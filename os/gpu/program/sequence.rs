// SPDX-License-Identifier: MIT
//! Record ordered compute runs and CE transfers in ONE channel pushbuffer.
//! Owns QMD run encoding, root, acquire and CAB5 sequencing. Capture import
//! builds a temporary index; no upload, polling, submission or owner loop.
use super::{
    layout::native_offsets,
    relocation::SlotAddresses,
    CoherentFlag, KernelSite, ProgramTemplate, RelocationSite, RelocationSlot,
};
use crate::gpu::{
    dma::{self, DmaCopy},
    entry::{self, DriverWindows, Prepared},
    launch::{self, LocalStorage},
    Error, Result,
};
use core::num::NonZeroUsize;

/// Driver stream recording, at the same hardware seam as native QMD/COPY
/// encoding. Models still supply their original entries, arguments and flags.
pub trait Stream {
    fn kernel(&mut self, entry: u32, parameters: &[u8], grid: [u32; 3],
        block: [u32; 3], shared: u32, cluster: Option<launch::Cluster>) -> Result<()>;
    fn copy(&mut self, source: u64, destination: u64, bytes: u32) -> Result<()>;
    fn flag(&mut self, _address: u64, _value: u32, _publish: bool) -> Result<()> { Err(Error::Unsupported) }
}

#[cfg(test)]
fn read_qmd(bytes: &[u8]) -> [u32; 96] {
    let mut q = [0; 96];
    for (word, raw) in q.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes(raw.try_into().unwrap());
    }
    q
}
/// Counters and extents of a completely recorded unpublished Program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recording {
    pub first_root: u64,
    pub bytes: usize,
    pub start: usize,
    pub words: usize,
    pub kernels: u32,
    pub roots: u32,
    pub copies: u32,
}

/// Data that can change between uses of one recorded copy dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOperands {
    pub source: u64,
    pub destination: u64,
    pub bytes: u32,
}

impl CopyOperands {
    /// Split the owner's mapped addresses into the retained COPY list.
    pub(crate) fn chunks(
        source: u64,
        destination: u64,
        bytes: u64,
        chunk: u64,
    ) -> impl Iterator<Item = Self> {
        (0..bytes).step_by(chunk as usize).map(move |offset| Self {
            source: source + offset,
            destination: destination + offset,
            bytes: (bytes - offset).min(chunk) as u32,
        })
    }
    pub(crate) fn with_release(self, release: u64, value: u32) -> DmaCopy {
        let Self { source, destination, bytes } = self;
        DmaCopy { source, destination, bytes, release, value }
    }
}

/// One encoded CE copy/acquire in an unpublished Program. It is command
/// metadata, never a completion or permission to reuse storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopySlot {
    at: usize,
    release: u64,
    value: u32,
    external: bool,
    pub(super) operands: CopyOperands,
}
impl CopySlot {
    pub const WORDS: usize = 17 + 6;

    /// Ordinal of a COPY emitted by on_stream, for the driver's graph update.
    pub fn stream_index(&self) -> usize { self.at }

    pub(super) fn bind(self, signal: u64, flag: Option<&CoherentFlag<'_>>) -> Self {
        let (release, value) = flag.map_or((signal, self.value), |flag| {
            (flag.range().address(), flag.value())
        });
        Self { release, value, ..self }
    }

    pub(super) fn write(&self, operands: CopyOperands, push: &mut [u32]) {
        let copy = operands.with_release(self.release, self.value).packet(false);
        let wait = launch::acquire_words(self.release, self.value, self.external);
        let packet = &mut push[self.at..self.at + Self::WORDS];
        let (command, acquire) = packet.split_at_mut(copy.len());
        command.copy_from_slice(&copy);
        acquire.copy_from_slice(&wait);
    }
}

pub struct Sequence<'a> {
    stream: Option<&'a mut dyn Stream>,
    stage: &'a mut [u8],
    addresses: SlotAddresses,
    push: &'a mut [u32],
    recording: Recording,
    root: Option<u64>,
    last: Option<usize>,
    windows: &'a DriverWindows,
    local: &'a LocalStorage,
    initialize: bool,
    final_value: u32,
    next: u32,
    run_value: u32,
    failed: Option<Error>,
    workers: &'a [CoherentFlag<'a>],
    descriptor_upload: Option<u32>,
    slots: &'a mut [RelocationSlot],
    relocations: usize,
    relocation_tail: usize,
    parameter_base: Option<usize>,
}
impl<'a> Sequence<'a> {
    fn note(&mut self, site: RelocationSite) {
        if self.failed.is_none() {
            if let Some(slot) = self.slots.get_mut(self.relocations) {
                *slot = RelocationSlot(Some(site));
                if let RelocationSite::Kernel(kernel) = site {
                    self.parameter_base = Some(kernel.start);
                }
                self.relocations += 1;
            } else {
                self.failed = Some(Error::Bounds);
            }
        }
    }

    fn record_qmd(
        &mut self,
        qmd: usize,
        end: usize,
        words: &mut [u32; 96],
        native: bool,
        site: RelocationSite,
    ) {
        let address = self.addresses.descriptors + qmd as u64;
        if let Some(tail) = self.last {
            if native {
                // Reuse Program/CB uploads while retaining input data invalidation.
                words[14] &= !((1 << 28) | (1 << 29));
                words[19] |= 2 << 16;
            }
            launch::chain(self.stage[tail..tail + 384].as_chunks_mut::<4>().0, address);
        }
        for (raw, word) in self.stage[qmd..qmd + 384].as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *raw = word.to_le_bytes();
        }
        if self.last.is_some() && self.failed.is_none() {
            let next = match &mut self.slots[self.relocation_tail].0 {
                Some(RelocationSite::Kernel(site)) => &mut site.next,
                Some(RelocationSite::Captured { next, .. }) => next,
                _ => unreachable!("the linked predecessor was recorded in this run"),
            };
            *next = NonZeroUsize::new(qmd);
        }
        self.relocation_tail = self.relocations;
        self.note(site);
        self.root.get_or_insert(address);
        self.recording.bytes = end;
        self.recording.kernels += 1;
        self.last = Some(qmd);
    }

    /// All storage is private, owner-charged and unposted. `signal` is one
    /// retained coherent release word. Channel::post initializes it to !value.
    /// Each intermediate producer uses a distinct value and is followed by an
    /// acquire BEFORE a later producer can overwrite it. None equals value or
    /// !value. Normally the tail QMD alone releases value with no later words.
    /// With timing, its intermediate release is acquired before the end report
    /// and final CE SYS release. Either form consumes every push word before
    /// the Channel ticket permits reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stage: &'a mut [u8],
        base: u64,
        push: &'a mut [u32],
        windows: &'a DriverWindows,
        local: &'a LocalStorage,
        signal: u64,
        value: u32,
        initialize: bool,
        slots: &'a mut [RelocationSlot],
        workers: &'a [CoherentFlag<'a>],
        descriptor_source: Option<u64>,
        reports: Option<u64>,
    ) -> Self {
        let mut sequence = Self {
            stream: None,
            stage,
            addresses: SlotAddresses { descriptors: base, descriptor_source, signal, reports },
            push,
            recording: Recording { first_root: 0, bytes: 0, start: 0, words: 0, kernels: 0, roots: 0, copies: 0 },
            root: None,
            last: None,
            windows,
            local,
            initialize,
            final_value: value,
            next: 1,
            run_value: 0,
            failed: None,
            workers,
            descriptor_upload: None,
            slots,
            relocations: 0,
            relocation_tail: 0,
            parameter_base: None,
        };
        if descriptor_source.is_some() {
            let value = sequence.value();
            sequence.words(&[0; CopySlot::WORDS]);
            sequence.descriptor_upload = Some(value);
            sequence.recording.copies = 1;
        }
        sequence
    }
    /// Vendor drivers own command storage, context windows and local memory.
    /// Empty native staging is never encoded, installed or submitted here.
    pub fn on_stream(stream: &'a mut dyn Stream) -> Self {
        const WINDOWS: DriverWindows = DriverWindows { shared: 0, local: 0 };
        const LOCAL: LocalStorage = LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 };
        let mut sequence = Self::new(&mut [], 0, &mut [], &WINDOWS, &LOCAL, 0, 0, false, &mut [], &[], None, None);
        sequence.stream = Some(stream);
        sequence
    }
    /// Driver recording has no native descriptor/template to install.
    pub fn finish_stream(self) -> Result<()> {
        self.failed.map_or(Ok(()), Err)
    }
    /// Extend this recording with an operation that can fail outside the GPU
    /// encoder, such as resolving a later graph operand.
    pub fn append<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let result = record(self);
        if result.is_err() {
            self.failed.get_or_insert(Error::Invalid);
        }
        result
    }

    fn value(&mut self) -> u32 {
        loop {
            let value = self.next;
            self.next = self.next + 1;
            if value != self.final_value && value != !self.final_value {
                return value;
            }
        }
    }
    fn words(&mut self, words: &[u32]) {
        let end = self.recording.words + words.len();
        self.push[self.recording.words..end].copy_from_slice(words);
        self.recording.words = end;
    }
    fn push_command(&mut self, site: RelocationSite) -> Result<()> {
        site.push_command(self.addresses, (self.windows, self.local), self.workers, |_, words| {
            self.words(words)
        })?;
        self.note(site);
        Ok(())
    }

    fn flush(&mut self, wait: bool) -> Result<()> {
        let Some(root) = self.root else {
            return Ok(());
        };
        let words = self.recording.words;
        let initialize = self.recording.roots == 0 && self.initialize;
        self.push_command(RelocationSite::Root {
            words, descriptor: (root - self.addresses.descriptors) as usize, initialize,
        })?;
        if wait {
            self.push_command(RelocationSite::Acquire {
                words: self.recording.words, value: self.run_value,
            })?;
        }
        if self.recording.roots == 0 {
            self.recording.first_root = root;
        }

        self.recording.roots = self.recording.roots + 1;
        self.root = None;
        self.last = None;
        self.run_value = 0;
        Ok(())
    }

    fn next_kernel(&mut self) -> Result<()> {
        if self.addresses.reports.is_some() && self.recording.kernels == 0 {
            let value = self.value();
            self.push_command(RelocationSite::Report { words: self.recording.words, end: false })?;
            // The ordered CE SYS release/acquire fences the report before compute.
            self.push_command(RelocationSite::Release { words: self.recording.words, value })?;
            self.push_command(RelocationSite::Acquire { words: self.recording.words, value })?;
        }
        if self.run_value == 0 {
            self.run_value = self.value();
        }
        Ok(())
    }

    /// Append one original entry to the dependent QMD run or vendor stream.
    /// Supply explicit cluster geometry and the retained vendor ordinal for a driver stream.
    pub fn kernel(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        cluster: Option<launch::Cluster>,
        vendor: Option<u32>,
    ) -> Result<()> {
        if let Some(ordinal) = vendor {
            return self.append(|sequence| {
                sequence.stream.as_mut().ok_or(Error::Invalid)?.kernel(ordinal, parameters, grid, block, shared, cluster)?;
                sequence.recording.kernels += 1;
                Ok(())
            });
        }
        self.append(|sequence| {
            sequence.next_kernel()?;
            let (bank, qmd, end) = native_offsets(sequence.recording.bytes, entry.constant0_bytes);
            let bank_va = sequence.addresses.descriptors + bank as u64;
            let constants = &mut sequence.stage[bank..qmd];
            let template = &template[..entry.constant0_bytes];
            constants[..template.len()].copy_from_slice(template);
            let entry = entry::rebind(entry, bank_va, constants, parameters, &*sequence.windows);
            let config = launch::Launch {
                program: entry.program,
                code_bytes: entry.code_bytes,
                registers: entry.registers,
                barriers: entry.barriers,
                shared_bytes: entry.shared_section_bytes + shared,
                local_bytes: entry.local_bytes,
                grid: grid,
                block: block,
                constants: entry.constants,
                release_address: sequence.addresses.signal,
                release_value: sequence.run_value,
            };
            let mut words = launch::qmd(&config, cluster)?;
            match cluster {
                Some(cluster) => launch::constant_geometry_cluster(constants, &config, cluster, shared),
                None => launch::constant_geometry(constants, &config),
            }
            constants[0x37c..0x380]
                .copy_from_slice(&(config.local_bytes.div_ceil(16) * 16).to_le_bytes());
            let arguments = KernelSite {
                bank,
                start: bank + entry.parameter_base as usize,
                bytes: entry.parameter_bytes as usize,
                qmd,
                next: None,
            };
            sequence.record_qmd(qmd, end, &mut words, true, RelocationSite::Kernel(arguments));
            Ok(())
        })
    }
    /// Bind a row-table value into an eight-byte ABI field; port zero uses readback.
    /// `base` is the recorded value times `scale`; the remaining bits stay fixed.
    pub fn argument(&mut self, parameter_offset: usize, port: u16, base: u64, scale: u64) {
        // Stream recordings consume this round's concrete operands. Native
        // relocations describe reuse of descriptors across later rounds.
        if self.stream.is_some() { return; }
        let parameter = self.parameter_base.unwrap() + parameter_offset;
        let offset = crate::gpu::gsp::wide(&self.stage, parameter) - base;
        self.note(RelocationSite::Argument { parameter, port, offset, scale });
    }
    fn captured(&mut self, words: &[u32; 96], input: Option<(usize, &[u8], u64, usize)>) -> Result<()> {
        self.append(|sequence| {
            sequence.next_kernel()?;
            let (bank, qmd, end) = native_offsets(sequence.recording.bytes, input.map_or(0, |(_, bytes, _, _)| bytes.len()));
            let mut words = launch::captured(words, sequence.addresses.signal, sequence.run_value);
            let site = if let Some((parameter, constants, source, parameters)) = input {
                let bytes = &mut sequence.stage[bank..bank + constants.len()];
                bytes.copy_from_slice(constants);
                bytes[parameter..parameter + 8].copy_from_slice(&source.to_le_bytes());
                RelocationSite::Kernel(KernelSite { bank,
                    start: bank + 0x380, bytes: parameters, qmd, next: None })
            } else { RelocationSite::Captured { qmd, next: None } };
            sequence.record_qmd(qmd, end, &mut words, false, site);
            if let RelocationSite::Kernel(site) = site {
                super::relocation::kernel(site, sequence.addresses, sequence.stage);
            }
            Ok(())
        })
    }
    /// Import an Image capture into the same retained Program as composition.
    /// Original descriptors run in capture rank order; declared worker waits
    /// use the Program's ports. Input roles bind the caller's retained records
    /// into declared CB0 parameters. The caller records outputs at the Image's
    /// declared patch point, before its consumer or after the captured tail.
    pub fn import_captured(
        &mut self,
        template: crate::image::GraphTemplate<'_>,
        mut input: impl FnMut(u32) -> Result<u64>,
        mut patch: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.append(|sequence| {
            // Index the rank table and worker waits once, before recording.
            let mut indices = alloc::vec![(None::<u32>, None::<crate::image::GraphWait>, None);
                template.qmds() as usize];
            for q in 0..template.qmds() {
                let rank = template.rank(q);
                if let Some(entry) = indices.get_mut(rank as usize) {
                    entry.0.get_or_insert(q);
                }
            }
            for i in 0..template.waits() {
                let wait = template.wait(i);
                if let Some(entry) = indices.get_mut(wait.consumer as usize) {
                    entry.1.get_or_insert(wait);
                }
            }
            for i in 0..template.inputs() {
                let (qmd, role, parameter, constants, parameters) = template.input(i);
                indices[qmd as usize].2 = Some((parameter, constants, input(role)?, parameters));
            }
            for &(q, _, _) in &indices {
                let Some(q) = q else { continue };
                if q == template.patch_before() { patch(sequence)?; }
                let words = template.qmd(q).words;
                if words[39] == 0 || words[40] & 0xffff == 0 || words[41] & 0xffff == 0 { continue; }
                if let Some(wait) = indices[q as usize].1 {
                    let flag = sequence.workers.iter().find(|flag|
                        flag.range().address() == wait.flag && flag.value() == wait.value)
                        .ok_or(Error::Missing)?;
                    sequence.wait_external(flag)?;
                } else {
                    sequence.captured(&words, indices[q as usize].2)?;
                }
            }
            if template.patch_before() == template.qmds() { patch(sequence)?; }
            Ok(())
        })
    }

    /// Record an acquired CE copy and return its unpublished command slot.
    /// An external flag, when supplied, receives the copy's SYS completion.
    /// The caller retains the mappings and excludes physical aliases.
    /// `patch` names the dynamic operand; `None` retains the recorded operands.
    pub fn copy(
        &mut self,
        source: u64,
        destination: u64,
        bytes: u32,
        flag: Option<&CoherentFlag<'_>>,
        patch: Option<usize>,
    ) -> Result<CopySlot> {
        self.append(|sequence| {
            if let Some(stream) = sequence.stream.as_mut() {
                stream.copy(source, destination, bytes)?;
                if let Some(flag) = flag { stream.flag(flag.range().address(), flag.value(), true)?; }
                let at = sequence.recording.copies as usize;
                sequence.recording.copies += 1;
                return Ok(CopySlot { at, release: 0, value: 0, external: false,
                    operands: CopyOperands { source, destination, bytes } });
            }
            let (release, value, port) = match flag {
                Some(flag) => (flag.range().address(), flag.value(), Some(sequence.worker_port(flag)?)),
                None => (sequence.addresses.signal, sequence.value(), None),
            };
            sequence.flush(true)?;
            let slot = CopySlot {
                at: sequence.recording.words,
                release,
                value,
                external: flag.is_some(),
                operands: CopyOperands { source, destination, bytes },
            };
            slot.write(slot.operands, sequence.push);
            // The slot write checked the full copy and acquire extent.
            sequence.recording.words += CopySlot::WORDS;
            sequence.recording.copies += 1;
            sequence.note(RelocationSite::Copy {
                slot, worker: port, patch, arguments: None,
            });
            Ok(slot)
        })
    }
    /// Relocate the last COPY's fixed-size operands through argument ports.
    pub fn copy_arguments(&mut self, [(source, from), (destination, to)]: [(u16, u64); 2]) {
        if self.stream.is_some() || self.failed.is_some() { return; }
        let RelocationSite::Copy { slot, arguments, .. } = self.slots[self.relocations - 1].0.as_mut().unwrap() else { unreachable!() };
        *arguments = Some([source, destination]);
        slot.operands.source -= from;
        slot.operands.destination -= to;
    }
    fn worker_port(&self, flag: &CoherentFlag<'_>) -> Result<usize> {
        self.workers.iter().position(|declared|
            declared.range().address() == flag.range().address() && declared.value() == flag.value())
            .ok_or(Error::Invalid)
    }

    /// Publish a CPU-visible H flag from the current compute run's real SYS
    /// completion. The run is closed so later kernels cannot move this release
    /// past its intended producer. Only finish_template() can release the Step ticket.
    /// Retain this fixed publication port and all data readers/writers through drainage.
    pub fn publish(&mut self, flag: &CoherentFlag<'_>) -> Result<()> {
        self.append(|sequence| {
            if let Some(stream) = sequence.stream.as_mut() {
                return stream.flag(flag.range().address(), flag.value(), true);
            }
            let port = sequence.worker_port(flag)?;
            let at = sequence.last.ok_or(Error::Invalid)?;
            let tail = sequence.stage[at..at + 384].as_chunks_mut::<4>().0;
            dma::secondary_release(tail, flag.range().address(), flag.value(), false);
            sequence.note(RelocationSite::WorkerPublish { qmd: at, port });
            sequence.flush(true)
        })
    }
    /// Wait for a cooperating external CPU/CE producer's X flag in this SAME
    /// pushbuffer. A new compute root after the wait retains the QMD SYS input
    /// barrier and data invalidations; a semaphore packet alone is insufficient.
    /// Producer success remains the enclosing Step's separate result.
    pub fn wait_external(&mut self, flag: &CoherentFlag<'_>) -> Result<()> {
        self.append(|sequence| {
            if let Some(stream) = sequence.stream.as_mut() {
                return stream.flag(flag.range().address(), flag.value(), false);
            }
            let port = sequence.worker_port(flag)?;
            sequence.flush(true)?;
            sequence.push_command(RelocationSite::WorkerAcquire { words: sequence.recording.words, port })
        })
    }
    /// Seal a Program and its complete relocation manifest for retention.
    pub fn finish_template(mut self) -> Result<ProgramTemplate<'a>> {
        if let Some(error) = self.failed { return Err(error); }
        if self.recording.kernels == 0 && self.recording.copies == 0 {
            return Err(Error::Invalid);
        }
        if let Some(value) = self.descriptor_upload {
            let slot = CopySlot {
                at: 0,
                release: self.addresses.signal,
                value,
                external: false,
                operands: self.addresses.descriptor_upload(self.recording.bytes),
            };
            slot.write(slot.operands, self.push);
            self.note(RelocationSite::DescriptorUpload(slot));
        }
        let timed = self.addresses.reports.is_some();
        let tail = self.last;
        if let Some(at) = tail {
            if !timed {
                self.stage[at + 68..at + 72].copy_from_slice(&self.final_value.to_le_bytes());
            }
            self.flush(timed)?;
        }
        if timed || tail.is_none() {
            // The final SYS release follows all preceding acquires and reports.
            if timed {
                self.push_command(RelocationSite::Report { words: self.recording.words, end: true })?;
            }
            self.push_command(RelocationSite::Release {
                words: self.recording.words, value: self.final_value,
            })?;
        }
        if let Some(error) = self.failed { return Err(error); }
        Ok(ProgramTemplate {
            addresses: self.addresses,
            recording: self.recording,
            descriptors: &self.stage[..self.recording.bytes],
            push_words: &self.push[..self.recording.words],
            relocations: &self.slots[..self.relocations],
            patch_end: 0,
        })
    }

}

#[cfg(test)]
#[path = "../../../tests/support/gpu_program.rs"]
mod test_support;

#[cfg(test)]
mod encoding_tests {
    use super::super::{TemplateStorage, Timing};
/// Grid, block and
/// parameters are data for this invocation, not model constants in the kernel.
struct Invocation {
    grid: [u32; 3],
    block: [u32; 3],
    dynamic_shared: u32,
    cluster: Option<launch::Cluster>,
    windows: DriverWindows,
    local: launch::LocalStorage,
    release_address: u64,
    release_value: u32,
}

    use super::*;
    fn assert_written(slot: &CopySlot, operands: CopyOperands, push: &[u32]) {
        let (copy, wait) = (operands.with_release(slot.release, slot.value).packet(false), launch::acquire_words(slot.release, slot.value, slot.external));
        assert!(push[slot.at..slot.at + CopySlot::WORDS].iter().copied().eq(copy.into_iter().chain(wait)));
    }
    use crate::gpu::launch::{ConstantBank, LocalStorage};
    #[repr(align(256))]
    struct Stage([u8; 8192]);
    fn prototype() -> Prepared {
        let mut constants = [ConstantBank::default(); 8];
        constants[0] = ConstantBank {
            address: 64,
            bytes: 0x380 + 1144,
        };
        Prepared {
            program: 0x400008000,
            image_bytes: 8192,
            constant0_bytes: 0x380 + 1144,
            code_bytes: 8192,
            registers: 32,
            barriers: 1,
            shared_section_bytes: 16384,
            local_bytes: 0,
            parameter_base: 0x380,
            parameter_bytes: 1144,
            constants,
        }
    }
    fn op() -> Invocation {
        Invocation {
            grid: [120, 2, 1],
            block: [256, 1, 1],
            dynamic_shared: 0,
            cluster: None,
            windows: DriverWindows {
                shared: 0x5000000000,
                local: 0x6000000000,
            },
            local: LocalStorage {
                address: 0x700000000,
                bytes: LocalStorage::requirements(256, 512).unwrap().1,
                bytes_per_thread: 256,
                tpc_slots: 512,
            },
            release_address: 0x60000a000,
            release_value: 91,
        }
    }
    #[test]
    fn retained_template_restores_descriptors_and_patches_declared_operands() {
        use crate::{
            gpu::program::{ProgramTemplate, Storage, TemplateStorage},
            memory::{state::transfer::MappedRange, Tier},
        };
        use core::cell::UnsafeCell;
        let mut owner = test_support::Owner::new();
        let target = owner.map(0x500000000, 8192);
        let source = owner.map_in(Tier::Ram, 0x400000000, 8192);
        let commands = owner.map_in(Tier::Ram, 0x600000000, 4096);
        let signal = MappedRange::new(&commands, 512, 4);
        let signal_cpu = UnsafeCell::new(0);
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let op = op();
        let mut trace = [RelocationSlot::EMPTY; 16];
        let mut sequence = Sequence::new(
            &mut stage.0, target.virtual_address(), &mut push,
            &op.windows, &op.local, signal.address(), 91, false,
            &mut trace, &[], Some(source.virtual_address()), None,
        );

        let copy = sequence.copy(0x420000000, 0x710000000, 4096, None, Some(0)).unwrap();
        sequence
            .kernel(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0; 1144],
                op.grid,
                op.block,
                0,
                None, None,
            )
            .unwrap();
        let recorded = sequence.finish_template().unwrap();
        let mut saved_stage = [0; 8192];
        let mut saved_push = [0; 128];
        let mut relocations = [RelocationSlot::EMPTY; 16];
        // The private descriptor upload also encodes a valid COPY packet.
        // It is not a patchable operand port, even when its slot and bytes match.
        let upload = super::super::relocation::sites(recorded.relocations)
            .find_map(|site| match site {
                RelocationSite::DescriptorUpload(slot) => Some(slot),
                _ => None,
            })
            .unwrap();
        assert_written(&upload, CopyOperands {
                    source: source.virtual_address(),
                    destination: target.virtual_address(),
                    bytes: recorded.recording.bytes as u32,
                },
                recorded.push_words,
            );
        let template = ProgramTemplate::retain(
            &recorded,
            TemplateStorage {
                descriptors: &mut saved_stage,
                push_words: &mut saved_push,
                relocations: &mut relocations,
            },
        );
        let before = stage.0;
        let original_push = push;

        // Simulate a device QMD modification and stale writable commands.
        stage.0.fill(0xff);
        push.fill(0xffffffff);
        let mut storage = Storage {
            descriptors: MappedRange::new(&target, 0, 8192),
            descriptor_source: Some(MappedRange::new(&source, 0, 8192)),
            descriptor_bytes: &mut stage.0,
            push: MappedRange::new(&commands, 0, 512),
            push_words: &mut push,
            signal,
            signal_cpu: &signal_cpu,
            value: 91,
            windows: op.windows,
            local: op.local,
            timing: None,
            initialize_context: false,
        };
        let operands = CopyOperands {
            source: 0x420002000,
            destination: 0x710000000,
            bytes: 8192,
        };
        let done = template
            .prepare(&mut storage, (&[operands], &|port| [][port]), false, false, &[], None)
            .unwrap();
        assert_eq!(&storage.descriptor_bytes[..done.bytes], &before[..done.bytes]);
        assert_eq!(storage.push_words[23 + 4], operands.source as u32);
        assert_eq!(storage.push_words[23 + 8], operands.bytes);
        assert_eq!(
            &storage.push_words[23 + 9..done.words],
            &original_push[23 + 9..done.words]
        );
        assert_eq!(&storage.push_words[..23], &original_push[..23]);
        // COPY ports also patch consecutive replays without restoring the template.
        let mut expected = original_push;
        for (current, bytes, copy_source) in [(false, 4096, 0x420003000), (true, 12, 0x420000004), (true, 4096, 0x420004000)] {
            let operands = CopyOperands { source: copy_source, bytes, destination: 0x710000000 };
            let replayed = template.prepare(&mut storage, (&[operands], &|port| [][port]), current, current, &[], None).unwrap();
            copy.write(operands, &mut expected);
            assert_eq!(replayed.start, if current { CopySlot::WORDS } else { 0 });
            assert_eq!(replayed.copies, done.copies - u32::from(current));
            assert_eq!(&storage.descriptor_bytes[..replayed.bytes], &before[..replayed.bytes]);
            assert_eq!(&storage.push_words[replayed.start..replayed.words], &expected[replayed.start..replayed.words]);
        }
    }

    #[test]
    fn worker_binding_uses_address_and_value_for_declared_and_reconstructed_flags() {
        use crate::{gpu::program::{ProgramTemplate, Storage, TemplateStorage},
            memory::{state::transfer::MappedRange, Tier}};
        use core::cell::UnsafeCell;
        let mut owner = test_support::Owner::new();
        let commands = owner.map_in(Tier::Ram, 0x600000000, 4096);
        let range = MappedRange::new(&commands, 1024, 4);
        let first = unsafe { CoherentFlag::after_prepare(range, 3) };
        let second = unsafe { CoherentFlag::after_prepare(range, 3) };
        let reconstructed = unsafe { CoherentFlag::after_prepare(range, 3) };
        let workers = [first, second];
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let mut sites = [RelocationSlot::EMPTY; 16];
        let mut sequence = Sequence::new(
            &mut stage.0, commands.virtual_address()+2048, &mut push,
            &op.windows, &op.local, commands.virtual_address()+512, 91, false,
            &mut sites, &workers, None, None,
        );
        sequence.wait_external(&workers[1]).unwrap();
        sequence.wait_external(&reconstructed).unwrap();
        sequence.copy(0x420000000, 0x710000000, 4, None, None).unwrap();
        let recorded = sequence.finish_template().unwrap();
        let mut saved_push = [0; 128];
        let mut saved_sites = [RelocationSlot::EMPTY; 16];
        let template = ProgramTemplate::retain(&recorded,
            TemplateStorage { descriptors: &mut [], push_words: &mut saved_push, relocations: &mut saved_sites });
        let new_first = unsafe { CoherentFlag::after_prepare(MappedRange::new(&commands, 1032, 4), 5) };
        let new_second = unsafe { CoherentFlag::after_prepare(MappedRange::new(&commands, 1036, 4), 7) };
        let workers = [new_first, new_second];
        let signal_cpu = UnsafeCell::new(0);
        let mut storage = Storage { timing: None, descriptors: MappedRange::new(&commands, 2048, 512),
            descriptor_source: None, descriptor_bytes: &mut stage.0, push: MappedRange::new(&commands, 0, 512),
            push_words: &mut push, signal: MappedRange::new(&commands, 512, 4), signal_cpu: &signal_cpu,
            value: 91, windows: op.windows, local: op.local, initialize_context: false };
        template.prepare(&mut storage, (&[], &|port| [][port]), false, false, &workers, None).unwrap();
        assert_eq!(&storage.push_words[..6], &launch::acquire_words(workers[0].range().address(), 5, true));
        assert_eq!(&storage.push_words[6..12], &launch::acquire_words(workers[0].range().address(), 5, true));
    }

    #[test]
    fn relocating_a_composed_program_with_workers_matches_direct_recording() {
        verify_relocated_composition(false, true);
        verify_relocated_composition(true, false);
    }

    fn verify_relocated_composition(initialize: bool, upload: bool) {
        use crate::{
            gpu::{
                page_tables::Mapping,
                program::{
                    ProgramTemplate, Storage,
                },
            },
            memory::{state::transfer::MappedRange, Tier},
            model::graph::{compose, Graph, Operand, Places, Writer},
        };
        use core::{cell::UnsafeCell, mem::MaybeUninit};

        #[repr(align(16))]
        struct Reports([UnsafeCell<u64>; 4]);

        struct Slot {
            descriptor: Stage,
            commands: [u32; 256],
            signal: UnsafeCell<u32>,
            reports: Reports,
        }
        impl Slot {
            fn new() -> Self {
                Self {
                    descriptor: Stage([0; 8192]),
                    commands: [0; 256],
                    signal: UnsafeCell::new(0),
                    reports: Reports(core::array::from_fn(|_| UnsafeCell::new(0))),
                }
            }

            fn storage<'a>(
                &'a mut self,
                maps: &'a (Mapping, Option<Mapping>, Mapping),
                initialize: bool,
            ) -> Storage<'a> {
                let op = op();
                let (descriptor, source, commands) = maps;
                let reports = MappedRange::new(commands, 1040, 32);
                let timing = unsafe { Timing::after_mapping(reports, &self.reports.0) };
                Storage {
                    timing: Some(timing),
                    descriptors: MappedRange::new(descriptor, 0, 8192),
                    descriptor_source: source.as_ref().map(|range| MappedRange::new(range, 0, 8192)),
                    descriptor_bytes: &mut self.descriptor.0,
                    push: MappedRange::new(commands, 0, 1024),
                    push_words: &mut self.commands,
                    signal: MappedRange::new(commands, 1024, 4),
                    signal_cpu: &self.signal,
                    value: 91,
                    windows: op.windows,
                    local: op.local,
                    initialize_context: initialize,
                }
            }
        }

        struct InputPort(u64);
        impl Places for InputPort {
            fn live(&self, layer: u32, role: u32) -> crate::Result<(u64, u64)> {
                if layer == 0 && role == 0 {
                    Ok((self.0, 8))
                } else {
                    Err(crate::Error::Invalid)
                }
            }
        }

        fn record<'a>(
            storage: &'a mut Storage<'_>,
            trace: &'a mut [RelocationSlot],
            workers: &'a [CoherentFlag<'a>],
            copies: [CopyOperands; 2],
            fixed_copy: CopyOperands,
            argument: [u8; 8],
            readback: MappedRange<'_>, patches: [Option<usize>; 3],
        ) -> (ProgramTemplate<'a>, [CopySlot; 3]) {
            let mut sequence = storage.record(trace, workers);
            let op = op();
            let prepared = prototype();
            let constant = [0; 0x380 + 1144];
            let live = Operand { kind: Operand::LIVE, index: 0 };
            let mut writer = Writer::<0, 0, 2, 16>::new([]);
            writer.stage("target", 0, 0, 0, 0, 0, &[live]).unwrap();
            writer.stage("tail", 0, 0, 0, 0, 1, &[live]).unwrap();
            let mut bytes = [0; 512];
            let used = writer.finish(&mut bytes).unwrap();
            let graph = Graph::parse(&bytes[..used]).unwrap();
            let ports = InputPort(u64::from_le_bytes(argument));
            let mut emit = |sequence: &mut Sequence<'a>,
                            name: &str,
                            layer: u32,
                            rows: u32,
                            operands: &[crate::model::graph::Resolved]| {
                assert_eq!((layer, rows, operands.len()), (0, 1, 1));
                let fill = match name {
                    "target" => 0x44,
                    "tail" => 0x66,
                    _ => return Err(Error::Unsupported),
                };
                let mut params = [fill; 1144];
                assert_eq!(
                    (operands[0].kind, operands[0].value, operands[0].bytes),
                    (Operand::LIVE, ports.0, 8),
                );
                params[..8].copy_from_slice(&operands[0].value.to_le_bytes());
                if name == "tail" {
                    params[1008..1016].copy_from_slice(&(readback.address() + 8).to_le_bytes());
                    params[1016..1024].copy_from_slice(&readback.address().to_le_bytes());
                }
                sequence.kernel(&prepared, &constant, &params, op.grid, op.block, 0, None, None)?;
                if name == "tail" {
                    sequence.argument(1008, 1, readback.address(), 1);
                    sequence.argument(1016, 0, readback.address(), 1);
                }
                Ok(())
            };
            assert_eq!(
                sequence.append(|s| compose(&graph, &ports, 0..1, 1, 1, (0, &[]), crate::gpu::Error::from, |op, l, r, o| emit(s, op, l, r, o))),
                Ok(1)
            );
            let captured = launch::qmd(
                &launch::Launch {
                    program: prepared.program,
                    code_bytes: prepared.code_bytes,
                    registers: prepared.registers,
                    barriers: prepared.barriers,
                    shared_bytes: prepared.shared_section_bytes,
                    local_bytes: prepared.local_bytes,
                    grid: op.grid,
                    block: op.block,
                    constants: prepared.constants,
                    release_address: op.release_address,
                    release_value: 42,
                },
                None,
            ).unwrap();
            sequence.captured(&captured, None).unwrap();
            sequence.publish(&workers[0]).unwrap();
            sequence.wait_external(&workers[1]).unwrap();
            let [first_copy, second_copy] = core::array::from_fn(|i| {
                let copy = copies[i];
                sequence.copy(copy.source, copy.destination, copy.bytes, None, patches[i]).unwrap()
            });
            sequence
                .copy(fixed_copy.source, fixed_copy.destination, fixed_copy.bytes, None, None)
                .unwrap();
            let worker_copy = sequence
                .copy(
                    fixed_copy.source,
                    fixed_copy.destination,
                    fixed_copy.bytes,
                    Some(&workers[2]), patches[2],
                )
                .unwrap();
            sequence.captured(&captured, Some((0x388, &constant, 0x700000000, prepared.parameter_bytes as usize))).unwrap();
            assert_eq!(
                sequence.append(|s| compose(&graph, &ports, 0..1, 2, 1, (0, &[]), crate::gpu::Error::from, |op, l, r, o| emit(s, op, l, r, o))),
                Ok(1)
            );
            (sequence.finish_template().unwrap(), [first_copy, second_copy, worker_copy])
        }

        let mut owner = test_support::Owner::new();
        let descriptor_tier = if upload { Tier::Vram } else { Tier::Ram };
        let from = (
            owner.map_in(descriptor_tier, 0x500000000, 8192),
            upload.then(|| owner.map_in(Tier::Ram, 0x410000000, 8192)),
            owner.map_in(Tier::Ram, 0x600000000, 4096),
        );
        let to = (
            owner.map_in(descriptor_tier, 0x520000000, 8192),
            upload.then(|| owner.map_in(Tier::Ram, 0x430000000, 8192)),
            owner.map_in(Tier::Ram, 0x620000000, 4096),
        );
        let original_flags = owner.map_in(Tier::Ram, 0x660000000, 4096);
        let rebound_flags = owner.map_in(Tier::Ram, 0x680000000, 4096);
        let old_h = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&original_flags, 0, 4), 3)
        };
        let old_x = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&original_flags, 4, 4), 3)
        };
        let new_h = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&rebound_flags, 8, 4), 9)
        };
        let new_x = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&rebound_flags, 12, 4), 9)
        };
        let old_copy_h = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&original_flags, 8, 4),
                3,
            )
        };
        let new_copy_h = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&rebound_flags, 16, 4),
                9,
            )
        };
        let old_workers = [old_h, old_x, old_copy_h];
        let workers = [new_h, new_x, new_copy_h];
        let input = owner.map_in(Tier::Ram, 0x460000000, 8192);
        let destination = owner.map(0x710000000, 8192);
        let old_copy = CopyOperands {
            source: input.virtual_address(),
            destination: destination.virtual_address(),
            bytes: 8192,
        };
        let new_copy = CopyOperands {
            source: old_copy.source + 4096,
            bytes: 4096,
            ..old_copy
        };
        let fixed_copy = CopyOperands {
            destination: old_copy.destination + 4096,
            bytes: 4096,
            ..old_copy
        };
        let argument = input.virtual_address().to_le_bytes();
        let old_readback = MappedRange::new(&from.2, 1088, 16);
        let new_readback = MappedRange::new(&to.2, 1104, 16);
        let same_readback = Some(old_readback);
        let moved_readback = Some(new_readback);

        let second_copy = CopyOperands {
            source: old_copy.source + 4096,
            destination: old_copy.destination + 4096,
            bytes: 4096,
        };
        let old_copies = [old_copy, second_copy];
        let new_copies = [
            new_copy,
            CopyOperands { source: second_copy.source + 1024, bytes: 2048, ..second_copy },
        ];
        let mut first = Slot::new();
        let mut storage = first.storage(&from, initialize);
        let mut sites = [MaybeUninit::uninit(); 64];
        let sites = RelocationSlot::initialize(&mut sites);
        let (recording, _) = record(
            &mut storage, sites, &old_workers, old_copies, fixed_copy, argument, old_readback, [Some(0), Some(1), None],
        );
        assert_eq!(recording.recording.kernels, 4);
        let capacity = recording.relocations.len();
        let mut source = [0; 8192];
        let mut commands = [0; 256];
        let source = &mut source[..recording.descriptors.len()];
        let commands = &mut commands[..recording.push_words.len()];
        let mut retained = [MaybeUninit::uninit(); 64];
        let retained = RelocationSlot::initialize(&mut retained[..capacity]);
        let storage = TemplateStorage {
            descriptors: source,
            push_words: commands,
            relocations: retained,
        };
        let template = ProgramTemplate::retain(&recording, storage);

        let mut reused = Slot::new();
        let mut original_slot = reused.storage(&from, initialize);
        let replayed = template
            .prepare(&mut original_slot, (&new_copies, &|port| [old_readback.address()][port]), false, false, &workers, same_readback)
            .unwrap();
        let mut direct = Slot::new();
        let mut direct_slot = direct.storage(&from, initialize);
        let mut direct_sites = [RelocationSlot::EMPTY; 22];
        let (direct, _) = record(
            &mut direct_slot,
            &mut direct_sites[..capacity],
            &workers,
            new_copies,
            fixed_copy,
            argument,
            old_readback, [Some(0), Some(1), None],
        );
        assert_eq!(replayed, direct.recording);
        assert_eq!(
            &original_slot.descriptor_bytes[..replayed.bytes],
            direct.descriptors
        );
        assert_eq!(&original_slot.push_words[..replayed.words], direct.push_words);

        let mut second = Slot::new();
        let mut target = second.storage(&to, initialize);
        let rebound = template
            .prepare(&mut target, (&new_copies, &|port| [new_readback.address()][port]), false, false, &workers, moved_readback)
            .unwrap();

        let mut fresh = Slot::new();
        let mut fresh_storage = fresh.storage(&to, initialize);
        let mut fresh_sites = [RelocationSlot::EMPTY; 22];
        let (fresh, _) = record(
            &mut fresh_storage,
            &mut fresh_sites[..capacity],
            &workers,
            new_copies,
            fixed_copy,
            argument,
            new_readback, [Some(0), Some(1), None],
        );
        assert_eq!(
            (rebound.roots, rebound.kernels, rebound.copies),
            (2, 4, 4 + u32::from(upload)),
        );
        assert_eq!(rebound, fresh.recording);
        assert_eq!(
            &target.descriptor_bytes[..rebound.bytes],
            fresh.descriptors
        );
        assert_eq!(&target.push_words[..rebound.words], fresh.push_words);
        let mut device = [0u8; 8192];
        device[..rebound.bytes].copy_from_slice(&target.descriptor_bytes[..rebound.bytes]);
        let skip = if upload { CopySlot::WORDS } else { 0 };
        let mut uploaded = 0;
        let mut again = rebound;
        for (copies, dependencies, base) in [(&old_copies, &old_workers[..], old_readback.address()),
            (&new_copies, &workers[..], new_readback.address())] {
            let workers = core::array::from_fn::<_, 3, _>(|port| {
                let flag = if port == 0 { &workers[0] } else { &dependencies[port] };
                unsafe { CoherentFlag::after_prepare(flag.range(), flag.value()) }
            });
            again = template
                .prepare(&mut target, (copies, &|port| [base][port]), true, true, &workers, moved_readback)
                .unwrap();
            if upload {
                // The Step's own COPY moves the changed bytes into the device image.
                let push = &target.push_words;
                let word = |at: usize| u64::from(push[at]);
                let (source, destination) = (word(3) << 32 | word(4), word(5) << 32 | word(6));
                let at = (destination - target.descriptors.address()) as usize;
                uploaded = push[8] as usize;
                assert_eq!(source - target.descriptor_source.unwrap().address(), at as u64);
                device[at..at + uploaded]
                    .copy_from_slice(&target.descriptor_bytes[at..at + uploaded]);
                assert_eq!(&device[..again.bytes], &target.descriptor_bytes[..again.bytes]);
            }
        }
        assert_eq!(again, fresh.recording);
        assert_eq!(&target.push_words[skip..again.words], &fresh.push_words[skip..]);
        assert_eq!(&target.descriptor_bytes[..again.bytes], fresh.descriptors);
        assert!(!upload || (0 < uploaded && uploaded < rebound.bytes));
        let unchanged = template.prepare(&mut target, (&new_copies, &|port| [new_readback.address()][port]), true, true, &workers, moved_readback).unwrap();
        assert_eq!((unchanged.start, unchanged.copies), (skip, rebound.copies - u32::from(upload)));
        let mut worker_descriptors = [0; 8192];
        let mut worker_commands = [0; 256];
        let mut worker_sites = [RelocationSlot::EMPTY; 22];
        let mut storage = first.storage(&from, initialize);
        let (recording, ports) = record(&mut storage, sites, &old_workers, old_copies, fixed_copy,
            argument, old_readback, [None, Some(0), Some(1)]);
        let worker_template = ProgramTemplate::retain(
            &recording,
            TemplateStorage {
                descriptors: &mut worker_descriptors,
                push_words: &mut worker_commands,
                relocations: &mut worker_sites[..capacity],
            },
        );
        let worker_data = CopyOperands {
            source: fixed_copy.source + 32,
            bytes: fixed_copy.bytes - 32,
            ..fixed_copy
        };
        let mut worker_slot = Slot::new();
        let mut worker_target = worker_slot.storage(&to, initialize);
        let moved = worker_template
            .prepare(&mut worker_target, (&[new_copies[1], worker_data], &|port| [new_readback.address()][port]), false, false, &workers, moved_readback)
            .unwrap();
        let push = &worker_target.push_words[..moved.words];
        assert_written(&ports[2].bind(worker_target.signal.address(), Some(&workers[2])), worker_data, push);
        assert_written(&ports[1].bind(worker_target.signal.address(), None), new_copies[1], push);
    }

    // A real Image directory fixture: three QMD records, their rank table,
    // and an optional worker dependency. The production parser admits it.
    fn capture_image(wait: bool, patch_before: u32) -> std::vec::Vec<u8> {
        let mut data = std::vec![0; 1376];
        let mut put = |at: usize, words: &[u32]| {
            for (raw, word) in data[at..].chunks_exact_mut(4).zip(words) {
                raw.copy_from_slice(&word.to_le_bytes());
            }
        };
        put(0, &[1, 88, 16, 0]);
        put(88, &[crate::image::TEMPLATE_WINDOW, 1, 0, patch_before, 152, 3,
            0, 0, 0, 0, 0, 1344, u32::from(wait), 1328, 0, 0]);
        for index in 0..3 {
            let mut qmd = [0; 96];
            qmd[14] = 5 << 20;
            qmd[32] = index;
            qmd[39] = u32::from(index != 1);
            qmd[40] = 1;
            qmd[41] = 1;
            qmd[42] = 0x123;
            put(152 + index as usize * 392 + 8, &qmd);
        }
        put(1328, &[2, 1, 0]);
        // QMD 2 is replaced by a wait on a declared Program worker.
        put(1344, &[0, 2, 0, 0, 0x1000, 6, 7, 0]);
        data
    }

    #[test]
    fn captured_templates_insert_declared_patch_in_rank_order_and_poison_failures() {
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let data = capture_image(false, 0);
        let template = crate::image::Graphs::parse(&data, 0).unwrap().get(0).unwrap();
        let original = template.qmd(2).words;
        let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
        let mut sequence = Sequence::new(
            &mut stage.0, 0x500000000, &mut push,
            &op.windows, &op.local, op.release_address, 91, false,
            modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
        );
        let mut patches = 0;
        sequence.import_captured(template, |_| panic!("No input declared"), |sequence| {
            patches += 1;
            sequence.copy(0x1000, 0x2000, 4, None, None)?;
            Ok(())
        }).unwrap();
        let done = sequence.finish_template().map(|program| program.recording).unwrap();
        assert_eq!(patches, 1);
        assert_eq!((done.kernels, done.roots, done.copies), (2, 2, 1));
        assert_eq!(done.first_root, 0x500000000);
        assert_eq!(read_qmd(&stage.0[..384])[32], 2);
        assert_eq!(read_qmd(&stage.0[..384])[42], original[42]);
        assert_eq!(read_qmd(&stage.0[512..896])[32], 0);
        assert_eq!(template.qmd(2).words, original);
        let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
        let mut sequence = Sequence::new(
            &mut stage.0, 0x500000000, &mut push,
            &op.windows, &op.local, op.release_address, 91, false,
            modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
        );
        assert_eq!(sequence.import_captured(template, |_| panic!("No input declared"), |_| Err(Error::Unsupported)),
            Err(Error::Unsupported));
        assert_eq!(sequence.finish_template().map(|program| program.recording), Err(Error::Invalid));
    }

    #[test]
    fn a_capture_tail_patch_runs_once_after_its_original_kernels() {
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let data = capture_image(false, 3);
        let template = crate::image::Graphs::parse(&data, 0).unwrap().get(0).unwrap();
        let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
        let mut sequence = Sequence::new(
            &mut stage.0, 0x500000000, &mut push,
            &op.windows, &op.local, op.release_address, 91, false,
            modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
        );
        let mut patches = 0;
        sequence.import_captured(template, |_| panic!("No input declared"), |sequence| {
            patches += 1;
            sequence.copy(0x1000, 0x2000, 4, None, None)?;
            Ok(())
        }).unwrap();
        let done = sequence.finish_template().map(|program| program.recording).unwrap();
        assert_eq!((patches, done.kernels, done.roots, done.copies), (1, 2, 1, 1));
        assert_eq!(read_qmd(&stage.0[..384])[32], 2);
        assert_eq!(read_qmd(&stage.0[512..896])[32], 0);
    }

    #[test]
    fn an_imported_capture_retains_opaque_constants_and_declared_worker_waits() {
        use crate::memory::state::transfer::MappedRange;
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let mut sites = [RelocationSlot::EMPTY; 16];
        let mut owner = test_support::Owner::new();
        let mapping = owner.map(0x600001000, 4096);
        let flag = unsafe { CoherentFlag::after_prepare(MappedRange::new(&mapping, 0, 4), 7) };
        let workers = core::slice::from_ref(&flag);
        let data = capture_image(true, u32::MAX);
        let template = crate::image::Graphs::parse(&data, 0).unwrap().get(0).unwrap();
        let original = template.qmd(0).words;
        let mut sequence = Sequence::new(
            &mut stage.0, 0x500000000, &mut push,
            &op.windows, &op.local, op.release_address, 91, false,
            &mut sites, &workers, None, None,
        );
        sequence.import_captured(template, |_| panic!("No input declared"), |_| panic!("No insertion declared")).unwrap();
        let compiled = sequence.finish_template().unwrap();
        assert_eq!(compiled.recording.kernels, 1);
        assert_eq!(&read_qmd(compiled.descriptors)[32..62], &original[32..62]);
        let wait = launch::acquire_words(flag.range().address(), 7, true);
        assert!(compiled.push_words.windows(wait.len()).any(|words| words == wait));
        assert!(super::super::relocation::sites(compiled.relocations).any(|site|
            matches!(site, RelocationSite::WorkerAcquire { port: 0, .. })));
        drop(compiled);
        owner.retire(mapping);
    }

    #[test]
    fn compute_copy_compute_is_one_recording_with_no_early_final_release() {
        let mut stage = Stage([0; 8192]);
        let mut push = [0u32; 128];
        let p = prototype();
        let op = op();
        let template = [0; 0x380 + 1144];
        let parameters = [0; 1144];
        let base = 0x500000000;
        let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
        let mut sequence = Sequence::new(
            &mut stage.0, base, &mut push,
            &op.windows, &op.local, op.release_address, 91, true,
            modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
        );
        sequence
            .kernel(
                &p,
                &template,
                &parameters,
                op.grid,
                op.block,
                op.dynamic_shared,
                None, None,
            )
            .unwrap();
        sequence.copy(0x600020000, 0x600030000, 4096, None, None).unwrap();
        sequence
            .kernel(
                &p,
                &template,
                &parameters,
                op.grid,
                op.block,
                op.dynamic_shared,
                None, None,
            )
            .unwrap();
        let done = sequence.finish_template().map(|program| program.recording).unwrap();
        assert_eq!(
            (done.kernels, done.roots, done.copies, done.words),
            (2, 2, 1, 62)
        );
        assert_eq!(read_qmd(&stage.0[2048..2432])[17], 1);
        assert_eq!(read_qmd(&stage.0[4608..4992])[17], 91);
        assert_eq!(
            &push[23..29],
            &launch::acquire_words(op.release_address, 1, false)
        );
        assert_eq!(
            &push[46..52],
            &launch::acquire_words(op.release_address, 2, false)
        );
        assert_eq!(&push[52..62], &launch::pushbuffer(base + 4608));
        // A caller may choose 1 as the final ticket value. Intermediate
        // producers must skip it (and its initialized complement).
        let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
        let mut seq = Sequence::new(
            &mut stage.0, base, &mut push,
            &op.windows, &op.local, op.release_address, 1, true,
            modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
        );
        seq.kernel(
            &p,
            &template,
            &parameters,
            op.grid,
            op.block,
            op.dynamic_shared,
            None, None,
        )
        .unwrap();
        seq.copy(0x600020000, 0x600030000, 4096, None, None).unwrap();
        seq.kernel(
            &p,
            &template,
            &parameters,
            op.grid,
            op.block,
            op.dynamic_shared,
            None, None,
        )
        .unwrap();
        seq.finish_template().map(|program| program.recording).unwrap();
        assert_eq!(read_qmd(&stage.0[2048..2432])[17], 2);
        assert_eq!(read_qmd(&stage.0[4608..4992])[17], 1);
        assert_eq!(
            &push[23..29],
            &launch::acquire_words(op.release_address, 2, false)
        );

    }
}
