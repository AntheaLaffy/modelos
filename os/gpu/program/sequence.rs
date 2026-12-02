// SPDX-License-Identifier: MIT
//! Record ordered compute runs and CE transfers in ONE channel pushbuffer.
//! Owns QMD run encoding, root, acquire and CAB5 sequencing. No allocation,
//! upload, polling, device submission, model policy or alternate owner loop.
use super::{
    layout::{emit_root, native_offsets},
    relocation::{SlotAddresses, Trace as RelocationTrace},
    CoherentFlag, KernelSite, RelocationSite, RelocationSlot,
};
use crate::gpu::{
    dma::{self, DmaCopy},
    entry::{self, DriverWindows, Prepared},
    launch::{self, LocalStorage},
    Error, Result,
};
use crate::memory::state::transfer::MappedRange;

// Private state for the current dependent compute run. Only Sequence owns
// its lifetime and may combine it with copy/wait operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Run {
    used: usize,
    root: Option<u64>,
    last: Option<usize>,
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
    pub words: usize,
    pub kernels: u32,
    pub roots: u32,
    pub copies: u32,
}

/// The private host bytes and relocation sites of a finished recording. Address operands still
/// name this recording's binding. A consumer installing a reusable template
/// must preserve that binding or patch the declared locations before use.
pub struct RecordedProgram<'a> {
    pub(super) layout: RecordedLayout,
    pub(super) addresses: SlotAddresses,
    pub(super) recording: Recording,
    pub(super) descriptors: &'a [u8],
    pub(super) push_words: &'a [u32],
    pub(super) relocations: &'a [RelocationSlot],
    pub(super) worker_sites: usize,
}

#[derive(Clone, Copy)]
pub(super) struct RecordedLayout {
    pub(super) windows: DriverWindows,
    pub(super) local: LocalStorage,
}

/// Data that can change between uses of one recorded copy dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOperands {
    pub source: u64,
    pub destination: u64,
    pub bytes: u32,
}

impl CopyOperands {
    pub(super) fn with_release(self, release: u64, value: u32) -> DmaCopy {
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
}
impl CopySlot {
    pub(super) const WORDS: usize = 17 + 6;

    /// Rebind only the data fields of previously recorded COPY slots.
    /// The owner supplies the recording's original command storage and
    /// retains its new operands through the Step fence.
    pub fn patch(patches: &[(Self, CopyOperands)], push: &mut [u32]) -> Result<()> {
        for (slot, operands) in patches {
            let command = &mut push[slot.at..slot.at + Self::WORDS];
            command[3..7].copy_from_slice(&[
                (operands.source >> 32) as u32,
                operands.source as u32,
                (operands.destination >> 32) as u32,
                operands.destination as u32,
            ]);
            command[8] = operands.bytes;
        }
        Ok(())
    }

    fn packets(&self, operands: CopyOperands) -> ([u32; 17], [u32; 6]) {
        (
            operands.with_release(self.release, self.value).packet(false),
            launch::acquire_words(self.release, self.value, self.external),
        )
    }

    pub(super) fn bind(self, signal: u64, flag: Option<&CoherentFlag<'_>>) -> Self {
        let (release, value) = flag.map_or((signal, self.value), |flag| {
            (flag.range().address(), flag.value())
        });
        Self { release, value, ..self }
    }

    pub(super) fn write(&self, operands: CopyOperands, push: &mut [u32]) {
        let (copy, wait) = self.packets(operands);
        let packet = &mut push[self.at..self.at + Self::WORDS];
        let (command, acquire) = packet.split_at_mut(copy.len());
        command.copy_from_slice(&copy);
        acquire.copy_from_slice(&wait);
    }
}

pub struct Sequence<'a> {
    stage: &'a mut [u8],
    base: u64,
    push: &'a mut [u32],
    words: usize,
    list: Run,
    windows: &'a DriverWindows,
    local: &'a LocalStorage,
    initialize: bool,
    signal: u64,
    timing: Option<u64>,
    final_value: u32,
    next: u32,
    run_value: u32,
    first_root: u64,
    kernels: u32,
    roots: u32,
    copies: u32,
    failed: bool,
    workers: &'a [&'a CoherentFlag<'a>],
    descriptor_upload: Option<(u64, u32)>,
    relocations: Option<RelocationTrace<'a>>,
}
impl<'a> Sequence<'a> {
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
    ) -> Result<Self> {
        Ok(Self {
            stage,
            base,
            push,
            words: 0,
            list: Run::default(),
            windows,
            local,
            initialize,
            signal,
            timing: None,
            final_value: value,
            next: 1,
            run_value: 0,
            first_root: 0,
            kernels: 0,
            roots: 0,
            copies: 0,
            failed: false,
            workers: &[],
            descriptor_upload: None,
            relocations: None,
        })
    }
    /// Extend this recording with an operation that can fail outside the GPU
    /// encoder, such as resolving a later graph operand.
    pub fn append<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let result = record(self);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    /// Declare relocation storage and worker ports before emitting commands.
    pub fn with_relocations(
        mut self,
        slots: &'a mut [RelocationSlot],
        workers: &'a [&'a CoherentFlag<'a>],
    ) -> Result<Self> {
        self.relocations = Some(RelocationTrace::new(slots));
        self.workers = workers;
        Ok(self)
    }

    fn note_relocation(&mut self, site: RelocationSite) {
        if let Some(trace) = &mut self.relocations {
            trace.note(site);
        }
    }

    /// Record timestamps around device execution. The publisher validates the
    /// retained 32-byte coherent range against every command/data alias.
    pub fn time_interval(&mut self, address: u64) -> Result<()> {
        self.append(|sequence| {
            sequence.timing = Some(address);
            Ok(())
        })
    }
    fn start_timing(&mut self) -> Result<()> {
        if self.timing.is_some() && self.kernels == 0 {
            let value = self.value();
            self.push_command(RelocationSite::Report { words: self.words, end: false })?;
            // The ordered CE SYS release/acquire fences the report before compute.
            self.push_command(RelocationSite::Release { words: self.words, value })?;
            self.push_command(RelocationSite::Acquire { words: self.words, value })?;
        }
        Ok(())
    }
    /// Reserve one existing CAB5 transfer/acquire ahead of all compute roots.
    /// `source` is the actual coherent alias backing `stage`; `base` is its
    /// distinct device destination. The owner excludes physical aliases and
    /// retains both mappings until the final Step fence. No host post or wait.
    pub fn upload_descriptors(&mut self, source: u64) -> Result<()> {
        self.append(|sequence| {
            let value = sequence.value();
            sequence.words(&[0; CopySlot::WORDS])?;
            sequence.descriptor_upload = Some((source, value));
            sequence.copies = 1;
            Ok(())
        })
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
    fn words(&mut self, words: &[u32]) -> Result<()> {
        let end = self.words + words.len();
        self.push[self.words..end].copy_from_slice(words);
        self.words = end;
        Ok(())
    }
    fn push_command(&mut self, site: RelocationSite) -> Result<()> {
        site.push_command(self.addresses(), (self.windows, self.local), self.workers, |_, words| {
            self.words(words)
        })?;
        self.note_relocation(site);
        Ok(())
    }

    fn flush(&mut self, wait: bool) -> Result<()> {
        let Some(root) = self.list.root else {
            return Ok(());
        };
        let words = self.words;
        let initialize = self.roots == 0 && self.initialize;
        let context = initialize.then_some((self.windows, self.local));
        emit_root(root, context, |root| self.words(root))?;
        self.note_relocation(RelocationSite::Root {
            words, descriptor: (root - self.base) as usize, initialize,
        });
        if wait {
            self.push_command(RelocationSite::Acquire {
                words: self.words, value: self.run_value,
            })?;
        }
        if self.roots == 0 {
            self.first_root = root;
        }

        self.roots = self.roots + 1;
        self.list = Run {
            used: self.list.used,
            ..Run::default()
        };
        self.run_value = 0;
        Ok(())
    }

    fn next_kernel(&mut self) -> Result<u32> {
        self.start_timing()?;
        if self.run_value == 0 {
            self.run_value = self.value();
        }
        Ok(self.kernels + 1)
    }

    /// Append one original entry to the current dependent QMD run.
    /// Supply a cluster when the launch requires explicit GPC geometry.
    pub fn kernel(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        cluster: Option<launch::Cluster>,
    ) -> Result<()> {
        self.append(|sequence| {
            let count = sequence.next_kernel()?;
            let chained = sequence.list.last.is_some();
            let (bank, qmd, end) = native_offsets(sequence.list.used, entry.constant0_bytes);
            let bank_va = sequence.base + bank as u64;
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
                release_address: sequence.signal,
                release_value: sequence.run_value,
            };
            let mut words = launch::qmd_with_local(&config, &*sequence.local, cluster)?;
            match cluster {
                Some(cluster) => launch::constant_geometry_cluster(constants, &config, cluster, shared),
                None => launch::constant_geometry(constants, &config),
            }
            constants[0x37c..0x380]
                .copy_from_slice(&(config.local_bytes.div_ceil(16) * 16).to_le_bytes());
            let address = sequence.base + qmd as u64;
            if let Some(tail) = sequence.list.last {
                launch::chain_inputs(&mut words, false);
                launch::chain(sequence.stage[tail..tail + 384].as_chunks_mut::<4>().0, address);
            }
            for (raw, word) in sequence.stage[qmd..qmd + 384].as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *raw = word.to_le_bytes();
            }
            sequence.list.root.get_or_insert(address);
            sequence.list.used = end;
            sequence.list.last = Some(qmd);
            let arguments = KernelSite {
                bank,
                bank_bytes: entry.constant0_bytes,
                start: bank + entry.parameter_base as usize,
                bytes: entry.parameter_bytes as usize,
                qmd,
                next: None,
            };
            sequence.kernels = count;
            if let Some(trace) = &mut sequence.relocations {
                trace.kernel(RelocationSite::Kernel(arguments), arguments.qmd, chained);
            }
            Ok(())
        })
    }
    /// Declare the slot-local output address in the preceding native kernel.
    /// The offset is relative to that kernel's parameter payload. The model
    /// supplies the full byte footprint written through the encoded address.
    /// Declare disjoint fields of the same output range consecutively.
    /// Each declaration uses one entry in the charged relocation table.
    pub fn readback_argument(
        &mut self,
        parameter_offset: usize,
        range: MappedRange<'_>,
        _bytes: u64,
    ) -> Result<()> {
        self.append(|sequence| {
            let trace = sequence.relocations.as_mut().unwrap();
            let parameter = trace.readback_parameter(parameter_offset);
            let address = crate::gpu::gsp::wide(&sequence.stage, parameter);
            let offset = address - range.address();
            trace.note(RelocationSite::Readback { parameter, offset });
            Ok(())
        })
    }
    /// Record an acquired CE copy and return its unpublished command slot.
    /// An external flag, when supplied, receives the copy's SYS completion.
    /// The caller retains the mappings and excludes physical aliases.
    pub fn copy(
        &mut self,
        source: u64,
        destination: u64,
        bytes: u32,
        flag: Option<&CoherentFlag<'_>>,
    ) -> Result<CopySlot> {
        self.append(|sequence| {
            let (release, value, port) = match flag {
                Some(flag) => (flag.range().address(), flag.value(), sequence.worker_port(flag)?),
                None => (sequence.signal, sequence.value(), None),
            };
            let count = sequence.copies + 1;
            sequence.flush(true)?;
            let slot = CopySlot {
                at: sequence.words,
                release,
                value,
                external: flag.is_some(),
            };
            let operands = CopyOperands {
                source,
                destination,
                bytes,
            };
            slot.write(operands, sequence.push);
            // The slot write checked the full copy and acquire extent.
            sequence.words += CopySlot::WORDS;
            sequence.copies = count;
            sequence.note_relocation(RelocationSite::Copy {
                slot, operands, worker: port, patch: None,
            });
            Ok(slot)
        })
    }
    fn worker_port(&mut self, flag: &CoherentFlag<'_>) -> Result<Option<usize>> {
        if self.workers.is_empty() {
            if let Some(trace) = &mut self.relocations {
                trace.unsupported();
            }
            return Ok(None);
        }
        self.workers
            .iter()
            .position(|declared| core::ptr::eq(*declared, flag))
            .map(Some)
            .ok_or(Error::Invalid)
    }

    /// Publish a CPU-visible H flag from the current compute run's real SYS
    /// completion. The run is closed so later kernels cannot move this release
    /// past its intended producer. Only finish() can release the Step ticket.
    /// Retain this flag and all data writers/readers through actual drainage.
    pub fn publish(&mut self, flag: &CoherentFlag<'_>) -> Result<()> {
        self.append(|sequence| {
            let port = sequence.worker_port(flag)?;
            let at = sequence.list.last.ok_or(Error::Invalid)?;
            let tail = sequence.stage[at..at + 384].as_chunks_mut::<4>().0;
            dma::secondary_release(tail, flag.range().address(), flag.value(), false);
            if let Some(port) = port {
                sequence.note_relocation(RelocationSite::WorkerPublish { qmd: at, port });
            }
            sequence.flush(true)
        })
    }
    /// Wait for a cooperating external CPU/CE producer's X flag in this SAME
    /// pushbuffer. A new compute root after the wait retains the QMD SYS input
    /// barrier and data invalidations; a semaphore packet alone is insufficient.
    /// Producer success remains the enclosing Step's separate result.
    pub fn wait_external(&mut self, flag: &CoherentFlag<'_>) -> Result<()> {
        self.append(|sequence| {
            let port = sequence.worker_port(flag)?;
            let wait = launch::acquire_words(flag.range().address(), flag.value(), true);
            sequence.flush(true)?;
            let words = sequence.words;
            sequence.words(&wait)?;
            if let Some(port) = port {
                sequence.note_relocation(RelocationSite::WorkerAcquire { words, port });
            }
            Ok(())
        })
    }
    /// Seal a Program and its complete relocation manifest for retention.
    pub fn finish_template(mut self) -> Result<RecordedProgram<'a>> {
        let recording = self.finish()?;
        let addresses = self.addresses();
        let descriptors = &self.stage[..recording.bytes];
        let push_words = &self.push[..recording.words];
        let layout = RecordedLayout {
            windows: *self.windows,
            local: *self.local,
        };
        let (relocations, worker_sites) = self
            .relocations.ok_or(Error::Unsupported)?.finish()?;
        Ok(RecordedProgram {
            addresses,
            layout,
            recording,
            descriptors,
            push_words,
            relocations,
            worker_sites,
        })
    }

    fn addresses(&self) -> SlotAddresses {
        SlotAddresses {
            descriptors: self.base,
            descriptor_source: self.descriptor_upload.map(|(source, _)| source),
            signal: self.signal,
            reports: self.timing,
        }
    }

    /// A nonempty source plan ends in compute or an acquired copy. On any prior failure, no Recording
    /// is returned even if a caller ignored the earlier error. Unused private
    /// staging may be dirty; it is never a ready Program.
    pub fn finish(&mut self) -> Result<Recording> {
        if self.failed || (self.kernels == 0 && self.copies == 0) {
            return Err(Error::Invalid);
        }
        if let Some((_, value)) = self.descriptor_upload {
            let slot = CopySlot {
                at: 0,
                release: self.signal,
                value,
                external: false,
            };
            slot.write(self.addresses().descriptor_upload(self.list.used), self.push);
            self.note_relocation(RelocationSite::DescriptorUpload(slot));
        }
        if let Some(at) = self.list.last {
            if self.timing.is_none() {
                self.stage[at + 68..at + 72].copy_from_slice(&self.final_value.to_le_bytes());
                self.flush(false)?;
                return Ok(self.recording());
            }
            // Fence the last QMD before issuing the end report.
            self.flush(true)?;
        }
        // A final copy already closed its preceding run.
        // The CE SYS release follows all preceding acquires and timing reports.
        if self.timing.is_some() {
            self.push_command(RelocationSite::Report { words: self.words, end: true })?;
        }
        self.push_command(RelocationSite::Release {
            words: self.words, value: self.final_value,
        })?;
        Ok(self.recording())
    }

    fn recording(&self) -> Recording {
        Recording {
            first_root: self.first_root,
            bytes: self.list.used,
            words: self.words,
            kernels: self.kernels,
            roots: self.roots,
            copies: self.copies,
        }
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
        let (copy, wait) = slot.packets(operands);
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
            model::graph::{ShapeClassId, TemplateKey},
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
            &mut stage.0,
            target.virtual_address(),
            &mut push,
            &op.windows,
            &op.local,
            signal.address(),
            91,
            false,
        )
        .unwrap()
        .with_relocations(&mut trace, &[])
        .unwrap();
        sequence
            .upload_descriptors(source.virtual_address())
            .unwrap();
        let copy = sequence.copy(0x420000000, 0x710000000, 4096, None).unwrap();
        sequence
            .kernel(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0; 1144],
                op.grid,
                op.block,
                0,
                None,
            )
            .unwrap();
        let recorded = sequence.finish_template().unwrap();
        let mut saved_stage = [0; 8192];
        let mut saved_push = [0; 128];
        let mut relocations = [RelocationSlot::EMPTY; 16];
        let key = TemplateKey {
            image: target.object(),
            shape: ShapeClassId(1),
            pass: None, mask: 1,
        };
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
            key,
            &recorded,
            &[copy],
            TemplateStorage {
                descriptors: &mut saved_stage,
                push_words: &mut saved_push,
                relocations: &mut relocations,
            },
        )
        .ok()
        .unwrap();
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
            .prepare(&mut storage, &[operands], false, &[], None)
            .unwrap();
        assert_eq!(template.key(), key);
        assert_eq!(&storage.descriptor_bytes[..done.bytes], &before[..done.bytes]);
        assert_eq!(storage.push_words[23 + 4], operands.source as u32);
        assert_eq!(storage.push_words[23 + 8], operands.bytes);
        assert_eq!(
            &storage.push_words[23 + 9..done.words],
            &original_push[23 + 9..done.words]
        );
        assert_eq!(&storage.push_words[..23], &original_push[..23]);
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
            model::graph::{compose, Graph, Operand, Places, ShapeClassId, TemplateKey, Writer},
        };
        use core::{cell::UnsafeCell, mem::MaybeUninit, sync::atomic::AtomicU32};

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
                let timing = unsafe { Timing::after_mapping(reports, &self.reports.0) }.unwrap();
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
            workers: &'a [&'a CoherentFlag<'a>],
            copies: [CopyOperands; 2],
            fixed_copy: CopyOperands,
            argument: [u8; 8],
            readback: MappedRange<'_>,
        ) -> (RecordedProgram<'a>, [CopySlot; 3]) {
            let mut sequence = storage.record(Some(trace), workers).unwrap();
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
                sequence.kernel(&prepared, &constant, &params, op.grid, op.block, 0, None)?;
                if name == "tail" {
                    sequence.readback_argument(1008, readback, 8)?;
                    sequence.readback_argument(1016, readback, 8)?;
                }
                Ok(())
            };
            assert_eq!(
                sequence.append(|s| compose(&graph, &ports, 0..1, 1, 1, 0, crate::gpu::Error::from, |op, l, r, o| emit(s, op, l, r, o))),
                Ok(1)
            );
            sequence.publish(workers[0]).unwrap();
            sequence.wait_external(workers[1]).unwrap();
            let [first_copy, second_copy] = copies.map(|copy| {
                sequence.copy(copy.source, copy.destination, copy.bytes, None).unwrap()
            });
            sequence
                .copy(fixed_copy.source, fixed_copy.destination, fixed_copy.bytes, None)
                .unwrap();
            let worker_copy = sequence
                .copy(
                    fixed_copy.source,
                    fixed_copy.destination,
                    fixed_copy.bytes,
                    Some(workers[2]),
                )
                .unwrap();
            assert_eq!(
                sequence.append(|s| compose(&graph, &ports, 0..1, 2, 1, 0, crate::gpu::Error::from, |op, l, r, o| emit(s, op, l, r, o))),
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
        let original_h = AtomicU32::new(0);
        let original_x = AtomicU32::new(0);
        let original_copy_h = AtomicU32::new(0);
        let rebound_h = AtomicU32::new(0);
        let rebound_x = AtomicU32::new(0);
        let rebound_copy_h = AtomicU32::new(0);
        let old_h = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&original_flags, 0, 4), &original_h, 3)
        }.unwrap();
        let old_x = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&original_flags, 4, 4), &original_x, 3)
        }.unwrap();
        let new_h = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&rebound_flags, 8, 4), &rebound_h, 9)
        }.unwrap();
        let new_x = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&rebound_flags, 12, 4), &rebound_x, 9)
        }.unwrap();
        let old_copy_h = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&original_flags, 8, 4),
                &original_copy_h,
                3,
            )
        }.unwrap();
        let new_copy_h = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&rebound_flags, 16, 4),
                &rebound_copy_h,
                9,
            )
        }.unwrap();
        let old_workers = [&old_h, &old_x, &old_copy_h];
        let workers = [&new_h, &new_x, &new_copy_h];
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
        let same_readback = Some((old_readback, old_readback));
        let moved_readback = Some((old_readback, new_readback));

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
        let (recording, ports) = record(
            &mut storage, sites, &old_workers, old_copies, fixed_copy, argument, old_readback,
        );
        assert_eq!(recording.recording.kernels, 2);
        let capacity = recording.relocations.len();
        let mut source = [0; 8192];
        let mut commands = [0; 256];
        let source = &mut source[..recording.descriptors.len()];
        let commands = &mut commands[..recording.push_words.len()];
        let mut retained = [MaybeUninit::uninit(); 64];
        let retained = RelocationSlot::initialize(&mut retained[..capacity]);
        let key = TemplateKey {
            image: input.object(),
            shape: ShapeClassId(3),
            pass: None, mask: 1,
        };
        let storage = TemplateStorage {
            descriptors: source,
            push_words: commands,
            relocations: retained,
        };
        let template = match ProgramTemplate::retain(
            key,
            &recording,
            &ports[..2],
            storage,
        ) {
            Ok(template) => template,
            Err((error, _)) => panic!("retry with sufficient storage failed: {error:?}"),
        };

        let mut reused = Slot::new();
        let mut original_slot = reused.storage(&from, initialize);
        let replayed = template
            .prepare(&mut original_slot, &new_copies, false, &workers, same_readback)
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
            old_readback,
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
            .prepare(&mut target, &new_copies, false, &workers, moved_readback)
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
            new_readback,
        );
        assert_eq!(
            (rebound.roots, rebound.kernels, rebound.copies),
            (2, 2, 4 + u32::from(upload)),
        );
        assert_eq!(rebound, fresh.recording);
        assert_eq!(
            &target.descriptor_bytes[..rebound.bytes],
            fresh.descriptors
        );
        assert_eq!(&target.push_words[..rebound.words], fresh.push_words);
        // A later bind of the same Program into the slot an earlier accepted
        // Step left it in writes only the per-Step sites, uploads only the
        // descriptor bytes they changed and still equals a fresh bind.
        let mut device = [0u8; 8192];
        device[..rebound.bytes].copy_from_slice(&target.descriptor_bytes[..rebound.bytes]);
        let skip = if upload { CopySlot::WORDS } else { 0 };
        let mut uploaded = 0;
        let mut again = rebound;
        for (copies, workers) in [(&old_copies, &old_workers[..]), (&new_copies, &workers[..])] {
            again = template
                .prepare(&mut target, copies, true, workers, moved_readback)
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

        // An ordinary port and a worker port may be patched together, in
        // declared order independent of the worker event's recording order.
        let mut worker_descriptors = [0; 8192];
        let mut worker_commands = [0; 256];
        let mut worker_sites = [RelocationSlot::EMPTY; 22];
        let worker_template = ProgramTemplate::retain(
            key,
            &recording,
            &[ports[1], ports[2]],
            TemplateStorage {
                descriptors: &mut worker_descriptors,
                push_words: &mut worker_commands,
                relocations: &mut worker_sites[..capacity],
            },
        )
        .ok()
        .unwrap();
        let worker_data = CopyOperands {
            source: fixed_copy.source + 32,
            bytes: fixed_copy.bytes - 32,
            ..fixed_copy
        };
        let mut worker_slot = Slot::new();
        let mut worker_target = worker_slot.storage(&to, initialize);
        let moved = worker_template
            .prepare(&mut worker_target, &[new_copies[1], worker_data], false, &workers, moved_readback)
            .unwrap();
        let push = &worker_target.push_words[..moved.words];
        assert_written(&ports[2].bind(worker_target.signal.address(), Some(workers[2])), worker_data, push);
        assert_written(&ports[1].bind(worker_target.signal.address(), None), new_copies[1], push);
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
        let mut sequence = Sequence::new(
            &mut stage.0,
            base,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            91,
            true,
        )
        .unwrap();
        sequence
            .kernel(
                &p,
                &template,
                &parameters,
                op.grid,
                op.block,
                op.dynamic_shared,
                None,
            )
            .unwrap();
        sequence.copy(0x600020000, 0x600030000, 4096, None).unwrap();
        sequence
            .kernel(
                &p,
                &template,
                &parameters,
                op.grid,
                op.block,
                op.dynamic_shared,
                None,
            )
            .unwrap();
        let done = sequence.finish().unwrap();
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
        let mut seq = Sequence::new(
            &mut stage.0,
            base,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            1,
            true,
        )
        .unwrap();
        seq.kernel(
            &p,
            &template,
            &parameters,
            op.grid,
            op.block,
            op.dynamic_shared,
            None,
        )
        .unwrap();
        seq.copy(0x600020000, 0x600030000, 4096, None).unwrap();
        seq.kernel(
            &p,
            &template,
            &parameters,
            op.grid,
            op.block,
            op.dynamic_shared,
            None,
        )
        .unwrap();
        seq.finish().unwrap();
        assert_eq!(read_qmd(&stage.0[2048..2432])[17], 2);
        assert_eq!(read_qmd(&stage.0[4608..4992])[17], 1);
        assert_eq!(
            &push[23..29],
            &launch::acquire_words(op.release_address, 2, false)
        );

    }
}
