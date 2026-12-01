// SPDX-License-Identifier: MIT
//! Record ordered compute runs and CE transfers in ONE channel pushbuffer.
//! Owns QMD run encoding, root, acquire and CAB5 sequencing. No allocation,
//! upload, polling, device submission, model policy or alternate owner loop.
use super::{
    layout::{captured_offsets, emit_root, native_offsets},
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
impl Run {
    fn record(
        &mut self,
        stage: &mut [u8],
        base: u64,
        qmd: usize,
        end: usize,
        words: &mut [u32; 96],
        native: bool,
    ) {
        let address = base + qmd as u64;
        if let Some(tail) = self.last {
            if native {
                launch::chain_inputs(words, false);
            }
            launch::chain(stage[tail..tail + 384].as_chunks_mut::<4>().0, address);
        }
        write_qmd(&mut stage[qmd..qmd + 384], words);
        self.root.get_or_insert(address);
        self.used = end;
        self.last = Some(qmd);
    }
}

#[cfg(test)]
fn read_qmd(bytes: &[u8]) -> [u32; 96] {
    let mut q = [0; 96];
    for (word, raw) in q.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes(raw.try_into().unwrap());
    }
    q
}
fn write_qmd(bytes: &mut [u8], qmd: &[u32; 96]) {
    for (raw, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(qmd) {
        *raw = word.to_le_bytes();
    }
}

/// Place one captured QMD in the run, chained after the previous one exactly
/// as the native encoder chains its own. The QMD's constant banks are the
/// Image's (already initialized at their alias VAs), unless the caller supplies
/// a complete replacement CB0. That bank is copied into the same retained
/// descriptor storage; all other captured constants and launch fields stay.
fn encode_captured(
    list: &mut Run,
    stage: &mut [u8],
    device_va: u64,
    captured: &[u32; 96],
    release_address: u64,
    release_value: u32,
    progress: Option<(u64, u32)>,
    constant0: Option<(&[u8], &mut dyn FnMut(&mut [u8]) -> Result<()>)>,
) -> Result<usize> {
    let constant0_bytes = constant0.as_ref().map_or(0, |(bytes, _)| bytes.len());
    let (bank, qmd, end) = captured_offsets(list.used, constant0_bytes);
    let mut words = launch::captured(captured, release_address, release_value, progress)?;
    if let Some((bytes, rebind)) = constant0 {
        let address = device_va + bank as u64;
        // CB0's address is in 64-byte units. Its extent, validity and cache
        // fields remain exactly those of the original launch.
        words[42] = (address >> 6) as u32;
        words[43] = (words[43] & !0x7ffff) | (address >> 38) as u32;
        let bank = &mut stage[bank..end];
        bank.copy_from_slice(bytes);
        rebind(bank)?;
    }
    // Preserve the captured consumer's CWD membar bits.
    list.record(stage, device_va, qmd, end, &mut words, false);
    Ok(qmd)
}

/// A Program's descriptor region its CPU worker records into (`worker_run`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerRun {
    at: usize,
    bytes: usize,
    base: u64,
    signal: u64,
    value: u32,
}
impl WorkerRun {
    /// The fixed QMD the pushbuffer roots; the chain follows it.
    const HEAD: usize = 512;
    /// The region's offset and length in the Program's descriptor staging.
    pub fn region(&self) -> (usize, usize) {
        (self.at, self.bytes)
    }
    /// Record the run's launches into `region`, the CPU alias of exactly
    /// this run's descriptors, with the Program's windows and local storage.
    /// The first QMD is copied to the head the pushbuffer roots, and only
    /// the chain's tail releases the value the pushbuffer waits for. Write
    /// it all before raising the flag the run waits on.
    pub fn record(
        &self,
        region: &mut [u8],
        windows: &DriverWindows,
        local: &LocalStorage,
        record: impl FnOnce(&mut Sequence<'_>) -> Result<()>,
    ) -> Result<Recording> {
        if region.len() != self.bytes {
            return Err(Error::Invalid);
        }
        let (head, body) = region.split_at_mut(Self::HEAD);
        let body_base = self.base + Self::HEAD as u64;
        // The tail's own root lands here and is never posted.
        let mut push = [0; launch::ROOT_WORDS];
        let mut sequence =
            Sequence::new(body, body_base, &mut push, windows, local, self.signal, self.value, false)?;
        record(&mut sequence)?;
        let recording = sequence.finish()?;
        if recording.roots != 1 || recording.copies != 0 || recording.packets != 0 {
            return Err(Error::Unsupported);
        }
        let first = (recording.first_root - body_base) as usize;
        head[..384].copy_from_slice(&body[first..first + 384]);
        Ok(recording)
    }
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
    /// Passed-through captured packets, each a launch of its own.
    pub packets: u32,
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
    pub(super) data_sites: usize,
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
    packets: u32,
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
            packets: 0,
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
        if self.failed {
            return Err(Error::Invalid);
        }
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

    fn fixed_only(&mut self) {
        if let Some(trace) = &mut self.relocations {
            trace.unsupported();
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
        if parameters.len() != entry.parameter_bytes as usize {
            return Err(Error::Arguments);
        }
        self.append(|sequence| {
            let count = sequence.next_kernel()?;
            let chained = sequence.list.last.is_some();
            let (bank, qmd, end) = native_offsets(sequence.list.used, entry.constant0_bytes);
            let bank_va = sequence.base + bank as u64;
            let constants = &mut sequence.stage[bank..qmd];
            let template = &template[..entry.constant0_bytes];
            constants[..template.len()].copy_from_slice(template);
            let entry = entry::rebind(entry, bank_va, constants, parameters, &*sequence.windows)?;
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
            let mut words = if let Some(cluster) = cluster {
                let words = launch::qmd_cluster_with_local(&config, &*sequence.local, cluster)?;
                launch::constant_geometry_cluster(constants, &config, cluster, shared);
                words
            } else {
                let words = launch::qmd_with_local(&config, &*sequence.local)?;
                launch::constant_geometry(constants, &config);
                words
            };
            constants[0x37c..0x380]
                .copy_from_slice(&(config.local_bytes.div_ceil(16) * 16).to_le_bytes());
            sequence.list.record(sequence.stage, sequence.base, qmd, end, &mut words, true);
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
            let address = u64::from_le_bytes(
                sequence.stage[parameter..parameter + 8].try_into().unwrap(),
            );
            let offset = address - range.address();
            trace.note(RelocationSite::Readback { parameter, offset });
            Ok(())
        })
    }
    /// Record an Image's captured QMD with this Program's chain and release.
    /// An optional complete CB0 is copied into this Program's descriptors and
    /// its callback edits only that copy. Other captured operands stay intact.
    /// Retained programs use declared worker flags for secondary releases.
    /// A raw progress probe has an absolute destination and cannot be retained.
    pub fn captured(
        &mut self,
        words: &[u32; 96],
        progress: Option<(u64, u32)>,
        constant0: Option<(&[u8], &mut dyn FnMut(&mut [u8]) -> Result<()>)>,
    ) -> Result<()> {
        self.append(|sequence| {
            if progress.is_some() {
                sequence.fixed_only();
            }
            let count = sequence.next_kernel()?;
            let chained = sequence.list.last.is_some();
            let external_bank = constant0.is_none().then(|| {
                (u64::from(words[42]) << 6) | (u64::from(words[43] & 0x7ffff) << 38)
            });
            let qmd = encode_captured(
                &mut sequence.list,
                sequence.stage,
                sequence.base,
                words,
                sequence.signal,
                sequence.run_value,
                progress,
                constant0,
            )?;
            sequence.kernels = count;
            if let Some(trace) = &mut sequence.relocations {
                trace.kernel(RelocationSite::Captured { qmd, external_bank, next: None }, qmd, chained);
            }
            Ok(())
        })
    }
    /// Import one original capture packet into the shared Program recorder.
    /// The caller supplies the packet's admitted operand edits. Endianness
    /// and scratch extent are checked before applying them. The same packet
    /// recorder roots its QMD and leaves capture-specific control untouched.
    pub fn import_captured(
        &mut self,
        bytes: &[u8],
        scratch: &mut [u32],
        adapt: impl FnOnce(&mut [u32]) -> Result<()>,
    ) -> Result<()> {
        self.append(|sequence| {
            let (source, []) = bytes.as_chunks::<4>() else {
                return Err(Error::Bounds);
            };
            let words = scratch.get_mut(..source.len()).ok_or(Error::Bounds)?;
            for (out, raw) in words.iter_mut().zip(source) {
                *out = u32::from_le_bytes(*raw);
            }
            adapt(words)?;
            sequence.packet(words)
        })
    }

    fn packet(&mut self, words: &mut [u32]) -> Result<()> {
        let (root_argument, inline_qmd) = Self::packet_layout(words)?;
        self.flush(true)?;
        // A packet names its own launches (`0x2b4`) but, as captured, no
        // root: the capture's driver appended it to a stream whose root
        // it had already published. Replaying it needs one *before* its
        // words, or nothing rings the channel's doorbell — a round posts
        // and never fences. The run is rooted here, at the first packet.
        // The packet's root names the capture's own descriptor
        // staging (`0x600`, `0x3a00`, `0x1f000`, … — a per-publication
        // slide of a buffer this boot does not map), while the
        // descriptor itself travels inline in the packet. Place that
        // descriptor in this recorder's staging and point the root at
        // it, which is what `encode_captured` does for a window launch.
        let root = self.stage_packet_qmd(words, root_argument, inline_qmd)?;
        // Every packet names a root of its own, and its words follow
        // that root's descriptor entry in the same push buffer. Rooting
        // only the first packet left packets 1..n published with no root
        // entry at all: `flush` resets the list, nothing re-added to it,
        // so the run rang the doorbell once and the device never advanced
        // a later publication (`roots=1`, `completed=0` over 65,536
        // passes, `reads = written`).
        self.list.root = Some(root);
        if self.packets == 0 {
            self.run_value = self.value();
            self.start_timing()?;
        }
        // The first packet's run waits on the Program's own signal; a
        // later one must not, or it waits for the value `finish` writes
        // after the whole stream (`semaphore(self.signal, final_value)`),
        // which no packet's release reaches: a deadlock that leaves
        // `flight=1`, `seq=0` for 65,536 passes. A packet's own `0x2c0`
        // join orders it against the publication before it, as the
        // capture's driver had it.
        self.flush(self.packets == 0)?;
        self.words(words)?;
        self.packets = self.packets + 1;
        self.kernels += 1;
        Ok(())
    }
    /// Stage the inline descriptor when the capture supplies one before its payload.
    fn stage_packet_qmd(
        &mut self,
        words: &mut [u32],
        root_argument: usize,
        body: Option<usize>,
    ) -> Result<u64> {
        let Some(start) = body else {
            return Ok(u64::from(words[root_argument]) << 8);
        };
        let (_, qmd, end) = captured_offsets(self.list.used, 0);
        let address = self.base + qmd as u64;
        let body = words.get(start..).and_then(|tail| tail.first_chunk()).ok_or(Error::Bounds)?;
        let output = &mut self.stage[qmd..end];
        write_qmd(output, body);
        // Release at system scope so the Channel can observe completion.
        output[9 * 4] |= 0x8;
        // Drop the captured dependency controls and keep the QMD layout bits.
        output[10 * 4..11 * 4].copy_from_slice(&(body[10] & (0x7f << 23)).to_le_bytes());
        self.list.used = end;
        words[root_argument] = (address >> 8) as u32;
        Ok(address)
    }

    /// Locate the first PCAS address and the last releasing inline QMD
    /// before the capture's payload marker.
    fn packet_layout(words: &[u32]) -> Result<(usize, Option<usize>)> {
        let mut at = 0;
        let mut root = None;
        let mut body = None;
        let mut inline = true;
        while let Some(&header) = words.get(at) {
            if header == 0 {
                at += 1;
                continue;
            }
            let count = ((header >> 16) & 0x1fff) as usize;
            if header >> 29 != 1 || count == 0 || count > words.len() - at - 1 {
                // The capture may truncate a trailing wait after the first launch.
                if root.is_none() {
                    return Err(Error::Invalid);
                }
                break;
            }
            match ((header & 8191) * 4, count) {
                (0x2b4, 1) if root.is_none() => {
                    if words[at + 1] == 0 {
                        return Err(Error::Invalid);
                    }
                    root = Some(at + 1);
                }
                (0x1b0, 1) => inline = false,
                (0x318, 98) if inline => {
                    // The two address words precede the 96-word QMD.
                    let qmd = at + 3;
                    if (words[qmd + 14] >> 20) & 15 == 5 && words[qmd + 9] & 1 != 0 {
                        body = Some(qmd);
                    }
                }
                _ => {}
            }
            if root.is_some() && !inline {
                break;
            }
            at += count + 1;
        }
        Ok((root.ok_or(Error::Missing)?, body))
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
            self.fixed_only();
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
            let wait = launch::acquire_external_pushbuffer(flag.range().address(), flag.value())?;
            sequence.flush(true)?;
            let words = sequence.words;
            sequence.words(&wait)?;
            if let Some(port) = port {
                sequence.note_relocation(RelocationSite::WorkerAcquire { words, port });
            }
            Ok(())
        })
    }
    /// Reserve `bytes` of descriptors for a run the CPU worker records after
    /// this point, when routing has chosen its launches (docs/design.md §5 B:
    /// the worker prepares a layer's sources and groups). The pushbuffer
    /// waits for `flag`, roots the region's head and waits for the chain's
    /// tail; the worker fills the region with `WorkerRun::record` first.
    pub fn worker_run(&mut self, flag: &CoherentFlag<'_>, bytes: usize) -> Result<WorkerRun> {
        self.append(|sequence| {
            sequence.wait_external(flag)?;
            // A worker run is recorded after the Program: no relocation
            // can name its descriptors.
            sequence.fixed_only();
            let at = (sequence.list.used + 255) & !255;
            let end = at
                .checked_add(bytes)
                .filter(|&end| bytes > WorkerRun::HEAD && end <= sequence.stage.len())
                .ok_or(Error::Bounds)?;
            sequence.list.used = end;
            let value = sequence.value();
            let root = sequence.base + at as u64;
            let initialize = sequence.roots == 0 && sequence.initialize;
            let context = initialize.then_some((sequence.windows, sequence.local));
            emit_root(root, context, |words| sequence.words(words))?;
            let wait = launch::acquire_pushbuffer(sequence.signal, value)?;
            sequence.words(&wait)?;
            if sequence.roots == 0 {
                sequence.first_root = root;
            }
            sequence.roots += 1;
            Ok(WorkerRun {
                at,
                bytes: end - at,
                base: root,
                signal: sequence.signal,
                value,
            })
        })
    }
    /// A nonempty source plan ends in compute or an acquired copy. On any prior failure, no Recording
    /// is returned even if a caller ignored the earlier error. Unused private
    /// staging may be dirty; it is never a ready Program.
    pub fn finish(mut self) -> Result<Recording> {
        self.finish_recording()
    }

    /// Seal a Program and its complete relocation manifest for retention.
    pub fn finish_template(mut self) -> Result<RecordedProgram<'a>> {
        let recording = self.finish_recording()?;
        if recording.kernels == 0 || recording.packets != 0 {
            return Err(Error::Unsupported);
        }
        let addresses = self.addresses();
        let descriptors = &self.stage[..recording.bytes];
        let push_words = &self.push[..recording.words];
        let layout = RecordedLayout {
            windows: *self.windows,
            local: *self.local,
        };
        let (relocations, worker_sites, data_sites) = self
            .relocations.ok_or(Error::Unsupported)?.finish()?;
        Ok(RecordedProgram {
            addresses,
            layout,
            recording,
            descriptors,
            push_words,
            relocations,
            worker_sites,
            data_sites,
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

    fn finish_recording(&mut self) -> Result<Recording> {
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
        // A captured packet or final copy already closed its preceding run.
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
            packets: self.packets,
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
        let signal = MappedRange::new(&commands, 512, 4).unwrap();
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
            descriptors: MappedRange::new(&target, 0, 8192).unwrap(),
            descriptor_source: Some(MappedRange::new(&source, 0, 8192).unwrap()),
            descriptor_bytes: &mut stage.0,
            push: MappedRange::new(&commands, 0, 512).unwrap(),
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
                let reports = MappedRange::new(commands, 1040, 32).unwrap();
                let timing = unsafe { Timing::after_mapping(reports, &self.reports.0) }.unwrap();
                Storage {
                    timing: Some(timing),
                    descriptors: MappedRange::new(descriptor, 0, 8192).unwrap(),
                    descriptor_source: source.as_ref().map(|range| MappedRange::new(range, 0, 8192).unwrap()),
                    descriptor_bytes: &mut self.descriptor.0,
                    push: MappedRange::new(commands, 0, 1024).unwrap(),
                    push_words: &mut self.commands,
                    signal: MappedRange::new(commands, 1024, 4).unwrap(),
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
            let captured = launch::qmd_with_local(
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
                &op.local,
            ).unwrap();
            sequence.captured(&captured, None, None).unwrap();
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
            sequence
                .captured(
                    &captured,
                    None,
                    Some((&[0; 2048], &mut |bank| {
                        bank[0x380..0x388].copy_from_slice(&argument);
                        Ok(())
                    })),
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
            CoherentFlag::after_prepare(MappedRange::new(&original_flags, 0, 4).unwrap(), &original_h, 3)
        }.unwrap();
        let old_x = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&original_flags, 4, 4).unwrap(), &original_x, 3)
        }.unwrap();
        let new_h = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&rebound_flags, 8, 4).unwrap(), &rebound_h, 9)
        }.unwrap();
        let new_x = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&rebound_flags, 12, 4).unwrap(), &rebound_x, 9)
        }.unwrap();
        let old_copy_h = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&original_flags, 8, 4).unwrap(),
                &original_copy_h,
                3,
            )
        }.unwrap();
        let new_copy_h = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&rebound_flags, 16, 4).unwrap(),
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
        let old_readback = MappedRange::new(&from.2, 1088, 16).unwrap();
        let new_readback = MappedRange::new(&to.2, 1104, 16).unwrap();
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
        assert_eq!(recording.recording.kernels, 4);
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
            (2, 4, 4 + u32::from(upload)),
        );
        assert_eq!(rebound, fresh.recording);
        assert_eq!(
            &target.descriptor_bytes[..rebound.bytes],
            fresh.descriptors
        );
        assert_eq!(&target.push_words[..rebound.words], fresh.push_words);
        // A later bind of the same Program into the slot its last bind left it
        // in writes only the per-Step sites and still equals a fresh bind.
        template
            .prepare(&mut target, &old_copies, true, &old_workers, moved_readback)
            .unwrap();
        let again = template
            .prepare(&mut target, &new_copies, true, &workers, moved_readback)
            .unwrap();
        assert_eq!(again, fresh.recording);
        assert_eq!(&target.descriptor_bytes[..again.bytes], fresh.descriptors);
        assert_eq!(&target.push_words[..again.words], fresh.push_words);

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
    fn rebound_captured_constants_are_owned_by_the_same_recording() {
        let p = prototype();
        let op = op();
        let config = launch::Launch {
            program: p.program,
            code_bytes: p.code_bytes,
            registers: p.registers,
            barriers: p.barriers,
            shared_bytes: p.shared_section_bytes,
            local_bytes: 0,
            grid: op.grid,
            block: op.block,
            constants: p.constants,
            release_address: 0x206a3eedc,
            release_value: 6,
        };
        let original = launch::qmd_with_local(&config, &op.local).unwrap();
        let stage = &mut Stage([0; 8192]).0[1..];
        let mut push = [0u32; 128];
        let base = 0x500000000;
        let mut sequence = Sequence::new(
            stage,
            base,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            91,
            true,
        )
        .unwrap();
        sequence.captured(&original, None, None).unwrap();
        // The architecture's private recording scratch may immediately change.
        let mut constants = [0xa5; 2048];
        sequence
            .captured(
                &original,
                None,
                Some((&constants, &mut |bytes| {
                    bytes[0x380..0x388].copy_from_slice(&0x740000200u64.to_le_bytes());
                    Ok(())
                })),
            )
            .unwrap();
        constants.fill(0);
        sequence.captured(&original, None, None).unwrap();
        let done = sequence.finish().unwrap();
        assert_eq!((done.kernels, done.roots), (3, 1));
        let first = read_qmd(&stage[..384]);
        let rebound = read_qmd(&stage[512..896]);
        let last = read_qmd(&stage[3072..3456]);
        assert_eq!(done.bytes, 3456);
        assert_eq!((first[42], first[43]), (original[42], original[43]));
        assert_eq!((last[42], last[43]), (original[42], original[43]));
        let bank = (u64::from(rebound[42]) | (u64::from(rebound[43] & 0x7ffff) << 32)) << 6;
        assert_eq!(bank, base + 896);
        assert_eq!(rebound[43] >> 19, original[43] >> 19);
        assert_eq!(
            &stage[896 + 0x380..896 + 0x388],
            &0x740000200u64.to_le_bytes()
        );
        assert!(stage[896..896 + 0x380].iter().all(|&b| b == 0xa5));
        assert!(stage[896 + 0x388..2944].iter().all(|&b| b == 0xa5));
        for i in (32..42).chain(44..62) {
            assert_eq!(rebound[i], original[i], "captured field {i}");
        }
        assert_eq!(first[12], ((base + 512) >> 8) as u32);
        assert_eq!(rebound[12], ((base + 3072) >> 8) as u32);
        assert_eq!(last[12], 0);
        assert_eq!(last[17], 91);
        // A late extent failure never changes a previously encoded parent.
        let mut list = Run::default();
        let mut scratch = Stage([0; 8192]);
        encode_captured(
            &mut list,
            &mut scratch.0,
            base,
            &original,
            op.release_address,
            1,
            None,
            None,
        )
        .unwrap();
        let kept = list;
        let parent = scratch.0;
        assert_eq!(
            encode_captured(
                &mut list,
                &mut scratch.0,
                base,
                &original,
                op.release_address,
                1,
                None,
                Some((&constants, &mut |_| Err(Error::Bounds))),
            ),
            Err(Error::Bounds)
        );
        assert_eq!(list, kept);
        assert_eq!(scratch.0, parent);
        assert_eq!(
            encode_captured(
                &mut list,
                &mut scratch.0,
                base,
                &original,
                op.release_address,
                1,
                None,
                Some((&constants, &mut |_| Err(Error::Unsupported))),
            ),
            Err(Error::Unsupported)
        );
        assert_eq!(list, kept);
        assert_eq!(&scratch.0[..384], &parent[..384]);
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
            &launch::acquire_pushbuffer(op.release_address, 1).unwrap()
        );
        assert_eq!(
            &push[46..52],
            &launch::acquire_pushbuffer(op.release_address, 2).unwrap()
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
            &launch::acquire_pushbuffer(op.release_address, 2).unwrap()
        );

    }
    #[test]
    fn worker_run_roots_the_head_of_the_chain_the_worker_records_after_its_flag() {
        use crate::memory::{state::transfer::MappedRange, Tier};
        let mut owner = test_support::Owner::new();
        let commands = owner.map_in(Tier::Ram, 0x600000000, 4096);
        let flag_cpu = core::sync::atomic::AtomicU32::new(0);
        let flag = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&commands, 1536, 4).unwrap(), &flag_cpu, 13)
        }
        .unwrap();
        let mut stage = Stage([0; 8192]);
        let mut push = [0u32; 128];
        let p = prototype();
        let op = op();
        let template = [0; 0x380 + 1144];
        let parameters = [7; 1144];
        let base = 0x500000000;
        let mut sequence = Sequence::new(
            &mut stage.0, base, &mut push, &op.windows, &op.local, op.release_address, 91, false,
        )
        .unwrap();
        sequence
            .kernel(&p, &template, &parameters, op.grid, op.block, 0, None)
            .unwrap();
        let run = sequence.worker_run(&flag, 5632).unwrap();
        assert_eq!(run.region(), (2560, 5632));
        // A region past the staging is refused.
        assert_eq!(sequence.worker_run(&flag, 4096), Err(Error::Bounds));
        let mut sequence = Sequence::new(
            &mut stage.0, base, &mut push, &op.windows, &op.local, op.release_address, 91, false,
        )
        .unwrap();
        sequence
            .kernel(&p, &template, &parameters, op.grid, op.block, 0, None)
            .unwrap();
        let run = sequence.worker_run(&flag, 5632).unwrap();
        sequence.finish().unwrap();
        assert_eq!(&push[16..22], &launch::acquire_external_pushbuffer(flag.range().address(), 13).unwrap());
        assert_eq!(&push[22..32], &launch::pushbuffer(base + 2560));
        assert_eq!(&push[32..38], &launch::acquire_pushbuffer(op.release_address, 2).unwrap());
        // The worker records two launches; the head is the first one, and
        // only the tail releases the value the pushbuffer waits for.
        let done = run
            .record(&mut stage.0[2560..], &op.windows, &op.local, |s| {
                for _ in 0..2 {
                    s.kernel(&p, &template, &parameters, op.grid, op.block, 0, None)?;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!((done.kernels, done.roots), (2, 1));
        let body = 2560 + 512;
        assert_eq!(done.first_root, base + body as u64 + 2048);
        assert_eq!(stage.0[2560..2560 + 384], stage.0[body + 2048..body + 2048 + 384]);
        let tail = read_qmd(&stage.0[body + 4608..body + 4992]);
        assert_eq!(tail[17], 2);
        assert_eq!(read_qmd(&stage.0[2560..2944])[12], ((base + body as u64 + 4608) >> 8) as u32);
        // A region of the wrong length is refused.
        assert_eq!(
            run.record(&mut stage.0[2560..8000], &op.windows, &op.local, |_| Ok(())),
            Err(Error::Invalid)
        );
    }
}
