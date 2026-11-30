// SPDX-License-Identifier: MIT
//! Record ordered compute runs and CE transfers in ONE channel pushbuffer.
//! Owns QMD run encoding, root, acquire and CAB5 sequencing. No allocation,
//! upload, polling, device submission, model policy or alternate owner loop.
use super::{
    relocation::Trace as RelocationTrace, CoherentFlag, KernelArguments, KernelLayout,
    RecordedRelocations, RelocationSite, RelocationSlot,
};
use crate::gpu::{
    cubin::align,
    dma::{self, DmaCopy},
    entry::{self, DriverWindows, Prepared},
    launch::{self, LocalStorage},
    Error, Result,
};

// Private state for the current dependent compute run. Only Sequence owns
// its lifetime and may combine it with copy/wait operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    used: u64,
    root: u64,
    count: u32,
    last: Option<u64>,
}
impl Default for Run {
    fn default() -> Self {
        Self {
            used: 0,
            root: 0,
            count: 0,
            last: None,
        }
    }
}

/// Grid, block and
/// parameters are data for this invocation, not model constants in the kernel.
struct Invocation {
    parameter_used: u32,
    grid: [u32; 3],
    block: [u32; 3],
    dynamic_shared: u32,
    cluster: Option<launch::Cluster>,
    windows: DriverWindows,
    local: launch::LocalStorage,
    release_address: u64,
    release_value: u32,
    first_root: u32,
}

pub(super) fn read_qmd(bytes: &[u8]) -> [u32; 96] {
    let mut q = [0; 96];
    for (word, raw) in q.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes(raw.try_into().unwrap());
    }
    q
}
pub(super) fn write_qmd(bytes: &mut [u8], qmd: &[u32; 96]) {
    for (raw, word) in bytes.chunks_exact_mut(4).zip(qmd) {
        raw.copy_from_slice(&word.to_le_bytes());
    }
}

/// Append one original kernel and its CB0 data. Existing chain/state remain
/// unchanged on error; unused unpublished scratch may have been written.
/// The caller retains module/template/parameter targets and local backing
/// through actual final retirement. No allocation, upload or post occurs here.
#[allow(clippy::too_many_arguments)]
fn encode_kernel(
    list: &mut Run,
    stage: &mut [u8],
    device_va: u64,
    prototype: &Prepared,
    template: &[u8],
    parameters: &[u8],
    op: &Invocation,
) -> Result<KernelArguments> {
    if device_va == 0
        || device_va & 255 != 0
        || stage.as_ptr() as usize & 3 != 0
        || op.first_root > 1
        || op.parameter_used > prototype.parameter_bytes
        || prototype.parameter_bytes as usize > parameters.len()
        || prototype.constant0_bytes > template.len()
    {
        return Err(Error::Invalid);
    }
    let used = usize::try_from(list.used).map_err(|_| Error::Bounds)?;
    let bank = align(used, 256)?;
    let qmd = align(
        bank.checked_add(prototype.constant0_bytes)
            .ok_or(Error::Bounds)?,
        256,
    )?;
    let end = qmd.checked_add(384).ok_or(Error::Bounds)?;
    let qmd_va = device_va.checked_add(qmd as u64).ok_or(Error::Bounds)?;
    let bank_va = device_va.checked_add(bank as u64).ok_or(Error::Bounds)?;
    let count = list.count.checked_add(1).ok_or(Error::Bounds)?;
    if used > stage.len() || end > stage.len() || qmd_va >= 1 << 40 {
        return Err(Error::Bounds);
    }
    let previous = if list.count == 0 {
        if list.last.is_some() || list.root != 0 {
            return Err(Error::Invalid);
        }
        None
    } else {
        let offset =
            usize::try_from(list.last.ok_or(Error::Invalid)?).map_err(|_| Error::Invalid)?;
        let root_offset = list.root.checked_sub(device_va).ok_or(Error::Invalid)?;
        if offset & 255 != 0
            || offset.checked_add(384).is_none_or(|n| n > used)
            || root_offset & 255 != 0
            || root_offset >= used as u64
        {
            return Err(Error::Invalid);
        }
        Some(offset)
    };
    stage[bank..bank + prototype.constant0_bytes]
        .copy_from_slice(&template[..prototype.constant0_bytes]);
    let entry = entry::rebind(
        prototype,
        bank_va,
        &mut stage[bank..qmd],
        &parameters[..prototype.parameter_bytes as usize],
        &op.windows,
    )?;
    let config = launch::Launch {
        program: entry.program,
        code_bytes: entry.code_bytes,
        registers: entry.registers,
        barriers: entry.barriers,
        shared_bytes: entry
            .shared_section_bytes
            .checked_add(op.dynamic_shared)
            .ok_or(Error::Bounds)?,
        local_bytes: entry.local_bytes,
        grid: op.grid,
        block: op.block,
        constants: entry.constants,
        release_address: op.release_address,
        release_value: op.release_value,
    };
    let mut words = if let Some(cluster) = op.cluster {
        launch::qmd_cluster_with_local(&config, &op.local, cluster)?
    } else {
        launch::qmd_with_local(&config, &op.local)?
    };
    if let Some(cluster) = op.cluster {
        launch::constant_geometry_cluster(
            &mut stage[bank..qmd],
            &config,
            cluster,
            op.dynamic_shared,
        )?;
    } else {
        launch::constant_geometry(&mut stage[bank..qmd], &config)?;
    }
    stage[bank + 0x37c..bank + 0x380]
        .copy_from_slice(&(config.local_bytes.div_ceil(16) * 16).to_le_bytes());
    if let Some(offset) = previous {
        let mut parent = read_qmd(&stage[offset..offset + 384]);
        launch::chain_dependent(&mut parent, qmd_va, &mut words, false)?;
        write_qmd(&mut stage[offset..offset + 384], &parent);
    } else if op.first_root == 0 {
        launch::immutable_inputs(&mut words, false)?;
    }
    write_qmd(&mut stage[qmd..end], &words);
    list.used = end as u64;
    if previous.is_none() {
        list.root = qmd_va;
    }
    list.count = count;
    list.last = Some(qmd as u64);
    Ok(KernelArguments {
        bank,
        bank_bytes: prototype.constant0_bytes,
        start: bank + prototype.parameter_base as usize,
        bytes: prototype.parameter_bytes as usize,
        qmd,
        entry: [words[32], words[33]],
        constant0: [words[42], words[43]],
    })
}

/// Place one captured QMD in the run, chained after the previous one exactly
/// as `encode_kernel` chains its own. The QMD's constant banks are the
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
    captured_base: u64,
    constant0: Option<&[u8]>,
    rebind: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<()> {
    if device_va == 0 || device_va & 255 != 0 || stage.as_ptr() as usize & 3 != 0 {
        return Err(Error::Invalid);
    }
    let used = usize::try_from(list.used).map_err(|_| Error::Bounds)?;
    let qmd = align(used, 256)?;
    let bank = qmd.checked_add(384).ok_or(Error::Bounds)?;
    let end = bank
        .checked_add(constant0.map_or(0, <[u8]>::len))
        .ok_or(Error::Bounds)?;
    let qmd_va = device_va.checked_add(qmd as u64).ok_or(Error::Bounds)?;
    let count = list.count.checked_add(1).ok_or(Error::Bounds)?;
    if used > stage.len() || end > stage.len() || qmd_va >= 1 << 40 {
        return Err(Error::Bounds);
    }
    if constant0
        .is_some_and(|bytes| bytes.is_empty() || bytes.len() != (captured[43] >> 19) as usize * 16)
    {
        return Err(Error::Invalid);
    }
    let previous = if list.count == 0 {
        if list.last.is_some() || list.root != 0 {
            return Err(Error::Invalid);
        }
        None
    } else {
        let offset =
            usize::try_from(list.last.ok_or(Error::Invalid)?).map_err(|_| Error::Invalid)?;
        if offset & 255 != 0 || offset.checked_add(384).is_none_or(|n| n > used) {
            return Err(Error::Invalid);
        }
        Some(offset)
    };
    let mut words = launch::captured_at(
        captured,
        release_address,
        release_value,
        progress,
        captured_base,
    )?;
    if let Some(bytes) = constant0 {
        let address = device_va.checked_add(bank as u64).ok_or(Error::Bounds)?;
        if address >= 1 << 57 {
            return Err(Error::Bounds);
        }
        // CB0's address is in 64-byte units. Its extent, validity and cache
        // fields remain exactly those of the original launch.
        words[42] = (address >> 6) as u32;
        words[43] = (words[43] & !0x7ffff) | (address >> 38) as u32;
        stage[bank..end].copy_from_slice(bytes);
        rebind(&mut stage[bank..end])?;
    }
    if let Some(offset) = previous {
        let mut parent = read_qmd(&stage[offset..offset + 384]);
        // The consumer keeps its captured CWD membar type, as CUDA ran it;
        // only its producer's link is new.
        launch::chain(&mut parent, qmd_va)?;
        write_qmd(&mut stage[offset..offset + 384], &parent);
    }
    write_qmd(&mut stage[qmd..bank], &words);
    list.used = end as u64;
    if previous.is_none() {
        list.root = qmd_va;
    }
    list.count = count;
    list.last = Some(qmd as u64);
    Ok(())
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

/// The private host bytes of a finished recording. Address operands still
/// name this recording's binding. A consumer installing a reusable template
/// must preserve that binding or patch the declared locations before use.
#[derive(Clone, Copy)]
pub struct RecordedProgram<'a> {
    layout: RecordedLayout,
    recording: Recording,
    descriptors: &'a [u8],
    push_words: &'a [u32],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RecordedLayout {
    descriptor_va: u64,
    descriptor_source: Option<u64>,
    signal: u64,
    release_value: u32,
    windows: (u64, u64),
    local: (u64, u64, u32, u32),
    timing: Option<u64>,
    initialize: bool,
}

fn local_layout(local: &LocalStorage) -> (u64, u64, u32, u32) {
    (
        local.address,
        local.bytes,
        local.bytes_per_thread,
        local.tpc_slots,
    )
}

impl RecordedProgram<'_> {
    pub fn recording(&self) -> Recording {
        self.recording
    }

    pub fn descriptors(&self) -> &[u8] {
        self.descriptors
    }

    pub fn push_words(&self) -> &[u32] {
        self.push_words
    }

    /// Locate a native kernel from the recorder's typed handle in the
    /// finished image. Raw captured packets do not produce this handle.
    pub(super) fn kernel_layout(&self, arguments: KernelArguments) -> Result<KernelLayout> {
        arguments.layout(
            self.descriptors,
            self.layout.descriptor_va,
            self.layout.signal,
        )
    }

    pub(super) fn same_recording(&self, other: &RecordedProgram<'_>) -> bool {
        self.layout == other.layout
            && self.recording == other.recording
            && self.descriptors == other.descriptors
            && self.push_words == other.push_words
    }

    pub(super) fn slot_addresses(&self) -> super::relocation::SlotAddresses {
        super::relocation::SlotAddresses {
            descriptors: self.layout.descriptor_va,
            descriptor_source: self.layout.descriptor_source,
            signal: self.layout.signal,
            reports: self.layout.timing,
        }
    }

    pub(super) fn restore_relocated(&self, storage: &mut super::Storage<'_>) -> Result<()> {
        self.check_relocation_storage(storage)?;
        self.copy_into(storage.descriptor_bytes, storage.push_words);
        Ok(())
    }

    pub(super) fn check_relocation_storage(&self, storage: &super::Storage<'_>) -> Result<()> {
        storage.validate()?;
        let layout = self.layout;
        if layout.initialize
            || storage.initialize_context
            || layout.release_value != storage.value
            || layout.windows != (storage.windows.local, storage.windows.shared)
            || layout.local != local_layout(&storage.local)
            || layout.descriptor_source.is_some() != storage.descriptor_source.is_some()
            || layout.timing.is_some() != storage.timing.is_some()
        {
            return Err(Error::Invalid);
        }
        self.check_retained_capacity(storage.descriptor_bytes.len(), storage.push_words.len())
    }

    pub(super) fn check_retained_capacity(
        &self,
        descriptors: usize,
        push_words: usize,
    ) -> Result<()> {
        if descriptors < self.recording.bytes || push_words < self.recording.words {
            return Err(Error::Bounds);
        }
        Ok(())
    }

    /// Copy into storage whose lengths were validated before the transaction.
    pub(super) fn copy_into<'a>(
        &self,
        descriptors: &'a mut [u8],
        push_words: &'a mut [u32],
    ) -> RecordedProgram<'a> {
        let descriptors = &mut descriptors[..self.recording.bytes];
        let push_words = &mut push_words[..self.recording.words];
        descriptors.copy_from_slice(self.descriptors);
        push_words.copy_from_slice(self.push_words);
        RecordedProgram {
            layout: self.layout,
            recording: self.recording,
            descriptors,
            push_words,
        }
    }

    pub(super) fn restore(&self, storage: &mut super::Storage<'_>) -> Result<()> {
        self.check_storage(storage)?;
        self.copy_into(storage.descriptor_bytes, storage.push_words);
        Ok(())
    }

    pub(super) fn check_storage(&self, storage: &super::Storage<'_>) -> Result<()> {
        storage.validate()?;
        let layout = self.layout;
        if layout.descriptor_va != storage.descriptors.address()
            || layout.descriptor_source != storage.descriptor_source.map(|source| source.address())
            || layout.signal != storage.signal.address()
            || layout.release_value != storage.value
            || layout.windows != (storage.windows.local, storage.windows.shared)
            || layout.local != local_layout(&storage.local)
            || layout.timing != storage.timing.map(|timing| timing.range().address())
            || layout.initialize != storage.initialize_context
        {
            return Err(Error::Invalid);
        }
        self.check_retained_capacity(storage.descriptor_bytes.len(), storage.push_words.len())
    }
}

/// Data that can change between uses of one recorded copy dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOperands {
    pub source: u64,
    pub destination: u64,
    pub bytes: u32,
}

/// One encoded CE copy/acquire in an unpublished Program. It is command
/// metadata, never a completion or permission to reuse storage.
#[derive(Clone, Copy, Debug)]
pub struct CopySlot {
    at: usize,
    release: u64,
    value: u32,
    external: bool,
}
impl CopySlot {
    /// Update an existing copy in the same private pushbuffer after all
    /// accepted readers drain. The caller retains the actual Mapping owners
    /// and excludes physical aliases.
    pub fn refresh(
        &self,
        source: u64,
        destination: u64,
        bytes: u32,
        push: &mut [u32],
    ) -> Result<()> {
        self.patch(
            CopyOperands {
                source,
                destination,
                bytes,
            },
            push,
        )
    }

    /// Patch only source, destination and transfer size. Validate the
    /// recorded commands and their release/acquire before writing any data.
    pub fn patch(&self, operands: CopyOperands, push: &mut [u32]) -> Result<()> {
        let (copy, wait) = self.encode(operands)?;
        let out = self.words(push)?;
        Self::check_dependency(out, &copy, &wait)?;
        out[3..7].copy_from_slice(&copy[3..7]);
        out[8] = copy[8];
        Ok(())
    }

    pub(super) fn position(&self) -> usize {
        self.at
    }

    pub(super) fn recorded_operands(&self, push: &[u32]) -> Result<CopyOperands> {
        let out = self.packet(push)?;
        let operands = CopyOperands {
            source: (u64::from(out[3]) << 32) | u64::from(out[4]),
            destination: (u64::from(out[5]) << 32) | u64::from(out[6]),
            bytes: out[8],
        };
        let (copy, wait) = self.encode(operands)?;
        Self::check_dependency(out, &copy, &wait)?;
        Ok(operands)
    }

    fn check_dependency(out: &[u32], copy: &[u32; 17], wait: &[u32; 6]) -> Result<()> {
        // CAB5 addresses at words 3–6 and transfer size at word 8 are data.
        if out[..3] != copy[..3]
            || out[7] != copy[7]
            || out[9..17] != copy[9..]
            || out[17..] != *wait
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    fn packet<'a>(&self, push: &'a [u32]) -> Result<&'a [u32]> {
        let end = self.at.checked_add(23).ok_or(Error::Bounds)?;
        push.get(self.at..end).ok_or(Error::Bounds)
    }

    fn encode(&self, operands: CopyOperands) -> Result<([u32; 17], [u32; 6])> {
        let copy = DmaCopy {
            source: operands.source,
            destination: operands.destination,
            bytes: operands.bytes,
            release: self.release,
            value: self.value,
        }
        .build()?;
        let wait = if self.external {
            launch::acquire_external_pushbuffer(self.release, self.value)?
        } else {
            launch::acquire_pushbuffer(self.release, self.value)?
        };
        Ok((copy, wait))
    }

    fn words<'a>(&self, push: &'a mut [u32]) -> Result<&'a mut [u32]> {
        let end = self.at.checked_add(23).ok_or(Error::Bounds)?;
        push.get_mut(self.at..end).ok_or(Error::Bounds)
    }

    pub(super) fn relocate_signal(
        self,
        release: u64,
        operands: CopyOperands,
        push: &mut [u32],
    ) -> Result<()> {
        self.on_signal(release)?.write(operands, push)
    }

    pub(super) fn on_signal(self, release: u64) -> Result<Self> {
        if self.external {
            return Err(Error::Unsupported);
        }
        Ok(Self { release, ..self })
    }

    fn write(&self, operands: CopyOperands, push: &mut [u32]) -> Result<()> {
        let (copy, wait) = self.encode(operands)?;
        let out = self.words(push)?;
        out[..17].copy_from_slice(&copy);
        out[17..].copy_from_slice(&wait);
        Ok(())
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
    progress: Option<u64>,
    final_value: u32,
    next: u32,
    run_value: u32,
    first_root: u64,
    kernels: u32,
    roots: u32,
    packets: u32,
    copies: u32,
    failed: bool,
    descriptor_upload: Option<(u64, u32)>,
    relocations: Option<RelocationTrace<'a>>,
    /// Shift applied to every replayed QMD's constant-bank base: the
    /// difference between the base a capture used and the base this Image
    /// places the same ports at.
    captured_base: u64,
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
        launch::acquire_pushbuffer(signal, value)?;
        if base == 0
            || base & 255 != 0
            || base
                .checked_add(stage.len() as u64)
                .is_none_or(|end| end > 1 << 40)
        {
            return Err(Error::Invalid);
        }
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
            progress: None,
            final_value: value,
            next: 1,
            run_value: 0,
            first_root: 0,
            kernels: 0,
            roots: 0,
            packets: 0,
            copies: 0,
            failed: false,
            descriptor_upload: None,
            relocations: None,
            captured_base: 0,
        })
    }
    /// Extend this recording with an operation that can fail outside the GPU
    /// encoder, such as resolving a later graph operand.
    pub(super) fn append<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = record(self);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    /// Collect typed relocation sites while the original Sequence records.
    /// An unsupported operation or insufficient trace storage leaves the
    /// fixed-binding Program available without a relocation manifest.
    pub fn with_relocations(mut self, slots: &'a mut [RelocationSlot]) -> Self {
        let mut trace = RelocationTrace::new(slots);
        if self.initialize || self.words != 0 || self.kernels != 0 || self.relocations.is_some() {
            trace.unsupported();
        }
        self.relocations = Some(trace);
        self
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
    /// retained32-byte coherent range against every command/data alias.
    pub fn time_interval(&mut self, address: u64) -> Result<()> {
        if self.failed
            || self.kernels != 0
            || self.timing.is_some()
            || address == 0
            || address & 15 != 0
            || address.checked_add(32).is_none_or(|end| end > 1 << 57)
            || address < self.signal + 4 && self.signal < address + 32
            || self
                .progress
                .is_some_and(|at| address < at + 4 && at < address + 32)
            || address < self.base + self.stage.len() as u64 && self.base < address + 32
        {
            self.failed = true;
            return Err(Error::Invalid);
        }
        dma::semaphore(address, 0, true)?;
        self.timing = Some(address);
        Ok(())
    }
    /// Optional diagnostic ordinal written by each generated QMD's original
    /// release1. It is never the Step completion or a Version publication.
    /// No new command, allocation, queue or host post is introduced.
    /// # Safety
    /// The owner retains an initialized coherent four-byte word at address,
    /// disjoint from every command/descriptor/timing/data operand and the
    /// primary release until all accepted writers drain, including failure.
    pub unsafe fn trace_kernels(&mut self, address: u64) -> Result<()> {
        if self.failed
            || self.kernels != 0
            || self.progress.is_some()
            || address == 0
            || address & 3 != 0
            || address >= 1 << 57
            || address == self.signal
            || address < self.base + self.stage.len() as u64 && self.base < address + 4
            || self
                .timing
                .is_some_and(|at| address < at + 32 && at < address + 4)
        {
            return Err(Error::Invalid);
        }
        self.fixed_only();
        self.progress = Some(address);
        Ok(())
    }
    fn start_timing(&mut self) -> Result<()> {
        if self.kernels == 0 {
            if let Some(address) = self.timing {
                let value = self.value()?;
                self.report(address, false)?;
                // Timestamp payload is NOT a completion. The ordered CE SYS
                // release/acquire establishes its report before compute.
                self.release(value)?;
                self.acquire(value)?;
            }
        }
        Ok(())
    }
    /// Reserve one existing CAB5 transfer/acquire ahead of all compute roots.
    /// `source` is the actual coherent alias backing `stage`; `base` is its
    /// distinct device destination. The owner excludes physical aliases and
    /// retains both mappings until the final Step fence. No host post or wait.
    pub fn upload_descriptors(&mut self, source: u64) -> Result<()> {
        let result = (|| {
            if self.failed
                || self.words != 0
                || self.kernels != 0
                || self.copies != 0
                || self.descriptor_upload.is_some()
                || source == 0
                || source
                    .checked_add(self.stage.len() as u64)
                    .is_none_or(|end| {
                        end > 1 << 57
                            || source < self.base + self.stage.len() as u64 && self.base < end
                    })
            {
                return Err(Error::Invalid);
            }
            let value = self.value()?;
            self.words(&[0; 23])?;
            self.descriptor_upload = Some((source, value));
            self.copies = 1;
            Ok(())
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn value(&mut self) -> Result<u32> {
        loop {
            let value = self.next;
            self.next = self.next.checked_add(1).ok_or(Error::Bounds)?;
            if value != self.final_value && value != !self.final_value {
                return Ok(value);
            }
        }
    }
    fn words(&mut self, words: &[u32]) -> Result<()> {
        let end = self.words.checked_add(words.len()).ok_or(Error::Bounds)?;
        if end > self.push.len() {
            return Err(Error::Bounds);
        }
        self.push[self.words..end].copy_from_slice(words);
        self.words = end;
        Ok(())
    }
    fn report(&mut self, address: u64, end: bool) -> Result<()> {
        let words = self.words;
        self.words(&dma::semaphore(address, 0, true)?)?;
        self.note_relocation(RelocationSite::Report { words, end });
        Ok(())
    }

    fn release(&mut self, value: u32) -> Result<()> {
        let words = self.words;
        self.words(&dma::semaphore(self.signal, value, false)?)?;
        self.note_relocation(RelocationSite::Release { words, value });
        Ok(())
    }

    fn acquire(&mut self, value: u32) -> Result<()> {
        let words = self.words;
        self.words(&launch::acquire_pushbuffer(self.signal, value)?)?;
        self.note_relocation(RelocationSite::Acquire { words, value });
        Ok(())
    }

    fn flush(&mut self, wait: bool) -> Result<()> {
        if self.list.count == 0 {
            return Ok(());
        }
        let root = self.list.root;
        if self.roots == 0 && self.initialize {
            self.words(&launch::local_pushbuffer(self.local)?)?;
            self.words(&launch::pushbuffer_with_windows(
                root,
                self.windows.local,
                self.windows.shared,
            )?)?;
        } else {
            let words = self.words;
            self.words(&launch::pushbuffer(root)?)?;
            if let Some(descriptor) = root
                .checked_sub(self.base)
                .and_then(|n| usize::try_from(n).ok())
            {
                self.note_relocation(RelocationSite::Root { words, descriptor });
            } else {
                self.fixed_only();
            }
        }
        if wait {
            self.acquire(self.run_value)?;
        }
        if self.roots == 0 {
            self.first_root = root;
        }

        self.roots = self.roots.checked_add(1).ok_or(Error::Bounds)?;
        self.list = Run {
            used: self.list.used,
            ..Run::default()
        };
        self.run_value = 0;
        Ok(())
    }
    /// Append one original entry to the current dependent QMD run. Changing
    /// grids/arguments supplies no source code and cannot substitute a module.
    pub fn kernel(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Result<()> {
        self.kernel_with_arguments(entry, template, parameters, grid, block, shared)
            .map(|_| ())
    }

    /// Record an original non-cluster launch and return its declared
    /// argument bank in the same private descriptor storage.
    pub(crate) fn kernel_with_arguments(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Result<KernelArguments> {
        self.kernel_configured(entry, template, parameters, grid, block, shared, None)
    }
    /// Append an original kernel with CUDA's explicit GPC cluster geometry.
    pub fn kernel_cluster(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        cluster: launch::Cluster,
    ) -> Result<()> {
        self.kernel_configured(
            entry,
            template,
            parameters,
            grid,
            block,
            shared,
            Some(cluster),
        )
        .map(|_| ())
    }
    fn kernel_configured(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        cluster: Option<launch::Cluster>,
    ) -> Result<KernelArguments> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = self.kernel_inner(entry, template, parameters, grid, block, shared, cluster);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn kernel_inner(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        cluster: Option<launch::Cluster>,
    ) -> Result<KernelArguments> {
        self.start_timing()?;
        if self.run_value == 0 {
            self.run_value = self.value()?;
        }
        let count = self.kernels.checked_add(1).ok_or(Error::Bounds)?;
        let used = u32::try_from(parameters.len()).map_err(|_| Error::Bounds)?;
        let arguments = encode_kernel(
            &mut self.list,
            self.stage,
            self.base,
            entry,
            template,
            parameters,
            &Invocation {
                parameter_used: used,
                grid,
                block,
                dynamic_shared: shared,
                cluster,
                windows: DriverWindows {
                    local: self.windows.local,
                    shared: self.windows.shared,
                },
                local: *self.local,
                release_address: self.signal,
                release_value: self.run_value,
                first_root: 1,
            },
        )?;
        if let Some(address) = self.progress {
            let at = usize::try_from(self.list.last.ok_or(Error::Invalid)?)
                .map_err(|_| Error::Bounds)?;
            let tail = &mut self.stage[at..at + 384];
            let mut words = read_qmd(tail);
            dma::secondary_release(&mut words, address, count, false)?;
            write_qmd(tail, &words);
        }
        self.kernels = count;
        self.note_relocation(RelocationSite::Kernel(arguments));
        Ok(arguments)
    }
    /// Append one captured QMD (an Image's own launch) to the current
    /// dependent run. Its code, constants and geometry are the Image's; only
    /// its chain and release are this Program's (`launch::captured`), and
    /// with `progress` it reports its ordinal there when it completes.
    /// Shift every replayed QMD's constant-bank base by `delta` (capture base
    /// minus this Image's base). Set once, before any packet or launch.
    pub fn set_captured_base(&mut self, delta: u64) {
        self.captured_base = delta;
    }
    pub fn captured(&mut self, words: &[u32; 96], progress: Option<(u64, u32)>) -> Result<()> {
        self.captured_constants(words, progress, None, |_| Ok(()))
    }
    /// Record the original launch with a complete caller-rebound CB0. The
    /// architecture resolves declared operands in `rebind`; this recorder
    /// neither discovers nor interprets pointers. The callback edits the copied
    /// bank directly, without another scratch allocation. It lives with this
    /// Program's descriptors until its accepted Step drains.
    pub fn captured_with_constant0(
        &mut self,
        words: &[u32; 96],
        progress: Option<(u64, u32)>,
        constant0: &[u8],
        rebind: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.captured_constants(words, progress, Some(constant0), rebind)
    }
    fn captured_constants(
        &mut self,
        words: &[u32; 96],
        progress: Option<(u64, u32)>,
        constant0: Option<&[u8]>,
        rebind: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.fixed_only();
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = self.captured_inner(words, progress, constant0, rebind);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn captured_inner(
        &mut self,
        words: &[u32; 96],
        progress: Option<(u64, u32)>,
        constant0: Option<&[u8]>,
        rebind: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.start_timing()?;
        if self.run_value == 0 {
            self.run_value = self.value()?;
        }
        let count = self.kernels.checked_add(1).ok_or(Error::Bounds)?;
        encode_captured(
            &mut self.list,
            self.stage,
            self.base,
            words,
            self.signal,
            self.run_value,
            progress,
            self.captured_base,
            constant0,
            rebind,
        )?;
        self.kernels = count;
        Ok(())
    }
    /// Source/destination must be retained actual mappings; callers must also
    /// exclude physical aliases and all command/release storage. This method
    /// encodes virtual copies only, through the one CAB5 encoder.
    pub fn copy(&mut self, source: u64, destination: u64, bytes: u32) -> Result<()> {
        self.copy_slot(source, destination, bytes).map(|_| ())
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
            let (source, trailing) = bytes.as_chunks::<4>();
            if !trailing.is_empty() {
                return Err(Error::Bounds);
            }
            let words = scratch.get_mut(..source.len()).ok_or(Error::Bounds)?;
            for (out, raw) in words.iter_mut().zip(source) {
                *out = u32::from_le_bytes(*raw);
            }
            adapt(words)?;
            sequence.packet(words)
        })
    }

    /// Publish an already-encoded push packet verbatim: the words a template
    /// recorded, which name their own sources and lengths. The recorder only
    /// bounds them against this Program's push storage.
    pub fn packet(&mut self, words: &mut [u32]) -> Result<()> {
        self.fixed_only();
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = self.root_of(words).and_then(|root| {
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
            let root = self.stage_packet_qmd(words, root)?;
            // Every packet names a root of its own, and its words follow
            // that root's descriptor entry in the same push buffer. Rooting
            // only the first packet left packets 1..n published with no root
            // entry at all: `flush` resets the list, nothing re-added to it,
            // so the run rang the doorbell once and the device never advanced
            // a later publication (`roots=1`, `completed=0` over 65,536
            // passes, `reads = written`).
            self.list.root = root;
            self.list.count = 1;
            if self.packets == 0 {
                self.run_value = self.value()?;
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
            self.packets = self.packets.checked_add(1).ok_or(Error::Bounds)?;
            self.kernels = self.kernels.checked_add(1).ok_or(Error::Bounds)?;
            Ok(())
        });
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// Place a replayed packet's inline descriptor in this recorder's staging
    /// and return the address its root must name.
    ///
    /// A captured packet carries its launch descriptor inline (`0x1b0`, one
    /// argument: the descriptor's word count) and roots at the capture's own
    /// staging slot for it. Nothing maps those slots here, so the descriptor
    /// is copied into `stage` at the run's free tail and the root rewritten.
    fn stage_packet_qmd(&mut self, words: &mut [u32], root: u64) -> Result<u64> {
        const QMD_WORDS: usize = 96;
        let mut at = 0;
        let mut body = None;
        while at < words.len() {
            let h = words[at];
            let n = ((h >> 16) & 0x1fff) as usize;
            if h == 0 {
                at += 1;
                continue;
            }
            // A packet may end in a group whose arguments run past its last
            // word (the test's eight-word packet keeps only three of the
            // wait's four). Stop there: the launch descriptor is what this
            // looks for, and it is earlier.
            if h >> 29 != 1 || n == 0 {
                break;
            }
            if n > words.len() - at - 1 {
                break;
            }
            // The descriptor travels as a `0x318 n=98` group: the header,
            // a 64-bit address, then the 96-word QMD. (`0x1b0 n=1` also
            // appears, at word 12, with 360 words after it — a placeholder
            // region whose QMD fields are all zero, so it is not the
            // descriptor.)
            if (h & 8191) * 4 == 0x318 && n == 98 && at + 3 + QMD_WORDS <= words.len() {
                let q = at + 3;
                if (words[q + 14] >> 20) & 15 == 5 && words[q + 9] & 1 != 0 {
                    body = Some(q);
                }
            }
            // `0x1b0` ends the group list: its argument is a word count and
            // the packet's remaining words are payload, not headers.
            if (h & 8191) * 4 == 0x1b0 && n == 1 {
                break;
            }
            at += n + 1;
        }
        let Some(start) = body else { return Ok(root) };
        let used = usize::try_from(self.list.used).map_err(|_| Error::Bounds)?;
        let qmd = align(used, 256)?;
        let end = qmd.checked_add(QMD_WORDS * 4).ok_or(Error::Bounds)?;
        if end > self.stage.len() {
            return Err(Error::Bounds);
        }
        let address = self.base.checked_add(qmd as u64).ok_or(Error::Bounds)?;
        if address & 255 != 0 || address >= 1 << 40 {
            return Err(Error::Invalid);
        }
        let mut body = [0u32; QMD_WORDS];
        body.copy_from_slice(&words[start..start + QMD_WORDS]);
        // The captured descriptor releases with `q[9] = 3`: release0 enabled,
        // no system-scope membar. `launch::captured` — the window path —
        // writes 11, which is what makes the release visible to the Channel
        // that waits on it. Without it the flight never completes: `seq=0`,
        // `completed=0`, `flight=1` over 65,536 passes.
        if body[9] & 1 != 0 {
            body[9] |= 0x8;
        }
        // `launch::captured` keeps only `q[10] & (0x7f << 23)` at word 10,
        // clearing the dependent-QMD bits (16 and 24) a capture set to chain
        // its own publications. Every replayed publication carries them
        // (`q[10] = 0x09090000` on all of the first 2,000 packets of the
        // 505-row template), naming a predecessor at a capture address this
        // boot does not hold — so the launch waits on a QMD that will never
        // fire. Measured: `seq=0`, `completed=0`, `flight=1`.
        body[10] &= 0x7f << 23;
        // The launch's constant bank is named at `q[42]`/`q[43]` as the
        // capture's base; this Image places the same bytes at its own base,
        // a fixed shift. `launch::captured_at` applies it (`out[42]` /
        // `out[43]`, bits 1344-1375 and 1376-1394) and the replay did not,
        // so every launch read its constants from an unmapped cell.
        if self.captured_base != 0 {
            let lo = u64::from(body[42]) & 0xffff_ffff;
            let hi = u64::from(body[43]) & 0x3ffff;
            let base = (lo << 6) | (hi << 38);
            if base != 0 {
                let shifted = base.checked_add(self.captured_base).ok_or(Error::Bounds)?;
                if shifted >= 1 << 57 {
                    return Err(Error::Invalid);
                }
                body[42] = (shifted >> 6) as u32;
                body[43] = (body[43] & !0x3ffff) | ((shifted >> 38) & 0x3ffff) as u32;
            }
        }
        for (i, word) in body.iter().enumerate() {
            self.stage[qmd + 4 * i..qmd + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
        }
        self.list.used = end as u64;
        // The packet's root argument is a count of 256-byte units.
        let mut k = 0;
        while k + 3 <= words.len() {
            let h = words[k];
            if h >> 29 == 1 && (h & 8191) * 4 == 0x2b4 && ((h >> 16) & 0x1fff) == 1 {
                words[k + 1] = (address >> 8) as u32;
                break;
            }
            k += 1;
        }
        Ok(address)
    }
    /// The QMD address a packet's first launch names (`0x2b4`, method 0x2b4,
    /// one argument, a count of 256-byte units).
    fn root_of(&self, words: &[u32]) -> Result<u64> {
        let mut at = 0;
        while at < words.len() {
            let h = words[at];
            let n = ((h >> 16) & 0x1fff) as usize;
            if h == 0 {
                at += 1;
                continue;
            }
            if h >> 29 != 1 || n == 0 || n > words.len() - at - 1 {
                return Err(Error::Invalid);
            }
            if (h & 8191) * 4 == 0x2b4 && n == 1 {
                let address = u64::from(words[at + 1]) << 8;
                if address == 0 || address & 255 != 0 || address >= 1 << 40 {
                    return Err(Error::Invalid);
                }
                return Ok(address);
            }
            at += n + 1;
        }
        Err(Error::Missing)
    }
    /// Record through the same copy path and retain its operand update slot.
    /// Only unpublished/drained command storage may later be refreshed.
    pub fn copy_slot(&mut self, source: u64, destination: u64, bytes: u32) -> Result<CopySlot> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = (|| {
            let value = self.value()?;
            self.copy_released(source, destination, bytes, self.signal, value, false)
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn copy_released(
        &mut self,
        source: u64,
        destination: u64,
        bytes: u32,
        release: u64,
        value: u32,
        external: bool,
    ) -> Result<CopySlot> {
        let count = self.copies.checked_add(1).ok_or(Error::Bounds)?;
        self.flush(true)?;
        let slot = CopySlot {
            at: self.words,
            release,
            value,
            external,
        };
        slot.write(
            CopyOperands {
                source,
                destination,
                bytes,
            },
            self.push,
        )?;
        self.words = self.words.checked_add(23).ok_or(Error::Bounds)?;
        self.copies = count;
        if external {
            self.fixed_only();
        } else {
            self.note_relocation(RelocationSite::Copy(slot));
        }
        Ok(slot)
    }
    fn flag(&self, flag: &CoherentFlag<'_>) -> Result<()> {
        let address = flag.range().address();
        // As with copy(), the owner also excludes physical aliases, private
        // pushbuffer/local storage and code. This recorder knows staging VA.
        if address == self.signal
            || address < self.base + self.stage.len() as u64 && self.base < address + 4
        {
            return Err(Error::Invalid);
        }
        launch::acquire_external_pushbuffer(address, flag.value())?;
        Ok(())
    }
    /// Publish a CPU-visible H flag from the current compute run's real SYS
    /// completion. The run is closed so later kernels cannot move this release
    /// past its intended producer. Only finish() can release the Step ticket.
    /// Retain this flag and all data writers/readers through actual drainage.
    pub fn publish(&mut self, flag: &CoherentFlag<'_>) -> Result<()> {
        self.fixed_only();
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = (|| {
            self.flag(flag)?;
            let at = usize::try_from(self.list.last.ok_or(Error::Invalid)?)
                .map_err(|_| Error::Bounds)?;
            let tail = self.stage.get_mut(at..at + 384).ok_or(Error::Bounds)?;
            let mut q = read_qmd(tail);
            dma::secondary_release(&mut q, flag.range().address(), flag.value(), false)?;
            write_qmd(tail, &q);
            self.flush(true)
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// Wait for a cooperating external CPU/CE producer's X flag in this SAME
    /// pushbuffer. A new compute root after the wait retains the QMD SYS input
    /// barrier and data invalidations; a semaphore packet alone is insufficient.
    /// Producer success remains the enclosing Step's separate result.
    pub fn wait_external(&mut self, flag: &CoherentFlag<'_>) -> Result<()> {
        self.fixed_only();
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = (|| {
            self.flag(flag)?;
            let wait = launch::acquire_external_pushbuffer(flag.range().address(), flag.value())?;
            self.flush(true)?;
            self.words(&wait)
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// Copy data and publish its real SYS-flushing CE completion as H. The
    /// existing CAB5 encoder serves RAM inputs and streaming weights alike;
    /// there is no second transport. Consumer data/flag aliases and lifetime
    /// remain the owner's responsibility, exactly as for copy()/publish().
    pub fn copy_publish(
        &mut self,
        source: u64,
        destination: u64,
        bytes: u32,
        flag: &CoherentFlag<'_>,
    ) -> Result<()> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = (|| {
            self.flag(flag)?;
            self.copy_released(
                source,
                destination,
                bytes,
                flag.range().address(),
                flag.value(),
                true,
            )
            .map(|_| ())
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// A nonempty source plan ends in compute or an acquired copy. On any prior failure, no Recording
    /// is returned even if a caller ignored the earlier error. Unused private
    /// staging may be dirty; it is never a ready Program.
    pub fn finish(mut self) -> Result<Recording> {
        self.finish_recording()
    }

    /// Finish either producer's Sequence and borrow exactly its command
    /// spans. Keep this CPU source private while it is borrowed. A GPU
    /// submission still needs its own binding and retained destination.
    pub fn finish_image(self) -> Result<RecordedProgram<'a>> {
        self.finish_relocatable().map(|(image, _)| image)
    }

    pub fn finish_relocatable(
        mut self,
    ) -> Result<(RecordedProgram<'a>, Option<RecordedRelocations<'a>>)> {
        let recording = self.finish_recording()?;
        let image = RecordedProgram {
            layout: RecordedLayout {
                descriptor_va: self.base,
                descriptor_source: self.descriptor_upload.map(|(source, _)| source),
                signal: self.signal,
                release_value: self.final_value,
                windows: (self.windows.local, self.windows.shared),
                local: local_layout(self.local),
                timing: self.timing,
                initialize: self.initialize,
            },
            recording,
            descriptors: &self.stage[..recording.bytes],
            push_words: &self.push[..recording.words],
        };
        let relocations = self
            .relocations
            .map(|trace| trace.finish(&image))
            .transpose()?
            .flatten();
        Ok((image, relocations))
    }

    fn finish_recording(&mut self) -> Result<Recording> {
        if self.failed || (self.kernels == 0 && self.copies == 0) {
            return Err(Error::Invalid);
        }
        if let Some((source, value)) = self.descriptor_upload {
            let slot = CopySlot {
                at: 0,
                release: self.signal,
                value,
                external: false,
            };
            slot.write(
                CopyOperands {
                    source,
                    destination: self.base,
                    bytes: u32::try_from(self.list.used).map_err(|_| Error::Bounds)?,
                },
                self.push,
            )?;
            self.note_relocation(RelocationSite::DescriptorUpload(slot));
        }
        // Replayed packets carry their own QMD releases. A final copy also
        // closes its preceding compute run. Only the pending run determines
        // whether a QMD remains to be rooted for this Program's final release.
        if self.list.count == 0 {
            // Every compute run or captured packet has already been rooted.
            // A final copy's acquire precedes this SYS release; the Channel
            // observes completion only after the copied data is visible.
            if let Some(address) = self.timing {
                self.report(address + 16, true)?;
            }
            self.release(self.final_value)?;
            return Ok(self.recording());
        }
        let at =
            usize::try_from(self.list.last.ok_or(Error::Invalid)?).map_err(|_| Error::Bounds)?;
        let tail = self.stage.get_mut(at..at + 384).ok_or(Error::Bounds)?;
        let mut q = read_qmd(tail);
        if q[9] & 1 == 0 || q[17] != self.run_value {
            return Err(Error::Invalid);
        }
        if self.timing.is_none() {
            q[17] = self.final_value;
            write_qmd(tail, &q);
        }
        if let Some(address) = self.timing {
            // Exact last-QMD dependency, never a global wait-for-idle. The
            // final CE SYS release drains both reports before ticket reuse.
            self.flush(true)?;
            self.report(address + 16, true)?;
            self.release(self.final_value)?;
        } else {
            self.flush(false)?;
        }
        Ok(self.recording())
    }

    fn recording(&self) -> Recording {
        Recording {
            first_root: self.first_root,
            bytes: self.list.used as usize,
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
    use super::*;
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
            parameter_used: 1144,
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
            first_root: 1,
        }
    }
    #[test]
    fn original_sized_arguments_chain_and_new_segment_refresh() {
        let mut stage = Stage([0xcc; 8192]);
        let mut list = Run::default();
        let mut op = op();
        let prototype = prototype();
        let template = [0; 0x380 + 1144];
        let parameters = [0xa5; 1144];
        let base = 0x500000000;
        encode_kernel(
            &mut list,
            &mut stage.0,
            base,
            &prototype,
            &template,
            &parameters,
            &op,
        )
        .unwrap();
        assert_eq!(&stage.0[0x380..0x380 + 1144], &parameters);
        assert_eq!(list.root, base + 2048);
        assert_eq!(list.used, 2432);
        let mut first = read_qmd(&stage.0[2048..2432]);
        assert_eq!(first[14] & (63 << 24), 63 << 24);
        assert_eq!(first[19] >> 16 & 3, 1);
        crate::gpu::dma::secondary_release(&mut first, 0x60000b170, 123, false).unwrap();
        write_qmd(&mut stage.0[2048..2432], &first);
        encode_kernel(
            &mut list,
            &mut stage.0,
            base,
            &prototype,
            &template,
            &parameters,
            &op,
        )
        .unwrap();
        let parent = read_qmd(&stage.0[2048..2432]);
        let child = read_qmd(&stage.0[4608..4992]);
        assert_eq!(list.count, 2);
        assert_eq!(list.root, base + 2048);
        assert_eq!(parent[9] & 1, 0);
        assert_eq!(child[9] & 1, 1);
        assert_eq!(&parent[24..28], &first[24..28]);
        assert_eq!(parent[12], ((base + 4608) >> 8) as u32);
        assert_eq!(child[14] & (63 << 24), 15 << 24);
        assert_eq!(child[19] >> 16 & 3, 3);
        list.count = 0;
        list.root = 0;
        list.last = None;
        op.first_root = 0;
        op.release_value = 92;
        encode_kernel(
            &mut list,
            &mut stage.0,
            base,
            &prototype,
            &template,
            &parameters,
            &op,
        )
        .unwrap();
        let later = read_qmd(&stage.0[7168..7552]);
        assert_eq!(later[14] & (63 << 24), 15 << 24);
        assert_eq!(later[19] >> 16 & 3, 3);
        assert_eq!(later[17], 92);
        assert_eq!(launch::pushbuffer(list.root).unwrap()[5], 0x1011);
        let before = stage.0;
        let state = list;
        assert!(encode_kernel(
            &mut list,
            &mut stage.0,
            base,
            &prototype,
            &template,
            &parameters,
            &op
        )
        .is_err());
        assert_eq!(list, state);
        assert_eq!(stage.0, before);
    }
    #[test]
    fn generated_trace_keeps_ordinals_across_copy_roots_without_changing_completion() {
        let mut stage = Stage([0; 8192]);
        let mut push = [0u32; 128];
        let op = op();
        let p = prototype();
        let template = [0; 0x380 + 1144];
        let parameters = [0; 1144];
        let base = 0x500000000;
        let flag = 0x60000b000;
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
        assert!(unsafe { sequence.trace_kernels(op.release_address) }.is_err());
        assert!(unsafe { sequence.trace_kernels(base) }.is_err());
        assert!(unsafe { sequence.trace_kernels(flag + 1) }.is_err());
        unsafe { sequence.trace_kernels(flag) }.unwrap();
        sequence
            .kernel(&p, &template, &parameters, op.grid, op.block, 0)
            .unwrap();
        assert!(unsafe { sequence.trace_kernels(flag + 4) }.is_err());
        sequence
            .kernel(&p, &template, &parameters, op.grid, op.block, 0)
            .unwrap();
        sequence.copy(0x700000000, 0x710000000, 4096).unwrap();
        sequence
            .kernel(&p, &template, &parameters, op.grid, op.block, 0)
            .unwrap();
        let image = sequence.finish_image().unwrap();
        let done = image.recording();
        assert_eq!((done.kernels, done.roots, done.copies), (3, 2, 1));
        assert_eq!(image.push_words().len(), done.words);
        assert_eq!(image.descriptors().len(), done.bytes);
        for (i, offset) in [2048, 4608, 7168].into_iter().enumerate() {
            let q = read_qmd(&image.descriptors()[offset..offset + 384]);
            assert_eq!(
                &q[24..28],
                &[flag as u32, (flag >> 32) as u32, i as u32 + 1, 0]
            );
            assert_eq!(q[9] >> 16 & 15, 11);
            assert_eq!(q[9] & 1, if i == 0 { 0 } else { 1 });
            if i == 2 {
                assert_eq!(q[17], 91);
            }
        }
    }
    #[test]
    fn copy_patch_cannot_rebind_a_different_dependency() {
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let mut sequence = Sequence::new(
            &mut stage.0,
            0x500000000,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            91,
            false,
        )
        .unwrap();
        let slot = sequence.copy_slot(0x400000000, 0x700000000, 4096).unwrap();
        sequence.finish().unwrap();
        let operands = CopyOperands {
            source: 0x400010000,
            destination: 0x700010000,
            bytes: 8192,
        };
        let another_slot = CopySlot {
            value: slot.value + 1,
            ..slot
        };
        let before = push;
        assert_eq!(another_slot.patch(operands, &mut push), Err(Error::Invalid));
        assert_eq!(push, before);
        slot.patch(operands, &mut push).unwrap();
        assert_ne!(&push[3..9], &before[3..9]);
        assert_eq!(&push[..3], &before[..3]);
        assert_eq!(push[7], before[7]);
        assert_eq!(&push[9..], &before[9..]);
    }

    #[test]
    fn a_recorded_argument_slot_updates_only_the_declared_parameter() {
        use crate::gpu::Parameter;
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let mut sequence = Sequence::new(
            &mut stage.0,
            0x500000000,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            91,
            false,
        )
        .unwrap();
        let arguments = sequence
            .kernel_with_arguments(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0x44; 1144],
                op.grid,
                op.block,
                0,
            )
            .unwrap();
        let parameter = arguments
            .declare(Parameter {
                ordinal: 1,
                offset: 8,
                bytes: 8,
            })
            .unwrap();
        assert!(matches!(
            arguments.declare(Parameter {
                ordinal: 2,
                offset: 1140,
                bytes: 8
            }),
            Err(Error::Arguments)
        ));
        let second = sequence
            .kernel_with_arguments(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0x55; 1144],
                op.grid,
                op.block,
                0,
            )
            .unwrap();
        let image = sequence.finish_image().unwrap();
        let first_layout = image.kernel_layout(arguments).unwrap();
        let second_layout = image.kernel_layout(second).unwrap();
        assert_eq!(first_layout.qmd, 2048);
        assert_eq!(first_layout.constant0, 0..0x380 + 1144);
        assert_eq!(first_layout.parameters, 0x380..0x380 + 1144);
        assert_eq!(first_layout.next, Some(second_layout.qmd));
        assert_eq!(second_layout.qmd, 4608);
        assert_eq!(second_layout.next, None);
        let done = image.recording();
        let before = stage.0;
        let data = 17_u64.to_le_bytes();
        assert_eq!(
            parameter.patch(&data[..7], &mut stage.0[..done.bytes]),
            Err(Error::Arguments)
        );
        assert_eq!(stage.0, before);
        parameter.patch(&data, &mut stage.0[..done.bytes]).unwrap();
        assert_eq!(&stage.0[0x388..0x390], &data);
        assert_eq!(&stage.0[..0x388], &before[..0x388]);
        assert_eq!(&stage.0[0x390..], &before[0x390..]);
        // A stage from a different entry is not the recorded argument bank.
        stage.0[2048 + 32 * 4] ^= 1;
        let other_entry = stage.0;
        assert_eq!(
            parameter.patch(&data, &mut stage.0[..done.bytes]),
            Err(Error::Invalid)
        );
        assert_eq!(stage.0, other_entry);
    }

    #[test]
    fn retained_template_restores_descriptors_and_patches_declared_operands() {
        use crate::{
            gpu::{
                program::{ProgramTemplate, Storage, TemplateStorage},
                Parameter,
            },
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
        .with_relocations(&mut trace);
        sequence
            .upload_descriptors(source.virtual_address())
            .unwrap();
        let copy = sequence.copy_slot(0x420000000, 0x710000000, 4096).unwrap();
        let args = sequence
            .kernel_with_arguments(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0; 1144],
                op.grid,
                op.block,
                0,
            )
            .unwrap();
        let (recorded, manifest) = sequence.finish_relocatable().unwrap();
        let mut saved_stage = [0; 8192];
        let mut saved_push = [0; 128];
        let mut relocations = [RelocationSlot::EMPTY; 16];
        let cb0 = [args
            .declare(Parameter {
                ordinal: 0,
                offset: 0,
                bytes: 8,
            })
            .unwrap()];
        let key = TemplateKey {
            image: target.object(),
            graph_version: 1,
            shape: ShapeClassId(1),
            vocabulary_abi: 1,
        };
        let template = ProgramTemplate::retain_relocatable(
            key,
            &recorded,
            &manifest.unwrap(),
            Some(copy),
            TemplateStorage {
                descriptors: &mut saved_stage,
                push_words: &mut saved_push,
                relocations: &mut relocations,
            },
        )
        .ok()
        .unwrap()
        .with_arguments(&cb0)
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
            value: 92,
            windows: op.windows,
            local: op.local,
            timing: None,
            initialize_context: false,
        };
        let operands = [CopyOperands {
            source: 0x420002000,
            destination: 0x710000000,
            bytes: 8192,
        }];
        let arg_value = 19_u64.to_le_bytes();
        assert_eq!(
            template.prepare_fixed_with_arguments(&mut storage, &operands, &[&arg_value]),
            Err(Error::Invalid)
        );
        assert_eq!(storage.push_words[0], 0xffffffff);
        storage.value = 91;
        assert_eq!(
            template.prepare_fixed_with_arguments(&mut storage, &operands, &[]),
            Err(Error::Invalid)
        );
        assert_eq!(storage.push_words[0], 0xffffffff);
        let done = template
            .prepare_fixed_with_arguments(&mut storage, &operands, &[&arg_value])
            .unwrap();
        assert_eq!(template.key(), key);
        let mut recorded_copies = template.recorded_copies();
        assert_eq!(recorded_copies.len(), 1);
        assert_eq!(
            recorded_copies.next(),
            Some(Ok(CopyOperands {
                source: 0x420000000,
                destination: 0x710000000,
                bytes: 4096,
            }))
        );
        assert_eq!(&storage.descriptor_bytes[..0x380], &before[..0x380]);
        assert_eq!(&storage.descriptor_bytes[0x380..0x388], &arg_value);
        assert_eq!(
            &storage.descriptor_bytes[0x388..done.bytes],
            &before[0x388..done.bytes]
        );
        assert_eq!(storage.push_words[23 + 4], operands[0].source as u32);
        assert_eq!(storage.push_words[23 + 8], operands[0].bytes);
        assert_eq!(
            &storage.push_words[23 + 9..done.words],
            &original_push[23 + 9..done.words]
        );

        assert_eq!(&storage.push_words[..23], &original_push[..23]);
        let new_arg = 23_u64.to_le_bytes();
        let new_copy = [CopyOperands {
            bytes: 2048,
            ..operands[0]
        }];
        // Only the CPU source is edited. The published Program already
        // transfers it before its first root.
        assert_eq!(
            unsafe { template.refresh_fixed_slot(&mut storage, &new_copy, &[&new_arg]) },
            Ok(done),
        );
        assert_eq!(&storage.descriptor_bytes[..0x380], &before[..0x380]);
        assert_eq!(&storage.descriptor_bytes[0x380..0x388], &new_arg);
        assert_eq!(
            &storage.descriptor_bytes[0x388..done.bytes],
            &before[0x388..done.bytes]
        );
        assert_eq!(storage.push_words[23 + 8], 2048);
        assert_eq!(&storage.push_words[..23], &original_push[..23]);
    }

    #[test]
    fn relocating_a_dense_program_matches_direct_recording_in_the_second_slot() {
        use crate::{
            gpu::{
                page_tables::Mapping,
                program::{
                    ArgumentSlot, ProgramTemplate, StagingLayout, Storage, TemplateStorage, Timing,
                },
                Parameter,
            },
            memory::{state::transfer::MappedRange, Tier},
            model::graph::{ShapeClassId, TemplateKey},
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

            fn storage<'a>(&'a mut self, maps: &'a [Mapping; 3]) -> Storage<'a> {
                let op = op();
                let [descriptor, source, commands] = maps;
                let reports = MappedRange::new(commands, 1040, 32).unwrap();
                let timing = unsafe { Timing::after_mapping(reports, &self.reports.0) }.unwrap();
                Storage {
                    timing: Some(timing),
                    descriptors: MappedRange::new(descriptor, 0, 8192).unwrap(),
                    descriptor_source: Some(MappedRange::new(source, 0, 8192).unwrap()),
                    descriptor_bytes: &mut self.descriptor.0,
                    push: MappedRange::new(commands, 0, 1024).unwrap(),
                    push_words: &mut self.commands,
                    signal: MappedRange::new(commands, 1024, 4).unwrap(),
                    signal_cpu: &self.signal,
                    value: 91,
                    windows: op.windows,
                    local: op.local,
                    initialize_context: false,
                }
            }
        }

        fn record<'a>(
            storage: &'a mut Storage<'_>,
            trace: &'a mut [RelocationSlot],
            copy: CopyOperands,
            argument: [u8; 8],
        ) -> (
            RecordedProgram<'a>,
            RecordedRelocations<'a>,
            CopySlot,
            ArgumentSlot,
        ) {
            let mut sequence = Sequence::new(
                storage.descriptor_bytes,
                storage.descriptors.address(),
                storage.push_words,
                &storage.windows,
                &storage.local,
                storage.signal.address(),
                storage.value,
                false,
            )
            .unwrap()
            .with_relocations(trace);
            sequence
                .upload_descriptors(storage.descriptor_source.unwrap().address())
                .unwrap();
            sequence
                .time_interval(storage.timing.unwrap().range().address())
                .unwrap();
            let op = op();
            let prepared = prototype();
            let constant = [0; 0x380 + 1144];
            let mut params = [0x44; 1144];
            params[..8].copy_from_slice(&argument);
            let abi = sequence
                .kernel_with_arguments(&prepared, &constant, &params, op.grid, op.block, 0)
                .unwrap();
            sequence
                .kernel(&prepared, &constant, &[0x55; 1144], op.grid, op.block, 0)
                .unwrap();
            let copy = sequence
                .copy_slot(copy.source, copy.destination, copy.bytes)
                .unwrap();
            sequence
                .kernel(&prepared, &constant, &[0x66; 1144], op.grid, op.block, 0)
                .unwrap();
            let (image, sites) = sequence.finish_relocatable().unwrap();
            let arg = abi
                .declare(Parameter {
                    ordinal: 0,
                    offset: 0,
                    bytes: 8,
                })
                .unwrap();
            (image, sites.unwrap(), copy, arg)
        }

        let mut owner = test_support::Owner::new();
        let from = [
            owner.map(0x500000000, 8192),
            owner.map_in(Tier::Ram, 0x410000000, 8192),
            owner.map_in(Tier::Ram, 0x600000000, 4096),
        ];
        let to = [
            owner.map(0x520000000, 8192),
            owner.map_in(Tier::Ram, 0x430000000, 8192),
            owner.map_in(Tier::Ram, 0x620000000, 4096),
        ];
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
        let new_argument = 0x1567_u64.to_le_bytes();

        let mut first = Slot::new();
        let mut storage = first.storage(&from);
        let capacity = StagingLayout {
            descriptors: storage.descriptor_bytes.len(),
            push_words: storage.push_words.len(),
            kernels: 3,
        }
        .relocation_slots()
        .unwrap();
        let mut sites = [MaybeUninit::uninit(); 64];
        let sites = RelocationSlot::initialize(&mut sites[..capacity]);
        let (recording, manifest, copy, arg) = record(&mut storage, sites, old_copy, [0; 8]);
        let mut source = [0; 8192];
        let mut commands = [0; 256];
        let mut retained = [MaybeUninit::uninit(); 64];
        let retained = RelocationSlot::initialize(&mut retained[..capacity]);
        let arguments = [arg];
        let key = TemplateKey {
            image: input.object(),
            graph_version: 1,
            shape: ShapeClassId(3),
            vocabulary_abi: 1,
        };
        let (short_trace, remaining) = retained.split_at_mut(manifest.sites().len() - 1);
        let storage = TemplateStorage {
            descriptors: &mut source,
            push_words: &mut commands,
            relocations: short_trace,
        };
        let (descriptors, push, trace) = (
            storage.descriptors.as_ptr(),
            storage.push_words.as_ptr(),
            storage.relocations.as_ptr(),
        );
        let refused = match ProgramTemplate::retain_relocatable(
            key,
            &recording,
            &manifest,
            Some(copy),
            storage,
        ) {
            Err((Error::Bounds, storage)) => storage,
            _ => panic!("a short trace must return the unpublished storage"),
        };
        assert_eq!(refused.descriptors.as_ptr(), descriptors);
        assert_eq!(refused.push_words.as_ptr(), push);
        assert_eq!(refused.relocations.as_ptr(), trace);
        assert_eq!(refused.descriptors.len(), 8192);
        assert_eq!(refused.push_words.len(), 256);
        assert_eq!(refused.relocations.len(), manifest.sites().len() - 1);
        assert!(refused.descriptors.iter().all(|&byte| byte == 0));
        assert!(refused.push_words.iter().all(|&word| word == 0));

        let storage = TemplateStorage {
            descriptors: refused.descriptors,
            push_words: refused.push_words,
            relocations: remaining,
        };
        let template = match ProgramTemplate::retain_relocatable(
            key,
            &recording,
            &manifest,
            Some(copy),
            storage,
        ) {
            Ok(template) => template.with_arguments(&arguments).unwrap(),
            Err((error, _)) => panic!("retry with sufficient storage failed: {error:?}"),
        };
        assert_eq!(template.recorded_copies().next(), Some(Ok(old_copy)));
        assert_eq!(template.recorded_copies().len(), 1);

        let mut second = Slot::new();
        let mut target = second.storage(&to);
        assert_eq!(
            template.prepare_fixed_with_arguments(&mut target, &[new_copy], &[&new_argument]),
            Err(Error::Invalid),
        );
        target.value = 92;
        assert_eq!(
            template.prepare_relocated(&mut target, &[new_copy], &[&new_argument]),
            Err(Error::Invalid),
        );
        assert_eq!(target.push_words[0], 0);
        target.value = 91;
        let rebound = template
            .prepare_relocated(&mut target, &[new_copy], &[&new_argument])
            .unwrap();

        let mut fresh = Slot::new();
        let mut fresh_storage = fresh.storage(&to);
        let mut fresh_sites = [RelocationSlot::EMPTY; 20];
        let (fresh, _, _, _) = record(&mut fresh_storage, &mut fresh_sites, new_copy, new_argument);
        assert_eq!((rebound.roots, rebound.kernels, rebound.copies), (2, 3, 2));
        assert_eq!(rebound, fresh.recording());
        assert_eq!(
            &target.descriptor_bytes[..rebound.bytes],
            fresh.descriptors()
        );
        assert_eq!(&target.push_words[..rebound.words], fresh.push_words());

        let next_argument = 0x2478_u64.to_le_bytes();
        let next_copy = CopyOperands {
            bytes: 2048,
            ..new_copy
        };
        // This fixture never submitted the slot. Its CPU command source
        // still holds this template's exact relocation binding.
        let refreshed = unsafe {
            template.refresh_relocated_slot(&mut target, &[next_copy], &[&next_argument])
        }
        .unwrap();
        let mut third = Slot::new();
        let mut fresh_storage = third.storage(&to);
        let mut third_sites = [RelocationSlot::EMPTY; 20];
        let (third, _, _, _) = record(
            &mut fresh_storage,
            &mut third_sites,
            next_copy,
            next_argument,
        );
        assert_eq!(refreshed, third.recording());
        assert_eq!(
            &target.descriptor_bytes[..refreshed.bytes],
            third.descriptors()
        );
        assert_eq!(&target.push_words[..refreshed.words], third.push_words());
    }

    #[test]
    fn dense_relocations_are_emitted_with_the_original_commands() {
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 256];
        let mut patches = [RelocationSlot::EMPTY; 16];
        let mut sequence = Sequence::new(
            &mut stage.0,
            0x500000000,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            91,
            false,
        )
        .unwrap()
        .with_relocations(&mut patches);
        sequence.upload_descriptors(0x410000000).unwrap();
        sequence.time_interval(0x600030000).unwrap();
        sequence
            .kernel(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0; 1144],
                op.grid,
                op.block,
                0,
            )
            .unwrap();
        sequence.copy(0x420000000, 0x710000000, 4096).unwrap();
        sequence
            .kernel(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0; 1144],
                op.grid,
                op.block,
                0,
            )
            .unwrap();
        let (image, relocations) = sequence.finish_relocatable().unwrap();
        let manifest = relocations.unwrap();
        let rec = image.recording();
        assert_eq!((rec.roots, rec.kernels, rec.copies), (2, 2, 2));
        assert_eq!(
            manifest
                .sites()
                .filter(|site| matches!(site, RelocationSite::Kernel(_)))
                .count(),
            2
        );
        assert_eq!(
            manifest
                .sites()
                .filter(|site| matches!(site, RelocationSite::Root { .. }))
                .count(),
            2
        );
        assert_eq!(
            manifest
                .sites()
                .filter(|site| matches!(site, RelocationSite::Copy(_)))
                .count(),
            1
        );
        assert_eq!(
            manifest
                .sites()
                .filter(|site| matches!(site, RelocationSite::DescriptorUpload(_)))
                .count(),
            1
        );
        let last = manifest.sites().last().unwrap();
        assert!(
            matches!(last, RelocationSite::Release { words, value: 91 } if words + 8 == rec.words)
        );
        for site in manifest.sites() {
            match site {
                RelocationSite::Root { words, descriptor } => {
                    assert_eq!(
                        &image.push_words()[words..words + 10],
                        &launch::pushbuffer(0x500000000 + descriptor as u64).unwrap()
                    );
                }
                RelocationSite::Report { words, end } => {
                    let address = if end { 0x600030010 } else { 0x600030000 };
                    assert_eq!(
                        &image.push_words()[words..words + 8],
                        &dma::semaphore(address, 0, true).unwrap()
                    );
                }
                _ => {}
            }
        }
    }

    #[test]
    fn a_partial_captured_packet_cannot_finish_a_program() {
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let mut sequence = Sequence::new(
            &mut stage.0,
            0x500000000,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            91,
            false,
        )
        .unwrap();
        sequence.copy(0x400000000, 0x710000000, 4096).unwrap();
        let mut scratch = [0; 1];
        assert_eq!(
            sequence.import_captured(&[1, 2, 3], &mut scratch, |_| unreachable!()),
            Err(Error::Bounds)
        );
        assert!(matches!(sequence.finish_image(), Err(Error::Invalid)));
    }

    #[test]
    fn a_run_of_packets_roots_its_first_launch_and_releases_after_it() {
        // A captured prefill packet, roomy for one launch: `0x2b4` at QMD
        // `0x2400`, its schedule, then the four-word work-completion wait.
        let mut packet = [0u32; 8];
        packet[..8].copy_from_slice(&[
            0x200120ad, 0x24, 0x200120b0, 3, 0x200426c0, 0x2, 0x6a0ffe0, 4,
        ]);
        let mut stage = Stage([0; 8192]);
        let mut push = [0u32; 128];
        let op = op();
        let base = 0x500000000;
        let mut patches = [RelocationSlot::EMPTY; 16];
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
        .unwrap()
        .with_relocations(&mut patches);
        let mut raw = [0u8; 32];
        for (bytes, word) in raw.chunks_exact_mut(4).zip(packet) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        let mut scratch = [0u32; 8];
        sequence
            .import_captured(&raw, &mut scratch, |words| {
                words[7] = 7;
                Ok(())
            })
            .unwrap();
        packet[7] = 7;
        let (image, relocations) = sequence.finish_relocatable().unwrap();
        assert!(relocations.is_none());
        let done = image.recording();
        assert_eq!((done.packets, done.roots, done.kernels), (1, 1, 1));
        // The root names the packet's own first launch, then the Program's
        // release follows the packet's words: without the root nothing rings
        // the channel's doorbell and a round posts and never fences.
        assert_eq!(done.first_root, 0x2400);
        let words = &push[..done.words];
        // The packet's words verbatim, preceded by the context setup and the
        // root that publishes its first launch, and followed by the
        // Program's own release.
        let tail: &[u32] = &packet[4..];
        let at = words.windows(4).position(|w| w == tail).unwrap();
        let start = at - 4;
        assert_eq!(&words[start..start + packet.len()], &packet[..]);
        // The context setup, then a root naming the packet's first launch,
        // then the packet.
        let setup = launch::local_pushbuffer(&op.local).unwrap();
        assert_eq!(&words[..setup.len()], &setup[..]);
        let root = words[setup.len()..start].to_vec();
        assert!(root.len() >= 10);
        assert_eq!(root[..2], [0x20012000, 0xcec0]);
        assert!(root.windows(2).any(|w| w == [0x200120ad, 0x24]));
        assert_eq!(
            &words[start + packet.len()..],
            &dma::semaphore(op.release_address, 91, false).unwrap()
        );
    }
    #[test]
    fn importing_a_packet_preserves_the_compute_runs_on_both_sides() {
        let op = op();
        let mut stage = [0; 16 * 1024];
        let mut push = [0; 256];
        let base = 0x500000000;
        let mut sequence = Sequence::new(
            &mut stage,
            base,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            91,
            false,
        )
        .unwrap();
        let parameters = [0; 1144];
        let constants = [0; 0x380 + 1144];
        let kernel = |sequence: &mut Sequence<'_>| {
            sequence.kernel_with_arguments(
                &prototype(),
                &constants,
                &parameters,
                op.grid,
                op.block,
                0,
            )
        };
        kernel(&mut sequence).unwrap();
        let packet = [
            0x200120ad_u32,
            0x24,
            0x200120b0,
            3,
            0x200426c0,
            0x2,
            0x6a0ffe0,
            4,
        ];
        let mut raw = [0u8; 32];
        for (bytes, word) in raw.as_chunks_mut::<4>().0.iter_mut().zip(packet) {
            *bytes = word.to_le_bytes();
        }
        sequence
            .import_captured(&raw, &mut [0; 8], |_| Ok(()))
            .unwrap();
        let first = kernel(&mut sequence).unwrap();
        sequence.copy(0x700000000, 0x710000000, 4096).unwrap();
        let second = kernel(&mut sequence).unwrap();
        sequence.copy(0x700000000, 0x710000000, 4096).unwrap();
        let tail = kernel(&mut sequence).unwrap();

        let program = sequence.finish_image().unwrap();
        let recording = program.recording();
        assert_eq!(
            (recording.kernels, recording.roots, recording.packets),
            (5, 5, 1)
        );
        assert_eq!(recording.first_root, base + 2048);
        let release = |kernel: KernelArguments| {
            read_qmd(&program.descriptors()[kernel.qmd..kernel.qmd + 384])[17]
        };
        assert!(release(first) < release(second));
        for kernel in [first, second] {
            let acquire = launch::acquire_pushbuffer(op.release_address, release(kernel)).unwrap();
            assert!(program
                .push_words()
                .windows(acquire.len())
                .any(|words| words == acquire));
        }
        assert_eq!(release(tail), 91);
        let root = launch::pushbuffer(base + tail.qmd as u64).unwrap();
        assert!(program.push_words().ends_with(&root));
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
        let mut stage = Stage([0; 8192]);
        let mut push = [0u32; 128];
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
        sequence.captured(&original, None).unwrap();
        // The architecture's private recording scratch may immediately change.
        let mut constants = [0xa5; 2048];
        constants[0x380..0x388].copy_from_slice(&0x740000200u64.to_le_bytes());
        sequence
            .captured_with_constant0(&original, None, &constants, |_| Ok(()))
            .unwrap();
        constants.fill(0);
        sequence.captured(&original, None).unwrap();
        let done = sequence.finish().unwrap();
        assert_eq!((done.kernels, done.roots), (3, 1));
        let first = read_qmd(&stage.0[..384]);
        let rebound = read_qmd(&stage.0[512..896]);
        let last = read_qmd(&stage.0[3072..3456]);
        assert_eq!(done.bytes, 3456);
        assert_eq!((first[42], first[43]), (original[42], original[43]));
        assert_eq!((last[42], last[43]), (original[42], original[43]));
        let bank = (u64::from(rebound[42]) | (u64::from(rebound[43] & 0x7ffff) << 32)) << 6;
        assert_eq!(bank, base + 896);
        assert_eq!(rebound[43] >> 19, original[43] >> 19);
        assert_eq!(
            &stage.0[896 + 0x380..896 + 0x388],
            &0x740000200u64.to_le_bytes()
        );
        assert!(stage.0[896..896 + 0x380].iter().all(|&b| b == 0xa5));
        assert!(stage.0[896 + 0x388..2944].iter().all(|&b| b == 0xa5));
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
            0,
            None,
            |_| Ok(()),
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
                0,
                Some(&constants[..2047]),
                |_| Ok(())
            ),
            Err(Error::Invalid)
        );
        assert_eq!(list, kept);
        assert_eq!(scratch.0, parent);
        assert_eq!(
            encode_captured(
                &mut list,
                &mut scratch.0[..1024],
                base,
                &original,
                op.release_address,
                1,
                None,
                0,
                Some(&constants),
                |_| Ok(())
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
                0,
                Some(&constants),
                |_| Err(Error::Unsupported),
            ),
            Err(Error::Unsupported)
        );
        assert_eq!(list, kept);
        assert_eq!(&scratch.0[..384], &parent[..384]);
    }
    #[test]
    fn captured_qmds_keep_their_code_and_take_this_programs_chain_and_release() {
        // A captured QMD: an OS-encoded one with a foreign release and a
        // dependent pointer, as a capture leaves them.
        let p = prototype();
        let op = op();
        let mut cfg = [0u32; 96];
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
        cfg.copy_from_slice(&launch::qmd_with_local(&config, &op.local).unwrap());
        cfg[12] = 0x1234;
        cfg[10] |= 1 << 16 | 1 << 21 | 1 << 24 | 1 << 30;
        // A join's dependence counter, its hardware copy and the PCAS
        // requirement, as the Flash capture leaves them.
        cfg[4] |= 2 | 1 << 30;
        cfg[6] = 2;
        cfg[0] = 1 << 31;
        let mut stage = Stage([0; 8192]);
        let mut push = [0u32; 128];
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
        sequence.captured(&cfg, None).unwrap();
        sequence.captured(&cfg, Some((0x600040000, 2))).unwrap();
        let image = sequence.finish_image().unwrap();
        let done = image.recording();
        assert_eq!((done.kernels, done.roots), (2, 1));
        assert_eq!(image.push_words().len(), done.words);
        assert_eq!(image.descriptors().len(), 896);
        let first = read_qmd(&image.descriptors()[0..384]);
        let second = read_qmd(&image.descriptors()[512..896]);
        // Code, constants and geometry are the captured ones.
        for i in [32, 33, 34, 35, 39, 40, 41, 42, 43] {
            assert_eq!(first[i], cfg[i]);
            assert_eq!(second[i], cfg[i]);
        }
        // The first QMD now depends on the second; the second ends the run
        // with this Program's final release, not the capture's.
        assert_eq!(first[12], ((base + 512) >> 8) as u32);
        assert_eq!(second[12], 0);
        assert_eq!(second[9] & 0xffff, 11);
        assert_eq!(second[17], 91);
        assert_eq!(
            u64::from(second[15]) | (u64::from(second[16] & 0x1ffffff) << 32),
            op.release_address
        );
        assert_eq!(second[10], 0);
        // The second reports its ordinal through release1; the first has none.
        assert_eq!(
            (second[9] >> 16, second[24], second[25], second[26]),
            (11, 0x00040000, 6, 2)
        );
        assert_eq!(first[9] >> 16, 0);
        // Scheduling words are the OS encoder's: no dependence counter, no
        // PCAS requirement, group 63, type 2.
        let ours = launch::qmd_with_local(&config, &op.local).unwrap();
        for i in 0..9 {
            assert_eq!(second[i], ours[i]);
            assert_eq!(first[i], ours[i]);
        }
        // A cluster launch keeps its QMD_TYPE (3, GPC CGA).
        let mut cluster = cfg;
        cluster[4] = (cluster[4] & !(7 << 23)) | 3 << 23;
        let kept = launch::captured(&cluster, op.release_address, 5, None).unwrap();
        assert_eq!(kept[4] >> 23 & 7, 3);
        assert_eq!(kept[4] & 0xffff, 0);
        assert_eq!(kept[4] >> 30 & 1, 0);
        // A QMD that is not version 5 is refused and ends the recording.
        let mut bad = cfg;
        bad[14] &= !(15 << 20);
        let mut seq = Sequence::new(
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
        assert!(seq.captured(&bad, None).is_err());
        assert!(seq.finish().is_err());
    }
    #[test]
    fn compute_readback_completes_after_the_copy_acquire() {
        for compute in [false, true] {
            for uploaded in [false, true] {
                for timed in [false, true] {
                    let mut stage = Stage([0; 8192]);
                    let mut push = [0; 128];
                    let op = op();
                    let p = prototype();
                    let mut sequence = Sequence::new(
                        &mut stage.0,
                        0x500000000,
                        &mut push,
                        &op.windows,
                        &op.local,
                        op.release_address,
                        91,
                        true,
                    )
                    .unwrap();
                    if uploaded {
                        sequence.upload_descriptors(0x720000000).unwrap();
                    }
                    if timed {
                        sequence.time_interval(0x730000000).unwrap();
                    }
                    if compute {
                        sequence
                            .kernel(&p, &[0; 0x380 + 1144], &[0; 1144], op.grid, op.block, 0)
                            .unwrap();
                    }
                    sequence.copy(0x600020000, 0x600030000, 4096).unwrap();
                    let done = sequence.finish();
                    if !compute && uploaded {
                        // No descriptor bytes exist for this requested upload.
                        assert_eq!(done.err(), Some(Error::Invalid));
                        continue;
                    }
                    let done = done.unwrap();
                    assert_eq!(
                        (done.kernels, done.roots, done.copies),
                        (
                            u32::from(compute),
                            u32::from(compute),
                            if uploaded { 2 } else { 1 }
                        )
                    );
                    let words = &push[..done.words];
                    assert_eq!(
                        &words[words.len() - 8..],
                        &dma::semaphore(op.release_address, 91, false).unwrap()
                    );
                    let tail = words.len() - 8 - if timed { 8 } else { 0 };
                    if timed {
                        assert_eq!(
                            &words[tail..tail + 8],
                            &dma::semaphore(0x730000010, 0, true).unwrap()
                        );
                    }
                    let at = tail - 23;
                    let release = (u64::from(words[at + 12]) << 32) | u64::from(words[at + 13]);
                    let value = words[at + 14];
                    assert_ne!(value, 91, "readback release precedes Program completion");
                    assert_eq!(
                        &words[at..at + 17],
                        &DmaCopy {
                            source: 0x600020000,
                            destination: 0x600030000,
                            bytes: 4096,
                            release,
                            value,
                        }
                        .build()
                        .unwrap()
                    );
                    assert_eq!(
                        &words[at + 17..at + 23],
                        &launch::acquire_pushbuffer(release, value).unwrap()
                    );
                    if uploaded {
                        assert_eq!(
                            &words[..17],
                            &DmaCopy {
                                source: 0x720000000,
                                destination: 0x500000000,
                                bytes: done.bytes as u32,
                                release: op.release_address,
                                value: 1,
                            }
                            .build()
                            .unwrap()
                        );
                    }
                    if compute {
                        let q = read_qmd(&stage.0[2048..2432]);
                        assert_ne!(
                            q[17], 91,
                            "compute alone cannot complete the readback Program"
                        );
                    }
                }
            }
        }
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
            )
            .unwrap();
        sequence.copy(0x600020000, 0x600030000, 4096).unwrap();
        sequence
            .kernel(
                &p,
                &template,
                &parameters,
                op.grid,
                op.block,
                op.dynamic_shared,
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
        assert_eq!(&push[52..62], &launch::pushbuffer(base + 4608).unwrap());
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
        )
        .unwrap();
        seq.copy(0x600020000, 0x600030000, 4096).unwrap();
        seq.kernel(
            &p,
            &template,
            &parameters,
            op.grid,
            op.block,
            op.dynamic_shared,
        )
        .unwrap();
        seq.finish().unwrap();
        assert_eq!(read_qmd(&stage.0[2048..2432])[17], 2);
        assert_eq!(read_qmd(&stage.0[4608..4992])[17], 1);
        assert_eq!(
            &push[23..29],
            &launch::acquire_pushbuffer(op.release_address, 2).unwrap()
        );
        // An ignored invalid transfer must not publish an incomplete plan.
        let mut seq = Sequence::new(
            &mut stage.0,
            base,
            &mut push,
            &op.windows,
            &op.local,
            op.release_address,
            91,
            false,
        )
        .unwrap();
        seq.kernel(
            &p,
            &template,
            &parameters,
            op.grid,
            op.block,
            op.dynamic_shared,
        )
        .unwrap();
        assert!(seq.copy(0x600020000, 0x600020000, 4096).is_err());
        assert!(seq.finish().is_err());
    }
    #[test]
    fn invalid_abi_or_chain_never_advances_or_rewrites_existing_entries() {
        let mut stage = Stage([0; 8192]);
        let mut list = Run::default();
        let op = op();
        let prototype = prototype();
        let template = [0; 0x380 + 1144];
        let parameters = [0; 1144];
        let base = 0x500000000;
        assert!(encode_kernel(
            &mut list,
            &mut stage.0,
            base,
            &prototype,
            &template,
            &parameters[..1024],
            &op
        )
        .is_err());
        encode_kernel(
            &mut list,
            &mut stage.0,
            base,
            &prototype,
            &template,
            &parameters,
            &op,
        )
        .unwrap();
        let used = list.used as usize;
        let state = list;
        let mut old = read_qmd(&stage.0[2048..2432]);
        old[10] |= 1 << 16;
        write_qmd(&mut stage.0[2048..2432], &old);
        let saved = stage.0;
        assert!(encode_kernel(
            &mut list,
            &mut stage.0,
            base,
            &prototype,
            &template,
            &parameters,
            &op
        )
        .is_err());
        assert_eq!(list, state);
        assert_eq!(&stage.0[..used], &saved[..used]);
    }
}
