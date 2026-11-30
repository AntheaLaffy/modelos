// SPDX-License-Identifier: MIT
//! Record ordered compute runs and CE transfers in ONE channel pushbuffer.
//! Owns QMD run encoding, root, acquire and CAB5 sequencing. No allocation,
//! upload, polling, device submission, model policy or alternate owner loop.
use super::{
    flag::worker_ports_alias,
    layout::{context_root, DescriptorLayout},
    relocation::{validate_copy_workers, SlotAddresses, Trace as RelocationTrace},
    CoherentFlag, KernelSite, RelocationSite, RelocationSlot, TemplateStorage,
};
use crate::gpu::{
    cubin::align,
    dma::{self, DmaCopy},
    entry::{self, DriverWindows, Prepared},
    launch::{self, LocalStorage},
    Error, Result,
};
use crate::memory::state::transfer::MappedRange;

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

fn read_qmd(bytes: &[u8]) -> [u32; 96] {
    let mut q = [0; 96];
    for (word, raw) in q.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes(raw.try_into().unwrap());
    }
    q
}
fn write_qmd(bytes: &mut [u8], qmd: &[u32; 96]) {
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
) -> Result<KernelSite> {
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
    let (bank, qmd, end) = DescriptorLayout::Native {
        constant0_bytes: prototype.constant0_bytes,
    }.offsets(used)?;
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
    Ok(KernelSite {
        bank,
        bank_bytes: prototype.constant0_bytes,
        start: bank + prototype.parameter_base as usize,
        bytes: prototype.parameter_bytes as usize,
        qmd,
        next: None,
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
    constant0: Option<(&[u8], &mut dyn FnMut(&mut [u8]) -> Result<()>)>,
) -> Result<usize> {
    if device_va == 0 || device_va & 255 != 0 || stage.as_ptr() as usize & 3 != 0 {
        return Err(Error::Invalid);
    }
    let used = usize::try_from(list.used).map_err(|_| Error::Bounds)?;
    let (bank, qmd, end) = DescriptorLayout::Captured {
        constant0_bytes: constant0.as_ref().map_or(0, |(bytes, _)| bytes.len()),
    }.offsets(used)?;
    let qmd_va = device_va.checked_add(qmd as u64).ok_or(Error::Bounds)?;
    let count = list.count.checked_add(1).ok_or(Error::Bounds)?;
    if used > stage.len() || end > stage.len() || qmd_va >= 1 << 40 {
        return Err(Error::Bounds);
    }
    if constant0
        .as_ref()
        .is_some_and(|(bytes, _)| bytes.is_empty() || bytes.len() != (captured[43] >> 19) as usize * 16)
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
    let mut words = launch::captured(captured, release_address, release_value, progress)?;
    if let Some((bytes, rebind)) = constant0 {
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
    Ok(qmd)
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
    recording: Recording,
    descriptors: &'a [u8],
    push_words: &'a [u32],
    pub(super) relocations: &'a [RelocationSlot],
    pub(super) worker_count: usize,
    pub(super) worker_sites: usize,
    pub(super) data_sites: usize,
}

#[derive(Clone, Copy)]
pub(super) struct RecordedLayout {
    release_value: u32,
    pub(super) windows: (u64, u64),
    pub(super) local: LocalStorage,
    pub(super) readback: Option<(u64, u64)>,
    initialize_context: bool,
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
    pub(super) fn recording(&self) -> Recording {
        self.recording
    }

    #[cfg(test)]
    pub(crate) fn descriptors(&self) -> &[u8] {
        self.descriptors
    }

    #[cfg(test)]
    fn push_words(&self) -> &[u32] {
        self.push_words
    }

    fn check_retained_capacity(
        &self,
        descriptors: usize,
        push_words: usize,
    ) -> Result<()> {
        if descriptors < self.descriptors.len() || push_words < self.push_words.len() {
            return Err(Error::Bounds);
        }
        Ok(())
    }

    /// Retain all sealed bytes and sites, returning the original storage on refusal.
    pub(super) fn retain<'a>(
        &self,
        storage: TemplateStorage<'a>,
        copy_slots: &[CopySlot],
    ) -> core::result::Result<(RecordedProgram<'a>, usize), (Error, TemplateStorage<'a>)> {
        if self
            .check_retained_capacity(storage.descriptors.len(), storage.push_words.len())
            .is_err()
            || storage.relocations.len() < self.relocations.len()
        {
            return Err((Error::Bounds, storage));
        }
        let (descriptors, push_words) = self.copy_commands(storage.descriptors, storage.push_words);
        let relocations = &mut storage.relocations[..self.relocations.len()];
        let patch_end = super::relocation::retain_sites(
            relocations, self.relocations, self.worker_sites, self.data_sites, copy_slots,
        );
        let recorded = RecordedProgram {
            layout: self.layout,
            addresses: self.addresses,
            recording: self.recording,
            descriptors,
            push_words,
            relocations,
            worker_count: self.worker_count,
            worker_sites: self.worker_sites,
            data_sites: self.data_sites,
        };
        Ok((recorded, patch_end))
    }

    fn copy_commands<'a>(
        &self,
        descriptors: &'a mut [u8],
        push_words: &'a mut [u32],
    ) -> (&'a [u8], &'a [u32]) {
        let descriptors = &mut descriptors[..self.descriptors.len()];
        let push_words = &mut push_words[..self.push_words.len()];
        descriptors.copy_from_slice(self.descriptors);
        push_words.copy_from_slice(self.push_words);
        (descriptors, push_words)
    }

    pub(super) fn restore(
        &self,
        storage: &mut super::Storage<'_>,
        relocated: bool,
    ) -> Result<SlotAddresses> {
        storage.validate()?;
        let layout = self.layout;
        let addresses = SlotAddresses::for_storage(storage);
        if relocated && self.relocations.is_empty() {
            return Err(Error::Unsupported);
        }
        if storage.initialize_context != layout.initialize_context
            || layout.release_value != storage.value
            || layout.windows != (storage.windows.local, storage.windows.shared)
            || local_layout(&layout.local) != local_layout(&storage.local)
        {
            return Err(Error::Invalid);
        }
        let ports_match = if relocated {
            self.addresses.descriptor_source.is_some() == addresses.descriptor_source.is_some()
                && self.addresses.reports.is_some() == addresses.reports.is_some()
        } else {
            self.addresses == addresses
        };
        if !ports_match {
            return Err(Error::Invalid);
        }
        self.check_retained_capacity(storage.descriptor_bytes.len(), storage.push_words.len())?;
        self.copy_commands(storage.descriptor_bytes, storage.push_words);
        Ok(addresses)
    }
}

/// Data that can change between uses of one recorded copy dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOperands {
    pub source: u64,
    pub destination: u64,
    pub bytes: u32,
}

impl CopyOperands {
    pub(crate) fn overlaps_address(self, address: u64, bytes: u64) -> bool {
        let end = address.saturating_add(bytes);
        [self.source, self.destination].into_iter().any(|start| {
            start < end && address < start.saturating_add(u64::from(self.bytes))
        })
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
    /// Every dependency and replacement is validated before any field is
    /// written. The owner drains accepted readers and retains disjoint
    /// Mapping ranges for the new operands.
    pub fn patch(patches: &[(Self, CopyOperands)], push: &mut [u32]) -> Result<()> {
        for (index, (slot, operands)) in patches.iter().enumerate() {
            let (copy, wait) = slot.encode(*operands)?;
            let packet = push.get(slot.packet_range()?).ok_or(Error::Bounds)?;
            Self::check_dependency(packet, &copy, &wait)?;
            if patches[..index]
                .iter()
                .any(|(prior, _)| prior.at.abs_diff(slot.at) < Self::WORDS)
            {
                return Err(Error::Invalid);
            }
        }
        for (slot, operands) in patches {
            let at = slot.at;
            push[at + 3..at + 7].copy_from_slice(&[
                (operands.source >> 32) as u32,
                operands.source as u32,
                (operands.destination >> 32) as u32,
                operands.destination as u32,
            ]);
            push[at + 8] = operands.bytes;
        }
        Ok(())
    }

    pub(super) fn validate(&self, operands: CopyOperands, push: &[u32]) -> Result<()> {
        let (copy, wait) = self.encode(operands)?;
        let packet = push.get(self.packet_range()?).ok_or(Error::Bounds)?;
        if packet[..copy.len()] != copy || packet[copy.len()..] != wait {
            return Err(Error::Invalid);
        }
        Ok(())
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

    fn packet_range(&self) -> Result<core::ops::Range<usize>> {
        let end = self.at.checked_add(Self::WORDS).ok_or(Error::Bounds)?;
        Ok(self.at..end)
    }

    pub(super) fn encode(&self, operands: CopyOperands) -> Result<([u32; 17], [u32; 6])> {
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

    pub(super) fn bind(
        self,
        signal: u64,
        worker: Option<usize>,
        workers: &[&CoherentFlag<'_>],
    ) -> Result<Self> {
        let Some(port) = worker else {
            return self.on_signal(signal);
        };
        let flag = workers.get(port).ok_or(Error::Invalid)?;
        Ok(Self {
            release: flag.range().address(),
            value: flag.value(),
            ..self
        })
    }

    pub(super) fn on_signal(self, release: u64) -> Result<Self> {
        if self.external {
            return Err(Error::Unsupported);
        }
        Ok(Self { release, ..self })
    }

    pub(super) fn write(&self, operands: CopyOperands, push: &mut [u32]) -> Result<()> {
        self.write_encoded(self.encode(operands)?, push)
    }

    pub(super) fn write_encoded(
        &self,
        (copy, wait): ([u32; 17], [u32; 6]),
        push: &mut [u32],
    ) -> Result<()> {
        let out = push.get_mut(self.packet_range()?).ok_or(Error::Bounds)?;
        let (command, acquire) = out.split_at_mut(copy.len());
        command.copy_from_slice(&copy);
        acquire.copy_from_slice(&wait);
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
    final_value: u32,
    next: u32,
    run_value: u32,
    first_root: u64,
    kernels: u32,
    roots: u32,
    packets: u32,
    copies: u32,
    failed: bool,
    live_worker_flags: bool,
    workers: &'a [&'a CoherentFlag<'a>],
    descriptor_upload: Option<(u64, u32)>,
    readback: Option<(u64, u64)>,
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
            final_value: value,
            next: 1,
            run_value: 0,
            first_root: 0,
            kernels: 0,
            roots: 0,
            packets: 0,
            copies: 0,
            failed: false,
            live_worker_flags: false,
            workers: &[],
            descriptor_upload: None,
            readback: None,
            relocations: None,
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
    /// `finish_template` checks that every required site was recorded.
    pub fn with_relocations(mut self, slots: &'a mut [RelocationSlot]) -> Self {
        let mut trace = RelocationTrace::new(slots);
        if self.words != 0 || self.kernels != 0 || self.relocations.is_some() {
            trace.unsupported();
        }
        self.relocations = Some(trace);
        self
    }

    /// Declare the ordered flag ports that a later binding will supply.
    /// Use one port per coherent flag word. Publishers and waits on the same
    /// flag share that port and use the same descriptor.
    pub fn declare_worker_flags(&mut self, workers: &'a [&'a CoherentFlag<'a>]) -> Result<()> {
        self.append(|sequence| {
            if sequence.relocations.is_none()
                || sequence.words != 0
                || sequence.kernels != 0
                || !sequence.workers.is_empty()
                || worker_ports_alias(workers)
            {
                return Err(Error::Invalid);
            }
            sequence.workers = workers;
            Ok(())
        })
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
            if sequence.kernels != 0
                || sequence.timing.is_some()
                || address == 0
                || address & 15 != 0
                || address.checked_add(32).is_none_or(|end| end > 1 << 57)
                || address < sequence.signal + 4 && sequence.signal < address + 32
                || address < sequence.base + sequence.stage.len() as u64
                    && sequence.base < address + 32
            {
                return Err(Error::Invalid);
            }
            sequence.timing = Some(address);
            Ok(())
        })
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
        self.append(|sequence| {
            if sequence.words != 0
                || sequence.kernels != 0
                || source == 0
                || source
                    .checked_add(sequence.stage.len() as u64)
                    .is_none_or(|end| {
                        end > 1 << 57
                            || source < sequence.base + sequence.stage.len() as u64
                                && sequence.base < end
                    })
            {
                return Err(Error::Invalid);
            }
            let value = sequence.value()?;
            sequence.words(&[0; CopySlot::WORDS])?;
            sequence.descriptor_upload = Some((source, value));
            sequence.copies = 1;
            Ok(())
        })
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
        let words = self.words;
        let initialize = self.roots == 0 && self.initialize;
        if initialize {
            let windows = (self.windows.local, self.windows.shared);
            self.words(&context_root(root, windows, self.local)?)?;
        } else {
            self.words(&launch::pushbuffer(root)?)?;
        }
        if let Some(descriptor) = root
            .checked_sub(self.base)
            .and_then(|n| usize::try_from(n).ok())
        {
            self.note_relocation(RelocationSite::Root { words, descriptor, initialize });
        } else {
            self.fixed_only();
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
            sequence.start_timing()?;
            if sequence.run_value == 0 {
                sequence.run_value = sequence.value()?;
            }
            let count = sequence.kernels.checked_add(1).ok_or(Error::Bounds)?;
            let used = u32::try_from(parameters.len()).map_err(|_| Error::Bounds)?;
            let arguments = encode_kernel(
                &mut sequence.list,
                sequence.stage,
                sequence.base,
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
                        local: sequence.windows.local,
                        shared: sequence.windows.shared,
                    },
                    local: *sequence.local,
                    release_address: sequence.signal,
                    release_value: sequence.run_value,
                    first_root: 1,
                },
            )?;
            sequence.kernels = count;
            sequence.note_relocation(RelocationSite::Kernel(arguments));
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
        bytes: u64,
    ) -> Result<()> {
        self.append(|sequence| {
            let port = (range.address(), range.bytes());
            if sequence.readback.is_some_and(|previous| previous != port) {
                return Err(Error::Invalid);
            }
            let trace = sequence.relocations.as_mut().ok_or(Error::Invalid)?;
            let parameter = trace.readback_parameter(parameter_offset)?;
            let address = u64::from_le_bytes(
                sequence.stage[parameter..parameter + 8].try_into().unwrap(),
            );
            let offset = address.checked_sub(range.address()).ok_or(Error::Bounds)?;
            range.sub(offset, bytes)?;
            trace.note(RelocationSite::Readback { parameter, offset });
            sequence.readback = Some(port);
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
                sequence.live_worker_flags = true;
            }
            sequence.start_timing()?;
            if sequence.run_value == 0 {
                sequence.run_value = sequence.value()?;
            }
            let count = sequence.kernels.checked_add(1).ok_or(Error::Bounds)?;
            let copied_bank = constant0.is_some();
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
            sequence.note_relocation(RelocationSite::Captured { qmd, copied_bank, next: None });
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

    fn packet(&mut self, words: &mut [u32]) -> Result<()> {
        self.fixed_only();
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
    }
    /// Stage the inline descriptor when the capture supplies one before its payload.
    fn stage_packet_qmd(
        &mut self,
        words: &mut [u32],
        root_argument: usize,
        body: Option<usize>,
    ) -> Result<u64> {
        const QMD_WORDS: usize = 96;
        let Some(start) = body else {
            return Ok(u64::from(words[root_argument]) << 8);
        };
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
        let body = words
            .get(start..)
            .and_then(|tail| tail.first_chunk::<QMD_WORDS>())
            .ok_or(Error::Bounds)?;
        let output = &mut self.stage[qmd..end];
        write_qmd(output, body);
        // Release at system scope so the Channel can observe completion.
        output[9 * 4] |= 0x8;
        // Drop the captured dependency controls and keep the QMD layout bits.
        output[10 * 4..11 * 4].copy_from_slice(&(body[10] & (0x7f << 23)).to_le_bytes());
        self.list.used = end as u64;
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
        while at < words.len() {
            let header = words[at];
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
            let method = (header & 8191) * 4;
            if root.is_none() && method == 0x2b4 && count == 1 {
                if words[at + 1] == 0 {
                    return Err(Error::Invalid);
                }
                root = Some(at + 1);
            }
            if inline {
                if method == 0x1b0 && count == 1 {
                    inline = false;
                } else if method == 0x318 && count == 98 {
                    // The two address words precede the 96-word QMD.
                    let qmd = at + 3;
                    if (words[qmd + 14] >> 20) & 15 == 5 && words[qmd + 9] & 1 != 0 {
                        body = Some(qmd);
                    }
                }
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
                None => (sequence.signal, sequence.value()?, None),
            };
            let count = sequence.copies.checked_add(1).ok_or(Error::Bounds)?;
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
            validate_copy_workers(operands, sequence.workers)?;
            slot.write(operands, sequence.push)?;
            // The slot write checked the full copy and acquire extent.
            sequence.words += CopySlot::WORDS;
            sequence.copies = count;
            if port.is_some() || !slot.external {
                sequence.note_relocation(RelocationSite::Copy {
                    slot, operands, worker: port, patch: None,
                });
            }
            Ok(slot)
        })
    }
    fn check_flag(&self, flag: &CoherentFlag<'_>) -> Result<()> {
        let address = flag.range().address();
        // As with copy(), the owner also excludes physical aliases, private
        // pushbuffer/local storage and code. This recorder knows staging VA.
        if address == self.signal
            || address < self.base + self.stage.len() as u64 && self.base < address + 4
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    fn worker_port(&mut self, flag: &CoherentFlag<'_>) -> Result<Option<usize>> {
        self.check_flag(flag)?;
        if self.workers.is_empty() {
            self.live_worker_flags = true;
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
            let at = usize::try_from(sequence.list.last.ok_or(Error::Invalid)?)
                .map_err(|_| Error::Bounds)?;
            let tail = sequence.stage.get_mut(at..at + 384).ok_or(Error::Bounds)?;
            let mut q = read_qmd(tail);
            dma::secondary_release(&mut q, flag.range().address(), flag.value(), false)?;
            write_qmd(tail, &q);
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
    /// A nonempty source plan ends in compute or an acquired copy. On any prior failure, no Recording
    /// is returned even if a caller ignored the earlier error. Unused private
    /// staging may be dirty; it is never a ready Program.
    pub fn finish(mut self) -> Result<Recording> {
        self.finish_recording()
    }

    /// Seal a Program for retention. Without relocation storage the commands
    /// may only be rebound to the original slot. A requested trace must be complete.
    pub fn finish_template(mut self) -> Result<RecordedProgram<'a>> {
        let recording = self.finish_recording()?;
        if self.live_worker_flags || recording.kernels == 0 {
            return Err(Error::Unsupported);
        }
        let addresses = SlotAddresses {
            descriptors: self.base,
            descriptor_source: self.descriptor_upload.map(|(source, _)| source),
            signal: self.signal,
            reports: self.timing,
        };
        let descriptors = &self.stage[..recording.bytes];
        let push_words = &self.push[..recording.words];
        let layout = RecordedLayout {
            release_value: self.final_value,
            windows: (self.windows.local, self.windows.shared),
            local: *self.local,
            readback: self.readback,
            initialize_context: self.initialize,
        };
        let (relocations, worker_sites, data_sites) = match self.relocations {
            Some(trace) => trace.finish(
                descriptors, push_words, addresses, recording, self.workers, layout,
            )?,
            None => (&[][..], 0, 0),
        };
        Ok(RecordedProgram {
            addresses,
            layout,
            recording,
            descriptors,
            push_words,
            relocations,
            worker_count: self.workers.len(),
            worker_sites,
            data_sites,
        })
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
        if self.list.count != 0 {
            let at = usize::try_from(self.list.last.ok_or(Error::Invalid)?)
                .map_err(|_| Error::Bounds)?;
            let tail = self.stage.get_mut(at..at + 384).ok_or(Error::Bounds)?;
            let mut q = read_qmd(tail);
            if q[9] & 1 == 0 || q[17] != self.run_value {
                return Err(Error::Invalid);
            }
            if self.timing.is_none() {
                q[17] = self.final_value;
                write_qmd(tail, &q);
                self.flush(false)?;
                return Ok(self.recording());
            }
            // Fence the last QMD before issuing the end report.
            self.flush(true)?;
        }
        // A captured packet or final copy already closed its preceding run.
        // The CE SYS release follows all preceding acquires and timing reports.
        if let Some(address) = self.timing {
            self.report(address + 16, true)?;
        }
        self.release(self.final_value)?;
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
    fn a_changed_copy_acquire_prevents_template_retention() {
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let mut sites = [RelocationSlot::EMPTY; 8];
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
        .with_relocations(&mut sites);
        let slot = sequence.copy(0x400000000, 0x700000000, 4096, None).unwrap();
        let second = sequence.copy(0x410000000, 0x710000000, 4096, None).unwrap();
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
        sequence.push[second.at + 17 + 3] ^= 1;
        let before = <[u32; 128]>::try_from(&*sequence.push).unwrap();
        let operands = CopyOperands {
            source: 0x420000000,
            destination: 0x720000000,
            bytes: 256,
        };
        assert_eq!(
            CopySlot::patch(&[(slot, operands), (second, operands)], sequence.push),
            Err(Error::Invalid)
        );
        assert_eq!(sequence.push, &before);
        let mut intact = before;
        intact[second.at + 17 + 3] ^= 1;
        CopySlot::patch(&[(slot, operands), (second, operands)], &mut intact).unwrap();
        slot.validate(operands, &intact).unwrap();
        second.validate(operands, &intact).unwrap();

        assert!(matches!(sequence.finish_template(), Err(Error::Invalid)));
    }

    #[test]
    fn a_worker_epoch_rejects_two_publishers_or_a_wait_before_its_gpu_producer() {
        use crate::memory::Tier;
        use core::sync::atomic::AtomicU32;

        let mut owner = test_support::Owner::new();
        let flags = owner.map_in(Tier::Ram, 0x660000000, 4096);
        let word = AtomicU32::new(0);
        let ready = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&flags, 0, 4).unwrap(), &word, 7)
        }
        .unwrap();
        let workers = [&ready];
        let op = op();
        let emit = |sequence: &mut Sequence<'_>| {
            sequence.kernel(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0; 1144],
                op.grid,
                op.block,
                0,
                None,
            )
        };
        for wait_first in [false, true] {
            let mut stage = Stage([0; 8192]);
            let mut push = [0; 256];
            let mut sites = [RelocationSlot::EMPTY; 16];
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
            .with_relocations(&mut sites);
            sequence.declare_worker_flags(&workers).unwrap();
            emit(&mut sequence).unwrap();
            if wait_first {
                sequence.wait_external(&ready).unwrap();
                sequence.copy(0x400000000, 0x700000000, 4096, Some(&ready)).unwrap();
            } else {
                sequence.publish(&ready).unwrap();
                emit(&mut sequence).unwrap();
                sequence.publish(&ready).unwrap();
            }
            assert!(matches!(sequence.finish_template(), Err(Error::Invalid)));
        }
    }

    #[test]
    fn a_recorded_kernel_layout_names_the_original_parameter_banks() {
        let op = op();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let mut sites = [RelocationSlot::EMPTY; 8];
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
        .with_relocations(&mut sites);
        sequence
            .kernel(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0x44; 1144],
                op.grid,
                op.block,
                0,
                None,
            )
            .unwrap();
        sequence
            .kernel(
                &prototype(),
                &[0; 0x380 + 1144],
                &[0x55; 1144],
                op.grid,
                op.block,
                0,
                None,
            )
            .unwrap();
        let image = sequence.finish_template().unwrap();
        let mut kernels = crate::gpu::program::relocation::sites(image.relocations)
            .filter_map(|site| match site {
                RelocationSite::Kernel(arguments) => Some(arguments),
                _ => None,
            });
        let first = kernels.next().unwrap();
        let second = kernels.next().unwrap();
        assert!(kernels.next().is_none());
        assert_eq!(first.qmd, 2048);
        assert_eq!((first.bank, first.bank_bytes), (0, 0x380 + 1144));
        assert_eq!((first.start, first.bytes), (0x380, 1144));
        assert_eq!(
            &image.descriptors()[first.start..first.start + first.bytes],
            &[0x44; 1144],
        );
        assert_eq!(first.next.map(core::num::NonZeroUsize::get), Some(second.qmd));
        assert_eq!(second.qmd, 4608);
        assert_eq!(
            &image.descriptors()[second.start..second.start + second.bytes],
            &[0x55; 1144],
        );
        assert_eq!(second.next, None);
    }

    #[test]
    fn fixed_template_replays_native_and_captured_kernels_in_the_original_slot() {
        use crate::{
            gpu::program::{ProgramTemplate, Storage},
            memory::{state::transfer::MappedRange, Tier},
            model::graph::{ShapeClassId, TemplateKey},
        };
        use core::{cell::UnsafeCell, sync::atomic::AtomicU32};

        let mut owner = test_support::Owner::new();
        let descriptors = owner.map_in(Tier::Ram, 0x500000000, 8192);
        let commands = owner.map_in(Tier::Ram, 0x600000000, 4096);
        let descriptors = MappedRange::new(&descriptors, 0, 8192).unwrap();
        let signal = MappedRange::new(&commands, 1024, 4).unwrap();
        let worker = AtomicU32::new(0);
        let ready = unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&commands, 1032, 4).unwrap(), &worker, 1)
        }.unwrap();
        let entry = prototype();
        let invocation = op();
        let captured = launch::qmd_with_local(
            &launch::Launch {
                program: entry.program,
                code_bytes: entry.code_bytes,
                registers: entry.registers,
                barriers: entry.barriers,
                shared_bytes: entry.shared_section_bytes,
                local_bytes: entry.local_bytes,
                grid: invocation.grid,
                block: invocation.block,
                constants: entry.constants,
                release_address: signal.address(),
                release_value: 91,
            },
            &invocation.local,
        ).unwrap();
        let mut stage = Stage([0; 8192]);
        let mut push = [0; 256];
        let mut saved_stage = [0; 8192];
        let mut saved_push = [0; 256];

        for live_worker in [true, false] {
            let mut sequence = Sequence::new(
                &mut stage.0,
                descriptors.address(),
                &mut push,
                &invocation.windows,
                &invocation.local,
                signal.address(),
                91,
                false,
            ).unwrap();
            sequence.kernel(
                &entry,
                &[0; 0x380 + 1144],
                &[0; 1144],
                invocation.grid,
                invocation.block,
                0,
                None,
            ).unwrap();
            sequence.captured(&captured, None, None).unwrap();
            if live_worker {
                sequence.wait_external(&ready).unwrap();
                assert!(matches!(sequence.finish_template(), Err(Error::Unsupported)));
                continue;
            }
            let recorded = sequence.finish_template().unwrap();
            assert!(recorded.relocations.is_empty());
            let key = TemplateKey {
                image: descriptors.mapping().object(),
                graph_version: 1,
                shape: ShapeClassId(1),
                pass: None,
                vocabulary_abi: 1,
            };
            let template = ProgramTemplate::retain(
                key,
                &recorded,
                &[],
                TemplateStorage {
                    descriptors: &mut saved_stage,
                    push_words: &mut saved_push,
                    relocations: &mut [],
                },
            ).ok().unwrap();
            let expected = recorded.recording();
            let signal_cpu = UnsafeCell::new(0);
            let mut replacement_stage = Stage([0xff; 8192]);
            let mut replacement_push = [u32::MAX; 256];
            let mut replacement = Storage {
                descriptors,
                descriptor_source: None,
                descriptor_bytes: &mut replacement_stage.0,
                push: MappedRange::new(&commands, 0, 1024).unwrap(),
                push_words: &mut replacement_push,
                signal: MappedRange::new(&commands, 1028, 4).unwrap(),
                signal_cpu: &signal_cpu,
                value: 91,
                windows: DriverWindows {
                    local: invocation.windows.local,
                    shared: invocation.windows.shared,
                },
                local: invocation.local,
                timing: None,
                initialize_context: false,
            };
            assert_eq!(template.prepare(&mut replacement, &[], true, &[], None), Err(Error::Unsupported));
            assert_eq!(template.prepare(&mut replacement, &[], false, &[], None), Err(Error::Invalid));
            assert_eq!(replacement.push_words[0], u32::MAX);
            replacement.signal = signal;
            assert_eq!(template.prepare(&mut replacement, &[], false, &[], None), Ok(expected));
            assert_eq!(expected.kernels, 2);
            assert_eq!(&replacement.descriptor_bytes[..expected.bytes], recorded.descriptors());
            assert_eq!(&replacement.push_words[..expected.words], recorded.push_words());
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
        .with_relocations(&mut trace);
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
            graph_version: 1,
            shape: ShapeClassId(1),
            pass: None,
            vocabulary_abi: 1,
        };
        // The private descriptor upload also encodes a valid COPY packet.
        // It is not a patchable operand port, even when its slot and bytes match.
        let upload = super::super::relocation::sites(recorded.relocations)
            .find_map(|site| match site {
                RelocationSite::DescriptorUpload(slot) => Some(slot),
                _ => None,
            })
            .unwrap();
        upload
            .validate(
                CopyOperands {
                    source: source.virtual_address(),
                    destination: target.virtual_address(),
                    bytes: recorded.recording().bytes as u32,
                },
                recorded.push_words(),
            )
            .unwrap();
        let refused = match ProgramTemplate::retain(
            key,
            &recorded,
            &[upload],
            TemplateStorage {
                descriptors: &mut saved_stage,
                push_words: &mut saved_push,
                relocations: &mut relocations,
            },
        ) {
            Err((Error::Invalid, storage)) => storage,
            _ => panic!("a descriptor upload is not an operand port"),
        };
        assert!(refused.descriptors.iter().all(|&byte| byte == 0));
        assert!(refused.push_words.iter().all(|&word| word == 0));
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
            value: 92,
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
        assert_eq!(
            template.prepare(&mut storage, &[operands], false, &[], None),
            Err(Error::Invalid)
        );
        assert_eq!(storage.push_words[0], 0xffffffff);
        storage.value = 91;
        storage.initialize_context = true;
        assert_eq!(
            template.prepare(&mut storage, &[operands], false, &[], None),
            Err(Error::Invalid)
        );
        assert_eq!(storage.push_words[0], 0xffffffff);
        storage.initialize_context = false;
        assert_eq!(
            template.prepare(&mut storage, &[], false, &[], None),
            Err(Error::Invalid)
        );
        assert_eq!(storage.push_words[0], 0xffffffff);
        let done = template
            .prepare(&mut storage, &[operands], false, &[], None)
            .unwrap();
        assert_eq!(template.key(), key);
        assert_eq!(
            template.recorded_copies().map(|(_, operands)| operands).next(),
            Some(CopyOperands {
                source: 0x420000000,
                destination: 0x710000000,
                bytes: 4096,
            })
        );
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
                    compose_program, ProgramTemplate, StagingLayout, Storage, TemplateStorage, Timing,
                },
            },
            memory::{state::transfer::MappedRange, Tier},
            model::graph::{Graph, Operand, Places, ShapeClassId, TemplateKey, Writer},
        };
        use core::{cell::UnsafeCell, mem::MaybeUninit, sync::atomic::{AtomicU32, Ordering}};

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
                layout: StagingLayout,
            ) -> Storage<'a> {
                let op = op();
                let (descriptor, source, commands) = maps;
                let reports = MappedRange::new(commands, 1040, 32).unwrap();
                let timing = unsafe { Timing::after_mapping(reports, &self.reports.0) }.unwrap();
                Storage {
                    timing: Some(timing),
                    descriptors: MappedRange::new(descriptor, 0, 8192).unwrap(),
                    descriptor_source: source.as_ref().map(|range| MappedRange::new(range, 0, 8192).unwrap()),
                    descriptor_bytes: &mut self.descriptor.0[..layout.descriptors],
                    push: MappedRange::new(commands, 0, 1024).unwrap(),
                    push_words: &mut self.commands[..layout.push_words],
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

            fn weight(&self, _: u32, _: u32) -> crate::Result<(u64, u64)> {
                Err(crate::Error::Invalid)
            }

            fn state(&self, _: u32) -> crate::Result<(u64, u64)> {
                Err(crate::Error::Invalid)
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
            let mut sequence = Sequence::new(
                storage.descriptor_bytes,
                storage.descriptors.address(),
                storage.push_words,
                &storage.windows,
                &storage.local,
                storage.signal.address(),
                storage.value,
                storage.initialize_context,
            )
            .unwrap()
            .with_relocations(trace);
            sequence.declare_worker_flags(workers).unwrap();
            if let Some(source) = storage.descriptor_source {
                sequence.upload_descriptors(source.address()).unwrap();
            }
            sequence
                .time_interval(storage.timing.unwrap().range().address())
                .unwrap();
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
                compose_program(&mut sequence, &graph, &ports, 0..1, 1, 1, 0, &mut emit),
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
                compose_program(&mut sequence, &graph, &ports, 0..1, 2, 1, 0, emit),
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
        let alias_map = owner.alias(&rebound_flags, 0x6a0000000);
        let alias_h = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&alias_map, 8, 4).unwrap(),
                &rebound_h,
                10,
            )
        }
        .unwrap();
        let alias_workers = [&new_h, &alias_h, &new_copy_h];

        let input = owner.map_in(Tier::Ram, 0x460000000, 8192);
        let destination = owner.map(0x710000000, 8192);
        let overlap_word = AtomicU32::new(0);
        let overlapping_flag = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&input, 0, 4).unwrap(),
                &overlap_word,
                9,
            )
        }
        .unwrap();
        let patch_overlap_word = AtomicU32::new(0);
        let patch_overlap_flag = unsafe {
            CoherentFlag::after_prepare(
                MappedRange::new(&input, 4096, 4).unwrap(),
                &patch_overlap_word,
                9,
            )
        }
        .unwrap();
        let overlapping_workers = [
            [&new_h, &new_x, &overlapping_flag],
            [&new_h, &overlapping_flag, &new_copy_h],
            [&new_h, &patch_overlap_flag, &new_copy_h],
        ];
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
        let copies = 4 + usize::from(upload);
        let (layout, command_sites) = StagingLayout::for_composition(
            [
                DescriptorLayout::Native { constant0_bytes: prototype().constant0_bytes },
                DescriptorLayout::Captured { constant0_bytes: 0 },
                DescriptorLayout::Captured { constant0_bytes: 2048 },
                DescriptorLayout::Native { constant0_bytes: prototype().constant0_bytes },
            ],
            2,
            4,
            copies,
            4,
            1,
            initialize,
        ).unwrap();
        let capacity = command_sites + 2; // The tail declares two output fields.
        let mut first = Slot::new();
        let mut storage = first.storage(&from, initialize, layout);
        let mut sites = [MaybeUninit::uninit(); 64];
        let sites = RelocationSlot::initialize(&mut sites[..capacity]);
        {
            let mut aliased = Sequence::new(
                storage.descriptor_bytes,
                storage.descriptors.address(),
                storage.push_words,
                &storage.windows,
                &storage.local,
                storage.signal.address(),
                storage.value,
                initialize,
            )
            .unwrap()
            .with_relocations(sites);
            assert_eq!(aliased.declare_worker_flags(&alias_workers), Err(Error::Invalid));
        }
        let (recording, ports) = record(
            &mut storage, sites, &old_workers, old_copies, fixed_copy, argument, old_readback,
        );
        assert_eq!(recording.descriptors.len(), layout.descriptors);
        assert_eq!(recording.push_words.len(), layout.push_words);
        assert_eq!(recording.recording.kernels as usize, layout.kernels);
        assert_eq!(recording.relocations.len(), capacity);
        let mut source = [0; 8192];
        let mut commands = [0; 256];
        let source = &mut source[..layout.descriptors];
        let commands = &mut commands[..layout.push_words];
        let mut retained = [MaybeUninit::uninit(); 64];
        let retained = RelocationSlot::initialize(&mut retained[..capacity]);
        let key = TemplateKey {
            image: input.object(),
            graph_version: 1,
            shape: ShapeClassId(3),
            pass: None,
            vocabulary_abi: 1,
        };
        for (bytes, words, sites) in [
            (recording.descriptors().len() - 1, commands.len(), retained.len()),
            (source.len(), recording.push_words().len() - 1, retained.len()),
            (source.len(), commands.len(), recording.relocations.len() - 1),
        ] {
            let storage = TemplateStorage {
                descriptors: &mut source[..bytes],
                push_words: &mut commands[..words],
                relocations: &mut retained[..sites],
            };
            let (descriptors, push, trace) = (
                storage.descriptors.as_ptr(),
                storage.push_words.as_ptr(),
                storage.relocations.as_ptr(),
            );
            let refused = match ProgramTemplate::retain(
                key,
                &recording,
                &ports[..2],
                storage,
            ) {
                Err((Error::Bounds, storage)) => storage,
                _ => panic!("a short destination must return the unpublished storage"),
            };
            assert_eq!(refused.descriptors.as_ptr(), descriptors);
            assert_eq!(refused.push_words.as_ptr(), push);
            assert_eq!(refused.relocations.as_ptr(), trace);
            assert_eq!(refused.descriptors.len(), bytes);
            assert_eq!(refused.push_words.len(), words);
            assert_eq!(refused.relocations.len(), sites);
            assert!(refused.descriptors.iter().all(|&byte| byte == 0));
            assert!(refused.push_words.iter().all(|&word| word == 0));
        }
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
        assert!(template.recorded_copies().eq(old_copies.into_iter().enumerate()));
        assert!(template.fixed_copies().eq([fixed_copy; 2]));
        assert!(fixed_copy.overlaps_address(input.virtual_address(), 4));
        assert!(!fixed_copy.overlaps_address(input.virtual_address() + 4096, 4));
        use crate::gpu::program::WorkerEvent::{Publish, Wait};
        assert!(template.worker_events().eq([Publish(0), Wait(1), Publish(2)]));

        let mut reused = Slot::new();
        let mut original_slot = reused.storage(&from, initialize, layout);
        let invalid_copy = CopyOperands {
            source: original_slot.signal.address(),
            bytes: 4,
            ..new_copy
        };
        assert_eq!(
            template.prepare(&mut original_slot, &[new_copy, invalid_copy], false, &workers, same_readback),
            Err(Error::Invalid),
        );
        assert!(original_slot.descriptor_bytes.iter().all(|&byte| byte == 0));
        assert!(original_slot.push_words.iter().all(|&word| word == 0));
        for workers in &overlapping_workers {
            assert_eq!(
                template.prepare(&mut original_slot, &new_copies, false, workers, same_readback),
                Err(Error::Invalid),
            );
            assert!(original_slot.descriptor_bytes.iter().all(|&byte| byte == 0));
            assert!(original_slot.push_words.iter().all(|&word| word == 0));
        }
        let replayed = template
            .prepare(&mut original_slot, &new_copies, false, &workers, same_readback)
            .unwrap();
        let mut direct = Slot::new();
        let mut direct_slot = direct.storage(&from, initialize, layout);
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
        assert_eq!(replayed, direct.recording());
        assert_eq!(
            &original_slot.descriptor_bytes[..replayed.bytes],
            direct.descriptors()
        );
        assert_eq!(&original_slot.push_words[..replayed.words], direct.push_words());

        let mut second = Slot::new();
        let mut target = second.storage(&to, initialize, layout);
        assert_eq!(
            template.prepare(&mut target, &new_copies, false, &workers, same_readback),
            Err(Error::Invalid),
        );
        target.value = 92;
        assert_eq!(
            template.prepare(&mut target, &new_copies, true, &workers, moved_readback),
            Err(Error::Invalid),
        );
        assert_eq!(target.push_words[0], 0);
        target.value = 91;
        target.initialize_context = !initialize;
        assert_eq!(
            template.prepare(&mut target, &new_copies, true, &workers, moved_readback),
            Err(Error::Invalid)
        );
        assert_eq!(target.push_words[0], 0);
        target.initialize_context = initialize;
        assert_eq!(
            template.prepare(&mut target, &new_copies, true, &alias_workers, moved_readback),
            Err(Error::Invalid),
        );
        assert_eq!(target.push_words[0], 0);
        let aliases_release = CopyOperands {
            source: target.signal.address(),
            bytes: 4,
            ..new_copy
        };
        assert_eq!(
            template.prepare(&mut target, &[aliases_release, new_copies[1]], true, &workers, moved_readback),
            Err(Error::Invalid)
        );
        assert!(target.descriptor_bytes.iter().all(|&byte| byte == 0));
        assert!(target.push_words.iter().all(|&word| word == 0));
        assert_eq!(
            template.prepare(&mut target, &new_copies, true, &[], moved_readback),
            Err(Error::Invalid)
        );
        for workers in &overlapping_workers {
            assert_eq!(
                template.prepare(&mut target, &new_copies, true, workers, moved_readback),
                Err(Error::Invalid),
            );
            assert!(target.descriptor_bytes.iter().all(|&byte| byte == 0));
            assert!(target.push_words.iter().all(|&word| word == 0));
        }
        for readback in [
            None,
            Some((new_readback, new_readback)),
            Some((old_readback, new_readback.head(8).unwrap())),
        ] {
            assert_eq!(
                template.prepare(&mut target, &new_copies, true, &workers, readback),
                Err(Error::Invalid),
            );
            assert!(target.descriptor_bytes.iter().all(|&byte| byte == 0));
            assert!(target.push_words.iter().all(|&word| word == 0));
        }
        rebound_x.store(9, Ordering::Release);
        assert_eq!(
            template.prepare(&mut target, &new_copies, true, &workers, moved_readback),
            Err(Error::Invalid)
        );
        rebound_x.store(0, Ordering::Release);
        let rebound = template
            .prepare(&mut target, &new_copies, true, &workers, moved_readback)
            .unwrap();

        let mut fresh = Slot::new();
        let mut fresh_storage = fresh.storage(&to, initialize, layout);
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
        assert_eq!((rebound.roots, rebound.kernels, rebound.copies), (2, 4, copies as u32));
        assert_eq!(rebound, fresh.recording());
        assert_eq!(
            &target.descriptor_bytes[..rebound.bytes],
            fresh.descriptors()
        );
        assert_eq!(&target.push_words[..rebound.words], fresh.push_words());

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
        assert!(worker_template.recorded_copies().eq([(1, fixed_copy), (0, second_copy)]));
        assert_eq!(worker_template.fixed_copies().count(), 2);
        assert!(worker_template.fixed_copies().any(|copy| copy == fixed_copy));
        assert!(worker_template.fixed_copies().any(|copy| copy == old_copy));
        assert!(worker_template.worker_events().eq([Publish(0), Wait(1), Publish(2)]));
        let worker_data = CopyOperands {
            source: fixed_copy.source + 32,
            bytes: fixed_copy.bytes - 32,
            ..fixed_copy
        };
        let mut worker_slot = Slot::new();
        let mut worker_target = worker_slot.storage(&to, initialize, layout);
        let moved = worker_template
            .prepare(&mut worker_target, &[new_copies[1], worker_data], true, &workers, moved_readback)
            .unwrap();
        let push = &worker_target.push_words[..moved.words];
        ports[2].bind(worker_target.signal.address(), Some(2), &workers)
            .unwrap().validate(worker_data, push).unwrap();
        ports[1].on_signal(worker_target.signal.address())
            .unwrap().validate(new_copies[1], push).unwrap();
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
                None,
            )
            .unwrap();
        sequence.copy(0x420000000, 0x710000000, 4096, None).unwrap();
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
        let image = sequence.finish_template().unwrap();
        let rec = image.recording();
        assert_eq!((rec.roots, rec.kernels, rec.copies), (2, 2, 2));
        assert_eq!(
            crate::gpu::program::relocation::sites(image.relocations)
                .filter(|site| matches!(site, RelocationSite::Kernel(_)))
                .count(),
            2
        );
        assert_eq!(
            crate::gpu::program::relocation::sites(image.relocations)
                .filter(|site| matches!(site, RelocationSite::Root { .. }))
                .count(),
            2
        );
        assert_eq!(
            crate::gpu::program::relocation::sites(image.relocations)
                .filter(|site| matches!(site, RelocationSite::Copy { .. }))
                .count(),
            1
        );
        assert_eq!(
            crate::gpu::program::relocation::sites(image.relocations)
                .filter(|site| matches!(site, RelocationSite::DescriptorUpload(_)))
                .count(),
            1
        );
        let last = crate::gpu::program::relocation::sites(image.relocations).last().unwrap();
        assert!(
            matches!(last, RelocationSite::Release { words, value: 91 } if words + 8 == rec.words)
        );
        for site in crate::gpu::program::relocation::sites(image.relocations) {
            match site {
                RelocationSite::Root { words, descriptor, initialize: false } => {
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
    fn relocatable_finish_rejects_short_trace_and_changed_root() {
        let op = op();
        for (initialize, capacity, changed_root, expected) in [
            (false, 0, false, Error::Bounds),
            (true, 0, false, Error::Bounds),
            (false, 8, true, Error::Invalid),
            (true, 8, true, Error::Invalid),
        ] {
            let mut stage = Stage([0; 8192]);
            let mut push = [0; 128];
            let mut sites = [RelocationSlot::EMPTY; 8];
            let mut sequence = Sequence::new(
                &mut stage.0,
                0x500000000,
                &mut push,
                &op.windows,
                &op.local,
                op.release_address,
                91,
                initialize,
            )
            .unwrap()
            .with_relocations(&mut sites[..capacity]);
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
            if changed_root {
                sequence.flush(false).unwrap();
                if initialize {
                    let root = context_root(
                        sequence.first_root, (op.windows.local, op.windows.shared), &op.local,
                    ).unwrap();
                    assert_eq!(&sequence.push[..root.len()], &root);
                    sequence.push[0] ^= 1;
                } else {
                    let root = launch::pushbuffer(sequence.first_root).unwrap();
                    assert_eq!(&sequence.push[..root.len()], &root);
                    sequence.push[7] ^= 1;
                }
            }
            assert!(matches!(sequence.finish_template(), Err(error) if error == expected));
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
        sequence.copy(0x400000000, 0x710000000, 4096, None).unwrap();
        let mut scratch = [0; 1];
        assert_eq!(
            sequence.import_captured(&[1, 2, 3], &mut scratch, |_| unreachable!()),
            Err(Error::Bounds)
        );
        assert!(matches!(sequence.finish(), Err(Error::Invalid)));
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
        let done = sequence.finish().unwrap();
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
    fn importing_an_inline_qmd_rewrites_only_the_launch_argument() {
        let mut packet = [0; 103];
        packet[0] = 0x206200c6;
        packet[8] = 0x200120ad;
        packet[9] = 0xface;
        packet[12] = 3;
        packet[13] = 0x29bb_c055;
        packet[17] = 5 << 20;
        packet[45] = 0x6432_1000;
        packet[46] = 0x0048_0040;
        packet[99..].copy_from_slice(&[0x200120ad, 0x24, 0x200120b0, 0]);
        let mut raw = [0; 103 * 4];
        for (bytes, word) in raw.as_chunks_mut::<4>().0.iter_mut().zip(packet) {
            *bytes = u32::to_le_bytes(word);
        }

        let mut stage = Stage([0; 8192]);
        let mut push = [0; 128];
        let op = op();
        let base = 0x500000000;
        let mut sequence = Sequence::new(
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
        sequence
            .import_captured(&raw, &mut [0; 103], |_| Ok(()))
            .unwrap();
        let done = sequence.finish().unwrap();
        assert_eq!(done.first_root, base);
        let mut descriptor: [u32; 96] = packet[3..99].try_into().unwrap();
        descriptor[9] |= 0x8;
        descriptor[10] &= 0x7f << 23;
        assert_eq!(read_qmd(&stage.0[..done.bytes]), descriptor);

        packet[100] = (base >> 8) as u32;
        assert!(push[..done.words]
            .windows(packet.len())
            .any(|words| words == packet));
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
            sequence.kernel(
                &prototype(),
                &constants,
                &parameters,
                op.grid,
                op.block,
                0,
                None,
            )?;
            Ok::<_, Error>(sequence.list.root)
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
        sequence.copy(0x700000000, 0x710000000, 4096, None).unwrap();
        let second = kernel(&mut sequence).unwrap();
        sequence.copy(0x700000000, 0x710000000, 4096, None).unwrap();
        let tail = kernel(&mut sequence).unwrap();

        let recording = sequence.finish().unwrap();
        assert_eq!(
            (recording.kernels, recording.roots, recording.packets),
            (5, 5, 1)
        );
        assert_eq!(recording.first_root, base + 2048);
        let release = |root| {
            let offset = usize::try_from(root - base).unwrap();
            read_qmd(&stage[offset..offset + 384])[17]
        };
        assert!(release(first) < release(second));
        for kernel in [first, second] {
            let acquire = launch::acquire_pushbuffer(op.release_address, release(kernel)).unwrap();
            assert!(push[..recording.words]
                .windows(acquire.len())
                .any(|words| words == acquire));
        }
        assert_eq!(release(tail), 91);
        let root = launch::pushbuffer(tail).unwrap();
        assert!(push[..recording.words].ends_with(&root));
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
                Some((&constants[..2047], &mut |_| Ok(()))),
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
                Some((&constants, &mut |_| Ok(()))),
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
        sequence.captured(&cfg, None, None).unwrap();
        sequence.captured(&cfg, Some((0x600040000, 2)), None).unwrap();
        let done = sequence.finish().unwrap();
        assert_eq!((done.kernels, done.roots), (2, 1));
        assert_eq!(done.bytes, 896);
        let first = read_qmd(&stage.0[0..384]);
        let second = read_qmd(&stage.0[512..896]);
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
        assert!(seq.captured(&bad, None, None).is_err());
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
                            .kernel(&p, &[0; 0x380 + 1144], &[0; 1144], op.grid, op.block, 0, None)
                            .unwrap();
                    }
                    sequence.copy(0x600020000, 0x600030000, 4096, None).unwrap();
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
            None,
        )
        .unwrap();
        assert!(seq.copy(0x600020000, 0x600020000, 4096, None).is_err());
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
