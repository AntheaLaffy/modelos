// SPDX-License-Identifier: MIT
//! Typed locations written by the existing dense recorder as it emits commands.
use super::{
    arguments::{constant0_address, seal_qmd}, layout::context_root, sequence::RecordedLayout,
    CoherentFlag, CopyOperands, CopySlot, KernelSite, RecordedProgram, Recording, Storage,
};
use crate::gpu::{dma, launch, Error, Result};
use core::{mem::MaybeUninit, num::NonZeroUsize};

#[derive(Clone, Copy)]
pub(super) enum RelocationSite {
    Kernel(KernelSite),
    Readback { parameter: usize, offset: u64 },
    Captured { qmd: usize, copied_bank: bool, next: Option<NonZeroUsize> },
    Root { words: usize, descriptor: usize, initialize: bool },
    Copy { slot: CopySlot, operands: CopyOperands, patch: Option<usize> },
    DescriptorUpload(CopySlot),
    Acquire { words: usize, value: u32 },
    Release { words: usize, value: u32 },
    Report { words: usize, end: bool },
    WorkerPublish { qmd: usize, port: usize },
    WorkerAcquire { words: usize, port: usize },
    WorkerCopy { words: usize, port: usize, operands: CopyOperands },
}

/// One dependency event in pushbuffer order, indexed by the declared flag port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerEvent {
    Publish(usize),
    Wait(usize),
}

impl WorkerEvent {
    fn port(self) -> usize {
        match self {
            Self::Publish(port) | Self::Wait(port) => port,
        }
    }
}

impl RelocationSite {
    fn worker_event(self) -> Option<WorkerEvent> {
        match self {
            Self::WorkerPublish { port, .. } | Self::WorkerCopy { port, .. } => {
                Some(WorkerEvent::Publish(port))
            }
            Self::WorkerAcquire { port, .. } => Some(WorkerEvent::Wait(port)),
            _ => None,
        }
    }

    fn push_command(
        self,
        addresses: SlotAddresses,
        layout: RecordedLayout,
        emit: impl FnOnce(usize, &[u32]) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Root { words, descriptor, initialize } => {
                let qmd = addresses.descriptor(descriptor)?;
                if initialize {
                    emit(words, &context_root(qmd, layout.windows, &layout.local)?)
                } else {
                    emit(words, &launch::pushbuffer(qmd)?)
                }
            }
            Self::Acquire { words, value } => {
                emit(words, &launch::acquire_pushbuffer(addresses.signal, value)?)
            }
            Self::Release { words, value } => {
                emit(words, &dma::semaphore(addresses.signal, value, false)?)
            }
            Self::Report { words, end } => {
                emit(words, &dma::semaphore(addresses.report(end)?, 0, true)?)
            }
            _ => Err(Error::Invalid),
        }
    }
}

/// Caller-charged recording storage. Only Sequence fills entries.
#[derive(Clone, Copy)]
pub struct RelocationSlot(Option<RelocationSite>);

impl RelocationSlot {
    pub(super) const EMPTY: Self = Self(None);

    /// Initialize a newly leased table in caller-owned storage before
    /// borrowing the entries for recording or retaining a manifest.
    pub fn initialize(storage: &mut [MaybeUninit<Self>]) -> &mut [Self] {
        storage.fill(MaybeUninit::new(Self::EMPTY));
        // Every element has just been initialized, and MaybeUninit has
        // the same layout as Self. The exclusive borrow covers the table.
        unsafe { core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), storage.len()) }
    }
}

pub(super) fn sites(slots: &[RelocationSlot]) -> impl ExactSizeIterator<Item = RelocationSite> + '_ {
    // A sealed trace contains only the prefix written by Trace::note.
    slots.iter().map(|slot| slot.0.unwrap())
}

pub(super) fn worker_events(
    slots: &[RelocationSlot],
) -> impl ExactSizeIterator<Item = WorkerEvent> + '_ {
    sites(slots).map(|site| site.worker_event().expect("sealed worker relocation"))
}

pub(super) fn retain_sites(
    retained: &mut [RelocationSlot],
    original: &[RelocationSlot],
    worker_sites: usize,
    patch_slots: &[CopySlot],
) -> usize {
    retained.copy_from_slice(original);
    // Keep the worker prefix and place declared COPY ports after it. A
    // same-slot bind then touches only the fields that actually change.
    for (index, declared) in patch_slots.iter().enumerate() {
        let start = worker_sites + index;
        let offset = sites(&retained[start..])
            .position(|site| {
                matches!(site, RelocationSite::Copy { slot, .. } if slot == *declared)
            })
            .expect("validated COPY slot");
        retained.swap(start, start + offset);
        if let Some(RelocationSite::Copy { patch, .. }) = &mut retained[start].0 {
            *patch = Some(index);
        }
    }
    // Data validation walks only the worker and COPY entries. The hardware
    // command order lives in the pushbuffer and is unaffected by this layout.
    let mut end = worker_sites + patch_slots.len();
    for index in end..retained.len() {
        if matches!(retained[index].0, Some(RelocationSite::Copy { patch: None, .. })) {
            retained.swap(end, index);
            end += 1;
        }
    }
    end
}

pub(super) struct Trace<'a> {
    slots: &'a mut [RelocationSlot],
    used: usize,
    error: Option<Error>,
}

impl<'a> Trace<'a> {
    pub(super) fn new(slots: &'a mut [RelocationSlot]) -> Self {
        Self {
            slots,
            used: 0,
            error: None,
        }
    }

    pub(super) fn readback_parameter(&self, offset: usize) -> Result<usize> {
        let slots = &self.slots[..self.used];
        let index = slots
            .iter()
            .rposition(|slot| !matches!(slot.0, Some(RelocationSite::Readback { .. })))
            .ok_or(Error::Invalid)?;
        let Some(RelocationSite::Kernel(kernel)) = slots[index].0 else {
            return Err(Error::Invalid);
        };
        if offset.checked_add(8).is_none_or(|end| end > kernel.bytes) {
            return Err(Error::Bounds);
        }
        let parameter = kernel.start + offset;
        if sites(&slots[index + 1..]).any(|site| {
            matches!(site, RelocationSite::Readback { parameter: previous, .. } if parameter.abs_diff(previous) < 8)
        }) {
            return Err(Error::Invalid);
        }
        Ok(parameter)
    }

    pub(super) fn unsupported(&mut self) {
        self.error.get_or_insert(Error::Unsupported);
    }

    pub(super) fn note(&mut self, site: RelocationSite) {
        if self.error.is_none() {
            if let Some(next) = self.slots.get_mut(self.used) {
                *next = RelocationSlot(Some(site));
                self.used += 1;
            } else {
                self.error = Some(Error::Bounds);
            }
        }
    }

    pub(super) fn finish(
        self,
        descriptors: &[u8],
        push_words: &[u32],
        addresses: SlotAddresses,
        recording: Recording,
        workers: &[&CoherentFlag<'_>],
        layout: RecordedLayout,
    ) -> Result<(&'a [RelocationSlot], usize)> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let slots = &mut self.slots[..self.used];
        let mut kernels = 0;
        let mut worker_sites = 0;
        for index in 0..slots.len() {
            let (previous, remaining) = slots.split_at_mut(index);
            let site = remaining[0].0.as_mut().ok_or(Error::Invalid)?;
            let event = site.worker_event();
            // A GPU producer must be the first use of its epoch. Otherwise
            // a prior GPU wait can block it, or another producer owns the word.
            if let Some(WorkerEvent::Publish(port)) = event {
                if worker_events(&previous[..worker_sites]).any(|prior| prior.port() == port) {
                    return Err(Error::Invalid);
                }
            }
            match site {
                RelocationSite::Kernel(site) => {
                    site.seal(descriptors, addresses.descriptors, addresses.signal)?;
                    kernels += 1;
                }
                RelocationSite::Readback { parameter, offset } => {
                    let (base, _) = layout.readback.ok_or(Error::Invalid)?;
                    let address = base.checked_add(*offset).ok_or(Error::Bounds)?;
                    if descriptors.get(*parameter..*parameter + 8) != Some(&address.to_le_bytes()) {
                        return Err(Error::Invalid);
                    }
                }
                RelocationSite::Captured { qmd, copied_bank, next } => {
                    let (words, successor) = seal_qmd(
                        descriptors, *qmd, addresses.descriptors, addresses.signal,
                    )?;
                    let bank = constant0_address(words);
                    if *copied_bank {
                        let bytes = (u32::from_le_bytes(words[43]) >> 19) as usize * 16;
                        if bytes == 0
                            || bank != addresses.descriptor(*qmd + 384)?
                            || *qmd + 384 + bytes > descriptors.len()
                        {
                            return Err(Error::Invalid);
                        }
                    } else if bank
                        .checked_sub(addresses.descriptors)
                        .is_some_and(|offset| offset < descriptors.len() as u64)
                    {
                        return Err(Error::Invalid);
                    }
                    *next = successor;
                    kernels += 1;
                }
                RelocationSite::Copy { slot, operands, .. } => {
                    slot.validate(*operands, push_words)?;
                }
                RelocationSite::DescriptorUpload(slot) => {
                    slot.validate(
                        CopyOperands {
                            source: addresses.descriptor_source.ok_or(Error::Invalid)?,
                            destination: addresses.descriptors,
                            bytes: u32::try_from(descriptors.len()).map_err(|_| Error::Bounds)?,
                        },
                        push_words,
                    )?;
                }
                RelocationSite::WorkerPublish { qmd, port } => {
                    let flag = workers.get(*port).ok_or(Error::Invalid)?;
                    let words = descriptors
                        .get(*qmd..*qmd + 384)
                        .ok_or(Error::Bounds)?
                        .as_chunks::<4>().0;
                    let address = flag.range().address();
                    if u32::from_le_bytes(words[9]) >> 16 != 11
                        || words[24] != (address as u32).to_le_bytes()
                        || words[25] != ((address >> 32) as u32).to_le_bytes()
                        || words[26] != flag.value().to_le_bytes()
                        || words[27] != [0; 4]
                    {
                        return Err(Error::Invalid);
                    }
                }
                RelocationSite::WorkerCopy { words, port, operands } => {
                    let flag = workers.get(*port).ok_or(Error::Invalid)?;
                    CopySlot::worker(*words, flag).validate(*operands, push_words)?;
                }
                RelocationSite::WorkerAcquire { words, port } => {
                    let flag = workers.get(*port).ok_or(Error::Invalid)?;
                    let expected = launch::acquire_external_pushbuffer(
                        flag.range().address(), flag.value(),
                    )?;
                    if push_words.get(*words..*words + expected.len()) != Some(&expected) {
                        return Err(Error::Invalid);
                    }
                }
                command => command.push_command(addresses, layout, |at, expected| {
                    let end = at.checked_add(expected.len()).ok_or(Error::Bounds)?;
                    if push_words.get(at..end) != Some(expected) {
                        return Err(Error::Invalid);
                    }
                    Ok(())
                })?,
            }
            if event.is_some() {
                slots.swap(worker_sites, index);
                worker_sites += 1;
            }
        }
        if kernels == 0 {
            return Err(Error::Unsupported);
        }
        if kernels != recording.kernels || recording.packets != 0 {
            return Err(Error::Invalid);
        }
        Ok((slots, worker_sites))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotAddresses {
    pub descriptors: u64,
    pub descriptor_source: Option<u64>,
    pub signal: u64,
    pub reports: Option<u64>,
}

impl SlotAddresses {
    pub fn for_storage(storage: &Storage<'_>) -> Self {
        Self {
            descriptors: storage.descriptors.address(),
            descriptor_source: storage.descriptor_source.map(|range| range.address()),
            signal: storage.signal.address(),
            reports: storage.timing.map(|timing| timing.range().address()),
        }
    }

    fn descriptor(self, offset: usize) -> Result<u64> {
        self.descriptors
            .checked_add(offset as u64)
            .filter(|&address| address < 1 << 40)
            .ok_or(Error::Bounds)
    }

    fn report(self, end: bool) -> Result<u64> {
        let base = self.reports.ok_or(Error::Invalid)?;
        base.checked_add(if end { 16 } else { 0 })
            .ok_or(Error::Bounds)
    }
}

fn patch_qmd(
    descriptors: &mut [u8],
    qmd: usize,
    addresses: SlotAddresses,
    bank: Option<u64>,
    next: Option<NonZeroUsize>,
) -> Result<()> {
    let successor = next.map(|offset| addresses.descriptor(offset.get())).transpose()?;
    let signal = addresses.signal;
    if signal == 0 || signal & 3 != 0 || signal >= 1 << 40 {
        return Err(Error::Invalid);
    }
    let bytes = descriptors.get_mut(qmd..qmd + 384).ok_or(Error::Bounds)?;
    let (words, _) = bytes.as_chunks_mut::<4>();
    // QMDv5 release0, CB0 and dependent QMD0 address fields.
    words[15] = (signal as u32).to_le_bytes();
    let release = u32::from_le_bytes(words[16]);
    words[16] = ((release & !0x1ffffff) | (signal >> 32) as u32).to_le_bytes();
    if let Some(bank) = bank {
        if bank & 63 != 0 {
            return Err(Error::Invalid);
        }
        words[42] = ((bank >> 6) as u32).to_le_bytes();
        let constant = u32::from_le_bytes(words[43]);
        words[43] = ((constant & !0x7ffff) | (bank >> 38) as u32).to_le_bytes();
    }
    if let Some(child) = successor {
        words[12] = ((child >> 8) as u32).to_le_bytes();
    }
    Ok(())
}

fn kernel(site: KernelSite, to: SlotAddresses, descriptors: &mut [u8]) -> Result<()> {
    let bank = to.descriptor(site.bank)?;
    let params_begin = to.descriptor(site.start)?;
    let params_end = to.descriptor(site.start + site.bytes)?;
    patch_qmd(descriptors, site.qmd, to, Some(bank), site.next)?;
    let bank_bytes = descriptors.get_mut(site.bank..site.bank + site.bank_bytes).ok_or(Error::Bounds)?;
    for (offset, address) in [(0x110, bank), (0x348, params_begin), (0x350, params_end)] {
        bank_bytes[offset..offset + 8].copy_from_slice(&address.to_le_bytes());
    }
    Ok(())
}

/// Worker flags are synchronization words, outside every CE data transfer.
pub(super) fn validate_copy_workers(
    operands: CopyOperands,
    workers: &[&CoherentFlag<'_>],
) -> Result<()> {
    if workers
        .iter()
        .any(|flag| operands.overlaps_address(flag.range().address(), flag.range().bytes()))
    {
        return Err(Error::Invalid);
    }
    Ok(())
}

pub(super) fn validate_worker_copies(
    data_sites: &[RelocationSlot],
    workers: &[&CoherentFlag<'_>],
    copies: &[CopyOperands],
) -> Result<()> {
    if workers.is_empty() {
        return Ok(());
    }
    for site in sites(data_sites) {
        let operands = match site {
            RelocationSite::Copy { operands, patch, .. } => {
                patch.map_or(operands, |port| copies[port])
            }
            RelocationSite::WorkerCopy { operands, .. } => operands,
            _ => continue,
        };
        validate_copy_workers(operands, workers)?;
    }
    Ok(())
}

pub(super) fn apply(
    source: &RecordedProgram<'_>,
    target: &mut Storage<'_>,
    new: SlotAddresses,
    copies: &[CopyOperands],
    workers: &[&CoherentFlag<'_>],
    relocated: bool,
    readback: Option<u64>,
) -> Result<Recording> {
    let old = source.addresses;
    // A reused slot only refreshes the declared COPY and worker fields.
    let relocations = if relocated {
        source.relocations
    } else {
        &source.relocations[..source.worker_sites + copies.len()]
    };
    for site in sites(relocations) {
        match site {
            RelocationSite::WorkerPublish { qmd, port } => {
                let flag = workers[port];
                let fields = &mut target.descriptor_bytes[qmd + 24 * 4..qmd + 27 * 4];
                fields[..8].copy_from_slice(&flag.range().address().to_le_bytes());
                fields[8..].copy_from_slice(&flag.value().to_le_bytes());
            }
            RelocationSite::WorkerAcquire { words, port } => {
                let flag = workers[port];
                let packet = launch::acquire_external_pushbuffer(
                    flag.range().address(), flag.value(),
                )?;
                target.push_words[words..words + packet.len()].copy_from_slice(&packet);
            }
            RelocationSite::WorkerCopy { words, port, operands } => {
                CopySlot::worker(words, workers[port]).write(operands, target.push_words)?;
            }
            RelocationSite::Copy { slot, patch: Some(port), .. } => {
                slot.on_signal(new.signal)?.write(copies[port], target.push_words)?;
            }
            _ if !relocated => {}
            RelocationSite::Readback { parameter, offset } => {
                let address = readback.ok_or(Error::Invalid)? + offset;
                target.descriptor_bytes[parameter..parameter + 8]
                    .copy_from_slice(&address.to_le_bytes());
            }
            RelocationSite::Kernel(site) => kernel(site, new, target.descriptor_bytes)?,
            RelocationSite::Captured { qmd, copied_bank, next } => {
                let bank = copied_bank.then(|| new.descriptor(qmd + 384)).transpose()?;
                patch_qmd(target.descriptor_bytes, qmd, new, bank, next)?;
            }
            RelocationSite::Copy { slot, operands, .. } => {
                slot.on_signal(new.signal)?.write(operands, target.push_words)?;
            }
            RelocationSite::DescriptorUpload(slot) => {
                let bytes = u32::try_from(source.recording().bytes).map_err(|_| Error::Bounds)?;
                slot.on_signal(new.signal)?.write(
                    CopyOperands {
                        source: new.descriptor_source.ok_or(Error::Invalid)?,
                        destination: new.descriptors,
                        bytes,
                    },
                    target.push_words,
                )?;
            }
            command => command.push_command(new, source.layout, |at, words| {
                target.push_words[at..at + words.len()].copy_from_slice(words);
                Ok(())
            })?,
        }
    }
    let mut recording = source.recording();
    if !relocated {
        return Ok(recording);
    }
    let root = recording
        .first_root
        .checked_sub(old.descriptors)
        .ok_or(Error::Invalid)?;
    recording.first_root = new.descriptor(usize::try_from(root).map_err(|_| Error::Bounds)?)?;
    Ok(recording)
}
