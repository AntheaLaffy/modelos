// SPDX-License-Identifier: MIT
//! Typed locations written by the existing dense recorder as it emits commands.
use super::{
    layout::emit_root, CoherentFlag, CopyOperands, CopySlot, RecordedProgram, Recording, Storage,
};
use crate::gpu::{dma, entry::DriverWindows, launch::{self, LocalStorage}, Error, Result};
use core::{mem::MaybeUninit, num::NonZeroUsize};

/// Offsets written by the native encoder and consumed by slot relocation.
#[derive(Clone, Copy)]
pub(super) struct KernelSite {
    pub(super) bank: usize,
    pub(super) bank_bytes: usize,
    pub(super) start: usize,
    pub(super) bytes: usize,
    pub(super) qmd: usize,
    pub(super) next: Option<NonZeroUsize>,
}

#[derive(Clone, Copy)]
pub(super) enum RelocationSite {
    Kernel(KernelSite),
    Readback { parameter: usize, offset: u64 },
    Captured { qmd: usize, external_bank: Option<u64>, next: Option<NonZeroUsize> },
    Root { words: usize, descriptor: usize, initialize: bool },
    Copy {
        slot: CopySlot,
        operands: CopyOperands,
        worker: Option<usize>,
        patch: Option<usize>,
    },
    DescriptorUpload(CopySlot),
    Acquire { words: usize, value: u32 },
    Release { words: usize, value: u32 },
    Report { words: usize, end: bool },
    WorkerPublish { qmd: usize, port: usize },
    WorkerAcquire { words: usize, port: usize },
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
            Self::WorkerPublish { port, .. } | Self::Copy { worker: Some(port), .. } => {
                Some(WorkerEvent::Publish(port))
            }
            Self::WorkerAcquire { port, .. } => Some(WorkerEvent::Wait(port)),
            _ => None,
        }
    }

    pub(super) fn push_command(
        self,
        addresses: SlotAddresses,
        (windows, local): (&DriverWindows, &LocalStorage),
        workers: &[&CoherentFlag<'_>],
        emit: impl FnOnce(usize, &[u32]) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Root { words, descriptor, initialize } => {
                let qmd = addresses.descriptor(descriptor)?;
                emit_root(qmd, initialize.then_some((windows, local)), |root| emit(words, root))
            }
            Self::Acquire { words, value } => {
                emit(words, &launch::acquire_pushbuffer(addresses.signal, value)?)
            }
            Self::WorkerAcquire { words, port } => {
                let flag = workers.get(port).ok_or(Error::Invalid)?;
                emit(
                    words,
                    &launch::acquire_external_pushbuffer(flag.range().address(), flag.value())?,
                )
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
        // Every element has just been initialized.
        unsafe { storage.assume_init_mut() }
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

pub(super) fn copy_site(slots: &[RelocationSlot], target: CopySlot) -> Option<usize> {
    slots.iter().position(|entry| {
        matches!(&entry.0, Some(RelocationSite::Copy { slot, .. }) if *slot == target)
    })
}

pub(super) fn retain_sites(
    retained: &mut [RelocationSlot],
    original: &[RelocationSlot],
    worker_sites: usize,
    data_sites: usize,
    patch_slots: &[CopySlot],
) -> usize {
    retained.copy_from_slice(original);
    // The worker events stay in order even when a worker COPY is patchable.
    let mut patch_end = worker_sites;
    for (index, declared) in patch_slots.iter().enumerate() {
        let found = copy_site(&retained[..data_sites], *declared).expect("validated COPY slot");
        let Some(RelocationSite::Copy { patch, .. }) = &mut retained[found].0 else {
            unreachable!("validated COPY slot");
        };
        *patch = Some(index);
        if found >= worker_sites {
            retained.swap(patch_end, found);
            patch_end += 1;
        }
    }

    patch_end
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

    pub(super) fn kernel(&mut self, site: RelocationSite, qmd: usize, chained: bool) {
        if chained && self.error.is_none() {
            let next = self.slots[..self.used].iter_mut().rev().find_map(|slot| match &mut slot.0 {
                Some(RelocationSite::Kernel(site)) => Some(&mut site.next),
                Some(RelocationSite::Captured { next, .. }) => Some(next),
                _ => None,
            }).expect("the linked predecessor was recorded in this run");
            *next = NonZeroUsize::new(qmd);
        }
        self.note(site);
    }

    pub(super) fn finish(
        self,
        descriptor_base: u64,
        descriptor_bytes: usize,
    ) -> Result<(&'a [RelocationSlot], usize, usize)> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let slots = &mut self.slots[..self.used];
        let mut worker_sites = 0;
        for index in 0..slots.len() {
            let site = slots[index].0.expect("recorder fills the used prefix");
            // A fixed captured bank cannot move with an extended descriptor arena.
            if let RelocationSite::Captured { external_bank: Some(bank), .. } = site {
                if (descriptor_base..descriptor_base + descriptor_bytes as u64).contains(&bank) {
                    return Err(Error::Invalid);
                }
            }
            if let Some(event) = site.worker_event() {
                // An earlier GPU wait blocks its producer, and only one producer owns a port.
                if matches!(event, WorkerEvent::Publish(_))
                    && worker_events(&slots[..worker_sites]).any(|prior| prior.port() == event.port())
                {
                    return Err(Error::Invalid);
                }
                slots.swap(worker_sites, index);
                worker_sites += 1;
            }
        }
        // Keep ordinary data copies next to the ordered worker sites. The
        // fixed upload, kernel and root entries never become COPY ports.
        let mut data_sites = worker_sites;
        for index in worker_sites..slots.len() {
            if matches!(slots[index].0, Some(RelocationSite::Copy { .. })) {
                slots.swap(data_sites, index);
                data_sites += 1;
            }
        }
        Ok((slots, worker_sites, data_sites))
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

    pub(super) fn descriptor_upload(self, bytes: usize) -> Result<CopyOperands> {
        Ok(CopyOperands {
            source: self.descriptor_source.ok_or(Error::Invalid)?,
            destination: self.descriptors,
            bytes: u32::try_from(bytes).map_err(|_| Error::Bounds)?,
        })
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

pub(super) fn validate_copies(
    data_sites: &[RelocationSlot],
    workers: &[&CoherentFlag<'_>],
    copies: &[CopyOperands],
    signal: u64,
    relocated: bool,
) -> Result<()> {
    // A worker alias takes precedence over a replacement encoding error.
    let mut encoding = Ok(());
    for site in sites(data_sites) {
        let RelocationSite::Copy { slot, operands, patch, worker } = site else {
            continue;
        };
        let operands = patch.map_or(operands, |port| copies[port]);
        validate_copy_workers(operands, workers)?;
        if (relocated || patch.is_some() || worker.is_some()) && encoding.is_ok() {
            encoding = slot.bind(signal, worker.map(|port| workers[port])).check_operands(operands);
        }
    }
    encoding
}

pub(super) fn apply(
    source: &RecordedProgram<'_>,
    target: &mut Storage<'_>,
    new: SlotAddresses,
    copies: &[CopyOperands],
    relocations: &[RelocationSlot],
    workers: &[&CoherentFlag<'_>],
    relocated: bool,
    readback: Option<u64>,
) -> Result<Recording> {
    let old = source.addresses;
    for site in sites(relocations) {
        match site {
            RelocationSite::WorkerPublish { qmd, port } => {
                let flag = workers[port];
                let words = target.descriptor_bytes[qmd..qmd + 384].as_chunks_mut::<4>().0;
                let release = dma::secondary_release_words(flag.range().address(), flag.value());
                words[24..28].copy_from_slice(&release);
            }
            RelocationSite::Copy { slot, operands, worker, patch } => {
                slot.bind(new.signal, worker.map(|port| workers[port]))
                    .write_checked(patch.map_or(operands, |port| copies[port]), target.push_words);
            }
            RelocationSite::Readback { parameter, offset } => {
                let address = readback.ok_or(Error::Invalid)? + offset;
                target.descriptor_bytes[parameter..parameter + 8]
                    .copy_from_slice(&address.to_le_bytes());
            }
            RelocationSite::Kernel(site) => kernel(site, new, target.descriptor_bytes)?,
            RelocationSite::Captured { qmd, external_bank, next } => {
                let bank = external_bank.is_none().then(|| new.descriptor(qmd + 384)).transpose()?;
                patch_qmd(target.descriptor_bytes, qmd, new, bank, next)?;
            }
            RelocationSite::DescriptorUpload(slot) => {
                slot.bind(new.signal, None)
                    .write(new.descriptor_upload(source.recording().bytes)?, target.push_words)?;
            }
            command => command.push_command(
                new, (&source.layout.windows, &source.layout.local), workers, |at, words| {
                    target.push_words[at..at + words.len()].copy_from_slice(words);
                    Ok(())
                },
            )?,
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
