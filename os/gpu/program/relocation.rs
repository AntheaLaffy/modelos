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
    Captured { qmd: usize, next: Option<NonZeroUsize> },
    Argument { parameter: usize, port: u16, offset: u64, scale: u64 },
    Root { words: usize, descriptor: usize, initialize: bool },
    Copy {
        slot: CopySlot,
        worker: Option<usize>,
        patch: Option<usize>,
        arguments: Option<[u16; 2]>,
    },
    DescriptorUpload(CopySlot),
    Acquire { words: usize, value: u32 },
    Release { words: usize, value: u32 },
    Report { words: usize, end: bool },
    WorkerPublish { qmd: usize, port: usize },
    WorkerAcquire { words: usize, port: usize },
}

impl RelocationSite {
    pub(super) fn push_command(
        self,
        addresses: SlotAddresses,
        (windows, local): (&DriverWindows, &LocalStorage),
        workers: &[&CoherentFlag<'_>],
        emit: impl FnOnce(usize, &[u32]),
    ) -> Result<()> {
        match self {
            Self::Root { words, descriptor, initialize } => {
                let qmd = addresses.descriptor(descriptor);
                emit_root(qmd, initialize.then_some((windows, local)), |root| emit(words, root))?
            }
            Self::Acquire { words, value } => {
                emit(words, &launch::acquire_words(addresses.signal, value, false))
            }
            Self::WorkerAcquire { words, port } => {
                let flag = workers.get(port).ok_or(Error::Invalid)?;
                emit(words, &launch::acquire_words(flag.range().address(), flag.value(), true))
            }
            Self::Release { words, value } => {
                emit(words, &dma::semaphore(addresses.signal, value, false))
            }
            Self::Report { words, end } => {
                emit(words, &dma::semaphore(addresses.report(end), 0, true))
            }
            _ => return Err(Error::Invalid),
        }
        Ok(())
    }
}

/// Caller-charged recording storage. Only Sequence fills entries.
#[derive(Clone, Copy)]
pub struct RelocationSlot(pub(super) Option<RelocationSite>);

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

pub(super) fn sites(slots: &[RelocationSlot]) -> impl ExactSizeIterator<Item = RelocationSite> + DoubleEndedIterator + '_ {
    // A sealed trace contains only the prefix written by Trace::note.
    slots.iter().map(|slot| slot.0.unwrap())
}

pub(super) fn retain_sites(
    retained: &mut [RelocationSlot],
    original: &[RelocationSlot],
    worker_sites: usize,
    patch_slots: &[CopySlot],
) -> usize {
    retained.copy_from_slice(original);
    // Slot-varying events stay in order even when a worker COPY is patchable.
    let mut patch_end = worker_sites;
    for (index, declared) in patch_slots.iter().enumerate() {
        let found = retained
            .iter()
            .position(|entry| matches!(&entry.0, Some(RelocationSite::Copy { slot, .. }) if slot == declared))
            .expect("validated COPY slot");
        let Some(RelocationSite::Copy { patch, .. }) = &mut retained[found].0 else {
            unreachable!("validated COPY slot");
        };
        *patch = Some(index);
        if found >= worker_sites {
            retained.swap(patch_end, found);
            patch_end += 1;
        }
    }
    // The upload ends the prefix: it sees the worker words the sites before it rewrote.
    if let Some(upload) = retained
        .iter()
        .rposition(|entry| matches!(entry.0, Some(RelocationSite::DescriptorUpload(_))))
    {
        retained.swap(patch_end, upload);
        patch_end += 1;
    }
    patch_end
}

pub(super) struct Trace<'a> {
    pub(super) slots: &'a mut [RelocationSlot],
    pub(super) used: usize,
    tail: usize,
    pub(super) parameter_base: Option<usize>,
    pub(super) error: Option<Error>,
}

impl<'a> Trace<'a> {
    pub(super) fn new(slots: &'a mut [RelocationSlot]) -> Self {
        Self {
            slots,
            used: 0,
            tail: 0,
            parameter_base: None,
            error: None,
        }
    }

    pub(super) fn note(&mut self, site: RelocationSite) {
        if self.error.is_none() {
            if let Some(slot) = self.slots.get_mut(self.used) {
                *slot = RelocationSlot(Some(site));
                if let RelocationSite::Kernel(kernel) = site {
                    self.parameter_base = Some(kernel.start);
                }
                self.used += 1;
            } else {
                self.error = Some(Error::Bounds);
            }
        }
    }

    pub(super) fn kernel(&mut self, site: RelocationSite, qmd: usize, chained: bool) {
        if chained && self.error.is_none() {
            let next = match &mut self.slots[self.tail].0 {
                Some(RelocationSite::Kernel(site)) => &mut site.next,
                Some(RelocationSite::Captured { next, .. }) => next,
                _ => unreachable!("the linked predecessor was recorded in this run"),
            };
            *next = NonZeroUsize::new(qmd);
        }
        self.tail = self.used;
        self.note(site);
    }

    pub(super) fn finish(
        self,
    ) -> Result<(&'a [RelocationSlot], usize)> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let slots = &mut self.slots[..self.used];
        let mut worker_sites = 0;
        for index in 0..slots.len() {
            let site = slots[index].0.expect("recorder fills the used prefix");
            if matches!(site, RelocationSite::WorkerPublish { .. } | RelocationSite::WorkerAcquire { .. } | RelocationSite::Copy { worker: Some(_), .. } | RelocationSite::Copy { arguments: Some(_), .. })
                || matches!(site, RelocationSite::Argument { port, .. } if port != 0) {
                slots.swap(worker_sites, index);
                worker_sites += 1;
            }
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

    fn descriptor(self, offset: usize) -> u64 {
        self.descriptors + offset as u64
    }

    pub(super) fn descriptor_upload(self, bytes: usize) -> CopyOperands {
        CopyOperands {
            source: self.descriptor_source.unwrap(),
            destination: self.descriptors,
            bytes: bytes as u32,
        }
    }

    fn report(self, end: bool) -> u64 {
        self.reports.unwrap() + if end { 16 } else { 0 }
    }

}

fn patch_qmd(
    descriptors: &mut [u8],
    qmd: usize,
    addresses: SlotAddresses,
    bank: Option<u64>,
    next: Option<NonZeroUsize>,
) {
    let successor = next.map(|offset| addresses.descriptor(offset.get()));
    let signal = addresses.signal;
    let bytes = &mut descriptors[qmd..qmd + 384];
    let (words, _) = bytes.as_chunks_mut::<4>();
    // QMDv5 release0, CB0 and dependent QMD0 address fields.
    words[15] = (signal as u32).to_le_bytes();
    let release = u32::from_le_bytes(words[16]);
    words[16] = ((release & !0x1ffffff) | (signal >> 32) as u32).to_le_bytes();
    if let Some(bank) = bank {
        words[42] = ((bank >> 6) as u32).to_le_bytes();
        let constant = u32::from_le_bytes(words[43]);
        words[43] = ((constant & !0x7ffff) | (bank >> 38) as u32).to_le_bytes();
    }
    if let Some(child) = successor {
        words[12] = ((child >> 8) as u32).to_le_bytes();
    }
}

pub(super) fn kernel(site: KernelSite, to: SlotAddresses, descriptors: &mut [u8]) {
    let bank = to.descriptor(site.bank);
    let params_begin = to.descriptor(site.start);
    let params_end = to.descriptor(site.start + site.bytes);
    patch_qmd(descriptors, site.qmd, to, Some(bank), site.next);
    let bank_bytes = &mut descriptors[site.bank..site.bank + site.bank_bytes];
    for (offset, address) in [(0x110, bank), (0x348, params_begin), (0x350, params_end)] {
        bank_bytes[offset..offset + 8].copy_from_slice(&address.to_le_bytes());
    }
}

pub(super) fn apply(
    source: &RecordedProgram<'_>,
    target: &mut Storage<'_>,
    new: SlotAddresses,
    (copies, arguments): (&[CopyOperands], &impl Fn(usize) -> u64),
    relocations: &[RelocationSlot],
    workers: &[&CoherentFlag<'_>],
    relocated: bool,
    uploaded: bool,
    readback: Option<u64>,
) -> Result<Recording> {
    let old = source.addresses;
    let mut recording = source.recording;
    let (mut first, mut end) = (usize::MAX, 0);
    for site in sites(relocations) {
        match site {
            RelocationSite::WorkerPublish { qmd, port } => {
                let flag = workers[port];
                let words = target.descriptor_bytes[qmd..qmd + 384].as_chunks_mut::<4>().0;
                let release = dma::secondary_release_words(flag.range().address(), flag.value());
                words[24..28].copy_from_slice(&release);
                first = first.min(qmd + 96);
                end = end.max(qmd + 112);
            }
            RelocationSite::Copy { slot, worker, patch, arguments: ports } => {
                let mut operands = patch.map_or(slot.operands, |port| copies[port]);
                if let Some([source, destination]) = ports {
                    operands.source = arguments(source as usize - 1) + u64::from(operands.source as u32);
                    operands.destination = arguments(destination as usize - 1) + u64::from(operands.destination as u32);
                }
                slot.bind(new.signal, worker.map(|port| workers[port])).write(operands, target.push_words);
            }
            RelocationSite::Argument { parameter, port, offset, scale } => {
                let address = if port == 0 { readback.unwrap() } else { arguments(port as usize - 1) } * scale + offset;
                let bytes = &mut target.descriptor_bytes[parameter..parameter + 8];
                bytes.copy_from_slice(&address.to_le_bytes());
                first = first.min(parameter);
                end = end.max(parameter + 8);
            }
            RelocationSite::Kernel(site) => kernel(site, new, target.descriptor_bytes),
            RelocationSite::Captured { qmd, next } => {
                patch_qmd(target.descriptor_bytes, qmd, new, None, next);
            }
            RelocationSite::DescriptorUpload(slot) => {
                let mut copy = new.descriptor_upload(source.recording.bytes);
                if uploaded {
                    // A successful Step fenced this retained descriptor range.
                    if first >= end {
                        recording.start = CopySlot::WORDS;
                        recording.copies -= 1;
                        continue;
                    }
                    copy.source += first as u64;
                    copy.destination += first as u64;
                    copy.bytes = (end - first) as u32;
                }
                slot.bind(new.signal, None).write(copy, target.push_words);
            }
            command => command.push_command(
                new, (&target.windows, &target.local), workers, |at, words| {
                    target.push_words[at..at + words.len()].copy_from_slice(words);
                },
            )?,
        }
    }
    if relocated && recording.roots != 0 {
        recording.first_root = new.descriptor((recording.first_root - old.descriptors) as usize);
    }
    Ok(recording)
}

#[cfg(test)]
mod tests;
