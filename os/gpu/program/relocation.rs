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

impl RelocationSite {
    pub(super) fn push_command(
        self,
        addresses: SlotAddresses,
        (windows, local): (&DriverWindows, &LocalStorage),
        workers: &[&CoherentFlag<'_>],
        emit: impl FnOnce(usize, &[u32]) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Root { words, descriptor, initialize } => {
                let qmd = addresses.descriptor(descriptor);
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
                emit(words, &dma::semaphore(addresses.report(end), 0, true)?)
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

pub(super) fn sites(slots: &[RelocationSlot]) -> impl ExactSizeIterator<Item = RelocationSite> + DoubleEndedIterator + '_ {
    // A sealed trace contains only the prefix written by Trace::note.
    slots.iter().map(|slot| slot.0.unwrap())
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

    pub(super) fn readback_parameter(&self, offset: usize) -> usize {
        let kernel = sites(&self.slots[..self.used]).rev().find_map(|site| match site {
            RelocationSite::Kernel(kernel) => Some(kernel),
            _ => None,
        }).unwrap();
        kernel.start + offset
    }

    pub(super) fn unsupported(&mut self) {
        self.error.get_or_insert(Error::Unsupported);
    }

    pub(super) fn note(&mut self, site: RelocationSite) {
        if self.error.is_none() {
            match self.slots.get_mut(self.used) {
                Some(slot) => {
                    *slot = RelocationSlot(Some(site));
                    self.used += 1;
                }
                None => self.error = Some(Error::Bounds),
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
    ) -> Result<(&'a [RelocationSlot], usize, usize)> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let slots = &mut self.slots[..self.used];
        let mut worker_sites = 0;
        for index in 0..slots.len() {
            let site = slots[index].0.expect("recorder fills the used prefix");
            if matches!(site, RelocationSite::WorkerPublish { .. } | RelocationSite::WorkerAcquire { .. } | RelocationSite::Copy { worker: Some(_), .. }) {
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

fn kernel(site: KernelSite, to: SlotAddresses, descriptors: &mut [u8]) {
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
                    .write(patch.map_or(operands, |port| copies[port]), target.push_words);
            }
            RelocationSite::Readback { parameter, offset } => {
                let address = readback.unwrap() + offset;
                target.descriptor_bytes[parameter..parameter + 8]
                    .copy_from_slice(&address.to_le_bytes());
            }
            RelocationSite::Kernel(site) => kernel(site, new, target.descriptor_bytes),
            RelocationSite::Captured { qmd, external_bank, next } => {
                let bank = external_bank.is_none().then(|| new.descriptor(qmd + 384));
                patch_qmd(target.descriptor_bytes, qmd, new, bank, next);
            }
            RelocationSite::DescriptorUpload(slot) => {
                slot.bind(new.signal, None)
                    .write(new.descriptor_upload(source.recording.bytes), target.push_words);
            }
            command => command.push_command(
                new, (&source.layout.windows, &source.layout.local), workers, |at, words| {
                    target.push_words[at..at + words.len()].copy_from_slice(words);
                    Ok(())
                },
            )?,
        }
    }
    let mut recording = source.recording;
    if !relocated {
        return Ok(recording);
    }
    recording.first_root = new.descriptor((recording.first_root - old.descriptors) as usize);
    Ok(recording)
}
