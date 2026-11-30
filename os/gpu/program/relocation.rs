// SPDX-License-Identifier: MIT
//! Typed locations written by the existing dense recorder as it emits commands.
use super::{
    CopyOperands, CopySlot, KernelArguments, KernelLayout, RecordedProgram, Recording, Storage,
};
use crate::gpu::{dma, launch, Error, Result};
use core::mem::MaybeUninit;

#[derive(Clone, Copy)]
pub(super) enum RelocationSite {
    Kernel(KernelArguments),
    Root { words: usize, descriptor: usize },
    Copy(CopySlot),
    DescriptorUpload(CopySlot),
    Acquire { words: usize, value: u32 },
    Release { words: usize, value: u32 },
    Report { words: usize, end: bool },
}

/// Caller-charged recording storage. Only Sequence fills entries.
#[derive(Clone, Copy)]
pub struct RelocationSlot(Option<RelocationSite>);

impl RelocationSlot {
    pub const EMPTY: Self = Self(None);

    /// Initialize a newly leased table in caller-owned storage before
    /// borrowing the entries for recording or retaining a manifest.
    pub fn initialize(storage: &mut [MaybeUninit<Self>]) -> &mut [Self] {
        storage.fill(MaybeUninit::new(Self::EMPTY));
        // Every element has just been initialized, and MaybeUninit has
        // the same layout as Self. The exclusive borrow covers the table.
        unsafe { core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), storage.len()) }
    }
}

/// Sites from an original, fully sealed Program in the supported dense form.
pub struct RecordedRelocations<'a> {
    slots: &'a [RelocationSlot],
    original: RecordedProgram<'a>,
}

impl RecordedRelocations<'_> {
    pub(super) fn retain<'a>(
        &self,
        source: &RecordedProgram<'_>,
        slots: &'a mut [RelocationSlot],
    ) -> Result<&'a [RelocationSlot]> {
        self.check_retained_source(source, slots.len())?;
        Ok(self.copy_into(slots))
    }

    pub(super) fn check_retained_source(
        &self,
        source: &RecordedProgram<'_>,
        capacity: usize,
    ) -> Result<()> {
        if !self.original.same_recording(source) {
            return Err(Error::Invalid);
        }
        if capacity < self.slots.len() {
            return Err(Error::Bounds);
        }
        Ok(())
    }

    /// Copy the manifest after its provenance and target length are validated.
    pub(super) fn copy_into<'a>(&self, slots: &'a mut [RelocationSlot]) -> &'a [RelocationSlot] {
        let target = &mut slots[..self.slots.len()];
        target.copy_from_slice(self.slots);
        target
    }

    pub(super) fn sites(&self) -> impl ExactSizeIterator<Item = RelocationSite> + '_ {
        // A sealed trace contains only the prefix written by Trace::note.
        self.slots.iter().map(|slot| slot.0.unwrap())
    }
}

pub(super) struct Trace<'a> {
    slots: &'a mut [RelocationSlot],
    used: usize,
    supported: bool,
}

impl<'a> Trace<'a> {
    pub(super) fn new(slots: &'a mut [RelocationSlot]) -> Self {
        Self {
            slots,
            used: 0,
            supported: true,
        }
    }

    pub(super) fn unsupported(&mut self) {
        self.supported = false;
    }

    pub(super) fn note(&mut self, site: RelocationSite) {
        if self.supported {
            if let Some(next) = self.slots.get_mut(self.used) {
                *next = RelocationSlot(Some(site));
                self.used += 1;
            } else {
                self.unsupported();
            }
        }
    }

    pub(super) fn finish(
        self,
        image: &RecordedProgram<'a>,
    ) -> Result<Option<RecordedRelocations<'a>>> {
        if !self.supported {
            return Ok(None);
        }
        let recorded = RecordedRelocations {
            slots: &self.slots[..self.used],
            original: *image,
        };
        let mut kernels = 0;
        for site in recorded.sites() {
            if let RelocationSite::Kernel(arguments) = site {
                image.kernel_layout(arguments)?;
                kernels += 1;
            }
        }
        if kernels == 0 {
            return Ok(None);
        }
        if kernels != image.recording().kernels || image.recording().packets != 0 {
            return Err(Error::Invalid);
        }
        Ok(Some(recorded))
    }
}

#[derive(Clone, Copy)]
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

fn rewrite<const N: usize>(
    original: &[u32],
    words: &mut [u32],
    at: usize,
    expected: [u32; N],
    updated: [u32; N],
) -> Result<()> {
    let end = at.checked_add(N).ok_or(Error::Bounds)?;
    if original.get(at..end) != Some(&expected[..]) {
        return Err(Error::Invalid);
    }
    words
        .get_mut(at..end)
        .ok_or(Error::Bounds)?
        .copy_from_slice(&updated);
    Ok(())
}

fn kernel(view: KernelLayout, to: SlotAddresses, descriptors: &mut [u8]) -> Result<()> {
    let bank = to.descriptor(view.constant0.start)?;
    let params_begin = to.descriptor(view.parameters.start)?;
    let params_end = to.descriptor(view.parameters.end)?;
    let successor = view.next.map(|offset| to.descriptor(offset)).transpose()?;
    if bank & 63 != 0 || to.signal == 0 || to.signal & 3 != 0 || to.signal >= 1 << 40 {
        return Err(Error::Invalid);
    }
    {
        let qmd = descriptors
            .get_mut(view.qmd..view.qmd + 384)
            .ok_or(Error::Bounds)?;
        let mut words = super::sequence::read_qmd(qmd);
        // QMDv5 release0 and CB0 fields, as written by launch::qmd_bound.
        words[15] = to.signal as u32;
        words[16] = (words[16] & !0x1ffffff) | (to.signal >> 32) as u32;
        words[42] = (bank >> 6) as u32;
        words[43] = (words[43] & !0x7ffff) | (bank >> 38) as u32;
        if let Some(child) = successor {
            // launch::chain already established the scheduling and fence bits.
            words[12] = (child >> 8) as u32;
        }
        super::sequence::write_qmd(qmd, &words);
    }
    let bank_bytes = descriptors.get_mut(view.constant0).ok_or(Error::Bounds)?;
    for (offset, address) in [(0x110, bank), (0x348, params_begin), (0x350, params_end)] {
        bank_bytes[offset..offset + 8].copy_from_slice(&address.to_le_bytes());
    }
    Ok(())
}

pub(super) fn apply(
    sites: &[RelocationSlot],
    source: &RecordedProgram<'_>,
    target: &mut Storage<'_>,
) -> Result<Recording> {
    let old = source.slot_addresses();
    let new = SlotAddresses::for_storage(target);
    let original = source.push_words();
    for site in sites {
        match site.0.ok_or(Error::Invalid)? {
            RelocationSite::Kernel(arguments) => {
                kernel(
                    source.kernel_layout(arguments)?,
                    new,
                    target.descriptor_bytes,
                )?;
            }
            RelocationSite::Root { words, descriptor } => rewrite(
                original,
                target.push_words,
                words,
                launch::pushbuffer(old.descriptor(descriptor)?)?,
                launch::pushbuffer(new.descriptor(descriptor)?)?,
            )?,
            RelocationSite::Copy(slot) => {
                let operands = slot.recorded_operands(target.push_words)?;
                slot.relocate_signal(new.signal, operands, target.push_words)?;
            }
            RelocationSite::DescriptorUpload(slot) => {
                let recorded = slot.recorded_operands(target.push_words)?;
                let bytes = u32::try_from(source.recording().bytes).map_err(|_| Error::Bounds)?;
                if recorded
                    != (CopyOperands {
                        source: old.descriptor_source.ok_or(Error::Invalid)?,
                        destination: old.descriptors,
                        bytes,
                    })
                {
                    return Err(Error::Invalid);
                }
                slot.relocate_signal(
                    new.signal,
                    CopyOperands {
                        source: new.descriptor_source.ok_or(Error::Invalid)?,
                        destination: new.descriptors,
                        bytes,
                    },
                    target.push_words,
                )?;
            }
            RelocationSite::Acquire { words, value } => rewrite(
                original,
                target.push_words,
                words,
                launch::acquire_pushbuffer(old.signal, value)?,
                launch::acquire_pushbuffer(new.signal, value)?,
            )?,
            RelocationSite::Release { words, value } => rewrite(
                original,
                target.push_words,
                words,
                dma::semaphore(old.signal, value, false)?,
                dma::semaphore(new.signal, value, false)?,
            )?,
            RelocationSite::Report { words, end } => rewrite(
                original,
                target.push_words,
                words,
                dma::semaphore(old.report(end)?, 0, true)?,
                dma::semaphore(new.report(end)?, 0, true)?,
            )?,
        }
    }
    recording_for(source, new)
}

pub(super) fn recording_for(source: &RecordedProgram<'_>, new: SlotAddresses) -> Result<Recording> {
    let old = source.slot_addresses();
    let mut recording = source.recording();
    let root = recording
        .first_root
        .checked_sub(old.descriptors)
        .ok_or(Error::Invalid)?;
    recording.first_root = new.descriptor(usize::try_from(root).map_err(|_| Error::Bounds)?)?;
    Ok(recording)
}
