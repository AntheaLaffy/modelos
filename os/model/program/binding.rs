// SPDX-License-Identifier: MIT
//! Template installation and materialization in an exclusively leased slot.
use crate::{
    gpu::{
        execution::Submission,
        page_tables::Mapping,
        program::{
            CoherentFlag, CopyOperands, ProgramTemplate, Recording, Storage,
        },
    },
    memory::state::transfer::MappedRange,
    model::PreparationSlot,
    Error, Result,
};
use core::cell::{Cell, UnsafeCell};

/// Small writable regions separately reserved for each known preparation.
/// A descriptor upload, when required, has independent CPU-written staging.
/// Optional private dependency flags and timing reports share the same slot.
#[derive(Clone, Copy)]
pub struct SlotStorage<'a> {
    pub rows: MappedRange<'a>,
    pub descriptor_source: Option<MappedRange<'a>>,
    pub descriptors: MappedRange<'a>,
    pub push: MappedRange<'a>,
    /// Slot-local tables and GPU outputs relocate together, including hidden-only Steps.
    pub readback: MappedRange<'a>,
    pub signal: MappedRange<'a>,
    pub extra: Option<MappedRange<'a>>,
}

pub(super) struct SlotCell<'a> {
    preparation: UnsafeCell<PreparationSlot<'a>>,
    held: Cell<bool>,
    /// Retained CPU source selected in this slot, independently of its device ranges.
    source: Cell<Option<(usize, usize)>>,
    /// CPU relocation (1), successful device fence (2).
    pub(super) image: Cell<u8>,
}

impl<'a> SlotCell<'a> {
    fn new(preparation: PreparationSlot<'a>) -> Self {
        Self {
            preparation: UnsafeCell::new(preparation),
            held: Cell::new(false),
            source: Cell::new(None),
            image: Cell::new(0),
        }
    }
}

/// One Instance's existing charged staging. With one admitted slot, the
/// same interface runs serially. Reserving it changes only slot metadata.
pub struct BindingSlots<'a> {
    first: SlotCell<'a>,
    second: Option<SlotCell<'a>>,
}

impl<'a> BindingSlots<'a> {
    pub fn new(first: PreparationSlot<'a>, second: Option<PreparationSlot<'a>>) -> Self {
        Self {
            first: SlotCell::new(first),
            second: second.map(SlotCell::new),
        }
    }

    pub fn reserve(&self) -> Option<SlotLease<'_, 'a>> {
        for slot in core::iter::once(&self.first).chain(&self.second) {
            if slot.held.get() {
                continue;
            }
            slot.held.set(true);
            return Some(SlotLease { slot, program: None });
        }
        None
    }
}

/// Unique ownership of the writable slot. The Step ticket holds
/// this value with their other owners for every accepted reader and writer.
#[must_use]
pub struct SlotLease<'s, 'a> {
    pub(super) slot: &'s SlotCell<'a>,
    /// Known row preparation retains its selected immutable source and COPY operands.
    pub program: Option<(&'s ProgramTemplate<'a>, &'s [CopyOperands], bool)>,
}

impl<'s, 'a> SlotLease<'s, 'a> {
    pub fn storage(&self) -> SlotStorage<'a> {
        unsafe { (*self.slot.preparation.get()).storage }
    }

    /// # Safety
    /// The idle owner excludes every old Program and CPU reader, and keeps
    /// these exclusive CPU aliases inside this lease's lifetime.
    pub unsafe fn aliases(&self) -> &'s mut PreparationSlot<'a> {
        &mut *self.slot.preparation.get()
    }

    /// Discard CPU relocation before the recorder overwrites this slot.
    /// Separate device storage retains its fenced immutable bytes.
    pub fn begin_recording(&self) {
        let keep = if self.storage().descriptor_source.is_some() { 2 } else { 0 };
        self.slot.image.set(self.slot.image.get() & keep);
    }
}

impl Drop for SlotLease<'_, '_> {
    fn drop(&mut self) {
        self.slot.held.set(false);
    }
}

/// Materialize the template in its original slot or in an independently
/// charged slot supported by its relocation manifest.
/// # Safety
/// The owner uses a lease from the same Image preparation. Imported Image commands
/// use no writable Storage; templates require their charged recording Storage.
/// Storage's CPU aliases cover the full charged slot; binding applies the
/// selected template at offset zero. They are exclusive views of these mapped
/// regions. The template's private CPU buffers are independent of every
/// writable slot and device QMD. A patched address still names a retained
/// Mapping with the original parameter's access rights. For relocation,
/// all slot-local addresses in model arguments and data copies have
/// declared patches. Remaining operands retain their original Mappings.
/// Patches contain COPY operands and the additional kernel address bases in
/// declared port order. The address lookup borrows the current projection and
/// receives the recorded port minus one. Port zero uses this slot's readback.
/// Worker flags are supplied in the recorder's declared order; their actual
/// producers, consumers and Mapping owners stay live through Step drainage.
pub unsafe fn bind<'s, 'a, 'd>(
    record: &'s ProgramTemplate<'_>,
    slot: SlotLease<'s, 'a>,
    mut storage: Storage<'d>,
    patches: (&[CopyOperands], &impl Fn(usize) -> u64),
    workers: &'d [&'d CoherentFlag<'d>],
) -> Result<BoundProgram<'s, 'a, 'd>> {
    let areas = slot.storage();
    let image = slot.slot.image.replace(0);
    let source = Some((record.commands.descriptors.as_ptr() as usize, record.commands.push_words.as_ptr() as usize));
    let image = if slot.slot.source.replace(source) == source { image } else { 0 };
    let recording = record.prepare(
        &mut storage, patches, image & 2 != 0, image & 1 != 0,
        workers, Some(areas.readback),
    ).map_err(|_| Error::Invalid)?;
    slot.slot.image.set(1);
    Ok(BoundProgram { slot, commands: Commands::Recording(storage, recording), _workers: workers })
}

/// Materialized commands and their unique slot, retained through the actual Flight.
#[must_use]
pub struct BoundProgram<'s, 'a, 'd> {
    pub(super) slot: SlotLease<'s, 'a>,
    pub(super) commands: Commands<'d>,
    _workers: &'d [&'d CoherentFlag<'d>],
}

pub(super) enum Commands<'a> {
    Vendor,
    Recording(Storage<'a>, Recording),
    Image(MappedRange<'a>, &'a UnsafeCell<u32>, u32),
}

impl<'s, 'a, 'd> BoundProgram<'s, 'a, 'd> {
    /// Vendor-owned commands retain the same charged writable slot.
    pub fn vendor(slot: SlotLease<'s, 'a>) -> Self {
        Self { slot, commands: Commands::Vendor, _workers: &[] }
    }

    /// Bind an Image's already linked commands in the same charged slot.
    /// # Safety
    /// Commands, operands and coherent release satisfy `Submission::new`;
    /// their Image mappings stay exclusive and live through Step drainage.
    pub unsafe fn image(slot: SlotLease<'s, 'a>, push: MappedRange<'d>, release: &'d UnsafeCell<u32>, value: u32) -> Self {
        slot.slot.source.set(None);
        slot.slot.image.set(0);
        Self { slot, commands: Commands::Image(push, release, value), _workers: &[] }
    }

    /// # Safety
    /// The native binding's GPU/CPU aliases and dependency ordering meet
    /// `Submission::new` for this binding. Keep the whole BoundProgram
    /// until the matching Step is drained and its submission cleared.
    pub unsafe fn submission(&self, mappings: &'d [&'d Mapping]) -> Submission<'d> {
        match &self.commands {
            Commands::Vendor => unreachable!(),
            Commands::Image(push, release, value) => Submission::new(*push, release, *value, mappings),
            Commands::Recording(storage, recording) => {
                let mut submission = Submission::new(
                    storage.push.sub((recording.start * 4) as u64, ((recording.words - recording.start) * 4) as u64),
                    storage.signal_cpu, storage.value, mappings,
                );
                if let Some(timing) = storage.timing { submission = submission.with_timing(timing); }
                submission
            }
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
