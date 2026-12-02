// SPDX-License-Identifier: MIT
//! Template installation and materialization in an exclusively leased slot.
use super::flight::next_id;
use crate::{
    gpu::{
        execution::{Key, Submission},
        page_tables::Mapping,
        program::{
            CoherentFlag, CopyOperands, CopySlot, ProgramTemplate, RecordedProgram, Recording,
            Storage, TemplateStorage,
        },
    },
    memory::state::transfer::MappedRange,
    model::graph::TemplateKey,
    Error, Result,
};
use core::cell::Cell;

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
    storage: SlotStorage<'a>,
    held: Cell<bool>,
    /// The installed bytes in CPU memory and on device. Coherent storage is
    /// current at binding; a separate upload becomes current at its Step fence.
    pub(super) bound: Cell<u64>,
    /// Immutable commands already copied and relocated in the CPU slot.
    prepared: Cell<u64>,
}

impl<'a> SlotCell<'a> {
    fn new(storage: SlotStorage<'a>) -> Self {
        Self {
            storage,
            held: Cell::new(false),
            bound: Cell::new(0),
            prepared: Cell::new(0),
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
    pub fn new(first: SlotStorage<'a>, second: Option<SlotStorage<'a>>) -> Self {
        Self {
            first: SlotCell::new(first),
            second: second.map(SlotCell::new),
        }
    }

    pub fn reserve(&self) -> Option<SlotLease<'_, 'a>> {
        for (index, slot) in core::iter::once(&self.first)
            .chain(&self.second)
            .enumerate()
        {
            if slot.held.get() {
                continue;
            }
            slot.held.set(true);
            return Some(SlotLease { slot, index });
        }
        None
    }
}

/// Unique ownership of the writable slot. The Step ticket holds
/// this value with their other owners for every accepted reader and writer.
#[must_use]
pub struct SlotLease<'s, 'a> {
    pub(super) slot: &'s SlotCell<'a>,
    index: usize,
}

impl<'a> SlotLease<'_, 'a> {
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn storage(&self) -> SlotStorage<'a> {
        self.slot.storage
    }

    /// Discard prior command bytes before the recorder can overwrite them.
    pub fn begin_recording(&self) {
        self.slot.bound.set(0);
        self.slot.prepared.set(0);
    }
}

impl Drop for SlotLease<'_, '_> {
    fn drop(&mut self) {
        self.slot.held.set(false);
    }
}

pub struct InstalledProgram<'a> {
    pub(super) program: u64,
    template: ProgramTemplate<'a>,
}

impl InstalledProgram<'_> {
    /// Prepare only immutable commands in this exclusively leased slot.
    /// # Safety
    /// `storage` aliases this slot's charged CPU regions, independently of
    /// all accepted readers. The template and mappings remain retained.
    pub unsafe fn prepare_slot(&self, slot: &SlotLease<'_, '_>, storage: &mut Storage<'_>) -> Result<()> {
        if slot.slot.prepared.get() != self.program {
            slot.begin_recording();
            self.template.prepare_slot(storage, Some(slot.storage().readback.address()))
                .map_err(|_| Error::Invalid)?;
            slot.slot.prepared.set(self.program);
        }
        Ok(())
    }
}

/// Retain the recording in the owner's charged template storage.
pub fn install<'a>(
    key: TemplateKey,
    recorded: &RecordedProgram<'_>,
    copies: &[CopySlot],
    storage: TemplateStorage<'a>,
) -> core::result::Result<InstalledProgram<'a>, (crate::gpu::Error, TemplateStorage<'a>)> {
    let program = match next_id(0) {
        Ok(program) => program,
        Err(_) => return Err((crate::gpu::Error::Bounds, storage)),
    };
    Ok(InstalledProgram {
        program,
        template: ProgramTemplate::retain(key, recorded, copies, storage),
    })
}

/// Materialize the template in its original slot or in an independently
/// charged slot supported by its relocation manifest.
/// # Safety
/// The owner uses a lease from the same preparation that recorded the template.
/// Storage's CPU aliases are the actual exclusive views of these mapped
/// regions. The template's private CPU buffers are independent of every
/// writable slot and device QMD. A patched address still names a retained
/// Mapping with the original parameter's access rights. For relocation,
/// all slot-local addresses in model arguments and data copies have
/// declared patches. Remaining operands retain their original Mappings.
/// Patches contain COPY operands and the additional kernel address bases in
/// declared port order. Port zero uses this slot's own readback Mapping.
/// Worker flags are supplied in the recorder's declared order; their actual
/// producers, consumers and Mapping owners stay live through Step drainage.
pub unsafe fn bind<'s, 'a, 'd>(
    record: &'s InstalledProgram<'a>,
    slot: SlotLease<'s, 'a>,
    mut storage: Storage<'d>,
    patches: (&[CopyOperands], &[u64]),
    workers: &'d [&'d CoherentFlag<'d>],
) -> Result<BoundProgram<'s, 'a, 'd>> {
    let areas = slot.storage();
    let current = slot.slot.bound.replace(0) == record.program;
    let prepared = slot.slot.prepared.replace(0) == record.program;
    let recording = record
        .template
        .prepare(
            &mut storage,
            patches,
            current,
            prepared,
            workers,
            Some(areas.readback),
        )
        .map_err(|_| Error::Invalid)?;
    slot.slot.prepared.set(record.program);
    if storage.descriptor_source.is_none() { slot.slot.bound.set(record.program); }
    Ok(BoundProgram {
        record,
        slot,
        storage,
        recording,
        workers,
    })
}

/// Materialized bytes and their unique slot. This borrows the installed
/// template throughout the next actual Flight.
#[must_use]
pub struct BoundProgram<'s, 'a, 'd> {
    pub(super) record: &'s InstalledProgram<'a>,
    pub(super) slot: SlotLease<'s, 'a>,
    storage: Storage<'d>,
    recording: Recording,
    pub(super) workers: &'d [&'d CoherentFlag<'d>],
}

impl<'s, 'a, 'd> BoundProgram<'s, 'a, 'd> {
    pub fn key(&self) -> Key {
        Key {
            program: self.record.program,
            segment: 0,
            bindings: self.slot.index() as u64,
        }
    }

    /// # Safety
    /// The original GPU/CPU aliases and dependency ordering meet
    /// `Submission::new` for this binding. Keep the whole BoundProgram
    /// until the matching Step is drained and its submission cleared.
    pub unsafe fn submission(&self, mappings: &'d [&'d Mapping]) -> Result<Submission<'d>> {
        if self.recording.kernels == 0 {
            return Err(Error::Invalid);
        }
        let mut submission = Submission::new(
            self.key(),
            self.storage.push.commands((self.recording.start * 4) as u64, self.recording.words - self.recording.start),
            self.storage.signal_cpu,
            self.storage.value,
            mappings,
        );
        if let Some(timing) = self.storage.timing {
            submission = submission.with_timing(timing);
        }
        Ok(submission)
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
