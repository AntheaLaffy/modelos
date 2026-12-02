// SPDX-License-Identifier: MIT
//! Template installation and materialization in an exclusively leased slot.
use super::flight::next_id;
use crate::{
    gpu::{
        execution::Submission,
        page_tables::Mapping,
        program::{
            CoherentFlag, CopyOperands, CopySlot, ProgramTemplate, RecordedProgram, Recording,
            Storage, TemplateStorage,
        },
    },
    memory::state::transfer::MappedRange,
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
    /// Prefixes of the retained arena copied into this CPU slot.
    prepared: Cell<(usize, usize)>,
}

impl<'a> SlotCell<'a> {
    fn new(storage: SlotStorage<'a>) -> Self {
        Self {
            storage,
            held: Cell::new(false),
            bound: Cell::new(0),
            prepared: Cell::new((0, 0)),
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

    /// Reclaiming the retained command arena replaces its prepared prefixes.
    pub fn invalidate_preparations(&self) {
        for slot in core::iter::once(&self.first).chain(&self.second) {
            slot.prepared.set((0, 0));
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

    /// Copy the new arena suffix while the predecessor uses another slot.
    /// # Safety
    /// These are this lease's exclusive CPU aliases and retained immutable bytes.
    pub unsafe fn prepare_commands(&self, storage: &mut Storage<'_>, descriptors: &[u8], push: &[u32]) {
        let (bytes, words) = self.slot.prepared.get();
        if (bytes, words) != (descriptors.len(), push.len()) {
            storage.descriptor_bytes[bytes..descriptors.len()].copy_from_slice(&descriptors[bytes..]);
            storage.push_words[words..push.len()].copy_from_slice(&push[words..]);
            self.slot.bound.set(0);
            self.slot.prepared.set((descriptors.len(), push.len()));
        }
    }

    /// Discard prior command bytes before the recorder can overwrite them.
    pub fn begin_recording(&self) {
        self.slot.bound.set(0);
        self.slot.prepared.set((0, 0));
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
    /// Descriptor bytes and push words within each charged binding slot.
    pub commands: (core::ops::Range<usize>, core::ops::Range<usize>),
}

/// Retain the recording in the owner's charged template storage.
pub fn install<'a>(
    recorded: &RecordedProgram<'_>,
    copies: &[CopySlot],
    storage: TemplateStorage<'a>,
    offsets: (usize, usize),
) -> core::result::Result<InstalledProgram<'a>, (crate::gpu::Error, TemplateStorage<'a>)> {
    let program = match next_id(0) {
        Ok(program) => program,
        Err(_) => return Err((crate::gpu::Error::Bounds, storage)),
    };
    Ok(InstalledProgram {
        program,
        template: ProgramTemplate::retain(recorded, copies, storage),
        commands: (offsets.0..offsets.0 + recorded.descriptors.len(),
            offsets.1..offsets.1 + recorded.push_words.len()),
    })
}

/// Materialize the template in its original slot or in an independently
/// charged slot supported by its relocation manifest.
/// # Safety
/// The owner uses a lease from the same preparation that recorded the template.
/// Storage's CPU aliases cover the full charged slot; binding applies the
/// installed template's offsets once. They are exclusive views of these mapped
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
    let window = |range: MappedRange<'d>, at: usize, bytes: usize| MappedRange::over(
        range.mapping(), range.more(),
        range.address() - range.mapping().virtual_address() + at as u64,
        bytes as u64,
    );
    let (descriptors, push) = &record.commands;
    storage.descriptors = window(storage.descriptors, descriptors.start, descriptors.len());
    storage.descriptor_source = storage.descriptor_source.map(|r| window(r, descriptors.start, descriptors.len()));
    storage.descriptor_bytes = &mut storage.descriptor_bytes[descriptors.clone()];
    storage.push = window(storage.push, push.start * 4, push.len() * 4);
    storage.push_words = &mut storage.push_words[push.clone()];
    let areas = slot.storage();
    let current = slot.slot.bound.replace(0) == record.program;
    let (bytes, words) = slot.slot.prepared.get();
    let prepared = (bytes >= descriptors.end && words >= push.end) || current;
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
    /// The installed Program's cache identity, independent of its binding slot.
    pub fn program(&self) -> u64 {
        self.record.program
    }

    /// # Safety
    /// The original GPU/CPU aliases and dependency ordering meet
    /// `Submission::new` for this binding. Keep the whole BoundProgram
    /// until the matching Step is drained and its submission cleared.
    pub unsafe fn submission(&self, mappings: &'d [&'d Mapping]) -> Submission<'d> {
        let mut submission = Submission::new(
            true,
            self.storage.push.commands((self.recording.start * 4) as u64, self.recording.words - self.recording.start),
            self.storage.signal_cpu,
            self.storage.value,
            mappings,
        );
        if let Some(timing) = self.storage.timing {
            submission = submission.with_timing(timing);
        }
        submission
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
