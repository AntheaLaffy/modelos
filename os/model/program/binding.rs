// SPDX-License-Identifier: MIT
//! Template installation and materialization in an exclusively leased slot.
use super::flight::next_id;
use crate::{
    gpu::{
        execution::{Key, Submission},
        page_tables::Mapping,
        program::{CopyOperands, ProgramTemplate, Recording, Storage},
    },
    memory::{
        state::transfer::{MappedRange, MappingIdentity},
        ObjectId,
    },
    model::graph::TemplateKey,
    Error, Result,
};
use core::cell::Cell;

/// One of the charged prepare slots of an Instance. An owner advances the
/// generation when it grants that storage again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingSlot {
    owner: u64,
    index: u8,
    generation: u64,
}

impl BindingSlot {
    pub fn new(owner: u64, index: u8, generation: u64) -> Result<Self> {
        if owner == 0 || index >= 2 || generation == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            owner,
            index,
            generation,
        })
    }

    pub fn owner(self) -> u64 {
        self.owner
    }

    pub fn index(self) -> u8 {
        self.index
    }

    pub fn generation(self) -> u64 {
        self.generation
    }
}

/// The complete retained capability of an execution owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingGeneration(ObjectId);

impl BindingGeneration {
    /// Retain the actual owner's complete generation-checked capability.
    pub fn from_object(object: ObjectId) -> Result<Self> {
        if object.generation == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self(object))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingDomain {
    pub instance: BindingGeneration,
    pub space: BindingGeneration,
    pub context: BindingGeneration,
    pub channel: BindingGeneration,
    slot_owner: u64,
}

impl BindingDomain {
    /// `slot_owner` is the activation that charged the slots. Use the same
    /// owner value for the matching `BindingSlots`.
    pub fn new(
        slot_owner: u64,
        instance: BindingGeneration,
        space: BindingGeneration,
        context: BindingGeneration,
        channel: BindingGeneration,
    ) -> Result<Self> {
        if slot_owner == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            instance,
            space,
            context,
            channel,
            slot_owner,
        })
    }
}

/// Exact Mapping ranges in patch-port order.
#[derive(Clone, Copy)]
pub enum BindingOperands<'a> {
    /// The fixed rows, metadata destination and readback ports can move with
    /// a cache entry. Absent ports are skipped without changing their order.
    Inline([Option<MappedRange<'a>>; 3]),
    /// Variable-size lists remain borrowed from their retained owner.
    Borrowed(&'a [MappedRange<'a>]),
}

impl<'a> BindingOperands<'a> {
    fn iter(&self) -> impl Iterator<Item = MappedRange<'a>> + '_ {
        let (inline, borrowed): (&[_], &[_]) = match self {
            Self::Inline(ports) => (ports, &[]),
            Self::Borrowed(ports) => (&[], ports),
        };
        inline.iter().flatten().chain(borrowed).copied()
    }
}

/// The exact Mapping ranges used for the template's address operands and
/// the domain that can interpret those addresses.
#[derive(Clone, Copy)]
pub struct BindingKey<'a> {
    pub domain: BindingDomain,
    pub operands: BindingOperands<'a>,
}

impl PartialEq for BindingKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        let mut other_ports = other.operands.iter();
        self.domain == other.domain
            && self
                .operands
                .iter()
                .all(|a| other_ports.next().is_some_and(|b| same_operand(a, b)))
            && other_ports.next().is_none()
    }
}
impl Eq for BindingKey<'_> {}

fn same_operand(a: MappedRange<'_>, b: MappedRange<'_>) -> bool {
    a.address() == b.address()
        && a.bytes() == b.bytes()
        && a.more().len() == b.more().len()
        && a.mappings()
            .zip(b.mappings())
            .all(|(x, y)| MappingIdentity::of(x) == MappingIdentity::of(y))
}

/// Private dependency or timing ranges in a charged preparation slot.
#[derive(Clone, Copy)]
pub enum SlotExtras<'a> {
    /// Fixed layouts carry their optional range without borrowing a separate list.
    Inline(Option<MappedRange<'a>>),
    /// Layouts with multiple regions can retain their original owner's list.
    Borrowed(&'a [MappedRange<'a>]),
}

impl<'a> SlotExtras<'a> {
    fn as_slice(&self) -> &[MappedRange<'a>] {
        match self {
            Self::Inline(range) => range.as_slice(),
            Self::Borrowed(ranges) => ranges,
        }
    }
}

/// Small writable regions separately reserved for each known preparation.
/// Descriptor source lives in an independent CPU-written staging range.
/// Optional private dependency flags and timing reports share the same slot.
#[derive(Clone, Copy)]
pub struct SlotStorage<'a> {
    pub rows: MappedRange<'a>,
    pub descriptor_source: MappedRange<'a>,
    pub descriptors: MappedRange<'a>,
    pub push: MappedRange<'a>,
    pub readback: MappedRange<'a>,
    pub signal: MappedRange<'a>,
    pub extra: SlotExtras<'a>,
}

impl<'a> SlotStorage<'a> {
    fn ranges(&self) -> impl Iterator<Item = MappedRange<'a>> + '_ {
        [
            self.rows,
            self.descriptor_source,
            self.descriptors,
            self.push,
            self.readback,
            self.signal,
        ]
        .into_iter()
        .chain(self.extra.as_slice().iter().copied())
    }

    fn validate(self) -> Result<()> {
        if self.descriptors.address() & 255 != 0
            || self.push.address() & 3 != 0
            || self.signal.bytes() != 4
            || self.signal.address() & 3 != 0
        {
            return Err(Error::Invalid);
        }
        for (index, area) in self.ranges().enumerate() {
            if area.head(area.bytes()).is_err()
                || self.ranges().take(index).any(|other| area.overlaps(other))
            {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }

    fn data_ports(self) -> [MappedRange<'a>; 2] {
        [self.rows, self.readback]
    }

    fn port_offset(data: MappedRange<'_>, range: MappedRange<'_>) -> Option<u64> {
        let offset = range.address().checked_sub(data.address())?;
        data.sub(offset, range.bytes())
            .ok()?
            .same_bytes(range)
            .then_some(offset)
    }

    fn same_ranges(self, other: SlotStorage<'_>) -> bool {
        self.extra.as_slice().len() == other.extra.as_slice().len()
            && self
                .ranges()
                .zip(other.ranges())
                .all(|(a, b)| a.same_bytes(b))
    }
}

struct SlotCell<'a> {
    storage: SlotStorage<'a>,
    held: Cell<bool>,
}

impl<'a> SlotCell<'a> {
    fn new(storage: SlotStorage<'a>) -> Self {
        Self {
            storage,
            held: Cell::new(false),
        }
    }
}

/// One Instance's existing charged staging. With one admitted slot, the
/// same interface runs serially. Reserving it changes only slot metadata.
pub struct BindingSlots<'a> {
    owner: u64,
    first: SlotCell<'a>,
    second: Option<SlotCell<'a>>,
}

impl<'a> BindingSlots<'a> {
    pub fn new(
        owner: u64,
        first: SlotStorage<'a>,
        second: Option<SlotStorage<'a>>,
    ) -> Result<Self> {
        if owner == 0 {
            return Err(Error::Invalid);
        }
        first.validate()?;
        if let Some(second) = second {
            second.validate()?;
            if first
                .ranges()
                .any(|a| second.ranges().any(|b| a.overlaps(b)))
            {
                return Err(Error::Invalid);
            }
        }
        Ok(Self {
            owner,
            first: SlotCell::new(first),
            second: second.map(SlotCell::new),
        })
    }

    pub fn reserve(&self) -> Result<Option<SlotLease<'_, 'a>>> {
        for (index, slot) in core::iter::once(&self.first)
            .chain(&self.second)
            .enumerate()
        {
            if slot.held.get() {
                continue;
            }
            let identity = BindingSlot::new(self.owner, index as u8, next_id()?)?;
            slot.held.set(true);
            return Ok(Some(SlotLease { slot, identity }));
        }
        Ok(None)
    }
}

/// Unique ownership of the writable slot. PreparedStep and StepTicket hold
/// this value with their other owners for every accepted reader and writer.
#[must_use]
pub struct SlotLease<'s, 'a> {
    slot: &'s SlotCell<'a>,
    identity: BindingSlot,
}

impl<'a> SlotLease<'_, 'a> {
    pub fn identity(&self) -> BindingSlot {
        self.identity
    }

    pub fn storage(&self) -> SlotStorage<'a> {
        self.slot.storage
    }
}

impl Drop for SlotLease<'_, '_> {
    fn drop(&mut self) {
        self.slot.held.set(false);
    }
}

/// A handle to an installed Image template. A recycled cache entry gets a
/// new identity even when the shape key is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramRef(u64);

pub struct InstalledProgram<'a> {
    reference: ProgramRef,
    template: ProgramTemplate<'a>,
    recorded_for: BindingKey<'a>,
    recorded_slot: SlotStorage<'a>,
}

impl<'a> InstalledProgram<'a> {
    fn binding_matches(
        &self,
        key: BindingKey<'_>,
        areas: SlotStorage<'a>,
        relocated: bool,
    ) -> bool {
        if !relocated {
            return self.recorded_for == key;
        }
        let mut actual = key.operands.iter();
        key.domain == self.recorded_for.domain
            && self.recorded_for.operands.iter().all(|original| {
                self.in_slot(original, areas)
                    .zip(actual.next())
                    .is_some_and(|(wanted, actual)| same_operand(wanted, actual))
            })
            && actual.next().is_none()
    }

    fn in_slot(&self, range: MappedRange<'a>, areas: SlotStorage<'a>) -> Option<MappedRange<'a>> {
        for (from, to) in self
            .recorded_slot
            .data_ports()
            .into_iter()
            .zip(areas.data_ports())
        {
            if let Some(offset) = SlotStorage::port_offset(from, range) {
                return to.sub(offset, range.bytes()).ok();
            }
        }
        Some(range)
    }

    fn copy_range(range: MappedRange<'_>, address: u64, bytes: u32) -> Option<MappedRange<'_>> {
        let offset = address.checked_sub(range.address())?;
        range.sub(offset, u64::from(bytes)).ok()
    }

    fn validate_copies(
        &self,
        areas: SlotStorage<'a>,
        relocated: bool,
        copies: &[CopyOperands],
    ) -> Result<()> {
        let recorded_copies = self.template.recorded_copies();
        if recorded_copies.len() != copies.len() {
            return Err(Error::Invalid);
        }
        let original = self.recorded_slot;
        let port = |address: u64, bytes: u32| {
            let range = self
                .recorded_for
                .operands
                .iter()
                .find(|&range| Self::copy_range(range, address, bytes).is_some())?;
            if relocated {
                self.in_slot(range, areas)
            } else {
                Some(range)
            }
        };
        let private = [
            areas.descriptor_source,
            areas.descriptors,
            areas.push,
            areas.signal,
        ];
        let touches_private = |range: MappedRange<'_>| {
            private
                .iter()
                .chain(areas.extra.as_slice())
                .any(|&other| range.overlaps(other))
                || (relocated && original.ranges().any(|other| range.overlaps(other)))
        };
        for (original, copy) in recorded_copies.zip(copies) {
            let original = original.map_err(|_| Error::Invalid)?;
            let src = port(original.source, original.bytes)
                .and_then(|range| Self::copy_range(range, copy.source, copy.bytes))
                .ok_or(Error::Invalid)?;
            let dst = port(original.destination, original.bytes)
                .and_then(|range| Self::copy_range(range, copy.destination, copy.bytes))
                .ok_or(Error::Invalid)?;
            if src.overlaps(dst) || touches_private(src) || touches_private(dst) {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
}

/// Entries are supplied by the owner. Template bytes and their retained
/// Mapping owners remain outside this metadata array.
pub struct ProgramCache<'a, 'slots> {
    entries: &'slots mut [Option<InstalledProgram<'a>>],
}

impl<'a, 'slots> ProgramCache<'a, 'slots> {
    pub fn new(entries: &'slots mut [Option<InstalledProgram<'a>>]) -> Self {
        Self { entries }
    }

    /// Install into the caller's stable entries. Any refusal returns the same
    /// retained template for retry or retirement and leaves the cache intact.
    /// # Safety
    /// The key, slot and Mapping ranges are the recorder's original operands.
    /// Their owners and the template's private buffers stay live through use.
    pub unsafe fn try_install(
        &mut self,
        key: TemplateKey,
        template: ProgramTemplate<'a>,
        recorded_for: BindingKey<'a>,
        recorded_slot: SlotStorage<'a>,
    ) -> core::result::Result<ProgramRef, (Error, ProgramTemplate<'a>)> {
        let validated = (|| {
            if key != template.key() || key.image.generation == 0 {
                return Err(Error::Invalid);
            }
            if self
                .entries
                .iter()
                .flatten()
                .any(|p| p.template.key() == key)
            {
                return Err(Error::State);
            }
            let empty = self
                .entries
                .iter()
                .position(Option::is_none)
                .ok_or(Error::Capacity)?;
            recorded_slot.validate()?;
            Ok((empty, ProgramRef(next_id()?)))
        })();
        let (empty, reference) = match validated {
            Ok(ready) => ready,
            Err(error) => return Err((error, template)),
        };
        self.entries[empty] = Some(InstalledProgram {
            reference,
            template,
            recorded_for,
            recorded_slot,
        });
        Ok(reference)
    }

    pub fn remove(&mut self, program: ProgramRef) -> Result<ProgramTemplate<'a>> {
        let entry = self
            .entries
            .iter_mut()
            .find(|p| p.as_ref().is_some_and(|p| p.reference == program))
            .ok_or(Error::Stale)?;
        Ok(entry.take().unwrap().template)
    }
}

/// Read-only binding access to an owner's stable Program entries. A bound
/// Program borrows the entry itself, so this view can be recreated on each
/// owner pass without taking a mutable borrow through a live Flight.
#[derive(Clone, Copy)]
pub struct ProgramCacheView<'a, 'slots> {
    entries: &'slots [Option<InstalledProgram<'a>>],
}

impl<'a, 'slots> ProgramCacheView<'a, 'slots> {
    pub fn new(entries: &'slots [Option<InstalledProgram<'a>>]) -> Self {
        Self { entries }
    }

    /// Bind a template with CopySlot values and no changing CB0 fields.
    /// # Safety
    /// As for `bind_with_arguments`.
    pub unsafe fn bind<'s, 'd>(
        self,
        program: ProgramRef,
        key: BindingKey<'_>,
        slot: SlotLease<'s, 'a>,
        storage: Storage<'d>,
        copies: &[CopyOperands],
    ) -> Result<BoundProgram<'s, 'a, 'd>>
    where
        'slots: 's,
    {
        self.bind_with_arguments(program, key, slot, storage, copies, &[])
    }

    /// Materialize the template in its original slot or in an independently
    /// charged slot supported by its relocation manifest. The key names the
    /// domain and this slot's actual ports. A slot-local rows
    /// or readback port must have the recorded offset in the acquired slot.
    /// # Safety
    /// Storage's CPU aliases are the actual exclusive views of these mapped
    /// regions. The template's private CPU buffers are independent of every
    /// writable slot and device QMD. A patched address still names a retained
    /// Mapping with the original parameter's access rights. For relocation,
    /// all slot-local addresses in model arguments and data copies have
    /// declared patches. Remaining operands are stable in this binding domain.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_with_arguments<'s, 'd>(
        self,
        program: ProgramRef,
        key: BindingKey<'_>,
        slot: SlotLease<'s, 'a>,
        mut storage: Storage<'d>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<BoundProgram<'s, 'a, 'd>>
    where
        'slots: 's,
    {
        let record = self
            .entries
            .iter()
            .flatten()
            .find(|p| p.reference == program)
            .ok_or(Error::Stale)?;
        if slot.identity().owner() != key.domain.slot_owner {
            return Err(Error::Stale);
        }
        let areas = slot.storage();
        let relocated = !areas.same_ranges(record.recorded_slot);
        if !record.binding_matches(key, areas, relocated) {
            return Err(Error::Stale);
        }
        if relocated {
            if areas
                .ranges()
                .any(|new| record.recorded_slot.ranges().any(|old| new.overlaps(old)))
            {
                return Err(Error::Invalid);
            }
        }
        if !areas.descriptors.same_bytes(storage.descriptors)
            || !storage
                .descriptor_source
                .is_some_and(|s| areas.descriptor_source.same_bytes(s))
            || !areas.push.same_bytes(storage.push)
            || !areas.signal.same_bytes(storage.signal)
            || storage.timing.is_some_and(|t| {
                !areas
                    .extra
                    .as_slice()
                    .iter()
                    .any(|a| a.same_bytes(t.range()))
            })
        {
            return Err(Error::Invalid);
        }
        record.validate_copies(areas, relocated, copies)?;

        let recording = if relocated {
            record
                .template
                .prepare_relocated(&mut storage, copies, arguments)
        } else {
            record
                .template
                .prepare_fixed_with_arguments(&mut storage, copies, arguments)
        }
        .map_err(|_| Error::Invalid)?;
        let bindings = slot.identity().generation();
        Ok(BoundProgram {
            record,
            slot,
            storage,
            recording,
            relocated,
            key: Key {
                program: program.0,
                segment: 0,
                bindings,
            },
        })
    }
}

/// Materialized bytes and their unique slot. This borrows the installed
/// template throughout the next actual Flight.
#[must_use]
pub struct BoundProgram<'s, 'a, 'd> {
    record: &'s InstalledProgram<'a>,
    slot: SlotLease<'s, 'a>,
    storage: Storage<'d>,
    recording: Recording,
    relocated: bool,
    key: Key,
}

impl<'s, 'a, 'd> BoundProgram<'s, 'a, 'd> {
    pub fn key(&self) -> Key {
        self.key
    }

    pub fn recording(&self) -> Recording {
        self.recording
    }

    pub fn slot(&self) -> BindingSlot {
        self.slot.identity()
    }

    /// Reuse the same drained command slot, updating only declared data.
    /// # Safety
    /// The original adapter has cleared this submission after actual drain.
    /// No other producer wrote the private CPU command or descriptor source.
    /// The current key and arguments meet the same owner and retained operand
    /// requirements as `ProgramCacheView::bind_with_arguments`.
    pub unsafe fn refresh(
        mut self,
        current: BindingKey<'_>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<Self> {
        let areas = self.slot.storage();
        if !self.record.binding_matches(current, areas, self.relocated) {
            return Err(Error::Stale);
        }
        self.record.validate_copies(areas, self.relocated, copies)?;
        let generation = next_id()?;
        if self.relocated {
            self.record
                .template
                .refresh_relocated_slot(&mut self.storage, copies, arguments)
        } else {
            self.record
                .template
                .refresh_fixed_slot(&mut self.storage, copies, arguments)
        }
        .map_err(|_| Error::Invalid)?;
        self.slot.identity.generation = generation;
        self.key.bindings = generation;
        Ok(self)
    }

    /// # Safety
    /// The original GPU/CPU aliases and dependency ordering meet
    /// `Submission::new` for this binding. Keep the whole BoundProgram
    /// until the matching Step is drained and its submission cleared.
    pub unsafe fn submission(&self, mappings: &'d [&'d Mapping]) -> Result<Submission<'d>> {
        let original_data = self.record.recorded_slot.data_ports();
        let operands = self.record.recorded_for.operands.iter().filter(|&range| {
            !self.relocated
                || original_data
                    .iter()
                    .all(|&data| SlotStorage::port_offset(data, range).is_none())
        });
        if self.recording.kernels == 0 && self.recording.packets == 0
            || !self
                .slot
                .storage()
                .ranges()
                .chain(operands)
                .all(|r| r.is_retained_by(mappings))
        {
            return Err(Error::Invalid);
        }
        let words = u32::try_from(self.recording.words).map_err(|_| Error::Capacity)?;
        let mut submission = Submission::new(
            self.key,
            self.storage.push.address(),
            words,
            self.storage.signal_cpu,
            self.storage.value,
            mappings,
        )?;
        if let Some(timing) = self.storage.timing {
            submission = submission.with_timing(timing)?;
        }
        Ok(submission)
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
