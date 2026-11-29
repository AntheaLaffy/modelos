// SPDX-License-Identifier: MIT
//! Ownership of a sealed Program across post, poll and state publication.
use crate::{
    gpu::{
        execution::{GpuDevice, Key, Submission},
        page_tables::Mapping,
        program::{CopyOperands, ProgramTemplate, Recording, Storage},
    },
    memory::{
        state::transfer::{MappedRange, MappingIdentity},
        ObjectId,
    },
    model::graph::TemplateKey,
    step::{Node, Status, Step},
    Device, Error, Result, Work,
};
use core::{
    cell::Cell,
    mem::ManuallyDrop,
    sync::atomic::{AtomicU64, Ordering},
};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BindingIdentity {
    Scoped { id: u64, generation: u64 },
    Object(ObjectId),
}

/// Owner generations are scoped by the identities of their live objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingGeneration(BindingIdentity);

impl BindingGeneration {
    /// Retain an existing owner-issued identity and generation pair.
    pub fn new(id: u64, generation: u64) -> Result<Self> {
        if id == 0 || generation == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self(BindingIdentity::Scoped { id, generation }))
    }

    /// Retain the actual owner's complete generation-checked capability.
    pub fn from_object(object: ObjectId) -> Result<Self> {
        if object.generation == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self(BindingIdentity::Object(object)))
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
            && self.operands.iter().all(|a| {
                other_ports.next().is_some_and(|b| {
                    a.address() == b.address()
                        && a.bytes() == b.bytes()
                        && a.more().len() == b.more().len()
                        && a.mappings()
                            .zip(b.mappings())
                            .all(|(x, y)| MappingIdentity::of(x) == MappingIdentity::of(y))
                })
            })
            && other_ports.next().is_none()
    }
}
impl Eq for BindingKey<'_> {}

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

    pub fn bytes(self) -> u64 {
        // Each range is bounded by the GPU address space and was charged
        // by the caller. This is metadata for the existing resource plan.
        self.ranges()
            .fold(0, |total, area| total.saturating_add(area.bytes()))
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
    slots: [Option<SlotCell<'a>>; 2],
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
            slots: [Some(SlotCell::new(first)), second.map(SlotCell::new)],
        })
    }

    pub fn reserve(&self) -> Result<Option<SlotLease<'_, 'a>>> {
        for (index, slot) in self.slots.iter().enumerate() {
            let Some(slot) = slot else { continue };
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

impl InstalledProgram<'_> {
    fn copy_range(range: MappedRange<'_>, address: u64, bytes: u32) -> Option<MappedRange<'_>> {
        let offset = address.checked_sub(range.address())?;
        range.sub(offset, u64::from(bytes)).ok()
    }

    fn validate_copies(
        &self,
        areas: SlotStorage<'_>,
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
                for (from, to) in original.data_ports().into_iter().zip(areas.data_ports()) {
                    if let Some(offset) = SlotStorage::port_offset(from, range) {
                        return to.sub(offset, range.bytes()).ok();
                    }
                }
            }
            Some(range)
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

    /// # Safety
    /// `recorded_for` names the exact actual mappings and object generations
    /// that the recorder used. `recorded_slot` is its original writable
    /// placement. These owners and the template's private CPU
    /// buffers stay retained through every use.
    pub unsafe fn install(
        &mut self,
        key: TemplateKey,
        template: ProgramTemplate<'a>,
        recorded_for: BindingKey<'a>,
        recorded_slot: SlotStorage<'a>,
    ) -> Result<ProgramRef> {
        self.try_install(key, template, recorded_for, recorded_slot)
            .map_err(|(error, _)| error)
    }

    /// Install into the caller's stable entries. Any refusal returns the same
    /// retained template for retry or retirement and leaves the cache intact.
    /// # Safety
    /// As for `install`.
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
            if self.find(key).is_some() {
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

    pub fn find(&self, key: TemplateKey) -> Option<ProgramRef> {
        self.view().find(key)
    }

    pub fn view(&self) -> ProgramCacheView<'a, '_> {
        ProgramCacheView::new(self.entries)
    }

    pub fn remove(&mut self, program: ProgramRef) -> Result<ProgramTemplate<'a>> {
        let entry = self
            .entries
            .iter_mut()
            .find(|p| p.as_ref().is_some_and(|p| p.reference == program))
            .ok_or(Error::Stale)?;
        Ok(entry.take().unwrap().template)
    }

    /// Bind a template with CopySlot values and no changing CB0 fields.
    /// # Safety
    /// As for `bind_with_arguments`.
    pub unsafe fn bind<'s, 'd>(
        &'s self,
        program: ProgramRef,
        key: BindingKey<'_>,
        slot: SlotLease<'s, 'a>,
        storage: Storage<'d>,
        copies: &[CopyOperands],
    ) -> Result<BoundProgram<'s, 'a, 'd>> {
        self.bind_with_arguments(program, key, slot, storage, copies, &[])
    }

    /// Bind while this cache keeps its entries exclusively borrowed.
    /// # Safety
    /// As for `ProgramCacheView::bind_with_arguments`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_with_arguments<'s, 'd>(
        &'s self,
        program: ProgramRef,
        key: BindingKey<'_>,
        slot: SlotLease<'s, 'a>,
        storage: Storage<'d>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<BoundProgram<'s, 'a, 'd>> {
        self.view()
            .bind_with_arguments(program, key, slot, storage, copies, arguments)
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

    pub fn find(self, key: TemplateKey) -> Option<ProgramRef> {
        self.entries
            .iter()
            .flatten()
            .find(|p| p.template.key() == key)
            .map(|p| p.reference)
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
    /// charged slot supported by its relocation manifest. The original key
    /// still identifies the domain and recorded CopySlot ports. A slot-local
    /// rows or readback port resolves at the same offset in the acquired slot.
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
        if record.recorded_for != key || slot.identity().owner() != key.domain.slot_owner {
            return Err(Error::Stale);
        }
        let areas = slot.storage();
        let relocated = !areas.same_ranges(record.recorded_slot);
        if relocated {
            if !record.template.is_relocatable() {
                return Err(Error::Stale);
            }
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
            || storage
                .timing
                .is_some_and(|t| {
                    !areas.extra.as_slice().iter().any(|a| a.same_bytes(t.range()))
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
    /// requirements as `ProgramCache::bind_with_arguments`.
    pub unsafe fn refresh(
        mut self,
        current: BindingKey<'_>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<Self> {
        if self.record.recorded_for != current {
            return Err(Error::Stale);
        }
        self.record
            .validate_copies(self.slot.storage(), self.relocated, copies)?;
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
        let operands = self
            .record
            .recorded_for
            .operands
            .iter()
            .filter(|&range| {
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

    /// Seal the recorded dependency list with exactly one registered compute
    /// submission. Separately declared GPU dependencies must be copy-only.
    /// # Safety
    /// `gpu_ports` corresponds to the actual launch device table, including
    /// wrappers that preserve the underlying GPU submission key and role.
    /// `resources` and `output` meet the `PreparedStep::new` owner contract.
    pub unsafe fn prepare_step<R, const N: usize>(
        self,
        id: StepId,
        nodes: &[Node<'d>],
        batch: &'d [Work],
        gpu_ports: &[Option<&GpuDevice<'_, '_>>],
        deps: StepDeps<'d, R>,
    ) -> core::result::Result<PreparedStep<'d, (Self, R), N>, (Error, StepId, Self, StepDeps<'d, R>)>
    {
        let validated = (|| {
            let mut compute = false;
            for node in nodes {
                if let crate::step::Op::Gpu {
                    program,
                    segment,
                    bindings,
                } = node.op
                {
                    let key = Key {
                        program,
                        segment,
                        bindings,
                    };
                    let role = gpu_ports
                        .get(node.device)
                        .and_then(|device| *device)
                        .and_then(|device| device.requires_compute(key))
                        .ok_or(Error::Stale)?;
                    if role {
                        if compute || key != self.key {
                            return Err(Error::Invalid);
                        }
                        compute = true;
                    }
                }
            }
            if !compute {
                return Err(Error::Invalid);
            }
            Step::new(id.0, nodes, batch)
        })();
        match validated {
            Ok(step) => Ok(PreparedStep {
                step,
                slot: self.slot.identity(),
                deps: StepDeps {
                    resources: (self, deps.resources),
                    output: deps.output,
                },
            }),
            Err(error) => Err((error, id, self, deps)),
        }
    }
}

/// A fixed runtime Program Step. The complete dense Program is one GPU
/// node, including its recorded copies; its retained slot lives in the value.
pub type PreparedProgramStep<'a> = PreparedStep<'a, (BoundProgram<'a, 'a, 'a>, ()), 1>;

/// The same fixed runtime Program after its actual device accepted work.
pub type ProgramStepTicket<'a> = StepTicket<'a, (BoundProgram<'a, 'a, 'a>, ()), 1>;

fn next_id() -> Result<u64> {
    next_id_after(0)
}

fn next_id_after(floor: u64) -> Result<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let minimum = floor.checked_add(1).ok_or(Error::Capacity)?;
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
        next.max(minimum).checked_add(1)
    })
    .map(|next| next.max(minimum))
    .map_err(|_| Error::Capacity)
}

/// A serial reserved before claiming the Step's state writers. Sealing
/// consumes the serial so two prepared Steps cannot share it.
pub struct StepId(u64);

impl StepId {
    pub fn reserve() -> Result<Self> {
        Self::reserve_after(0)
    }

    /// Reserve a unique Step serial after the owner's last activation,
    /// placement or execution serial. Use this same value for state writers.
    pub fn reserve_after(floor: u64) -> Result<Self> {
        next_id_after(floor).map(Self)
    }

    pub fn get(&self) -> u64 {
        self.0
    }
}

/// Reads the Step's retained readback in the original model's output ABI.
/// A row may have consumed input without producing an output token.
pub trait StepOutput {
    fn token(&self, row: usize) -> Option<u32>;
}

/// Resource ownership supplied by the binder. Includes every slot, mapping,
/// writer and staging pin a posted Op can use.
pub struct StepDeps<'a, R> {
    pub resources: R,
    pub output: Option<&'a dyn StepOutput>,
}

/// Identifies the original adapters of one live execution binding. Keep
/// this value across owner passes, and use a new set when replacing the
/// Space/Context/Channel. Device wrappers may be reconstructed per pass.
pub struct StepDeviceSet(u64);

impl StepDeviceSet {
    pub fn new() -> Result<Self> {
        next_id().map(Self)
    }
}

/// Sealed once over immutable Work and a complete dependency list.
#[must_use]
pub struct PreparedStep<'a, R, const N: usize = { crate::step::ROUND_NODES }> {
    step: Step<'a, N>,
    slot: BindingSlot,
    deps: StepDeps<'a, R>,
}

impl<'a, R, const N: usize> PreparedStep<'a, R, N> {
    /// # Safety
    /// The binder retains the exact initialized operands and outputs in
    /// `deps.resources`, including allocations named by borrowed or raw
    /// node metadata. Those owners must pin their storage independently of
    /// this value's lifetime when ownership is uncertain. `output` may read
    /// only this Step's actual completed readback, in batch order. State writes
    /// must use the same Work and consumed tokens, affect only the reserved
    /// state described by their writer, and fence every required promotion.
    pub unsafe fn new(
        id: StepId,
        slot: BindingSlot,
        nodes: &[Node<'a>],
        batch: &'a [Work],
        deps: StepDeps<'a, R>,
    ) -> Result<Self> {
        if nodes.is_empty() {
            return Err(Error::Invalid);
        }
        Ok(Self {
            step: Step::new(id.0, nodes, batch)?,
            slot,
            deps,
        })
    }

    pub fn id(&self) -> u64 {
        self.step.id()
    }

    pub fn slot(&self) -> BindingSlot {
        self.slot
    }

    /// Cancel a preparation that has never been accepted. The returned
    /// receipt only proves that its resources were never given to a device.
    pub fn withdraw(mut self) -> WithdrawnStep<'a, R, N> {
        self.step.cancel();
        WithdrawnStep(self)
    }

    /// # Safety
    /// The set names these actual, exclusively held adapters in device-index
    /// order. Their queues contain no unrelated flight. They honor the Device
    /// fence contract including after cancel and error.
    pub unsafe fn launch(
        mut self,
        set: &StepDeviceSet,
        devices: &mut [&mut dyn Device],
    ) -> LaunchOutcome<'a, R, N> {
        let posted = self.step.post_ready(devices);
        match posted {
            Ok(0) => LaunchOutcome::Busy(self),
            Err(error) if self.step.status() != Status::Quarantined => {
                LaunchOutcome::Rejected(error, self)
            }
            Ok(_) | Err(_) => {
                let uncertain = posted.is_err();
                let ticket = StepTicket {
                    flight: ManuallyDrop::new(self),
                    device_set: set.0,
                    device_count: devices.len(),
                    busy_ns: 0,
                };
                if uncertain {
                    LaunchOutcome::Quarantined(ticket)
                } else {
                    LaunchOutcome::Accepted(ticket)
                }
            }
        }
    }
}

#[must_use]
pub struct WithdrawnStep<'a, R, const N: usize>(PreparedStep<'a, R, N>);

impl<R, const N: usize> WithdrawnStep<'_, R, N> {
    pub fn proof(&self) -> DrainedProof<'_> {
        DrainedProof {
            id: self.0.step.id(),
            batch: self.0.step.batch(),
            status: Status::Cancelled,
            accepted: false,
        }
    }

    pub fn retire(self) -> R {
        self.0.deps.resources
    }
}

#[must_use]
pub enum LaunchOutcome<'a, R, const N: usize> {
    Busy(PreparedStep<'a, R, N>),
    Rejected(Error, PreparedStep<'a, R, N>),
    Accepted(StepTicket<'a, R, N>),
    Quarantined(StepTicket<'a, R, N>),
}

/// Owns the same preparation after the first accepted Op. The owner
/// reborrows its device adapters on each pass while this ticket retains the
/// accepted storage and the set identity.
#[must_use]
pub struct StepTicket<'a, R, const N: usize = { crate::step::ROUND_NODES }> {
    flight: ManuallyDrop<PreparedStep<'a, R, N>>,
    device_set: u64,
    device_count: usize,
    busy_ns: u64,
}

impl<R, const N: usize> StepTicket<'_, R, N> {
    pub fn id(&self) -> u64 {
        self.flight.id()
    }

    pub fn slot(&self) -> BindingSlot {
        self.flight.slot()
    }

    /// Sum of the busy time reported by this Step's collected completions.
    pub fn device_busy_ns(&self) -> u64 {
        self.busy_ns
    }

    pub fn cancel(&mut self) {
        if !self.flight.step.is_drained() {
            self.flight.step.cancel();
        }
    }

    /// # Safety
    /// These are the same underlying adapters, in the same index order,
    /// that accepted the Step. The set has remained exclusive to their
    /// original queues; the caller collects no completions outside this poll.
    pub unsafe fn poll(
        &mut self,
        set: &StepDeviceSet,
        devices: &mut [&mut dyn Device],
    ) -> Result<StepProgress<'_>> {
        if set.0 != self.device_set || devices.len() != self.device_count {
            return Err(Error::Stale);
        }
        let flight = &mut *self.flight;
        if !flight.step.is_drained() {
            flight.step.post_ready(devices)?;
            for (index, device) in devices.iter_mut().enumerate() {
                let collected = device.poll().and_then(|completion| match completion {
                    Some(completion) => {
                        let elapsed = completion.busy_ns;
                        flight.step.complete(index, completion)?;
                        self.busy_ns = self.busy_ns.saturating_add(elapsed);
                        Ok(())
                    }
                    None => Ok(()),
                });
                if collected.is_err() {
                    flight.step.quarantine();
                    return Err(Error::Quarantined);
                }
            }
        }
        let status = flight.step.status();
        Ok(match status {
            Status::Complete => StepProgress::Complete(CompletedStep {
                id: flight.step.id(),
                batch: flight.step.batch(),
                output: flight.deps.output,
            }),
            Status::Cancelled | Status::Failed(_) => StepProgress::Drained(DrainedProof {
                id: flight.step.id(),
                batch: flight.step.batch(),
                status,
                accepted: true,
            }),
            _ => StepProgress::Pending,
        })
    }

    /// Return the retained owners after collection proves no accepted users
    /// remain. An early attempt returns the same ticket.
    pub fn retire(self) -> core::result::Result<R, Self> {
        if !self.flight.step.is_drained() {
            return Err(self);
        }
        let mut ticket = ManuallyDrop::new(self);
        Ok(unsafe { ManuallyDrop::take(&mut ticket.flight) }
            .deps
            .resources)
    }
}

impl<R, const N: usize> Drop for StepTicket<'_, R, N> {
    fn drop(&mut self) {
        if self.flight.step.is_drained() {
            // An abandoned unknown flight retains its owners. Returning its
            // pins here could recycle memory still named by the device.
            unsafe { ManuallyDrop::drop(&mut self.flight) };
        }
    }
}

pub enum StepProgress<'a> {
    Pending,
    Complete(CompletedStep<'a>),
    Drained(DrainedProof<'a>),
}

/// A successful Step over this exact batch, collected from its bound device
/// table. Holding the proof keeps the output and its owners borrowed.
pub struct CompletedStep<'a> {
    id: u64,
    batch: &'a [Work],
    output: Option<&'a dyn StepOutput>,
}

impl CompletedStep<'_> {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn batch(&self) -> &[Work] {
        self.batch
    }

    pub fn token(&self, row: usize) -> Option<u32> {
        self.batch.get(row)?;
        self.output?.token(row)
    }
}

impl super::runtime::DrainedStep for CompletedStep<'_> {
    fn step_id(&self) -> u64 {
        self.id
    }

    fn batch(&self) -> &[Work] {
        self.batch
    }

    fn is_drained(&self) -> bool {
        true
    }

    fn status(&self) -> Status {
        Status::Complete
    }
}

/// The failed or withdrawn Step has no outstanding device ownership.
/// Drain does not prove restoration of state the Step could have changed.
pub struct DrainedProof<'a> {
    id: u64,
    batch: &'a [Work],
    status: Status,
    accepted: bool,
}

impl DrainedProof<'_> {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn batch(&self) -> &[Work] {
        self.batch
    }

    pub fn status(&self) -> Status {
        self.status
    }

    pub fn was_accepted(&self) -> bool {
        self.accepted
    }
}

impl super::runtime::DrainedStep for DrainedProof<'_> {
    fn step_id(&self) -> u64 {
        self.id
    }

    fn batch(&self) -> &[Work] {
        self.batch
    }

    fn is_drained(&self) -> bool {
        true
    }

    fn status(&self) -> Status {
        self.status
    }
}

#[cfg(test)]
#[path = "../../tests/support/gpu_program.rs"]
mod test_support;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::{Completion, Op, Posted, Ticket};
    use alloc::rc::Rc;
    use core::cell::Cell;

    struct Queue<'a> {
        ready: &'a Cell<bool>,
        accepts: usize,
        busy_first: bool,
        unknown: bool,
        ticket: Option<Ticket>,
    }

    impl Device for Queue<'_> {
        fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
            if core::mem::take(&mut self.busy_first) {
                return Ok(Posted::Busy);
            }
            assert!(self.ticket.replace(ticket).is_none());
            self.accepts += 1;
            Ok(Posted::Accepted)
        }

        fn poll(&mut self) -> Result<Option<Completion>> {
            if self.unknown {
                return Err(Error::Engine);
            }
            Ok(self.ready.get().then(|| Completion {
                ticket: self.ticket.take().unwrap(),
                result: Ok(()),
                busy_ns: 41,
            }))
        }
    }

    fn prepare<R>(id: StepId, slot: BindingSlot, resources: R) -> PreparedStep<'static, R, 1> {
        let node = Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 0,
                bindings: 0,
            },
            after: &[],
        };
        unsafe {
            PreparedStep::new(
                id,
                slot,
                &[node],
                &[],
                StepDeps {
                    resources,
                    output: None,
                },
            )
            .unwrap()
        }
    }

    #[test]
    fn busy_preserves_preparation_and_cancel_waits_for_exact_ticket() {
        let ready = Cell::new(false);
        let mut queue = Queue {
            ready: &ready,
            accepts: 0,
            busy_first: true,
            unknown: false,
            ticket: None,
        };
        let set = StepDeviceSet::new().unwrap();
        let mut devices: [&mut dyn Device; 1] = [&mut queue];
        let held = Rc::new(());
        let mut memory = super::test_support::Owner::new();
        let mapping = memory.map_in(crate::memory::Tier::Ram, 0x500000000, 32768);
        let slots = BindingSlots::new(1, areas(&mapping), None).unwrap();
        let slot = slots.reserve().unwrap().unwrap();
        let floor = 1024;
        let serial = StepId::reserve_after(floor).unwrap();
        let id = serial.get();
        assert!(id > floor);
        assert!(StepId::reserve_after(floor).unwrap().get() > id);
        assert!(matches!(StepId::reserve_after(u64::MAX), Err(Error::Capacity)));
        let prepared = prepare(serial, slot.identity(), (slot, Rc::clone(&held)));
        let prepared = match unsafe { prepared.launch(&set, &mut devices) } {
            LaunchOutcome::Busy(prepared) => prepared,
            _ => panic!("Busy must return the preparation"),
        };
        assert_eq!(prepared.id(), id);
        assert!(slots.reserve().unwrap().is_none());
        let mut flight = match unsafe { prepared.launch(&set, &mut devices) } {
            LaunchOutcome::Accepted(flight) => flight,
            _ => panic!("the same Program should accept on retry"),
        };
        let next = BindingSlot::new(1, 1, 1).unwrap();
        assert_ne!(next, flight.slot());
        assert!(matches!(
            unsafe { flight.poll(&set, &mut devices) }.unwrap(),
            StepProgress::Pending
        ));
        assert_eq!(flight.device_busy_ns(), 0);
        flight.cancel();
        assert!(matches!(
            unsafe { flight.poll(&set, &mut devices) }.unwrap(),
            StepProgress::Pending
        ));
        assert_eq!(Rc::strong_count(&held), 2);
        ready.set(true);
        let stale_set = StepDeviceSet::new().unwrap();
        assert!(matches!(
            unsafe { flight.poll(&stale_set, &mut devices) },
            Err(Error::Stale)
        ));
        let mut devices: [&mut dyn Device; 1] = [&mut queue];
        match unsafe { flight.poll(&set, &mut devices) }.unwrap() {
            StepProgress::Drained(proof) => {
                assert_eq!(proof.id(), id);
                assert_eq!(proof.status(), Status::Cancelled);
                assert!(proof.was_accepted());
                let legacy: &dyn super::super::runtime::DrainedStep = &proof;
                assert!(legacy.is_drained());
                assert_eq!(legacy.status(), Status::Cancelled);
                assert_eq!(legacy.step_id(), id);
            }
            _ => panic!("cancellation must wait for the accepted ticket"),
        }
        assert!(slots.reserve().unwrap().is_none());
        assert_eq!(flight.device_busy_ns(), 41);
        assert!(matches!(
            unsafe { flight.poll(&set, &mut devices) }.unwrap(),
            StepProgress::Drained(_)
        ));
        assert_eq!(flight.device_busy_ns(), 41);
        let owners = flight.retire().ok().unwrap();
        assert!(slots.reserve().unwrap().is_none());
        drop(owners);
        assert!(slots.reserve().unwrap().is_some());
        assert_eq!(Rc::strong_count(&held), 1);
        assert_eq!(queue.accepts, 1);
    }

    #[test]
    fn device_error_without_completion_retains_the_owners() {
        let ready = Cell::new(false);
        let mut queue = Queue {
            ready: &ready,
            accepts: 0,
            busy_first: false,
            unknown: true,
            ticket: None,
        };
        struct Pin<'a>(&'a Cell<bool>);
        impl Drop for Pin<'_> {
            fn drop(&mut self) {
                self.0.set(true);
            }
        }
        let released = Cell::new(false);
        let set = StepDeviceSet::new().unwrap();
        let mut devices: [&mut dyn Device; 1] = [&mut queue];
        let slot = BindingSlot::new(1, 0, 1).unwrap();
        let preparation = prepare(StepId::reserve().unwrap(), slot, Pin(&released));
        let mut flight = match unsafe { preparation.launch(&set, &mut devices) } {
            LaunchOutcome::Accepted(flight) => flight,
            _ => panic!("the device accepted before its fence became uncertain"),
        };
        assert!(matches!(
            unsafe { flight.poll(&set, &mut devices) },
            Err(Error::Quarantined)
        ));
        drop(flight.retire().err().unwrap());
        assert!(!released.get());
        assert_eq!(queue.accepts, 1);
    }
    #[test]
    fn binding_domain_preserves_each_capability_component_and_slot_owner() {
        let object = ObjectId {
            namespace: 7,
            slot: 3,
            generation: 2,
        };
        let live = BindingGeneration::from_object(object).unwrap();
        let domain = BindingDomain::new(11, live, live, live, live).unwrap();
        for replacement in [
            ObjectId {
                namespace: 8,
                ..object
            },
            ObjectId { slot: 4, ..object },
            ObjectId {
                generation: 3,
                ..object
            },
        ] {
            let changed = BindingGeneration::from_object(replacement).unwrap();
            for changed_domain in [
                BindingDomain {
                    instance: changed,
                    ..domain
                },
                BindingDomain {
                    space: changed,
                    ..domain
                },
                BindingDomain {
                    context: changed,
                    ..domain
                },
                BindingDomain {
                    channel: changed,
                    ..domain
                },
            ] {
                assert_ne!(domain, changed_domain);
            }
        }
        assert_ne!(domain, BindingDomain::new(12, live, live, live, live).unwrap());
        let legacy = BindingGeneration::new(object.namespace, u64::from(object.generation)).unwrap();
        assert_ne!(live, legacy);
        assert_eq!(
            BindingGeneration::from_object(ObjectId {
                generation: 0,
                ..object
            }),
            Err(Error::Invalid)
        );
        assert_eq!(BindingDomain::new(0, live, live, live, live), Err(Error::Invalid));
    }

    fn areas(map: &Mapping) -> SlotStorage<'_> {
        let range = |offset, bytes| MappedRange::new(map, offset, bytes).unwrap();
        SlotStorage {
            rows: range(0, 4096),
            descriptor_source: range(4096, 8192),
            descriptors: range(12288, 8192),
            push: range(20480, 4096),
            readback: range(24576, 4),
            signal: range(24580, 4),
            extra: SlotExtras::Inline(Some(range(25088, 32))),
        }
    }

    #[test]
    fn binding_key_rejects_a_different_mapping_at_the_same_va() {
        use crate::memory::Tier;

        let mut original_space = super::test_support::Owner::new();
        let original = original_space.map_in(Tier::Ram, 0x500000000, 32768);
        let mut other_space = super::test_support::Owner::new();
        let remapped = other_space.map_in(Tier::Ram, original.virtual_address(), original.bytes());
        let capability = BindingGeneration::from_object(original.object()).unwrap();
        let domain = BindingDomain::new(1, capability, capability, capability, capability).unwrap();
        let key = BindingKey {
            domain,
            operands: BindingOperands::Inline([Some(areas(&original).rows), None, None]),
        };
        assert!(key != BindingKey {
            operands: BindingOperands::Inline([Some(areas(&remapped).rows), None, None]),
            ..key
        });
    }

    #[test]
    fn cache_install_refusal_returns_the_template_for_retry() {
        use crate::{
            gpu::{entry::DriverWindows, launch::LocalStorage, program::Sequence},
            memory::Tier,
            model::graph::ShapeClassId,
        };

        let mut owner = super::test_support::Owner::new();
        let map = owner.map_in(Tier::Ram, 0x500000000, 32768);
        let area = areas(&map);
        let capability = BindingGeneration::from_object(map.object()).unwrap();
        let binding = BindingKey {
            domain: BindingDomain::new(1, capability, capability, capability, capability).unwrap(),
            operands: BindingOperands::Inline([Some(area.rows), Some(area.readback), None]),
        };
        let windows = DriverWindows {
            shared: 0x5000000000,
            local: 0x6000000000,
        };
        let local = LocalStorage {
            address: 0x710000000,
            bytes: LocalStorage::requirements(256, 512).unwrap().1,
            bytes_per_thread: 256,
            tpc_slots: 512,
        };
        let mut descriptors = [0u8; 512];
        let mut words = [0u32; 64];
        let mut recorder = Sequence::new(
            &mut descriptors,
            area.descriptors.address(),
            &mut words,
            &windows,
            &local,
            area.signal.address(),
            91,
            false,
        )
        .unwrap();
        let copy = recorder
            .copy_slot(area.rows.address(), area.readback.address(), 4)
            .unwrap();
        let recorded = recorder.finish_image().unwrap();
        let key = TemplateKey {
            image: map.object(),
            graph_version: 1,
            shape: ShapeClassId(1),
            vocabulary_abi: 1,
        };
        let mut cpu_source = [0u8; 512];
        let mut cpu_push = [0u32; 64];
        let template = ProgramTemplate::retain_with_copy_slot(
            key,
            &recorded,
            &mut cpu_source,
            &mut cpu_push,
            Some(copy),
        )
        .unwrap();
        let (error, template) = unsafe {
            ProgramCache::new(&mut []).try_install(key, template, binding, area)
        }
        .err()
        .unwrap();
        assert_eq!(error, Error::Capacity);

        let mut entries = [None];
        let mut cache = ProgramCache::new(&mut entries);
        let stale = TemplateKey {
            graph_version: key.graph_version + 1,
            ..key
        };
        let (error, template) = unsafe { cache.try_install(stale, template, binding, area) }
            .err()
            .unwrap();
        assert_eq!(error, Error::Invalid);
        assert_eq!(cache.find(stale), None);
        assert_eq!(cache.find(key), None);
        let overlapping = SlotStorage {
            rows: area.push,
            ..area
        };
        let (error, template) = unsafe { cache.try_install(key, template, binding, overlapping) }
            .err()
            .unwrap();
        assert_eq!(error, Error::Invalid);
        assert_eq!(cache.find(key), None);
        assert_eq!(template.key(), key);
        assert_eq!(template.recording(), recorded.recording());
        assert_eq!(template.recorded_copies().next().unwrap().unwrap().bytes, 4);
        let reference = unsafe { cache.try_install(key, template, binding, area) }
            .ok()
            .unwrap();
        assert_eq!(cache.find(key), Some(reference));
    }

    #[test]
    fn one_template_binds_two_charged_slots_and_each_flight_waits_for_its_release() {
        use crate::{
            gpu::{
                channel::{Aliases, Channel, Pending, Table},
                entry::{DriverWindows, Prepared},
                execution::Flight,
                launch::{ConstantBank, LocalStorage},
                program::{RelocationSlot, Sequence},
            },
            memory::Tier,
            model::graph::ShapeClassId,
        };
        use core::cell::UnsafeCell;

        let mut owner = super::test_support::Owner::new();
        let a = owner.map_in(Tier::Ram, 0x500000000, 32768);
        let b = owner.map_in(Tier::Ram, 0x600000000, 32768);
        let alias = owner.alias(&a, 0x700000000);
        assert!(BindingSlots::new(1, areas(&a), Some(areas(&alias))).is_err());
        let area = areas(&a);
        let area_b = areas(&b);
        let reports = [MappedRange::new(&a, 25088, 32).unwrap()];
        let borrowed = SlotStorage {
            extra: SlotExtras::Borrowed(&reports),
            ..area
        };
        assert!(area.same_ranges(borrowed));
        assert_eq!(area.bytes(), 4096 + 8192 + 8192 + 4096 + 4 + 4 + 32);
        let no_reports = SlotStorage {
            extra: SlotExtras::Inline(None),
            ..area
        };
        assert!(!area.same_ranges(no_reports));
        assert_eq!(area.bytes() - no_reports.bytes(), 32);
        let aliased_reports = SlotStorage {
            extra: SlotExtras::Inline(Some(MappedRange::new(&alias, 25088, 32).unwrap())),
            ..area_b
        };
        assert!(BindingSlots::new(1, area, Some(aliased_reports)).is_err());
        let slots = BindingSlots::new(1, area, Some(area_b)).unwrap();
        let instance = BindingGeneration::from_object(a.object()).unwrap();
        let device = BindingGeneration::from_object(b.object()).unwrap();
        let domain = BindingDomain::new(1, instance, device, device, device).unwrap();
        let metadata_port = MappedRange::new(&alias, 24580, 256).unwrap();
        let operands = [area.rows, metadata_port, area.readback];
        let binding = BindingKey {
            domain,
            operands: BindingOperands::Inline(operands.map(Some)),
        };
        let borrowed_key = BindingKey {
            domain,
            operands: BindingOperands::Borrowed(&operands),
        };
        assert!(binding == borrowed_key);
        let partial_key = BindingKey {
            operands: BindingOperands::Inline([Some(area.rows), None, Some(area.readback)]),
            ..binding
        };
        assert!(partial_key != borrowed_key);
        assert!(borrowed_key != partial_key);
        assert!(
            partial_key
                == BindingKey {
                    operands: BindingOperands::Borrowed(&[area.rows, area.readback]),
                    ..binding
                }
        );
        assert!(
            binding
                != BindingKey {
                    operands: BindingOperands::Inline([
                        Some(metadata_port),
                        Some(area.rows),
                        Some(area.readback),
                    ]),
                    ..binding
                }
        );
        let wrong_operands = [areas(&b).rows, metadata_port, area.readback];
        let other_binding = BindingKey {
            domain,
            operands: BindingOperands::Borrowed(&wrong_operands),
        };
        assert!(binding != other_binding);
        assert!(
            binding
                != BindingKey {
                    domain: BindingDomain {
                        channel: BindingGeneration::new(1, 2).unwrap(),
                        ..domain
                    },
                    ..binding
                }
        );
        let windows = || DriverWindows {
            shared: 0x5000000000,
            local: 0x6000000000,
        };
        let local = || LocalStorage {
            address: 0x710000000,
            bytes: LocalStorage::requirements(256, 512).unwrap().1,
            bytes_per_thread: 256,
            tpc_slots: 512,
        };
        #[repr(align(256))]
        struct Descriptors([u8; 8192]);
        let mut recorded_descriptors = Descriptors([0; 8192]);
        let mut recorded_push = [0u32; 256];
        let record_windows = windows();
        let record_local = local();
        let mut sites = [RelocationSlot::EMPTY; 16];
        let mut recorder = Sequence::new(
            &mut recorded_descriptors.0,
            area.descriptors.address(),
            &mut recorded_push,
            &record_windows,
            &record_local,
            area.signal.address(),
            91,
            false,
        )
        .unwrap()
        .with_relocations(&mut sites);
        recorder
            .upload_descriptors(area.descriptor_source.address())
            .unwrap();
        let copy_slots = [recorder
            .copy_slot(area.rows.address(), metadata_port.address() + 4, 4)
            .unwrap()];
        let copy = CopyOperands {
            source: area.rows.address() + 4,
            destination: metadata_port.address() + 16,
            bytes: 4,
        };
        let mut constants = [ConstantBank::default(); 8];
        constants[0] = ConstantBank {
            address: 64,
            bytes: 0x390,
        };
        let kernel = Prepared {
            program: 0x400008000,
            image_bytes: 8192,
            constant0_bytes: 0x390,
            code_bytes: 8192,
            registers: 32,
            barriers: 1,
            shared_section_bytes: 16384,
            local_bytes: 0,
            parameter_base: 0x380,
            parameter_bytes: 16,
            constants,
        };
        let arguments = [recorder
            .kernel_with_arguments(&kernel, &[0; 0x390], &[27; 16], [1, 1, 1], [256, 1, 1], 0)
            .unwrap()
            .declare(crate::gpu::Parameter {
                ordinal: 0,
                offset: 0,
                bytes: 16,
            })
            .unwrap()];
        let (recorded, sites) = recorder.finish_relocatable().unwrap();
        let key = TemplateKey {
            image: a.object(),
            graph_version: 1,
            shape: ShapeClassId(1),
            vocabulary_abi: 1,
        };
        let mut cpu_source = Descriptors([0; 8192]);
        let mut cpu_push = [0; 256];
        let mut retained_sites = [RelocationSlot::EMPTY; 16];
        let template = ProgramTemplate::retain(
            key,
            &recorded,
            &mut cpu_source.0,
            &mut cpu_push,
            &copy_slots,
        )
        .unwrap()
        .with_arguments(&arguments)
        .unwrap()
        .with_relocations(sites.unwrap(), &mut retained_sites)
        .unwrap();
        let mut entries = [None];
        let mut cache = ProgramCache::new(&mut entries);
        let reference = unsafe { cache.install(key, template, binding, area) }.unwrap();
        assert_eq!(cache.find(key), Some(reference));
        let view = || ProgramCacheView::new(&entries);

        let signal = UnsafeCell::new(0);
        fn storage<'a>(
            area: SlotStorage<'a>,
            descriptor_bytes: &'a mut [u8],
            push_words: &'a mut [u32],
            signal: &'a UnsafeCell<u32>,
            windows: DriverWindows,
            local: LocalStorage,
        ) -> Storage<'a> {
            Storage {
                timing: None,
                descriptors: area.descriptors,
                descriptor_source: Some(area.descriptor_source),
                descriptor_bytes,
                push: area.push,
                push_words,
                signal: area.signal,
                signal_cpu: signal,
                value: 91,
                windows,
                local,
                initialize_context: false,
            }
        }
        let mut staged = Descriptors([0xff; 8192]);
        let mut push = [u32::MAX; 256];
        let first = slots.reserve().unwrap().unwrap();
        let first_id = first.identity();
        assert!(matches!(
            unsafe {
                view().bind(
                    reference,
                    other_binding,
                    first,
                    storage(area, &mut staged.0, &mut push, &signal, windows(), local()),
                    &[],
                )
            },
            Err(Error::Stale)
        ));
        let other_activation = BindingSlots::new(2, area, None).unwrap();
        let stale_slot = other_activation.reserve().unwrap().unwrap();
        assert!(matches!(
            unsafe {
                view().bind_with_arguments(
                    reference,
                    binding,
                    stale_slot,
                    storage(area, &mut staged.0, &mut push, &signal, windows(), local()),
                    &[copy],
                    &[&[39; 16]],
                )
            },
            Err(Error::Stale)
        ));
        let protected = CopyOperands {
            destination: area.signal.address(),
            ..copy
        };
        let protected_alias = CopyOperands {
            destination: metadata_port.address(),
            ..copy
        };
        let wrong_port = CopyOperands {
            destination: area.readback.address(),
            ..copy
        };
        for copy in [protected, protected_alias, wrong_port] {
            let slot = slots.reserve().unwrap().unwrap();
            let bind = unsafe {
                view().bind_with_arguments(
                    reference,
                    binding,
                    slot,
                    storage(area, &mut staged.0, &mut push, &signal, windows(), local()),
                    &[copy],
                    &[&[39; 16]],
                )
            };
            assert!(matches!(bind, Err(Error::Invalid)));
        }
        assert!(staged.0.iter().all(|&byte| byte == 0xff));
        assert!(push.iter().all(|&word| word == u32::MAX));
        let signal_b = UnsafeCell::new(0);
        let mut staged_b = Descriptors([0xab; 8192]);
        let mut push_b = [0u32; 256];
        let copy_b = CopyOperands {
            source: area_b.rows.address() + 4,
            ..copy
        };
        let mut fifo = [0u64; 2];
        let mut userd = [0u32; 0x90 / 4];
        let mut doorbell = [0u32; 0x94 / 4];
        let mut pending = [Pending::FREE];
        let channel = unsafe {
            Channel::inherit_fenced(
                Aliases {
                    fifo: fifo.as_mut_ptr(),
                    entries: 2,
                    userd: userd.as_mut_ptr(),
                    userd_bytes: 0x90,
                    doorbell: doorbell.as_mut_ptr(),
                    doorbell_bytes: 0x94,
                    token: 7,
                },
                Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
            )
        }
        .unwrap();
        let mut device_flights = [Flight::FREE];
        let mut gpu = GpuDevice::new(channel, &[], &mut device_flights)
            .ok()
            .unwrap();

        let old = slots.reserve().unwrap().unwrap();
        assert!(old.identity().generation() > first_id.generation());
        let bound = unsafe {
            view().bind_with_arguments(
                reference,
                binding,
                old,
                storage(area, &mut staged.0, &mut push, &signal, windows(), local()),
                &[copy],
                &[&[39; 16]],
            )
        }
        .unwrap();
        let recording = bound.recording();
        assert_eq!(bound.storage.descriptor_bytes[0x380..0x390], [39; 16]);
        assert_eq!(
            &bound.storage.descriptor_bytes[..0x380],
            &recorded.descriptors()[..0x380]
        );
        assert_eq!(
            &bound.storage.descriptor_bytes[0x390..recording.bytes],
            &recorded.descriptors()[0x390..]
        );
        let mappings = [&a, &alias];
        let mappings_b = [&b, &alias];
        gpu.prepare(unsafe { bound.submission(&mappings) }.unwrap())
            .unwrap();
        let gpu_key = bound.key();
        let node = Node {
            device: 0,
            op: Op::Gpu {
                program: gpu_key.program,
                segment: gpu_key.segment,
                bindings: gpu_key.bindings,
            },
            after: &[],
        };
        let id = StepId::reserve().unwrap();
        let deps = StepDeps {
            resources: (),
            output: None,
        };
        let doubled =
            unsafe { bound.prepare_step::<_, 2>(id, &[node, node], &[], &[Some(&gpu)], deps) };
        let (error, id, bound, deps) = doubled.err().unwrap();
        assert_eq!(error, Error::Invalid);
        assert_eq!(gpu.channel().put(), 0);
        let prepared = unsafe { bound.prepare_step::<_, 1>(id, &[node], &[], &[Some(&gpu)], deps) }
            .ok()
            .unwrap();
        let set = StepDeviceSet::new().unwrap();
        let mut devices: [&mut dyn Device; 1] = [&mut gpu];
        let LaunchOutcome::Accepted(mut flight) = (unsafe { prepared.launch(&set, &mut devices) })
        else {
            panic!("the bound compute Program must post");
        };
        let current = flight.slot();
        let next = slots.reserve().unwrap().unwrap();
        assert_eq!(next.identity().index(), 1);
        assert_ne!(current, next.identity());
        assert!(slots.reserve().unwrap().is_none());
        assert!(matches!(
            unsafe {
                view().bind_with_arguments(
                    reference,
                    binding,
                    next,
                    storage(
                        area_b,
                        &mut staged_b.0,
                        &mut push_b,
                        &signal_b,
                        windows(),
                        local(),
                    ),
                    &[copy],
                    &[&[47; 16]],
                )
            },
            Err(Error::Invalid)
        ));
        assert!(staged_b.0.iter().all(|&byte| byte == 0xab));
        let next = slots.reserve().unwrap().unwrap();
        assert_eq!(next.identity().index(), 1);
        let bound_b = unsafe {
            view().bind_with_arguments(
                reference,
                borrowed_key,
                next,
                storage(
                    area_b,
                    &mut staged_b.0,
                    &mut push_b,
                    &signal_b,
                    windows(),
                    local(),
                ),
                &[copy_b],
                &[&[47; 16]],
            )
        }
        .unwrap();
        let recording_b = bound_b.recording();
        assert_eq!(
            recording_b.first_root - area_b.descriptors.address(),
            recording.first_root - area.descriptors.address()
        );
        assert_eq!(bound_b.storage.descriptor_bytes[0x380..0x390], [47; 16]);
        assert_ne!(bound_b.key(), gpu_key);
        assert!(matches!(
            unsafe { flight.poll(&set, &mut devices) }.unwrap(),
            StepProgress::Pending
        ));
        unsafe { signal.get().write_volatile(91) };
        assert!(matches!(
            unsafe { flight.poll(&set, &mut devices) }.unwrap(),
            StepProgress::Complete(_)
        ));
        assert!(slots.reserve().unwrap().is_none());
        let (bound, ()) = flight.retire().ok().unwrap();
        assert!(slots.reserve().unwrap().is_none());
        assert_eq!(gpu.channel().put(), 1);
        gpu.clear_prepared().unwrap();
        assert_eq!(bound.storage.descriptor_bytes[0x380..0x390], [39; 16]);
        let warm = unsafe { bound.refresh(binding, &[copy], &[&[49; 16]]) }.unwrap();
        assert_eq!(warm.slot().index(), current.index());
        assert!(warm.slot().generation() > current.generation());
        assert_eq!(warm.storage.descriptor_bytes[0x380..0x390], [49; 16]);
        assert_eq!(
            &warm.storage.descriptor_bytes[0x390..recording.bytes],
            &recorded.descriptors()[0x390..]
        );
        drop(warm);

        gpu.prepare(unsafe { bound_b.submission(&mappings_b) }.unwrap())
            .unwrap();
        let key_b = bound_b.key();
        let op_b = Op::Gpu {
            program: key_b.program,
            segment: key_b.segment,
            bindings: key_b.bindings,
        };
        let prepared_b: PreparedProgramStep<'_> = unsafe {
            bound_b.prepare_step::<_, 1>(
                StepId::reserve().unwrap(),
                &[Node { op: op_b, ..node }],
                &[],
                &[Some(&gpu)],
                StepDeps {
                    resources: (),
                    output: None,
                },
            )
        }
        .ok()
        .unwrap();
        let mut devices: [&mut dyn Device; 1] = [&mut gpu];
        let LaunchOutcome::Accepted(flight_b) =
            (unsafe { prepared_b.launch(&set, &mut devices) })
        else {
            panic!("relocated slot should launch its own compute");
        };
        let mut flight_b: ProgramStepTicket<'_> = flight_b;
        let identity_b = flight_b.slot();
        assert!(matches!(
            unsafe { flight_b.poll(&set, &mut devices) }.unwrap(),
            StepProgress::Pending
        ));
        let id_b = flight_b.id();
        unsafe { signal_b.get().write_volatile(91) };
        let StepProgress::Complete(done) = unsafe { flight_b.poll(&set, &mut devices) }.unwrap()
        else {
            panic!("the second slot's device release was visible");
        };
        let legacy: &dyn super::super::runtime::DrainedStep = &done;
        assert!(legacy.is_drained());
        assert_eq!(legacy.status(), Status::Complete);
        assert_eq!(legacy.step_id(), id_b);
        assert!(legacy.batch().is_empty());
        let (bound_b, ()) = flight_b.retire().ok().unwrap();
        assert_eq!(gpu.channel().put(), 0);
        gpu.clear_prepared().unwrap();
        let warm_b = unsafe { bound_b.refresh(binding, &[copy_b], &[&[51; 16]]) }.unwrap();
        assert_eq!(warm_b.recording(), recording_b);
        assert_eq!(warm_b.slot().index(), identity_b.index());
        assert!(warm_b.slot().generation() > identity_b.generation());
        assert_eq!(warm_b.storage.descriptor_bytes[0x380..0x390], [51; 16]);
        drop(warm_b);

        staged.0.fill(0xbe);
        push.fill(u32::MAX);
        let reused = slots.reserve().unwrap().unwrap();
        assert_eq!(reused.identity().index(), current.index());
        assert!(reused.identity().generation() > current.generation());
        let bound = unsafe {
            view().bind_with_arguments(
                reference,
                binding,
                reused,
                storage(area, &mut staged.0, &mut push, &signal, windows(), local()),
                &[copy],
                &[&[57; 16]],
            )
        }
        .unwrap();
        assert_eq!(bound.recording(), recording);
        assert_eq!(bound.storage.descriptor_bytes[0x380..0x390], [57; 16]);
        assert_eq!(
            &bound.storage.descriptor_bytes[..0x380],
            &recorded.descriptors()[..0x380]
        );
        assert_eq!(
            &bound.storage.descriptor_bytes[0x390..recording.bytes],
            &recorded.descriptors()[0x390..]
        );
        drop(bound);
        let mut cache = ProgramCache::new(&mut entries);
        drop(cache.remove(reference).unwrap());
        assert!(cache.find(key).is_none());
    }
}
