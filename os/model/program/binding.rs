// SPDX-License-Identifier: MIT
//! Template installation and materialization in an exclusively leased slot.
use super::flight::next_id;
use crate::{
    gpu::{
        execution::{Key, Submission},
        page_tables::Mapping,
        program::{CoherentFlag, CopyOperands, ProgramTemplate, Recording, Storage},
    },
    memory::{state::transfer::MappedRange, ObjectId},
    model::graph::TemplateKey,
    step::{Node, Op, Release, State},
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
    pub(crate) fn new(owner: u64, index: u8, generation: u64) -> Result<Self> {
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
pub struct BindingDomain {
    instance: ObjectId,
    space: ObjectId,
    context: ObjectId,
    channel: ObjectId,
    slot_owner: u64,
}

impl BindingDomain {
    /// `slot_owner` is the activation that charged the slots. Use the same
    /// owner value for the matching `BindingSlots`.
    pub fn new(
        slot_owner: u64,
        instance: ObjectId,
        space: ObjectId,
        context: ObjectId,
        channel: ObjectId,
    ) -> Result<Self> {
        if slot_owner == 0
            || [instance, space, context, channel]
                .iter()
                .any(|owner| owner.generation == 0)
        {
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

/// The exact Mapping ranges used for the template's address operands and
/// the domain that can interpret those addresses.
#[derive(Clone, Copy)]
pub struct BindingKey<'a> {
    pub domain: BindingDomain,
    /// Backed ports in patch order. An absent port contributes no operand.
    pub operands: [Option<MappedRange<'a>>; 3],
}

impl PartialEq for BindingKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        let mut other_ports = other.operands.iter().flatten().copied();
        self.domain == other.domain
            && self
                .operands
                .iter()
                .flatten()
                .copied()
                .all(|a| other_ports.next().is_some_and(|b| a.same_view(b)))
            && other_ports.next().is_none()
    }
}
impl Eq for BindingKey<'_> {}

/// Small writable regions separately reserved for each known preparation.
/// A descriptor upload, when required, has independent CPU-written staging.
/// Optional private dependency flags and timing reports share the same slot.
#[derive(Clone, Copy)]
pub struct SlotStorage<'a> {
    pub rows: MappedRange<'a>,
    pub descriptor_source: Option<MappedRange<'a>>,
    pub descriptors: MappedRange<'a>,
    pub push: MappedRange<'a>,
    pub readback: MappedRange<'a>,
    pub signal: MappedRange<'a>,
    pub extra: Option<MappedRange<'a>>,
}

impl<'a> SlotStorage<'a> {
    fn ranges(&self) -> impl Iterator<Item = MappedRange<'a>> + '_ {
        [
            self.rows,
            self.descriptors,
            self.push,
            self.readback,
            self.signal,
        ]
        .into_iter()
        .chain(self.descriptor_source)
        .chain(self.extra)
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
        let expected = data.sub(offset, range.bytes()).ok()?;
        let actual = range.head(range.bytes()).ok()?;
        expected.same_view(actual).then_some(offset)
    }

    fn data_offset(self, range: MappedRange<'_>) -> Option<(usize, u64)> {
        self.data_ports()
            .into_iter()
            .enumerate()
            .find_map(|(index, port)| Self::port_offset(port, range).map(|offset| (index, offset)))
    }

    fn same_ranges(self, other: SlotStorage<'_>) -> bool {
        self.descriptor_source.is_some() == other.descriptor_source.is_some()
            && self.extra.is_some() == other.extra.is_some()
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
            let identity = BindingSlot::new(self.owner, index as u8, next_id(0)?)?;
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
    copy_backings: &'a [MappedRange<'a>],
}

impl<'a> InstalledProgram<'a> {
    fn binding_matches(
        &self,
        key: BindingKey<'_>,
        areas: SlotStorage<'a>,
        relocated: bool,
    ) -> bool {
        let mut expected = self.recorded_for;
        if relocated && expected.domain == key.domain {
            for operand in expected.operands.iter_mut().flatten() {
                let Some(range) = self.in_slot(*operand, areas) else {
                    return false;
                };
                *operand = range;
            }
        }
        expected == key
    }

    fn in_slot(&self, range: MappedRange<'a>, areas: SlotStorage<'a>) -> Option<MappedRange<'a>> {
        if let Some((port, offset)) = self.recorded_slot.data_offset(range) {
            return areas.data_ports()[port].sub(offset, range.bytes()).ok();
        }
        // Stable operands may not borrow a different slot's writable bytes.
        (!areas.ranges().any(|area| area.overlaps(range))).then_some(range)
    }

    fn copy_range(range: MappedRange<'_>, address: u64, bytes: u32) -> Option<MappedRange<'_>> {
        let offset = address.checked_sub(range.address())?;
        range.sub(offset, u64::from(bytes)).ok()
    }

    fn validate_copy(
        &self,
        areas: SlotStorage<'a>,
        relocated: bool,
        recorded: CopyOperands,
        copy: CopyOperands,
    ) -> Result<()> {
        let original_slot = self.recorded_slot;
        let port = |address: u64, bytes: u32| {
            let range = self
                .recorded_for
                .operands
                .iter()
                .flatten()
                .chain(self.copy_backings)
                .copied()
                .find(|&range| Self::copy_range(range, address, bytes).is_some())?;
            if relocated {
                self.in_slot(range, areas)
            } else {
                Some(range)
            }
        };
        let private = [areas.descriptors, areas.push, areas.signal];
        let touches_private = |range: MappedRange<'_>| {
            private
                .iter()
                .chain(areas.descriptor_source.as_slice())
                .chain(areas.extra.as_slice())
                .any(|&other| range.overlaps(other))
                || (relocated && original_slot.ranges().any(|other| range.overlaps(other)))
        };
        let src = port(recorded.source, recorded.bytes)
            .and_then(|range| Self::copy_range(range, copy.source, copy.bytes))
            .ok_or(Error::Invalid)?;
        let dst = port(recorded.destination, recorded.bytes)
            .and_then(|range| Self::copy_range(range, copy.destination, copy.bytes))
            .ok_or(Error::Invalid)?;
        if src.overlaps(dst) || touches_private(src) || touches_private(dst) {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}

/// Install into the caller's stable entries. Any refusal returns the same
/// retained template for retry or retirement and leaves the cache intact.
/// # Safety
/// The key, slot and Mapping ranges are the recorder's original operands.
/// Include stable COPY endpoint ranges outside the BindingKey in copy_backings.
/// Their owners and the template's private buffers stay live through use.
pub unsafe fn install<'a>(
    entries: &mut [Option<InstalledProgram<'a>>],
    key: TemplateKey,
    template: ProgramTemplate<'a>,
    recorded_for: BindingKey<'a>,
    recorded_slot: SlotStorage<'a>,
    copy_backings: &'a [MappedRange<'a>],
) -> core::result::Result<ProgramRef, (Error, ProgramTemplate<'a>)> {
    let validated = (|| {
        if key != template.key() || key.image.generation == 0 {
            return Err(Error::Invalid);
        }
        if entries.iter().flatten().any(|p| p.template.key() == key) {
            return Err(Error::State);
        }
        let empty = entries
            .iter()
            .position(Option::is_none)
            .ok_or(Error::Capacity)?;
        recorded_slot.validate()?;
        if copy_backings
            .iter()
            .any(|&range| recorded_slot.ranges().any(|area| area.overlaps(range)))
        {
            return Err(Error::Invalid);
        }
        if recorded_for.operands.iter().flatten().any(|&range| {
            recorded_slot.data_offset(range).is_none()
                && recorded_slot.ranges().any(|area| area.overlaps(range))
        }) {
            return Err(Error::Invalid);
        }
        Ok((empty, ProgramRef(next_id(0)?)))
    })();
    let (empty, reference) = match validated {
        Ok(ready) => ready,
        Err(error) => return Err((error, template)),
    };
    let record = InstalledProgram {
        reference,
        template,
        recorded_for,
        recorded_slot,
        copy_backings,
    };
    let copies = record.template.recorded_copies().try_for_each(|(_, original)| {
        record.validate_copy(recorded_slot, false, original, original)
    });
    if let Err(error) = copies {
        return Err((error, record.template));
    }
    entries[empty] = Some(record);
    Ok(reference)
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
/// Worker flags are supplied in the recorder's declared order; their actual
/// producers, consumers and Mapping owners stay live through Step drainage.
pub unsafe fn bind<'s, 'a, 'd>(
    entries: &'s [Option<InstalledProgram<'a>>],
    program: ProgramRef,
    key: BindingKey<'_>,
    slot: SlotLease<'s, 'a>,
    mut storage: Storage<'d>,
    copies: &[CopyOperands],
    workers: &'d [&'d CoherentFlag<'d>],
) -> Result<BoundProgram<'s, 'a, 'd>> {
    let record = entries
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
            .any(|new| {
                record
                    .recorded_slot
                    .ranges()
                    .chain(record.copy_backings.iter().copied())
                    .any(|retained| new.overlaps(retained))
            })
            || record.template.fixed_copies().any(|copy| {
                record.recorded_slot.ranges().chain(areas.ranges()).any(|range| {
                    copy.overlaps_address(range.address(), range.bytes())
                })
            })
        {
            return Err(Error::Invalid);
        }
    }
    let descriptor_source_matches = match (areas.descriptor_source, storage.descriptor_source) {
        (Some(area), Some(source)) => area.same_bytes(source),
        (None, None) => true,
        _ => false,
    };
    let mut extra_ports = storage
        .timing
        .map(|timing| timing.range())
        .into_iter()
        .chain(workers.iter().map(|flag| flag.range()));
    if !areas.descriptors.same_bytes(storage.descriptors)
        || !descriptor_source_matches
        || !areas.push.same_bytes(storage.push)
        || !areas.signal.same_bytes(storage.signal)
        || extra_ports.any(|port| {
            areas
                .extra
                .and_then(|extra| SlotStorage::port_offset(extra, port))
                .is_none()
        })
    {
        return Err(Error::Invalid);
    }
    if copies.len() != record.template.copy_count() {
        return Err(Error::Invalid);
    }
    for (index, original) in record.template.recorded_copies() {
        record.validate_copy(areas, relocated, original, copies[index])?;
    }
    // These pairs already passed the exact original/target BindingKey and
    // Mapping checks above. Only the declared slot-local readback may move.
    let readback = record
        .recorded_for
        .operands
        .into_iter()
        .flatten()
        .zip(key.operands.into_iter().flatten())
        .find(|&(original, _)| {
            SlotStorage::port_offset(record.recorded_slot.readback, original).is_some()
        });

    let recording = record
        .template
        .prepare(&mut storage, copies, relocated, workers, readback)
        .map_err(|_| Error::Invalid)?;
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
    record: &'s InstalledProgram<'a>,
    slot: SlotLease<'s, 'a>,
    storage: Storage<'d>,
    recording: Recording,
    pub(super) workers: &'d [&'d CoherentFlag<'d>],
}

impl<'s, 'a, 'd> BoundProgram<'s, 'a, 'd> {
    /// A CPU peer may publish only a port not already owned by the GPU.
    /// The caller retains the flag and its CPU publisher through drainage.
    pub(super) unsafe fn cpu_release(&self, port: usize) -> Result<Release> {
        if self.record.template.gpu_publishes_worker(port) {
            return Err(Error::Invalid);
        }
        self.workers.get(port).ok_or(Error::Invalid)?.cpu_release()
    }

    pub(super) fn validate_step_scratch(&self, range: MappedRange<'_>, bytes: usize) -> Result<()> {
        if range.bytes() != bytes as u64
            || range.address() & (core::mem::align_of::<u64>() as u64 - 1) != 0
            || self.slot.storage().extra.is_none_or(|extra| SlotStorage::port_offset(extra, range).is_none())
            || self.workers.iter().any(|flag| flag.range().overlaps(range))
            || self.storage.timing.is_some_and(|timing| timing.range().overlaps(range))
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    /// Replay the declared waits to prove each node can reach its fence.
    /// The caller has validated the node indices and CPU flag ownership.
    pub(super) unsafe fn validate_worker_order(
        &self,
        nodes: &[Node<'d>],
        compute: usize,
        states: &mut [State],
        cpu_queue: &mut [u16],
    ) -> Result<()> {
        if self.workers.is_empty() && nodes.len() == 1 {
            return Ok(());
        }

        use crate::gpu::program::WorkerEvent::{Publish, Wait};
        let template = &self.record.template;
        let mut events = template.worker_events().peekable();
        let mut gpu_progress = 0;
        let mut cpu_head = 0;
        let mut cpu_tail = 0;
        let cpu = |op| matches!(op, Op::Cpu { .. } | Op::Move { .. });
        let published = |port, gpu_progress, states: &[State]| {
            template.worker_events().take(gpu_progress).any(|event| event == Publish(port))
                || self.workers[port].cpu_release().is_ok_and(|flag| {
                    nodes.iter().zip(states).any(|(node, &state)| {
                        state == State::Complete && matches!(node.op, Op::Cpu { release, .. } if release == flag)
                    })
                })
        };

        while states.iter().any(|&state| state != State::Complete) {
            let mut progressed = false;
            // Post ready CPU work in descriptor order, before collecting
            // this pass's fences. The worker can run only the ring's head.
            for (i, node) in nodes.iter().enumerate() {
                if cpu(node.op)
                    && states[i] == State::Pending
                    && node.after.iter().all(|&j| states[usize::from(j)] == State::Complete)
                    && !node.waits_for_cpu_publisher(
                        nodes.iter().zip(&*states).filter_map(|(other, &state)| (state == State::Pending).then_some(other))
                    )
                {
                    states[i] = State::Posted;
                    cpu_queue[cpu_tail] = i as u16;
                    cpu_tail += 1;
                }
            }
            for (i, node) in nodes.iter().enumerate() {
                if cpu(node.op)
                    || states[i] == State::Complete
                    || node.after.iter().any(|&j| states[usize::from(j)] != State::Complete)
                {
                    continue;
                }
                if i == compute {
                    while let Some(&event) = events.peek() {
                        if matches!(event, Wait(port) if !published(port, gpu_progress, states)) {
                            break;
                        }
                        events.next();
                        gpu_progress += 1;
                        progressed = true;
                    }
                    if events.peek().is_some() {
                        continue;
                    }
                }
                states[i] = State::Complete;
                progressed = true;
            }
            if cpu_head < cpu_tail {
                let i = usize::from(cpu_queue[cpu_head]);
                let ready = match nodes[i].op {
                    Op::Cpu { producer, .. } if !producer.is_none() => {
                        let port = self
                            .workers
                            .iter()
                            .position(|flag| flag.cpu_producer() == Ok(producer))
                            .ok_or(Error::Invalid)?;
                        published(port, gpu_progress, states)
                    }
                    _ => true,
                };
                if ready {
                    states[i] = State::Complete;
                    cpu_head += 1;
                    progressed = true;
                }
            }
            if !progressed {
                return Err(Error::Invalid);
            }
        }
        states.fill(State::Pending);
        Ok(())
    }

    pub fn key(&self) -> Key {
        Key {
            program: self.record.reference.0,
            segment: 0,
            bindings: self.slot.identity().generation(),
        }
    }

    pub(super) fn slot(&self) -> BindingSlot {
        self.slot.identity()
    }

    /// # Safety
    /// The original GPU/CPU aliases and dependency ordering meet
    /// `Submission::new` for this binding. Keep the whole BoundProgram
    /// until the matching Step is drained and its submission cleared.
    pub unsafe fn submission(&self, mappings: &'d [&'d Mapping]) -> Result<Submission<'d>> {
        let operands = self
            .record
            .recorded_for
            .operands
            .iter()
            .flatten()
            .copied()
            .filter(|&range| self.record.recorded_slot.data_offset(range).is_none());
        if self.recording.kernels == 0 && self.recording.packets == 0
            || !self
                .slot
                .storage()
                .ranges()
                .chain(operands)
                .chain(self.record.copy_backings.iter().copied())
                .all(|r| r.is_retained_by(mappings))
        {
            return Err(Error::Invalid);
        }
        let words = u32::try_from(self.recording.words).map_err(|_| Error::Capacity)?;
        let mut submission = Submission::new(
            self.key(),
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
