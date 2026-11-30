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
    step::{Node, Op, Release, State},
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

    fn port_offset(data: MappedRange<'_>, range: MappedRange<'_>) -> Option<u64> {
        let offset = range.address().checked_sub(data.address())?;
        let expected = data.sub(offset, range.bytes()).ok()?;
        let actual = range.head(range.bytes()).ok()?;
        expected.same_view(actual).then_some(offset)
    }

    fn contains_extra(self, range: MappedRange<'_>) -> bool {
        self.extra.is_some_and(|extra| Self::port_offset(extra, range).is_some())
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
    first: SlotCell<'a>,
    second: Option<SlotCell<'a>>,
}

impl<'a> BindingSlots<'a> {
    pub fn new(
        first: SlotStorage<'a>,
        second: Option<SlotStorage<'a>>,
    ) -> Result<Self> {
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
            first: SlotCell::new(first),
            second: second.map(SlotCell::new),
        })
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

/// Unique ownership of the writable slot. PreparedStep and StepTicket hold
/// this value with their other owners for every accepted reader and writer.
#[must_use]
pub struct SlotLease<'s, 'a> {
    slot: &'s SlotCell<'a>,
    index: usize,
}

impl<'a> SlotLease<'_, 'a> {
    pub fn index(&self) -> usize {
        self.index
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

pub struct InstalledProgram<'a> {
    program: u64,
    template: ProgramTemplate<'a>,
    recorded_slot: usize,
    readback: Option<MappedRange<'a>>,
}

/// Retain the recording in the owner's charged template storage.
pub fn install<'a>(
    key: TemplateKey,
    recorded: &RecordedProgram<'_>,
    copies: &[CopySlot],
    storage: TemplateStorage<'a>,
    slot: &SlotLease<'_, 'a>,
    sampled: bool,
) -> core::result::Result<InstalledProgram<'a>, (crate::gpu::Error, TemplateStorage<'a>)> {
    let program = match next_id(0) {
        Ok(program) => program,
        Err(_) => return Err((crate::gpu::Error::Bounds, storage)),
    };
    Ok(InstalledProgram {
        program,
        template: ProgramTemplate::retain(key, recorded, copies, storage)?,
        recorded_slot: slot.index(),
        readback: sampled.then(|| slot.storage().readback),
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
/// Worker flags are supplied in the recorder's declared order; their actual
/// producers, consumers and Mapping owners stay live through Step drainage.
pub unsafe fn bind<'s, 'a, 'd>(
    record: &'s InstalledProgram<'a>,
    slot: SlotLease<'s, 'a>,
    mut storage: Storage<'d>,
    copies: &[CopyOperands],
    workers: &'d [&'d CoherentFlag<'d>],
) -> Result<BoundProgram<'s, 'a, 'd>> {
    let areas = slot.storage();
    let relocated = slot.index() != record.recorded_slot;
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
        || extra_ports.any(|port| !areas.contains_extra(port))
    {
        return Err(Error::Invalid);
    }
    let recording = record
        .template
        .prepare(
            &mut storage,
            copies,
            relocated,
            workers,
            record.readback.map(|source| (source, areas.readback)),
        )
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
            || !self.slot.storage().contains_extra(range)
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
        if self.recording.kernels == 0 && self.recording.packets == 0 {
            return Err(Error::Invalid);
        }
        let mut submission = Submission::new(
            self.key(),
            self.storage.push.commands(0, self.recording.words).map_err(|_| Error::Invalid)?,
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
