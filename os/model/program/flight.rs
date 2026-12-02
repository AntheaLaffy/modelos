// SPDX-License-Identifier: MIT
//! Device submission, ticket ownership and completion proofs.
use super::binding::BoundProgram;
use crate::{
    step::{Node, Op, Producer, Release, Rows, Status, Step},
    Device, Error, Result, Work,
};
use core::{
    cell::{Cell, UnsafeCell},
    mem::ManuallyDrop,
    sync::atomic::{AtomicU64, Ordering},
};

impl<'s: 'd, 'a, 'd> BoundProgram<'s, 'a, 'd> {
    /// Declare a CPU kernel on the Runtime's worker port. The flag indices
    /// are the recorder's ports rebound to this exact charged slot. The owner
    /// posts the CPU Op once its producer published and publishes its release
    /// when it completes, without waiting for the entire GPU Op to finish.
    /// # Safety
    /// The accepted Step retains the actual kernel argument storage through
    /// drainage. The recording must publish the producer before waiting for
    /// the release, and must not consume output from a failed CPU kernel.
    pub unsafe fn cpu_peer(
        &self,
        kernel: u64,
        args: u64,
        rows: Rows,
        producer: Option<usize>,
        release: Option<usize>,
    ) -> Result<Node<'d>> {
        if producer.is_some() && producer == release {
            return Err(Error::Invalid);
        }
        let flag = |index| self.workers.get(index).copied().ok_or(Error::Invalid);
        let producer = match producer {
            Some(index) => flag(index)?.cpu_producer()?,
            None => Producer::NONE,
        };
        let release = match release {
            Some(index) => self.cpu_release(index)?,
            None => Release::NONE,
        };
        Ok(Node {
            device: CPU_PORT,
            op: Op::Cpu {
                kernel,
                args,
                rows,
                producer,
                release,
            },
            after: 0,
        })
    }

    /// Seal the binder's recorded node list, which holds exactly one
    /// compute submission.
    /// # Safety
    /// Device 1 is the CPU port when a CPU peer or RAM Move uses it.
    /// The borrowed nodes and their predecessor slices stay live through drain.
    /// The binder retains the exact initialized operands and outputs in
    /// `resources`, including allocations named by borrowed or raw
    /// node metadata. Those owners must pin their storage independently of
    /// this value's lifetime when ownership is uncertain. `output` may read
    /// only this Step's actual completed readback, in batch order. State writes
    /// must use the same Work and consumed tokens, affect only the reserved
    /// state described by their writer, and fence every required promotion.
    /// For workers with recorded Producer/Release flags, all peers belong to
    /// the same rendezvous and are safe to post while accepted work drains.
    /// Worker failures release consumers and fail the Step.
    pub unsafe fn prepare_step<R>(
        self,
        id: StepId,
        nodes: &'d [Node<'d>],
        batch: &'d [Work],
        resources: R,
        output: Option<&'d [UnsafeCell<i64>]>,
    ) -> core::result::Result<StepTicket<'d, (Self, R)>, (Error, StepId, Self, R)> {
        match Step::new(id.0, nodes, batch) {
            Ok(step) => Ok(StepTicket {
                step,
                image: Some((&self.slot.slot.bound, self.record.program)),
                resources: ManuallyDrop::new((self, resources)),
                output,
            }),
            Err(error) => Err((error, id, self, resources)),
        }
    }
}

const CPU_PORT: usize = 1;

/// One bound compute Program and its declared worker or copy peers.
pub type ProgramStep<'a> = StepTicket<'a, (BoundProgram<'a, 'a, 'a>, ())>;

pub(super) fn next_id(floor: u64) -> Result<u64> {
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
    /// Reserve a unique Step serial after the owner's last activation,
    /// placement or execution serial. Use this same value for state writers.
    pub fn reserve_after(floor: u64) -> Result<Self> {
        next_id(floor).map(Self)
    }

    pub fn get(&self) -> u64 {
        self.0
    }
}

/// Holds the sealed dependency graph and its resources from preparation
/// until the exact accepted device work drains.
#[must_use]
pub struct StepTicket<'a, R> {
    step: Step<'a>,
    /// The slot's device image record, set after the whole Step succeeds.
    image: Option<(&'a Cell<u64>, u64)>,
    resources: ManuallyDrop<R>,
    output: Option<&'a [UnsafeCell<i64>]>,
}

impl<'a, R> StepTicket<'a, R> {
    /// # Safety
    /// The nodes and their device users observe the same fence contract as
    /// a Step built by `BoundProgram::prepare_step`.
    #[cfg(test)]
    pub(crate) unsafe fn new(
        id: StepId,
        nodes: &[Node<'a>],
        batch: &'a [Work],
        resources: R,
        output: Option<&'a [UnsafeCell<i64>]>,
    ) -> Result<Self> {
        if nodes.is_empty() {
            return Err(Error::Invalid);
        }
        Ok(Self {
            step: Step::new(id.0, nodes, batch)?,
            image: None,
            resources: ManuallyDrop::new(resources),
            output,
        })
    }

    /// # Safety
    /// These are the Step's exclusive device adapters in device-index order.
    pub(crate) unsafe fn post(&mut self, devices: &mut [&mut dyn Device]) -> Result<usize> {
        let result = match self.step.post_ready(devices) {
            Err(error) => {
                self.step.refuse(error);
                if self.step.has_posted_work() {
                    Err(error)
                } else {
                    Ok(0)
                }
            }
            result => result,
        };
        result
    }

    /// The busy time this Step's collected completions reported, by Op kind.
    pub(crate) fn busy(&self) -> crate::engine::step::Busy {
        self.step.busy()
    }

    /// Whether a CPU Op of this Step still waits for its producer's flag.
    pub(crate) fn flag_blocked(&self) -> bool {
        self.step.flag_blocked()
    }

    pub fn cancel(&mut self) {
        self.step.cancel();
    }

    /// # Safety
    /// These are the same underlying adapters, in the same index order,
    /// that accepted the Step. Their queues remain exclusive to the owner;
    /// the caller collects no completions outside this poll.
    pub unsafe fn poll(
        &mut self,
        devices: &mut [&mut dyn Device],
    ) -> Result<Option<CompletedStep<'_>>> {
        if !self.step.is_drained() {
            self.post(devices)?;
        }
        if !self.step.is_drained() && self.step.has_posted_work() {
            for (index, device) in devices.iter_mut().enumerate() {
                let collected = device.poll().and_then(|completion| match completion {
                    Some(completion) => {
                        self.step.complete(index, completion)
                    }
                    None => Ok(()),
                });
                if collected.is_err() {
                    self.step.refuse(Error::Engine);
                    return Err(Error::Engine);
                }
            }
        }
        // This flight retains the original Step and every bound output cell.
        let mut proof = unsafe { self.step.retirement() };
        if let Some(done) = proof.as_mut().filter(|done| done.succeeded()) {
            if let Some((slot, program)) = self.image { slot.set(program); }
            done.output = self.output;
        }
        Ok(proof)
    }

    /// Return the retained owners after collection proves no accepted users
    /// remain. An early attempt returns the same ticket.
    pub fn retire(self) -> core::result::Result<R, Self> {
        if !self.step.is_drained() {
            return Err(self);
        }
        let mut ticket = ManuallyDrop::new(self);
        Ok(unsafe { ManuallyDrop::take(&mut ticket.resources) })
    }
}

impl<R> Drop for StepTicket<'_, R> {
    fn drop(&mut self) {
        if self.step.is_drained() || !self.step.has_posted_work() {
            // An abandoned accepted flight still owns its pins.
            unsafe { ManuallyDrop::drop(&mut self.resources) };
        }
    }
}

impl Step<'_> {
    /// Collect the terminal proof once the exact Step has drained.
    /// # Safety
    /// This is the authoritative Step for its batch and writer ID. Its Ops
    /// covered every device reader and producer, including visibility fences.
    pub unsafe fn retirement(&self) -> Option<CompletedStep<'_>> {
        let status = self.status();
        matches!(status, Status::Complete | Status::Cancelled | Status::Failed(_)).then(|| {
            CompletedStep {
                id: self.id(),
                batch: self.batch(),
                status,
                output: None,
                accepted: self.has_posted_work(),
            }
        })
    }
}

/// The terminal record of this exact Step. Accepted work has drained, but
/// only successful completion permits publication of its outputs.
pub struct CompletedStep<'a> {
    id: u64,
    batch: &'a [Work],
    status: Status,
    output: Option<&'a [UnsafeCell<i64>]>,
    accepted: bool,
}

impl<'a> CompletedStep<'a> {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn batch(&self) -> &'a [Work] {
        self.batch
    }

    pub fn status(&self) -> Status {
        self.status
    }

    pub fn succeeded(&self) -> bool {
        self.status == Status::Complete
    }

    pub fn was_accepted(&self) -> bool {
        self.accepted
    }

    pub fn token(&self, row: usize) -> Option<u32> {
        self.batch.get(row)?;
        let cell = self.output?.get(row)?;
        // Only successful collection sets these retained output cells.
        u32::try_from(unsafe { core::ptr::read_volatile(cell.get()) }).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::{Completion, Posted, Ticket};

    struct Queue {
        accepts: bool,
        result: Result<()>,
        ticket: Option<Ticket>,
    }
    impl Device for Queue {
        fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
            if !self.accepts { return Ok(Posted::Busy); }
            self.ticket = Some(ticket);
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(self.ticket.take().map(|ticket| Completion { ticket, result: self.result, busy_ns: 0 }))
        }
    }

    #[test]
    fn only_a_completed_program_keeps_its_slot_device_image() {
        for (gpu_accepts, cancel, fails) in [
            (false, true, false), (true, true, false),
            (true, false, true), (true, false, false),
        ] {
            let image = Cell::new(0);
            let nodes = [
                Node { device: 0, after: 0, op: Op::Gpu { program: 42, segment: 0, bindings: 0 } },
                Node { device: 1, after: 0, op: Op::Cpu {
                    kernel: 1, args: 0, rows: Rows { first: 0, count: 1 },
                    producer: Producer::NONE, release: Release::NONE,
                } },
            ];
            let mut gpu = Queue { accepts: gpu_accepts, result: if fails { Err(Error::Engine) } else { Ok(()) }, ticket: None };
            let mut cpu = Queue { accepts: true, result: Ok(()), ticket: None };
            let mut devices: [&mut dyn Device; 2] = [&mut gpu, &mut cpu];
            let mut step = unsafe { StepTicket::new(StepId::reserve_after(0).unwrap(), &nodes, &[], (), None) }.unwrap();
            step.image = Some((&image, 42));
            assert_eq!(unsafe { step.post(&mut devices) }, Ok(1 + usize::from(gpu_accepts)));
            assert_eq!(image.get(), 0, "a peer acceptance does not complete the Program upload");
            if cancel { step.cancel(); }
            let done = unsafe { step.poll(&mut devices) }.unwrap().unwrap();
            assert_eq!(done.succeeded(), !cancel && !fails);
            assert_eq!(image.get(), if done.succeeded() { 42 } else { 0 });
        }
    }
}
