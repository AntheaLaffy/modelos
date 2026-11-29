// SPDX-License-Identifier: MIT
//! Ownership of a sealed Program across post, poll and state publication.
use crate::{
    step::{Node, Status, Step},
    Device, Error, Result, Work,
};
use core::{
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

/// A serial reserved before claiming the Step's state writers. Sealing
/// consumes the serial so two prepared Steps cannot share it.
pub struct StepId(u64);

impl StepId {
    pub fn reserve() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map(Self)
            .map_err(|_| Error::Capacity)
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
    /// These are the actual, exclusively held device adapters for this
    /// Program's nodes. Their queues contain no unrelated flight. They must
    /// honor the Device fence contract including after cancel and error.
    pub unsafe fn launch<'q, 'd>(
        mut self,
        devices: &'q mut [&'d mut dyn Device],
    ) -> LaunchOutcome<'a, 'q, 'd, R, N> {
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
                    devices,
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
pub enum LaunchOutcome<'a, 'q, 'd, R, const N: usize> {
    Busy(PreparedStep<'a, R, N>),
    Rejected(Error, PreparedStep<'a, R, N>),
    Accepted(StepTicket<'a, 'q, 'd, R, N>),
    Quarantined(StepTicket<'a, 'q, 'd, R, N>),
}

/// Owns the same preparation after the first accepted Op. The device table
/// stays exclusively borrowed so subsequent collection uses those same rings.
#[must_use]
pub struct StepTicket<'a, 'q, 'd, R, const N: usize = { crate::step::ROUND_NODES }> {
    flight: ManuallyDrop<PreparedStep<'a, R, N>>,
    devices: &'q mut [&'d mut dyn Device],
}

impl<R, const N: usize> StepTicket<'_, '_, '_, R, N> {
    pub fn id(&self) -> u64 {
        self.flight.id()
    }

    pub fn slot(&self) -> BindingSlot {
        self.flight.slot()
    }

    pub fn cancel(&mut self) {
        if !self.flight.step.is_drained() {
            self.flight.step.cancel();
        }
    }

    pub fn poll(&mut self) -> Result<StepProgress<'_>> {
        let flight = &mut *self.flight;
        if !flight.step.is_drained() {
            flight.step.post_ready(self.devices)?;
            for (index, device) in self.devices.iter_mut().enumerate() {
                let collected = device.poll().and_then(|completion| match completion {
                    Some(completion) => flight.step.complete(index, completion),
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

impl<R, const N: usize> Drop for StepTicket<'_, '_, '_, R, N> {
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
                busy_ns: 0,
            }))
        }
    }

    fn prepare<R>(resources: R) -> PreparedStep<'static, R, 1> {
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
                StepId::reserve().unwrap(),
                BindingSlot::new(1, 0, 1).unwrap(),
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
        let mut devices: [&mut dyn Device; 1] = [&mut queue];
        let held = Rc::new(());
        let prepared = prepare(Rc::clone(&held));
        let id = prepared.id();
        let prepared = match unsafe { prepared.launch(&mut devices) } {
            LaunchOutcome::Busy(prepared) => prepared,
            _ => panic!("Busy must return the preparation"),
        };
        assert_eq!(prepared.id(), id);
        let mut flight = match unsafe { prepared.launch(&mut devices) } {
            LaunchOutcome::Accepted(flight) => flight,
            _ => panic!("the same Program should accept on retry"),
        };
        let next = BindingSlot::new(1, 1, 1).unwrap();
        assert_ne!(next, flight.slot());
        assert!(matches!(flight.poll().unwrap(), StepProgress::Pending));
        flight.cancel();
        assert!(matches!(flight.poll().unwrap(), StepProgress::Pending));
        assert_eq!(Rc::strong_count(&held), 2);
        ready.set(true);
        match flight.poll().unwrap() {
            StepProgress::Drained(proof) => {
                assert_eq!(proof.id(), id);
                assert_eq!(proof.status(), Status::Cancelled);
                assert!(proof.was_accepted());
            }
            _ => panic!("cancellation must wait for the accepted ticket"),
        }
        drop(flight.retire().ok().unwrap());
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
        let mut devices: [&mut dyn Device; 1] = [&mut queue];
        let mut flight = match unsafe { prepare(Pin(&released)).launch(&mut devices) } {
            LaunchOutcome::Accepted(flight) => flight,
            _ => panic!("the device accepted before its fence became uncertain"),
        };
        assert!(matches!(flight.poll(), Err(Error::Quarantined)));
        drop(flight.retire().err().unwrap());
        assert!(!released.get());
        assert_eq!(queue.accepts, 1);
    }
}
