// SPDX-License-Identifier: MIT
//! Device submission, ticket ownership and completion proofs.
use super::binding::{BoundProgram, SlotLease};
use crate::{
    step::{Status, Step},
    Device, Error, Result, Work,
};
use core::{
    cell::{Cell, UnsafeCell},
    mem::ManuallyDrop,
    sync::atomic::{AtomicU64, Ordering},
};

impl<'s: 'd, 'a, 'd> ProgramBinding<'s, 'a, 'd> {
    /// Seal the owner's already appended Step, which holds exactly one
    /// compute submission.
    /// # Safety
    /// Device 1 is the CPU port when a CPU peer or RAM Move uses it.
    /// The nodes' borrowed operands stay live through drain.
    /// The caller retains the exact initialized operands and outputs,
    /// including allocations named by borrowed or raw node metadata.
    /// Those owners must pin their storage independently of
    /// this value's lifetime when ownership is uncertain. `output` may read
    /// only this Step's actual completed readback, in batch order. State writes
    /// must use the same Work and consumed tokens, affect only the reserved
    /// state described by their writer, and fence every required promotion.
    /// For workers with recorded Producer/Release flags, all peers belong to
    /// the same rendezvous and are safe to post while accepted work drains.
    /// Worker failures release consumers and fail the Step.
    pub unsafe fn prepare_step(
        self,
        mut step: Step<'d>,
        output: Option<&'d [UnsafeCell<i64>]>,
    ) -> StepTicket<'d, ProgramBinding<'s, 'a, 'd>> {
        let image = match &self {
            Self::Native(bound) => Some(&bound.slot.slot.image),
            Self::Vendor(_) => None,
        };
        step.seal();
        StepTicket {
            step,
            image,
            resources: ManuallyDrop::new(self),
            output,
        }
    }
}

/// One bound compute Program and its declared worker or copy peers.
pub type ProgramStep<'a> = StepTicket<'a, ProgramBinding<'a, 'a, 'a>>;

/// A device's retained Program storage. Vendor drivers retain their own command
/// image; both backends hold the same exclusive slot through Step retirement.
pub enum ProgramBinding<'s, 'a, 'd> {
    Native(BoundProgram<'s, 'a, 'd>),
    Vendor(SlotLease<'s, 'a>),
}
/// Reserve a unique Step serial after the owner's last serial.
pub fn next_id(floor: u64) -> Result<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let minimum = floor.checked_add(1).ok_or(Error::Capacity)?;
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
        next.max(minimum).checked_add(1)
    })
    .map(|next| next.max(minimum))
    .map_err(|_| Error::Capacity)
}

/// Holds the dependency graph and its resources from preparation
/// until the exact accepted device work drains.
#[must_use]
pub struct StepTicket<'a, R> {
    pub(crate) step: Step<'a>,
    /// The slot's device image record, set after the whole Step succeeds.
    image: Option<&'a Cell<u8>>,
    resources: ManuallyDrop<R>,
    output: Option<&'a [UnsafeCell<i64>]>,
}

impl<'a, R> StepTicket<'a, R> {
    pub fn new(
        step: Step<'a>,
        resources: R,
        output: Option<&'a [UnsafeCell<i64>]>,
    ) -> Self {
        Self {
            step,
            image: None,
            resources: ManuallyDrop::new(resources),
            output,
        }
    }

    /// Reuse the graph storage while preserving the same uncertain-owner
    /// retention rule as Drop when the device has not drained.
    pub(crate) fn into_storage(self) -> crate::engine::step::Storage<'a> {
        let mut ticket = ManuallyDrop::new(self);
        if ticket.step.is_drained() || !ticket.step.has_posted_work() {
            unsafe { ManuallyDrop::drop(&mut ticket.resources) };
        }
        unsafe { core::ptr::read(&ticket.step) }.into_storage()
    }

    /// # Safety
    /// These are the Step's exclusive device adapters in device-index order.
    pub(crate) unsafe fn post(&mut self, devices: &mut [&mut dyn Device]) -> Result<usize> {
        match self.step.post_ready(devices) {
            Err(error) => {
                self.step.refuse(error);
                if self.step.has_posted_work() {
                    Err(error)
                } else {
                    Ok(0)
                }
            }
            result => result,
        }
    }

    /// The busy time this Step's collected completions reported, by Op kind.
    pub(crate) fn busy(&self) -> crate::engine::step::Busy {
        self.step.busy()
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
    ) -> Result<()> {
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
        Ok(())
    }

    /// Collect the exact Step after its devices and continuation have drained.
    /// # Safety
    /// The owner retains all original operands until this proof is consumed.
    pub unsafe fn retirement(&self) -> Option<CompletedStep<'_>> {
        let mut proof = unsafe { self.step.retirement() };
        if let Some(done) = proof.as_mut().filter(|done| done.succeeded()) {
            if let Some(image) = self.image { image.set(3); }
            done.output = self.output;
        }
        proof
    }

    /// Return the retained owners after collection proves no accepted users
    /// remain. An early attempt returns the same ticket.
    pub fn retire(self) -> core::result::Result<R, Self> {
        if !self.step.is_drained() {
            return Err(self);
        }
        let mut ticket = ManuallyDrop::new(self);
        unsafe { core::ptr::drop_in_place(&mut ticket.step) };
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

    /// Only successful collection exposes the retained readback in batch order.
    pub fn readback(&self) -> Option<&'a [UnsafeCell<i64>]> {
        self.output
    }
}
