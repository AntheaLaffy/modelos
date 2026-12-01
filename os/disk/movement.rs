// SPDX-License-Identifier: MIT
//! Own one non-Copy relocation plan and its original Step/Move fence.
use super::{BlockQueue, DiskDevice};
use crate::{
    memory::{self, Move, ObjectId, ObjectMemory, Range, Tier},
    step::{Device, Node, Op, Status, Step},
    Error, Result,
};
use core::{marker::PhantomPinned, pin::Pin};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveStatus {
    Pending,
    Committed,
    Cancelled,
    Failed(Error),
    DeviceFault,
}
/// Stable caller-owned metadata, charged separately from the moving Object.
/// There is no byte-copy or queue implementation here. The ordinary Step
/// schedules the ordinary DiskDevice, including its queued write flush.
pub struct ObjectMove<Q> {
    device: DiskDevice<Q>,
    step: Option<Step<'static>>,
    plan: Option<Move>,
    status: MoveStatus,
    _pin: PhantomPinned,
}
impl<Q: BlockQueue> ObjectMove<Q> {
    /// `base` is the Disk-tier address of the queue's byte zero.
    pub fn new(queue: Q, max_bytes: u32, base: u64) -> Self {
        let mut device = DiskDevice::new(queue, max_bytes);
        device.base = base;
        Self {
            device,
            step: None,
            plan: None,
            status: MoveStatus::Pending,
            _pin: PhantomPinned,
        }
    }
    pub fn status(&self) -> MoveStatus {
        self.status
    }
    /// No new location is published while a plan or transport can own bytes.
    pub fn is_drained(&self) -> bool {
        self.plan.is_none() && self.status != MoveStatus::Pending
    }
    /// Reuse the same stationary transport only after a terminal fenced Move.
    /// This never resets hardware or clears uncertain ownership.
    pub fn rearm(self: Pin<&mut Self>) {
        unsafe { self.get_unchecked_mut() }.status = MoveStatus::Pending;
    }
    /// Reserve Object `id`'s relocation to `tier` and queue its Move on this
    /// transport. `source` is the caller's sole pin on it, when it has one:
    /// it is exchanged atomically for the plan, so no unpinned window exists
    /// before reservation. A normal admission refusal restores the pin in
    /// `source`; uncertainty retains the plan here and leaves it empty. The
    /// caller can reconstruct its RAM region from the returned pin without
    /// another allocation or pin count change. `within` confines the
    /// destination to a namespace of the same table.
    /// # Safety
    /// Pin this metadata until is_drained, or retain it indefinitely if
    /// ownership becomes uncertain. Use the SAME serialized ObjectMemory for
    /// every call. Join all compute/MMU/data users, every old GPU mapping and
    /// CPU/DMA user of the pin included, and release their leases before
    /// begin; exclude external users through terminal publication.
    pub unsafe fn begin<const O: usize, const R: usize>(
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
        id: ObjectId,
        source: &mut Option<memory::Lease>,
        tier: Tier,
        alignment: u64,
        within: Option<Range>,
        step_id: u64,
    ) -> Result<()> {
        let j = self.get_unchecked_mut();
        let mut step = Step::open(step_id, &[])?;
        let plan = match (source.take(), within) {
            (Some(lease), _) => memory
                .begin_move_from_lease(lease, tier, alignment, within)
                .map_err(|(error, lease)| {
                    *source = Some(lease);
                    error
                }),
            (None, Some(range)) => memory
                .begin_move_within(id, tier, alignment, range),
            (None, None) => memory.begin_move(id, tier, alignment),
        }?;
        j.plan = Some(plan);
        // The reservation lives in this pinned metadata through the Step.
        let plan = &*(j.plan.as_ref().unwrap() as *const Move);
        let queued = step
            .append(Node {
                device: 0,
                op: Op::Move { plan },
                gated: false,
            })
            .and_then(|_| step.seal());
        j.step = Some(step);
        if queued.is_err() {
            j.status = MoveStatus::DeviceFault;
            return Err(Error::Engine);
        }
        Ok(())
    }
    pub fn cancel(self: Pin<&mut Self>) {
        if let Some(step) = unsafe { self.get_unchecked_mut() }.step.as_mut() {
            step.cancel();
        }
    }
    fn fault<const O: usize, const R: usize>(
        &mut self,
        _memory: &mut ObjectMemory<O, R>,
    ) -> MoveStatus {
        if let Some(step) = self.step.as_mut() {
            step.refuse(Error::Engine);
        }
        self.status = MoveStatus::DeviceFault;
        self.status
    }
    /// One prompt owner tick. Publication/abort occurs only after the Step
    /// drains. A cancelled accepted write still drains its queued flush before
    /// returning RAM to the owner; no early destination publication occurs.
    /// # Safety
    /// The begin contract and the same pinned metadata remain in force.
    pub unsafe fn poll<const O: usize, const R: usize>(
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<MoveStatus> {
        let j = self.get_unchecked_mut();
        if j.status != MoveStatus::Pending {
            return Ok(j.status);
        }
        match j.device.poll() {
            Ok(Some(done)) => {
                if j.step.as_mut().unwrap().complete(0, done).is_err() {
                    return Ok(j.fault(memory));
                }
            }
            Ok(None) => {}
            Err(_) => return Ok(j.fault(memory)),
        }
        if j.step
            .as_mut()
            .unwrap()
            .post_ready(&mut [&mut j.device])
            .is_err()
        {
            return Ok(j.fault(memory));
        }
        let status = match j.step.as_ref().unwrap().status() {
            Status::Complete => MoveStatus::Committed,
            Status::Cancelled => MoveStatus::Cancelled,
            Status::Failed(error) => MoveStatus::Failed(error),
            _ => return Ok(MoveStatus::Pending),
        };
        // End every Step borrow BEFORE moving the plan or either allocation.
        j.step = None;
        let plan = j.plan.take().unwrap();
        let result = if status == MoveStatus::Committed {
            memory.commit_move(plan)
        } else {
            memory.abort_move(plan)
        };
        if let Err((_, plan)) = result {
            j.plan = Some(plan);
            return Ok(j.fault(memory));
        }
        j.status = status;
        Ok(status)
    }
}

#[cfg(test)]
#[path = "movement_tests.rs"]
mod tests;
