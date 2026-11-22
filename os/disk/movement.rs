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
    Quarantined,
}
/// Stable caller-owned metadata, charged separately from the moving Object.
/// There is no byte-copy or queue implementation here. The ordinary Step
/// schedules the ordinary DiskDevice, including its queued write flush.
pub struct ObjectMove<Q> {
    device: DiskDevice<Q>,
    step: Option<Step<'static, 1>>,
    plan: Option<Move>,
    status: MoveStatus,
    _pin: PhantomPinned,
}
fn admission(error: memory::Error) -> Error {
    match error {
        memory::Error::Invalid => Error::Invalid,
        memory::Error::Capacity | memory::Error::NoSpace => Error::Capacity,
        memory::Error::Stale => Error::Stale,
        memory::Error::Busy => Error::State,
        memory::Error::Uncertain => Error::Quarantined,
    }
}
impl<Q: BlockQueue> ObjectMove<Q> {
    pub fn new(queue: Q, max_bytes: u32) -> Result<Self> {
        Ok(Self {
            device: DiskDevice::new(queue, max_bytes)?,
            step: None,
            plan: None,
            status: MoveStatus::Pending,
            _pin: PhantomPinned,
        })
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
    pub fn rearm(self: Pin<&mut Self>) -> Result<()> {
        let j = unsafe { self.get_unchecked_mut() };
        if !j.is_drained()
            || j.step.is_some()
            || j.device.in_flight()
            || j.device.progress() != (0, 0)
            || j.device.quarantined
        {
            return Err(Error::State);
        }
        j.status = MoveStatus::Pending;
        Ok(())
    }
    /// # Safety
    /// Pin this metadata until is_drained, or retain it indefinitely if
    /// ownership becomes uncertain. Use the SAME serialized ObjectMemory for
    /// every call. Join all compute/MMU/data users and release their leases
    /// before begin; exclude external users through terminal publication.
    pub unsafe fn begin<const O: usize, const R: usize>(
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
        id: ObjectId,
        tier: Tier,
        alignment: u64,
        step_id: u64,
    ) -> Result<()> {
        self.begin_within(memory, id, tier, alignment, None, step_id)
    }
    /// As begin, with an explicit destination namespace in the same table.
    /// # Safety
    /// The identical stable-metadata, memory and joined-user contract applies.
    pub unsafe fn begin_within<const O: usize, const R: usize>(
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
        id: ObjectId,
        tier: Tier,
        alignment: u64,
        within: Option<Range>,
        step_id: u64,
    ) -> Result<()> {
        let j = self.get_unchecked_mut();
        if j.step.is_some() || j.plan.is_some() || j.status != MoveStatus::Pending {
            return Err(Error::State);
        }
        let mut step = Step::open(step_id, &[])?;
        let object = memory.get(id).map_err(admission)?;
        if !matches!(
            (object.location.tier, tier),
            (Tier::Ram, Tier::Disk) | (Tier::Disk, Tier::Ram)
        ) {
            return Err(Error::Invalid);
        }
        let plan = match within {
            Some(range) => memory.begin_move_within(id, tier, alignment, range),
            None => memory.begin_move(id, tier, alignment),
        }
        .map_err(admission)?;
        if let Err(error) = j.device.validate_plan(&plan) {
            if let Err((_, plan)) = memory.abort_move(plan) {
                j.plan = Some(plan);
                j.status = MoveStatus::Quarantined;
                return Err(Error::Quarantined);
            }
            return Err(error);
        }
        j.plan = Some(plan);
        // The reservation lives in this pinned metadata through the Step.
        let plan = &*(j.plan.as_ref().unwrap() as *const Move);
        step.append(Node {
            device: 0,
            op: Op::Move { plan },
            after: &[],
        })?;
        step.seal()?;
        j.step = Some(step);
        Ok(())
    }
    /// Atomically exchange the caller's sole source pin for this original
    /// relocation plan. No unpinned window exists before reservation. A normal
    /// admission refusal restores the pin in `source`; uncertainty retains the
    /// plan here and leaves it empty. The caller can reconstruct its RamBuffer
    /// from the returned pin without another allocation or pin count change.
    /// # Safety
    /// As for begin_within. In particular every old GPU mapping and CPU/DMA
    /// user of this pin has actually drained before this call.
    pub unsafe fn begin_from_lease<const O: usize, const R: usize>(
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
        source: &mut Option<memory::Lease>,
        tier: Tier,
        alignment: u64,
        within: Option<Range>,
        step_id: u64,
    ) -> Result<()> {
        let j = self.get_unchecked_mut();
        if j.step.is_some() || j.plan.is_some() || j.status != MoveStatus::Pending {
            return Err(Error::State);
        }
        let mut step = Step::open(step_id, &[])?;
        let object = memory
            .pinned(source.as_ref().ok_or(Error::State)?)
            .map_err(admission)?;
        if !matches!(
            (object.location.tier, tier),
            (Tier::Ram, Tier::Disk) | (Tier::Disk, Tier::Ram)
        ) {
            return Err(Error::Invalid);
        }
        let lease = source.take().unwrap();
        let plan = match memory.begin_move_from_lease_within(lease, tier, alignment, within) {
            Ok(plan) => plan,
            Err((error, lease)) => {
                *source = Some(lease);
                return Err(admission(error));
            }
        };
        if let Err(error) = j.device.validate_plan(&plan) {
            if let Err((_, plan)) = memory.abort_move(plan) {
                j.plan = Some(plan);
                j.status = MoveStatus::Quarantined;
                return Err(Error::Quarantined);
            }
            // No callback or external borrower runs in this owner operation.
            // Abort does not change the original Object's placement/version.
            match memory.pin(object.id) {
                Ok(lease) => *source = Some(lease),
                Err(_) => {
                    j.status = MoveStatus::Quarantined;
                    return Err(Error::Quarantined);
                }
            }
            return Err(error);
        }
        j.plan = Some(plan);
        let plan = &*(j.plan.as_ref().unwrap() as *const Move);
        if step
            .append(Node {
                device: 0,
                op: Op::Move { plan },
                after: &[],
            })
            .and_then(|_| step.seal())
            .is_err()
        {
            j.step = Some(step);
            j.status = MoveStatus::Quarantined;
            return Err(Error::Quarantined);
        }
        j.step = Some(step);
        Ok(())
    }
    pub fn cancel(self: Pin<&mut Self>) -> Result<()> {
        let j = unsafe { self.get_unchecked_mut() };
        j.step.as_mut().ok_or(Error::State)?.cancel();
        Ok(())
    }
    fn quarantine<const O: usize, const R: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> MoveStatus {
        if let Some(step) = self.step.as_mut() {
            step.quarantine();
        }
        if let Some(plan) = self.plan.as_ref() {
            let _ = memory.quarantine(plan);
        }
        self.status = MoveStatus::Quarantined;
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
        if j.step.is_none() {
            return Err(Error::State);
        }
        match j.device.poll() {
            Ok(Some(done)) => {
                if j.step.as_mut().unwrap().complete(0, done).is_err() {
                    return Ok(j.quarantine(memory));
                }
            }
            Ok(None) => {}
            Err(_) => return Ok(j.quarantine(memory)),
        }
        if j.step
            .as_mut()
            .unwrap()
            .post_ready(&mut [&mut j.device])
            .is_err()
        {
            return Ok(j.quarantine(memory));
        }
        let status = match j.step.as_ref().unwrap().status() {
            Status::Complete => MoveStatus::Committed,
            Status::Cancelled => MoveStatus::Cancelled,
            Status::Failed(error) => MoveStatus::Failed(error),
            Status::Quarantined => return Ok(j.quarantine(memory)),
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
            return Ok(j.quarantine(memory));
        }
        j.status = status;
        Ok(status)
    }
}

#[cfg(test)]
#[path = "movement_tests.rs"]
mod tests;
