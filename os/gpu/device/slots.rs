// SPDX-License-Identifier: MIT
//! The GPU MMU as a Step device: a Map or Unmap Op is one batch of slots with
//! one shared MMU fence, complete once every fence has.
use crate::{
    gpu::device::space::Space,
    image::activation::retirement::Allocation,
    memory,
    resources::{Completion, Device, Op, Posted, SlotBatch, Status, Ticket, Work},
    step::{Node, Step},
    Error, Result,
};
/// The one Op a SlotDevice accepted and has not completed.
pub(crate) type Inflight = Option<(Ticket, Op<'static>, u64, Option<u64>)>;
pub(crate) struct SlotDevice<'a, 'c> {
    pub inflight: &'a mut Inflight,
    pub space: &'a mut Space<'c>,
}
impl Device for SlotDevice<'_, '_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.inflight.is_some() {
            return Ok(Posted::Busy);
        }
        *self.inflight = Some((
            ticket,
            match *op {
                Op::Map { batch } => Op::Map { batch },
                Op::Unmap { batch } => Op::Unmap { batch },
                _ => return Err(Error::Invalid),
            },
            crate::platform::envelope::now_ns(), None,
        ));
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        let Some((ticket, op, began, _)) = *self.inflight else {
            return Ok(None);
        };
        // Safety: `SlotBatch::new`'s contract, held until this completion.
        let done = match op {
            Op::Map { batch } => unsafe { self.map(batch) }?,
            Op::Unmap { batch } => unsafe { self.unmap(batch) }?,
            _ => return Err(Error::Invalid),
        };
        if !done {
            return Ok(None);
        }
        let now = crate::platform::envelope::now_ns();
        let (_, _, _, fence) = self.inflight.take().unwrap();
        crate::image::activation::timing::observe(2, now.saturating_sub(began));
        if let Some(begin) = fence { crate::image::activation::timing::observe(3, now.saturating_sub(begin)); }
        Ok(Some(Completion { ticket, result: Ok(()), busy_ns: now.saturating_sub(began) }))
    }
}
impl SlotDevice<'_, '_> {
    /// Map the batch's slots that hold an Object and its VA: all PTE writes,
    /// then one MMU invalidate that fences them together (the MMU runs one at
    /// a time), then their fences polled. Slots already mapped or holding
    /// nothing are passed over. Only a refused map post is `Capacity` and
    /// retryable: the Object records ran out.
    unsafe fn map(&mut self, batch: SlotBatch) -> Result<bool> {
        let (slots, indices) = batch.parts();
        for slot in indices.clone().map(|i| &mut *slots.add(i)) {
            if slot.pending.is_some() || slot.mapped.is_some() {
                continue;
            }
            let Some(id) = slot.id else { continue };
            let Some(reservation) = slot.reservation.take() else { continue };
            match self.space.map(id, 0, reservation) {
                Ok(pending) => slot.pending = Some(pending),
                Err((error, reservation)) => {
                    slot.reservation = Some(reservation);
                    return Err(if error == memory::Error::Capacity {
                        Error::Capacity
                    } else {
                        Error::Engine
                    });
                }
            }
        }
        self.share_fence(slots, indices.clone())?;
        let mut done = true;
        for slot in indices.map(|i| &mut *slots.add(i)) {
            let Some(pending) = slot.pending.take() else { continue };
            match pending.finish(self.space) {
                Ok(mapped) => slot.mapped = Some(mapped),
                Err((error, pending)) => {
                    slot.pending = Some(pending);
                    if error != memory::Error::Busy {
                        return Err(Error::Engine);
                    }
                    done = false;
                }
            }
        }
        Ok(done)
    }
    /// Unmap the batch's mapped slots, share one MMU fence, then release each
    /// slot's VA and backing, last slot first. Done once all hold nothing.
    unsafe fn unmap(&mut self, batch: SlotBatch) -> Result<bool> {
        let (slots, indices) = batch.parts();
        for slot in indices.clone().map(|i| &mut *slots.add(i)) {
            if let Some(mapped) = slot.mapped.take() {
                match mapped.unmap(self.space) {
                    Ok(unmapping) => slot.retiring = Some(unmapping),
                    Err((_, mapped)) => {
                        slot.mapped = Some(mapped);
                        return Err(Error::Engine);
                    }
                }
            }
        }
        self.share_fence(slots, indices.clone())?;
        let mut done = true;
        for i in indices.rev() {
            done &= (*slots.add(i)).retire(self.space)?;
        }
        Ok(done)
    }
    /// One invalidate for every map or unmap of the batch still without its
    /// own fence; while the MMU runs an earlier one they stay unfenced.
    unsafe fn share_fence(
        &mut self,
        slots: *mut Allocation,
        indices: impl Iterator<Item = usize> + Clone,
    ) -> Result<()> {
        let unfenced = |i: usize| {
            let slot = &*slots.add(i);
            slot.pending.as_ref().is_some_and(|p| p.mapping.unfenced())
                || slot.retiring.as_ref().and_then(|r| r.pending.as_ref()).is_some_and(|p| p.unfenced())
        };
        if !indices.clone().any(unfenced) {
            return Ok(());
        }
        if let Some(fence) = self.space.invalidate().map_err(|_| Error::Engine)? {
            if let Some((_, _, _, began)) = self.inflight.as_mut() {
                began.get_or_insert(crate::platform::envelope::now_ns());
            }
            for slot in indices.map(|i| &mut *slots.add(i)) {
                if let Some(pending) = slot.pending.as_mut() {
                    pending.mapping.adopt(fence);
                }
                if let Some(retiring) = slot.retiring.as_mut().and_then(|r| r.pending.as_mut()) {
                    retiring.adopt(fence);
                }
            }
        }
        Ok(())
    }
}
/// One batch as its own Step, driven a pass at a time by the owner that holds
/// the slots until the batch is fenced.
#[derive(Default)]
pub(crate) struct SlotStep(Option<(Step<'static>, Inflight)>);
impl SlotStep {
    pub(crate) const EMPTY: Self = Self(None);
    /// Map the batch. `Ok(true)` once every map is fenced; the Step is gone
    /// and the next call opens another. A refused map post is `Capacity` and
    /// a later call retries it.
    /// # Safety
    /// `SlotBatch::new`'s contract, until this returns `true`.
    pub(crate) unsafe fn map(&mut self, batch: SlotBatch, space: &mut Space<'_>) -> Result<bool> {
        self.drive(Op::Map { batch }, space)
    }
    /// Unmap the batch and release what its slots hold, as for `map`.
    /// # Safety
    /// `SlotBatch::new`'s contract, and every old model reader is detached.
    pub(crate) unsafe fn unmap(&mut self, batch: SlotBatch, space: &mut Space<'_>) -> Result<bool> {
        self.drive(Op::Unmap { batch }, space)
    }
    /// An error leaves nothing open: the slots hold the state, and the next
    /// call opens its own batch.
    fn drive(&mut self, op: Op<'static>, space: &mut Space<'_>) -> Result<bool> {
        let (step, inflight) = match &mut self.0 {
            Some(open) => open,
            none => {
                let node = Node { device: 0, op, after: 0 };
                none.insert((Step::new(1, &[node], &[])?, None))
            }
        };
        let mut slots = SlotDevice { inflight, space };
        let posted = step.post_ready(&mut [&mut slots]).map(drop);
        let done = posted.and_then(|()| slots.poll()).and_then(|done| match done {
            Some(done) => step.complete(0, done),
            None => Ok(()),
        });
        if done.is_err() || step.status() == Status::Complete {
            self.0 = None;
        }
        done.map(|()| self.0.is_none())
    }
}
