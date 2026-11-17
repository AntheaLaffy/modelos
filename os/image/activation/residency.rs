// SPDX-License-Identifier: MIT
//! An activation's RAM-tier parts, mapped for the GPU in place: no copy, no
//! second allocator. Each part is an existing RAM Object whose owner keeps it;
//! this owner holds only the reservation, the MMU ticket and the mapping, on
//! the same `Allocation` slots the other activation stages use.
use super::retirement::Allocation;
use crate::{
    gpu::{device::space::Space, page_tables::Mapping},
    memory::{self, ObjectId},
    Error, Result,
};

/// A graph Image's bank classes are Program, Tensor and Control
/// (`image::graph_loads::GraphBank`); one slot per class, plus one spare.
pub const PARTS: usize = 4;

#[must_use = "Retain the mappings through every reader, then retire them"]
pub struct Residency {
    slots: [Allocation; PARTS],
    count: usize,
    mapped: usize,
    mmu_error: Option<memory::Error>,
    failed: Option<Error>,
}
impl Residency {
    /// Reserve one GPU range per part. `parts` are `(object, bytes)` of RAM
    /// Objects whose owners outlive this Residency.
    /// # Safety
    /// The objects stay allocated and pinned until `retire` has finished.
    pub unsafe fn new(parts: &[(ObjectId, u64)], space: &mut Space<'_>) -> Result<Self> {
        if parts.is_empty() || parts.len() > PARTS {
            return Err(Error::Capacity);
        }
        let mut this = Self {
            slots: [Allocation::new(), Allocation::new(), Allocation::new(), Allocation::new()],
            count: parts.len(),
            mapped: 0,
            mmu_error: None,
            failed: None,
        };
        for (i, (object, bytes)) in parts.iter().enumerate() {
            let slot = &mut this.slots[i];
            slot.id = Some(*object);
            slot.reservation = Some(space.reserve(*bytes, 2 << 20).map_err(|e| {
                this.mmu_error = Some(e);
                Error::Capacity
            })?);
        }
        Ok(this)
    }
    /// One map or one MMU fence per owner pass; true once every part is mapped.
    pub fn poll(&mut self, space: &mut Space<'_>) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.mapped == self.count {
            return Ok(true);
        }
        let slot = &mut self.slots[self.mapped];
        if let Some(p) = slot.pending.take() {
            match p.finish(space) {
                Ok(m) => {
                    slot.mapped = Some(m);
                    self.mapped += 1;
                }
                Err((memory::Error::Busy, p)) => slot.pending = Some(p),
                Err((e, p)) => {
                    slot.pending = Some(p);
                    self.mmu_error = Some(e);
                    self.failed = Some(Error::Engine);
                    return Err(Error::Engine);
                }
            }
        } else {
            let r = slot.reservation.take().ok_or(Error::State)?;
            let id = slot.id.ok_or(Error::State)?;
            match unsafe { space.map(id, r) } {
                Ok(p) => slot.pending = Some(p),
                Err((e, r)) => {
                    slot.reservation = Some(r);
                    self.mmu_error = Some(e);
                    self.failed = Some(Error::Engine);
                    return Err(Error::Engine);
                }
            }
        }
        Ok(self.mapped == self.count)
    }
    /// Part `index`'s fenced mapping.
    pub fn mapping(&self, index: usize) -> Result<&'static Mapping> {
        if index >= self.mapped {
            return Err(Error::State);
        }
        let m = self.slots[index].mapped.as_ref().ok_or(Error::State)?.mapping();
        // The slot array lives in this owner, which the activation retains
        // for the mappings' whole life; the Mapping itself is the page-table
        // owner's, so the reference outlives this borrow.
        Ok(unsafe { &*(m as *const Mapping) })
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn mmu_error(&self) -> Option<memory::Error> {
        self.mmu_error
    }
}
