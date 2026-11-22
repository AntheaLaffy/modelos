// SPDX-License-Identifier: MIT
//! Stable-VA relocation. Data transport belongs to the Step executor; this
//! transaction owns both backing ranges through its copy and MMU completions.
use super::*;
use crate::memory::{Move, Object};

// All admitted VAs are below2^57. This sentinel also preserves valid VA0,
// and keeps the retained error proof compact without heap allocation.
const NO_ALIAS: u64 = u64::MAX;

#[must_use = "Retain the relocation until copied and rebound, or cancel after all users fence"]
pub struct Relocation {
    plan: Move,
    va: u64,
    root: Location,
    granule: u64,
    copy_alias: u64,
}

/// A completion consumes its relocation. It cannot be detached, reused after
/// cancellation or supplied to a different move.
pub struct CopyComplete {
    movement: Relocation,
}

#[must_use = "Poll the MMU completion before publishing placement or reusing either range"]
pub struct PendingRelocation<F> {
    movement: Relocation,
    fence: Option<F>,
    publish_destination: bool,
}

#[must_use = "Fence the copy destination's MMU update before posting DMA"]
pub struct PendingCopyDestination<F> {
    movement: Relocation,
    fence: Option<F>,
}

impl<const T: usize> PageTables<T> {
    pub fn begin_relocation<const O: usize, const R: usize>(
        &self,
        memory: &mut ObjectMemory<O, R>,
        mapping: Mapping,
        tier: Tier,
        _quiescent: &Quiescent,
    ) -> Result<Relocation, (Error, Mapping)> {
        if mapping.root != self.root {
            return Err((Error::Stale, mapping));
        }
        // Relocation moves a whole Object under one mapping; a part mapping
        // shares its Object with others.
        if mapping.offset != 0 {
            return Err((Error::Invalid, mapping));
        }
        if let Err(error) = self
            .check(mapping.va, mapping.bytes)
            .and_then(|()| aperture(tier).map(|_| ()))
        {
            return Err((error, mapping));
        }
        let Mapping {
            id,
            offset: _,
            va,
            bytes,
            root,
            granule,
            lease,
        } = mapping;
        let plan = match memory.begin_move_from_lease(lease, tier, granule) {
            Ok(plan) => plan,
            Err((error, lease)) => {
                return Err((
                    error,
                    Mapping {
                        offset: 0,
                        id,
                        va,
                        bytes,
                        root,
                        granule,
                        lease,
                    },
                ))
            }
        };
        let destination = plan.destination();
        if destination
            .address
            .checked_add(bytes)
            .is_none_or(|end| end > 1 << 52)
        {
            // Nothing was submitted or published. Returning the old mapping
            // restores its unique lease; failed admission never leaks a pin.
            memory
                .abort_move(plan)
                .expect("unpublished relocation invariant");
            let lease = memory.pin(id).expect("restored relocation lease invariant");
            return Err((
                Error::Invalid,
                Mapping {
                    offset: 0,
                    id,
                    va,
                    bytes,
                    root,
                    granule,
                    lease,
                },
            ));
        }
        Ok(Relocation {
            plan,
            va,
            root,
            granule,
            copy_alias: NO_ALIAS,
        })
    }
}

impl Relocation {
    /// Available after map_copy_destination's MMU completion. The returned
    /// alias is exclusively owned by this move, not an independent allocation.
    pub fn copy_destination(&self) -> Option<u64> {
        (self.copy_alias != NO_ALIAS).then_some(self.copy_alias)
    }

    pub fn map_copy_destination<const O: usize, const R: usize, const T: usize, H: Hardware>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
        va: u64,
        _quiescent: &Quiescent,
    ) -> Result<PendingCopyDestination<H::Fence>, (Error, Self)> {
        if let Err(error) = self
            .check(tables)
            .and_then(|()| tables.check(va, self.plan.object().bytes))
        {
            return Err((error, self));
        }
        let bytes = self.plan.object().bytes;
        if self.copy_alias != NO_ALIAS || va < self.va + bytes && self.va < va + bytes {
            return Err((Error::Busy, self));
        }
        match tables.map_backing(memory, hw, self.plan.destination(), bytes, va, self.granule) {
            Ok(fence) => {
                self.copy_alias = va;
                Ok(PendingCopyDestination {
                    movement: self,
                    fence,
                })
            }
            Err(error) => {
                if tables.uncertain {
                    self.copy_alias = va;
                    memory
                        .quarantine(&self.plan)
                        .expect("retained copy alias invariant");
                }
                Err((error, self))
            }
        }
    }

    /// Fence all DMA first. Unmap the temporary alias and invalidate before
    /// releasing destination storage; the original mapping stays unchanged.
    pub fn cancel_alias<const O: usize, const R: usize, const T: usize, H: Hardware>(
        self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
        quiescent: &Quiescent,
    ) -> Result<PendingRelocation<H::Fence>, (Error, Self)> {
        if self.copy_alias == NO_ALIAS {
            return Err((Error::Invalid, self));
        }
        self.update(memory, tables, hw, quiescent, false)
    }
    pub fn object(&self) -> Object {
        self.plan.object()
    }
    pub fn destination(&self) -> Location {
        self.plan.destination()
    }
    pub fn virtual_address(&self) -> u64 {
        self.va
    }

    /// # Safety
    /// The entire source object's bytes must have reached the reserved
    /// destination through an actual completed data-copy fence. No copy or
    /// worker may still access either range. A posted DMA alone is not enough.
    /// ```compile_fail
    /// use modelos_gpu_memory::Relocation;
    /// fn twice(movement: Relocation) {
    ///     let completed = unsafe { movement.after_copy_fence() };
    ///     let reused = unsafe { movement.after_copy_fence() };
    /// }
    /// ```
    pub unsafe fn after_copy_fence(self) -> CopyComplete {
        CopyComplete { movement: self }
    }

    /// Only before PTE publication; the owner fences every copy/user first.
    pub fn cancel<const O: usize, const R: usize, const T: usize>(
        self,
        memory: &mut ObjectMemory<O, R>,
        tables: &PageTables<T>,
        _quiescent: &Quiescent,
    ) -> Result<Mapping, (Error, Self)> {
        if let Err(error) = self.check(tables) {
            return Err((error, self));
        }
        if self.copy_alias != NO_ALIAS {
            return Err((Error::Busy, self));
        }
        let Self {
            plan,
            va,
            root,
            granule,
            copy_alias,
        } = self;
        let object = plan.object();
        if let Err((error, plan)) = memory.abort_move(plan) {
            return Err((
                error,
                Self {
                    plan,
                    va,
                    root,
                    granule,
                    copy_alias,
                },
            ));
        }
        let lease = memory
            .pin(object.id)
            .expect("cancelled relocation lease invariant");
        Ok(Mapping {
            offset: 0,
            id: object.id,
            va,
            root,
            bytes: object.bytes,
            granule,
            lease,
        })
    }
    fn check<const T: usize>(&self, tables: &PageTables<T>) -> Result<(), Error> {
        if self.root != tables.root {
            return Err(Error::Stale);
        }
        tables.check(self.va, self.plan.object().bytes)
    }

    fn update<const O: usize, const R: usize, const T: usize, H: Hardware>(
        self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
        _quiescent: &Quiescent,
        publish_destination: bool,
    ) -> Result<PendingRelocation<H::Fence>, (Error, Self)> {
        let object = self.plan.object();
        if let Err(error) = self.check(tables) {
            return Err((error, self));
        }
        // Inspect every existing PTE before changing any. The mapping lease
        // must still name this exact backing, not a third-party alias. No new
        // directories are allocated during replacement.
        let preflight = (|| {
            for (va, location) in [
                Some((self.va, object.location)),
                self.copy_destination()
                    .map(|va| (va, self.plan.destination())),
            ]
            .into_iter()
            .flatten()
            {
                let mut entries = [0; 512];
                for (start, length, leaf) in runs(object.bytes, self.granule) {
                    let mut offset = start;
                    while offset < start + length {
                        let slot = tables
                            .slot(memory, hw, va + offset, false, leaf)?
                            .ok_or(Error::Invalid)?;
                        let count = leaf_count(va + offset, start + length - offset, leaf);
                        let stride = leaf_stride(leaf);
                        hw.read_entries(slot, &mut entries[..count * stride])?;
                        for (index, entry) in
                            entries[..count * stride].chunks_exact(stride).enumerate()
                        {
                            if entry[0]
                                != pte(at(
                                    location.tier,
                                    location.address + offset + index as u64 * leaf,
                                ))
                                || entry[1..].iter().any(|v| *v != 0)
                            {
                                return Err(Error::Stale);
                            }
                        }
                        offset += count as u64 * leaf;
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = preflight {
            return Err((error, self));
        }
        let result = (|| {
            for (va, location) in [
                publish_destination.then_some((self.va, Some(self.plan.destination()))),
                self.copy_destination().map(|va| (va, None)),
            ]
            .into_iter()
            .flatten()
            {
                let mut entries = [0; 512];
                for (start, length, leaf) in runs(object.bytes, self.granule) {
                    let mut offset = start;
                    while offset < start + length {
                        let slot = tables
                            .slot(memory, hw, va + offset, false, leaf)?
                            .ok_or(Error::Invalid)?;
                        let count = leaf_count(va + offset, start + length - offset, leaf);
                        let stride = leaf_stride(leaf);
                        for index in 0..count {
                            entries[index * stride] = location.map_or(0, |location| {
                                pte(at(
                                    location.tier,
                                    location.address + offset + index as u64 * leaf,
                                ))
                            });
                        }
                        hw.write_entries(slot, &entries[..count * stride])?;
                        offset += count as u64 * leaf;
                    }
                }
            }
            hw.flush()?;
            match hw.invalidate(self.root) {
                Ok(fence) => Ok(Some(fence)),
                Err(Error::Busy) => Ok(None),
                Err(error) => Err(error),
            }
        })();
        match result {
            Ok(fence) => Ok(PendingRelocation {
                movement: self,
                fence,
                publish_destination,
            }),
            Err(error) => {
                tables.uncertain = true;
                memory
                    .quarantine(&self.plan)
                    .expect("relocation reservation invariant");
                Err((error, self))
            }
        }
    }
}

impl CopyComplete {
    pub fn cancel_alias<const O: usize, const R: usize, const T: usize, H: Hardware>(
        self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
        quiescent: &Quiescent,
    ) -> Result<PendingRelocation<H::Fence>, (Error, Self)> {
        self.movement
            .cancel_alias(memory, tables, hw, quiescent)
            .map_err(|(error, movement)| (error, Self { movement }))
    }
    pub fn publish<const O: usize, const R: usize, const T: usize, H: Hardware>(
        self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
        quiescent: &Quiescent,
    ) -> Result<PendingRelocation<H::Fence>, (Error, Self)> {
        self.movement
            .update(memory, tables, hw, quiescent, true)
            .map_err(|(error, movement)| (error, Self { movement }))
    }
    pub fn cancel<const O: usize, const R: usize, const T: usize>(
        self,
        memory: &mut ObjectMemory<O, R>,
        tables: &PageTables<T>,
        quiescent: &Quiescent,
    ) -> Result<Mapping, (Error, Self)> {
        self.movement
            .cancel(memory, tables, quiescent)
            .map_err(|(error, movement)| (error, Self { movement }))
    }
}

impl<F> PendingCopyDestination<F> {
    pub fn finish<const O: usize, const R: usize, const T: usize, H: Hardware<Fence = F>>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Relocation, (Error, Self)> {
        if let Err(error) = self.movement.check(tables) {
            return Err((error, self));
        }
        let result = (|| {
            if self.fence.is_none() {
                self.fence = Some(hw.invalidate(self.movement.root)?);
            }
            if !hw.completed(self.fence.as_ref().unwrap())? {
                return Err(Error::Busy);
            }
            Ok(())
        })();
        if let Err(error) = result {
            if error != Error::Busy {
                tables.uncertain = true;
                memory
                    .quarantine(&self.movement.plan)
                    .expect("retained copy alias invariant");
            }
            return Err((error, self));
        }
        Ok(self.movement)
    }
}

impl<F> PendingRelocation<F> {
    pub fn finish<const O: usize, const R: usize, const T: usize, H: Hardware<Fence = F>>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Mapping, (Error, Self)> {
        if let Err(error) = self.movement.check(tables) {
            return Err((error, self));
        }
        let result = (|| {
            if self.fence.is_none() {
                self.fence = Some(hw.invalidate(self.movement.root)?);
            }
            if !hw.completed(self.fence.as_ref().unwrap())? {
                return Err(Error::Busy);
            }
            Ok(())
        })();
        if let Err(error) = result {
            if error != Error::Busy {
                tables.uncertain = true;
                memory
                    .quarantine(&self.movement.plan)
                    .expect("relocation reservation invariant");
            }
            return Err((error, self));
        }
        let Relocation {
            plan,
            va,
            root,
            granule,
            copy_alias: _,
        } = self.movement;
        let object = plan.object();
        if self.publish_destination {
            memory.commit_move(plan)
        } else {
            memory.abort_move(plan)
        }
        .expect("fenced relocation placement invariant");
        let lease = memory
            .pin(object.id)
            .expect("rebound relocation lease invariant");
        Ok(Mapping {
            offset: 0,
            id: object.id,
            va,
            root,
            bytes: object.bytes,
            granule,
            lease,
        })
    }
}
