// SPDX-License-Identifier: MIT
//! Resource retirement shared by the original Image stages. A mapping's MMU
//! fence precedes backing release; every refusal returns ownership to the same field.
use crate::{
    gpu::device::space::{Mapped, Pending, Reservation, Space, Unmapping},
    memory::{ObjectId, Tier},
    platform::objects,
    memory::{CoherentRam, MemoryRegion},
    Error, Result,
};
/// One Image allocation slot shared by initialization and retirement owners.
/// It stores original capabilities, not another object table or allocator.
pub(crate) struct Allocation {
    pub id: Option<ObjectId>,
    // Direct allocator grants (KV and native targets) have no RAM region owner.
    owns_object: bool,
    pub reservation: Option<Reservation>,
    pub pending: Option<Pending>,
    pub mapped: Option<Mapped>,
    retiring: Option<Unmapping>,
    /// Release keeps this KV extent charged instead of freeing it: a growth
    /// that extends the KV adopts it (`Resources::keep_kv`).
    keep: bool,
    pub(crate) kept: Option<ObjectId>,
}
impl Allocation {
    pub fn new() -> Self {
        Self {
            id: None,
            owns_object: false,
            reservation: None,
            pending: None,
            mapped: None,
            retiring: None,
            keep: false,
            kept: None,
        }
    }
    /// Keep this slot's direct grant charged when it retires (`kept`).
    pub(crate) fn keep_backing(&mut self) -> Result<()> {
        if self.id.is_none() || !self.owns_object {
            return Err(Error::State);
        }
        self.keep = true;
        Ok(())
    }
    /// Adopt a direct ObjectMemory grant, including a RAM KV extent or native
    /// tensor target. Other RAM ids only borrow a RAM region's backing.
    pub(crate) fn adopt(&mut self, id: ObjectId) -> Result<()> {
        if self.has_ownership() {
            return Err(Error::State);
        }
        self.id = Some(id);
        self.owns_object = true;
        Ok(())
    }
    /// After the slot's real unmap and VA retirement, release its backing.
    /// ObjectMemory still refuses any outstanding Request or device pin. A
    /// refusal keeps the exact grant here; borrowed RAM stays with RAM region.
    fn release_backing(
        &mut self,
        object: crate::memory::Object,
        free: impl FnOnce(ObjectId) -> crate::memory::Result<()>,
    ) -> crate::memory::Result<()> {
        let Some(id) = self.id else {
            return Ok(());
        };
        if self.keep && self.owns_object {
            // Unmapped and its VA retired: the extending growth adopts it.
            self.kept = Some(id);
        } else if object.location.tier == Tier::Vram || self.owns_object {
            free(id)?;
        }
        self.id = None;
        self.owns_object = false;
        self.keep = false;
        Ok(())
    }
    /// Includes a retirement whose Mapping already moved into the real MMU Step.
    pub fn has_ownership(&self) -> bool {
        self.id.is_some()
            || self.reservation.is_some()
            || self.pending.is_some()
            || self.mapped.is_some()
            || self.retiring.is_some()
    }
    /// # Safety
    /// All old model users and typed views have been detached after actual
    /// drainage. The containing charged frame stays live through this operation.
    pub unsafe fn retire(&mut self, space: &mut Space<'_>) -> crate::Result<bool> {
        if self.pending.is_some() {
            return Err(crate::Error::State);
        }
        if let Some(mapped) = self.mapped.take() {
            match mapped.unmap(space) {
                Ok(unmapping) => self.retiring = Some(unmapping),
                Err((_, mapped)) => {
                    self.mapped = Some(mapped);
                    return Err(crate::Error::Engine);
                }
            }
        }
        if let Some(retiring) = self.retiring.as_mut() {
            if !retiring.poll(space).map_err(|_| crate::Error::Engine)? {
                return Ok(false);
            }
            self.retiring = None;
        }
        if let Some(reservation) = self.reservation.take() {
            if let Err((_e, r)) = space.release(reservation) {
                self.reservation = Some(r);
                return Err(crate::Error::Engine);
            }
        }
        if let Some(id) = self.id {
            let object = objects::with_memory(|m| m.get(id)).map_err(|_| crate::Error::Invalid)?;
            #[cfg(all(feature = "kernel", target_os = "none"))]
            let released_ram =
                if self.owns_object && !self.keep && object.location.tier == Tier::Ram {
                    Some(objects::with_memory(|m| m.owner(id)).map_err(|_| Error::State)?)
                } else {
                    None
                };
            self.release_backing(object, |id| space.free(id))
                .map_err(|_| crate::Error::Engine)?;
            #[cfg(all(feature = "kernel", target_os = "none"))]
            if let Some(instance) = released_ram {
                crate::log::note(
                    b"ROLE_NATIVE_RAM_RELEASE instance=",
                    &[
                        (b"", instance),
                        (b" object=", u64::from(id.slot)),
                        (b" bytes=", object.bytes),
                        (
                            b" ram_free=",
                            objects::with_memory(|m| m.stats(Tier::Ram).free_bytes),
                        ),
                    ],
                );
            }
        }
        Ok(true)
    }
}

/// Map the `slots` at `indices` that hold an Object and its VA as one
/// batch: all PTE writes, then one MMU invalidate of all VA that fences them
/// together (the MMU runs one invalidate at a time), then their fences
/// polled in one pass. Slots already mapped or holding nothing are passed
/// over. `Ok(true)` once every slot is fenced. An error is the MMU's, `true`
/// when it came from a finish, with that slot's capabilities back in place.
/// # Safety
/// As for `Space::map`: nothing uses a slot's VA until it is fenced. Each
/// index names a distinct live slot.
pub(crate) unsafe fn map_all(
    slots: *mut Allocation,
    indices: impl Iterator<Item = usize> + Clone,
    space: &mut Space<'_>,
) -> core::result::Result<bool, (crate::memory::Error, bool)> {
    for slot in indices.clone().map(|i| &mut *slots.add(i)) {
        if slot.pending.is_some() || slot.mapped.is_some() {
            continue;
        }
        let Some(id) = slot.id else { continue };
        let Some(reservation) = slot.reservation.take() else { continue };
        match space.map(id, reservation) {
            Ok(pending) => slot.pending = Some(pending),
            Err((error, reservation)) => {
                slot.reservation = Some(reservation);
                return Err((error, false));
            }
        }
    }
    share_fence(slots, indices.clone(), space).map_err(|error| (error, true))?;
    let mut done = true;
    for slot in indices.map(|i| &mut *slots.add(i)) {
        let Some(pending) = slot.pending.take() else { continue };
        match pending.finish(space) {
            Ok(mapped) => slot.mapped = Some(mapped),
            Err((error, pending)) => {
                slot.pending = Some(pending);
                if error != crate::memory::Error::Busy {
                    return Err((error, true));
                }
                done = false;
            }
        }
    }
    Ok(done)
}
/// One invalidate for every map or unmap of the batch still without its own
/// fence; while the MMU runs an earlier one they stay unfenced.
unsafe fn share_fence(
    slots: *mut Allocation,
    indices: impl Iterator<Item = usize> + Clone,
    space: &mut Space<'_>,
) -> crate::memory::Result<()> {
    let unfenced = |i: usize| {
        let slot = &*slots.add(i);
        slot.pending.as_ref().is_some_and(Pending::unfenced)
            || slot.retiring.as_ref().is_some_and(Unmapping::unfenced)
    };
    if !indices.clone().any(unfenced) {
        return Ok(());
    }
    if let Some(fence) = space.invalidate()? {
        for slot in indices.map(|i| &mut *slots.add(i)) {
            if let Some(pending) = slot.pending.as_mut() {
                pending.adopt(fence);
            }
            if let Some(retiring) = slot.retiring.as_mut() {
                retiring.adopt(fence);
            }
        }
    }
    Ok(())
}
/// Retire the `slots` at `indices` as one batch: all unmaps, one shared MMU
/// fence, then each slot's VA and backing released, last slot first.
/// `Ok(true)` once all of them hold nothing.
/// # Safety
/// The caller detached every old model reader. `slots` remains in its original
/// charged frame through all MMU operations and uncertain completions.
pub(crate) unsafe fn retire_all(
    slots: *mut Allocation,
    indices: impl DoubleEndedIterator<Item = usize> + Clone,
    space: &mut Space<'_>,
) -> Result<bool> {
    for slot in indices.clone().map(|i| &mut *slots.add(i)) {
        if slot.pending.is_some() {
            return Err(Error::State);
        }
        if let Some(mapped) = slot.mapped.take() {
            match mapped.unmap(space) {
                Ok(unmapping) => slot.retiring = Some(unmapping),
                Err((_, mapped)) => {
                    slot.mapped = Some(mapped);
                    return Err(Error::Engine);
                }
            }
        }
    }
    share_fence(slots, indices.clone(), space).map_err(|_| Error::Engine)?;
    let mut done = true;
    for i in indices.rev() {
        done &= (*slots.add(i)).retire(space)?;
    }
    Ok(done)
}
/// # Safety
/// Every original CPU/device/mapping user has actually drained or retired.
pub(crate) unsafe fn buffer(slot: &mut Option<MemoryRegion<CoherentRam>>) -> Result<()> {
    MemoryRegion::retire_slot(slot).map_err(|_| Error::Engine)
}

#[cfg(test)]
mod backing_tests {
    use super::Allocation;
    use crate::{
        gpu::{
            page_tables::{Hardware, PageTables, Quiescent},
            simulated::Mmu,
        },
        memory::{
            self,
            state::kv::{KvBacking, KvPool},
            Kind, Location, ObjectMemory, Range, Tier,
        },
    };
    const MIB: u64 = 1 << 20;
    const ALIGN: u64 = 2 * MIB;

    struct Delayed {
        mmu: Mmu,
        ready: bool,
    }
    impl Hardware for Delayed {
        type Fence = u64;
        fn read(&mut self, at: Location) -> memory::Result<u64> {
            self.mmu.read(at)
        }
        fn write(&mut self, at: Location, value: u64) -> memory::Result<()> {
            self.mmu.write(at, value)
        }
        fn flush(&mut self) -> memory::Result<()> {
            self.mmu.flush()
        }
        fn invalidate(&mut self, root: Location) -> memory::Result<u64> {
            self.mmu.invalidate(root)
        }
        fn completed(&mut self, _: &u64) -> memory::Result<bool> {
            Ok(self.ready)
        }
    }


    #[test]
    fn retired_ram_kv_extents_return_staging_room_after_request_and_mmu_fences() {
        retired_kv_extents_return_staging_room(false);
    }

    #[test]
    fn a_kept_kv_extent_stays_charged_for_the_growth_that_extends_it() {
        let mut memory = ObjectMemory::<16, 32>::new(197);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: ALIGN,
                    bytes: 16 * MIB,
                },
            )
            .unwrap();
        let backing = KvBacking::reserve(&mut memory, Tier::Ram, 8 * MIB, ALIGN, 8192, 1).unwrap();
        let extent = backing.extents()[0];
        let mut slot = Allocation::new();
        assert!(
            matches!(slot.keep_backing(), Err(crate::Error::State)),
            "no grant yet"
        );
        slot.adopt(extent.id).unwrap();
        slot.keep_backing().unwrap();
        assert_eq!(slot.release_backing(extent, |id| memory.free(id)), Ok(()));
        assert_eq!(memory.get(extent.id), Ok(extent), "charged, not freed");
        assert!(!slot.has_ownership());
        assert_eq!(slot.kept.take(), Some(extent.id));
        assert_eq!(slot.kept.take(), None);
        // A slot not told to keep frees its grant.
        let mut slot = Allocation::new();
        slot.adopt(extent.id).unwrap();
        assert_eq!(slot.release_backing(extent, |id| memory.free(id)), Ok(()));
        assert!(memory.get(extent.id).is_err());
        assert_eq!(slot.kept, None);
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 16 * MIB);
    }

    #[test]
    fn repeated_ram_pool_replacements_return_bytes_and_records_without_touching_neighbours() {
        let mut memory = ObjectMemory::<8, 16>::new(194);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: ALIGN,
                    bytes: 64 * MIB,
                },
            )
            .unwrap();
        let neighbour = memory
            .allocate(Kind::Tensor, Tier::Ram, 16 * MIB, ALIGN)
            .unwrap();
        let baseline = (memory.stats(Tier::Ram), memory.occupancy());
        for tokens in [8192, 16384, 32768, 8192, 16384, 32768] {
            let backing = KvBacking::reserve(
                &mut memory,
                Tier::Ram,
                u64::from(tokens) * 1024,
                ALIGN,
                tokens,
                1,
            )
            .unwrap();
            let mut pool = KvPool::<8>::from_backing(backing).ok().unwrap();
            let extents = pool.extents().to_vec();
            let request = pool
                .reserve(
                    &mut memory,
                    crate::Handle { slot: 0 },
                    crate::memory::state::KvDemand::new(1, 100, 100).unwrap(),
                )
                .unwrap();
            let mut slots: alloc::vec::Vec<_> = extents
                .iter()
                .map(|extent| {
                    let mut slot = Allocation::new();
                    slot.adopt(extent.id).unwrap();
                    slot
                })
                .collect();
            for (slot, extent) in slots.iter_mut().zip(&extents) {
                assert_eq!(
                    slot.release_backing(*extent, |id| memory.free(id)),
                    Err(memory::Error::Busy)
                );
            }
            pool.release(&mut memory, request).ok().unwrap();
            for (slot, extent) in slots.iter_mut().zip(&extents) {
                slot.release_backing(*extent, |id| memory.free(id)).unwrap();
            }
            drop(pool);
            assert_eq!((memory.stats(Tier::Ram), memory.occupancy()), baseline);
        }
        memory.free(neighbour).unwrap();
    }

    #[test]
    fn retired_mixed_tier_kv_returns_each_direct_grant_after_request_and_mmu_fences() {
        retired_kv_extents_return_staging_room(true);
    }


    fn retired_kv_extents_return_staging_room(mixed: bool) {
        let mut memory = ObjectMemory::<128, 256>::new(193);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: ALIGN,
                        bytes: 64 * MIB,
                    },
                )
                .unwrap();
        }
        let (hole_a_mib, neighbour_mib, hole_b_mib, guard_mib) = if mixed {
            (12, 32, 4, 16)
        } else {
            (8, 36, 8, 12)
        };
        let hole_a = memory
            .allocate(Kind::Tensor, Tier::Ram, hole_a_mib * MIB, ALIGN)
            .unwrap();
        let neighbour = memory
            .allocate(Kind::Tensor, Tier::Ram, neighbour_mib * MIB, ALIGN)
            .unwrap();
        let hole_b = memory
            .allocate(Kind::Tensor, Tier::Ram, hole_b_mib * MIB, ALIGN)
            .unwrap();
        let guard = memory
            .allocate(Kind::Tensor, Tier::Ram, guard_mib * MIB, ALIGN)
            .unwrap();
        let neighbour_pin = memory.pin(neighbour).unwrap();
        memory.free(hole_a).unwrap();
        memory.free(hole_b).unwrap();
        let baseline = (memory.stats(Tier::Ram), memory.occupancy());
        let backing = if mixed {
            KvBacking::reserve_split(
                &mut memory,
                &[Tier::Vram, Tier::Ram],
                &[8 * MIB, 12 * MIB],
                ALIGN,
                8192,
                1,
            )
            .unwrap()
        } else {
            KvBacking::reserve(&mut memory, Tier::Ram, 12 * MIB, ALIGN, 8192, 1).unwrap()
        };
        let mut pool = KvPool::<32>::from_backing(backing).ok().unwrap();
        let extents = pool.extents().to_vec();
        assert_eq!(extents.len(), 2);
        assert_eq!(
            extents[0].location.tier,
            if mixed { Tier::Vram } else { Tier::Ram }
        );
        assert_eq!(extents[1].location.tier, Tier::Ram);
        let mut slots: alloc::vec::Vec<_> = extents
            .iter()
            .map(|extent| {
                let mut slot = Allocation::new();
                slot.adopt(extent.id).unwrap();
                slot
            })
            .collect();
        let request = pool
            .reserve(
                &mut memory,
                crate::Handle {
                    slot: 0,
                },
                crate::memory::state::KvDemand::new(1, 4000, 96).unwrap(),
            )
            .unwrap();
        let mut request = Some(request);
        assert_eq!(
            memory.allocate(Kind::Tensor, Tier::Ram, 8 * MIB, ALIGN),
            Err(memory::Error::NoSpace)
        );
        let root = Location {
            tier: Tier::Vram,
            address: 0x1000,
        };
        let mut tables = PageTables::<128>::new_in(
            root,
            Range {
                address: 1 << 30,
                bytes: pool.bytes(),
            },
            Tier::Vram,
        );
        let quiet = unsafe { Quiescent::after_work_fence() };
        let mut hw = Delayed {
            mmu: Mmu::default(),
            ready: true,
        };
        let mut va = 1 << 30;
        let mut maps = alloc::vec::Vec::new();
        for extent in &extents {
            let mapping = tables
                .map(&mut memory, &mut hw, extent.id, va, &quiet)
                .unwrap()
                .finish(&mut tables, &mut hw)
                .ok()
                .unwrap();
            va += extent.bytes;
            maps.push(mapping);
        }
        hw.ready = false;
        let mut unmaps = alloc::vec::Vec::new();
        for mapping in maps {
            let pending = tables
                .unmap(&mut memory, &mut hw, mapping, &quiet)
                .ok()
                .unwrap();
            let (error, pending) = pending
                .finish(&mut tables, &mut hw)
                .err()
                .unwrap();
            assert_eq!(error, memory::Error::Busy);
            unmaps.push(pending);
        }
        if !mixed {
            pool.release(&mut memory, request.take().unwrap())
                .ok()
                .unwrap();
        }
        for (slot, extent) in slots.iter_mut().zip(&extents) {
            assert_eq!(
                slot.release_backing(*extent, |id| memory.free(id)),
                Err(memory::Error::Busy)
            );
            assert_eq!(slot.id, Some(extent.id));
            assert!(slot.owns_object);
        }
        hw.ready = true;
        for pending in unmaps {
            pending
                .finish(&mut tables, &mut hw)
                .ok()
                .unwrap()
                .release(&mut memory);
        }
        if let Some(request) = request.take() {
            // The mixed Request survives the MMU fence. Its pins still
            // prevent either backing from being returned to the allocator.
            for (slot, extent) in slots.iter_mut().zip(&extents) {
                assert_eq!(
                    slot.release_backing(*extent, |id| memory.free(id)),
                    Err(memory::Error::Busy)
                );
                assert_eq!(slot.id, Some(extent.id));
                assert!(slot.owns_object);
            }
            pool.release(&mut memory, request).ok().unwrap();
        }
        let held_records = memory.occupancy();
        let held_vram_free = memory.stats(Tier::Vram).free_bytes;
        let owned_vram: u64 = extents
            .iter()
            .filter(|extent| extent.location.tier == Tier::Vram)
            .map(|extent| extent.bytes)
            .sum();
        for (slot, extent) in slots.iter_mut().zip(&extents) {
            slot.release_backing(*extent, |id| memory.free(id)).unwrap();
            assert!(slot.id.is_none());
            assert!(!slot.owns_object);
            assert!(matches!(memory.get(extent.id), Err(memory::Error::Missing)));
        }
        // Resources drops only pool metadata after its Allocation slots retire.
        // It must not need a second pool retire to return the physical grants.
        drop(pool);
        assert_eq!(memory.stats(Tier::Ram), baseline.0);
        assert_eq!(
            memory.stats(Tier::Vram).free_bytes,
            held_vram_free + owned_vram
        );
        assert_eq!(
            memory.occupancy(),
            (
                held_records.0 - extents.len(),
                held_records.1 + extents.len()
            )
        );
        let staging_a = memory
            .allocate(Kind::Tensor, Tier::Ram, 8 * MIB, ALIGN)
            .unwrap();
        let staging_b = memory
            .allocate(Kind::Tensor, Tier::Ram, 4 * MIB, ALIGN)
            .unwrap();
        assert_eq!(memory.get(neighbour).unwrap().bytes, neighbour_mib * MIB);
        assert_eq!(memory.get(guard).unwrap().bytes, guard_mib * MIB);
        memory.free(staging_a).unwrap();
        memory.free(staging_b).unwrap();
        memory.unpin(neighbour_pin).unwrap();
        memory.free(neighbour).unwrap();
        memory.free(guard).unwrap();
    }

    #[test]
    fn raw_ram_target_refusals_keep_the_grant_but_a_borrowed_buffer_keeps_its_owner() {
        use crate::{memory::MemoryRegion, platform::objects::{self, HostPool}};
        let _host = HostPool::new((32 * MIB) as usize);
        let mut buffer = Some(unsafe { MemoryRegion::allocate(1, 8 * MIB, ALIGN) }.unwrap());
        let borrowed = buffer.as_ref().unwrap().object();
        let mut alias = Allocation::new();
        alias.id = Some(borrowed);
        unsafe {
            objects::with_memory(|memory| {
                let object = memory.get(borrowed).unwrap();
                alias.release_backing(object, |id| memory.free(id)).unwrap();
                assert!(alias.id.is_none());
                assert_eq!(memory.get(borrowed).unwrap(), object);
                let target = memory
                    .allocate(Kind::Tensor, Tier::Ram, 8 * MIB, ALIGN)
                    .unwrap();
                let object = memory.get(target).unwrap();
                let pin = memory.pin(target).unwrap();
                let mut owned = Allocation::new();
                owned.adopt(target).unwrap();
                assert!(
                    owned.adopt(borrowed).is_err(),
                    "never overwrite a held direct grant"
                );
                assert_eq!(
                    owned.release_backing(object, |id| memory.free(id)),
                    Err(memory::Error::Busy)
                );
                assert_eq!(owned.id, Some(target));
                assert!(owned.owns_object);
                memory.unpin(pin).unwrap();
                owned.release_backing(object, |id| memory.free(id)).unwrap();
                let replacement = memory
                    .allocate(Kind::Tensor, Tier::Ram, 8 * MIB, ALIGN)
                    .unwrap();
                owned
                    .release_backing(object, |_| panic!("already retired"))
                    .unwrap();
                assert_eq!(memory.get(replacement).unwrap().bytes, 8 * MIB);
                memory.free(replacement).unwrap();
            });
            super::buffer(&mut buffer).unwrap();
            objects::with_memory(|m| assert!(m.get(borrowed).is_err()));
        }
    }

}
