// SPDX-License-Identifier: MIT
//! Resource retirement shared by the original Image stages. Actual map Steps
//! precede backing release; every refusal returns ownership to the same field.
use crate::{
    engine::{Node, Step},
    gpu::device::space::{Mapped, Pending, Reservation, Space},
    memory::{ObjectId, Tier},
    platform::objects,
    platform::objects::RamBuffer,
    resources::{Op, Status},
    Error, Result,
};
/// One Image-owned retirement Step and its original VA capability.
#[must_use = "Retain original retirement/VA ownership through failure or reset"]
pub(crate) struct Retirement {
    mapping: crate::gpu::retirement::Unmap<u64>,
    step: Step<'static, 1>,
    reservation: Option<Reservation>,
}
impl Retirement {
    /// # Safety
    /// The Image detached and drained every old compiler, CPU and device user.
    unsafe fn new(mapped: Mapped, step_id: u64) -> core::result::Result<Self, (Error, Mapped)> {
        let mapping = mapped.mapping();
        let node = Node {
            device: 0,
            op: Op::Unmap {
                object: mapping.object(),
                virtual_address: mapping.virtual_address(),
                bytes: mapping.bytes(),
            },
            after: &[],
        };
        let step = match Step::new(step_id, &[node], &[]) {
            Ok(step) => step,
            Err(error) => return Err((error, mapped)),
        };
        let (mapping, reservation) = mapped.into_unmap();
        Ok(Self {
            mapping,
            step,
            reservation: Some(reservation),
        })
    }
    fn poll(&mut self, space: &mut Space<'_>) -> Result<bool> {
        let step = &mut self.step;
        space
            .with_unmap_device(&mut self.mapping, |device| {
                if let Some(completion) = device.poll()? {
                    step.complete(0, completion)?;
                }
                if step.status() != Status::Complete {
                    step.post_ready(&mut [device])?;
                }
                Ok(())
            })
            .map_err(|error| {
                if let Some(cause) = self.mapping.error() {
                    refusal(c"unmap", cause, None, 0);
                }
                error
            })?;
        if self.step.status() != Status::Complete {
            return Ok(false);
        }
        if let Some(reservation) = self.reservation.take() {
            if let Err((error, reservation)) = space.release(reservation) {
                refusal(c"release_va", error, None, 0);
                self.reservation = Some(reservation);
                return Err(Error::Engine);
            }
        }
        Ok(true)
    }
}

/// One Image allocation slot shared by initialization and retirement owners.
/// It stores original capabilities, not another object table or allocator.
pub(crate) struct Allocation {
    pub id: Option<ObjectId>,
    // Direct allocator grants (KV and native targets) have no RamBuffer owner.
    owns_object: bool,
    pub reservation: Option<Reservation>,
    pub pending: Option<Pending>,
    pub mapped: Option<Mapped>,
    retiring: Option<Retirement>,
    /// Release keeps this KV extent charged instead of freeing it: a growth
    /// that extends the KV adopts it (`Resources::keep_kv`).
    keep: bool,
    kept: Option<ObjectId>,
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
    /// The grant a retirement kept (`keep_backing`), once.
    pub(crate) fn take_kept(&mut self) -> Option<ObjectId> {
        self.kept.take()
    }
    /// Adopt a direct ObjectMemory grant, including a RAM KV extent or native
    /// tensor target. Other RAM ids only borrow a RamBuffer's backing.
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
    /// refusal keeps the exact grant here; borrowed RAM stays with RamBuffer.
    fn release_backing(
        &mut self,
        object: crate::memory::Object,
        free: impl FnOnce(ObjectId) -> crate::memory::Result<()>,
    ) -> crate::memory::Result<()> {
        let Some(id) = self.id else {
            return Ok(());
        };
        if object.id != id {
            return Err(crate::memory::Error::Stale);
        }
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
    /// Post this slot's map, or finish the one it posted. `Ok(true)` once
    /// the mapping is fenced: the MMU's one invalidate has then completed,
    /// so the caller posts the next slot's map in the same call. An error
    /// is the MMU's, `true` when it came from the finish, with the slot's
    /// capabilities back in place.
    /// # Safety
    /// As for `Space::map`: nothing uses the slot's VA until it is fenced.
    pub unsafe fn map_step(
        &mut self,
        space: &mut Space<'_>,
    ) -> core::result::Result<bool, (crate::memory::Error, bool)> {
        if let Some(pending) = self.pending.take() {
            return match pending.finish(space) {
                Ok(mapped) => {
                    self.mapped = Some(mapped);
                    Ok(true)
                }
                Err((crate::memory::Error::Busy, pending)) => {
                    self.pending = Some(pending);
                    Ok(false)
                }
                Err((error, pending)) => {
                    self.pending = Some(pending);
                    Err((error, true))
                }
            };
        }
        let id = self.id.ok_or((crate::memory::Error::Invalid, false))?;
        let reservation = self
            .reservation
            .take()
            .ok_or((crate::memory::Error::Invalid, false))?;
        match space.map(id, reservation) {
            Ok(pending) => {
                self.pending = Some(pending);
                Ok(false)
            }
            Err((error, reservation)) => {
                self.reservation = Some(reservation);
                Err((error, false))
            }
        }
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
    pub unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<Retirement>,
    ) -> crate::Result<bool> {
        if self.pending.is_some() {
            return Err(crate::Error::State);
        }
        if self.mapped.is_some() {
            let serial = next
                .checked_add(1)
                .filter(|_| *next != 0)
                .ok_or(crate::Error::Capacity)?;
            if self.retiring.is_some() {
                return Err(crate::Error::State);
            }
            let mapped = self.mapped.take().unwrap();
            match Retirement::new(mapped, *next) {
                Ok(r) => self.retiring = Some(r),
                Err((e, m)) => {
                    self.mapped = Some(m);
                    return Err(e);
                }
            }
            *next = serial;
        }
        if let Some(retiring) = self.retiring.as_mut() {
            if !retiring.poll(space)? {
                return Ok(false);
            }
            *last = self.retiring.take();
        }
        if let Some(reservation) = self.reservation.take() {
            if let Err((_e, r)) = space.release(reservation) {
                self.reservation = Some(r);
                return Err(crate::Error::Engine);
            }
        }
        if let Some(id) = self.id {
            let object = objects::with_memory(|m| m.get(id)).map_err(|_| crate::Error::Stale)?;
            #[cfg(all(feature = "kernel", target_os = "none"))]
            let released_ram =
                if self.owns_object && !self.keep && object.location.tier == Tier::Ram {
                    Some(objects::with_memory(|m| m.owner(id)).map_err(|_| Error::Stale)?)
                } else {
                    None
                };
            self.release_backing(object, |id| space.free(id))
                .map_err(|error| {
                    refusal(c"free_backing", error, Some(id), object.bytes);
                    crate::Error::Engine
                })?;
            #[cfg(all(feature = "kernel", target_os = "none"))]
            if let Some(instance) = released_ram {
                crate::log::note(
                    b"ROLE_NATIVE_RAM_RELEASE instance=",
                    &[
                        (b"", instance),
                        (b" object=", u64::from(id.slot)),
                        (b" generation=", u64::from(id.generation)),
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

impl Retirement {
    /// Original empty-batch Step after actual MMU and VA retirement.
    pub(crate) fn completed_step(&self) -> crate::Result<&crate::step::Step<'static, 1>> {
        if self.reservation.is_some()
            || !self.mapping.finished()
            || self.step.status() != crate::step::Status::Complete
        {
            return Err(crate::Error::State);
        }
        Ok(&self.step)
    }
}

/// # Safety
/// The caller detached every old model reader. `slots` remains in its original
/// charged frame through all MMU operations and uncertain completions.
pub(super) unsafe fn allocations(
    slots: *mut Allocation,
    cursor: &mut usize,
    space: &mut Space<'_>,
    next: &mut u64,
    last: &mut Option<Retirement>,
) -> Result<bool> {
    if *cursor != 0 {
        if (*slots.add(*cursor - 1)).retire(space, next, last)? {
            *cursor -= 1;
        }
        return Ok(false);
    }
    Ok(true)
}
/// # Safety
/// Every original CPU/device/mapping user has actually drained or retired.
pub(crate) unsafe fn buffer(slot: &mut Option<RamBuffer>) -> Result<()> {
    objects::retire_buffer(slot).map_err(|error| {
        refusal(
            c"retire_ram",
            error,
            slot.as_ref().map(RamBuffer::object),
            slot.as_ref().map_or(0, |owner| owner.physical().bytes),
        );
        Error::Engine
    })
}

/// Name the original storage refusal before a stage erases its error domain.
/// Observation only: ownership, retry and quarantine behavior are unchanged.
pub(crate) fn refusal(
    stage: &core::ffi::CStr,
    error: crate::memory::Error,
    object: Option<ObjectId>,
    bytes: u64,
) {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    unsafe {
        use crate::log::{role_hex, write_str};
        write_str(c"ROLE_STORAGE_REFUSAL stage=".as_ptr().cast());
        write_str(stage.as_ptr().cast());
        write_str(c" memory_error=".as_ptr().cast());
        role_hex(error as u64);
        if let Some(object) = object {
            write_str(c" object=".as_ptr().cast());
            role_hex(u64::from(object.slot));
            write_str(c" generation=".as_ptr().cast());
            role_hex(u64::from(object.generation));
        }
        write_str(c" bytes=".as_ptr().cast());
        role_hex(bytes);
        write_str(c"; original_error_and_owners_retained\n".as_ptr().cast());
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    let _ = (stage, error, object, bytes);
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
    fn retired_mixed_tier_kv_returns_each_direct_grant_after_request_and_mmu_fences() {
        retired_kv_extents_return_staging_room(true);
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
        assert_eq!(slot.take_kept(), Some(extent.id));
        assert_eq!(slot.take_kept(), None);
        // A slot not told to keep frees its grant, as before.
        let mut slot = Allocation::new();
        slot.adopt(extent.id).unwrap();
        assert_eq!(slot.release_backing(extent, |id| memory.free(id)), Ok(()));
        assert!(memory.get(extent.id).is_err());
        assert_eq!(slot.take_kept(), None);
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 16 * MIB);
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
        let mut pool = KvPool::<32>::from_backing(&memory, backing).ok().unwrap();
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
                    generation: 1,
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
        )
        .unwrap();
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
                .finish(&mut memory, &mut tables, &mut hw)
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
                .finish(&mut memory, &mut tables, &mut hw)
                .ok()
                .unwrap();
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
            assert!(matches!(memory.get(extent.id), Err(memory::Error::Stale)));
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
        use crate::platform::objects::{self, HostPool, RamBuffer};
        let _host = HostPool::new((32 * MIB) as usize);
        let mut buffer = Some(unsafe { RamBuffer::allocate(1, 8 * MIB, ALIGN) }.unwrap());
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
            let mut pool = KvPool::<8>::from_backing(&memory, backing).ok().unwrap();
            let extents = pool.extents().to_vec();
            let request = pool
                .reserve(
                    &mut memory,
                    crate::Handle {
                        slot: 0,
                        generation: 1,
                    },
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
}

/// Direct grants over the original aligned split rule; an unposted refusal
/// returns every piece. The caller adopts each successful grant in its slot.
struct ExtentCharge<'a, const O: usize, const R: usize> {
    memory: &'a mut crate::memory::ObjectMemory<O, R>,
    tier: Tier,
    kind: crate::memory::Kind,
    ids: [Option<ObjectId>; crate::memory::state::kv::KV_EXTENTS],
    count: usize,
}
impl<const O: usize, const R: usize> crate::memory::state::kv::Free for ExtentCharge<'_, O, R> {
    fn take(&mut self, bytes: u64, alignment: u64) -> crate::memory::Result<()> {
        if self.count == self.ids.len() {
            return Err(crate::memory::Error::NoSpace);
        }
        let id = self
            .memory
            .allocate(self.kind, self.tier, bytes, alignment)?;
        self.ids[self.count] = Some(id);
        self.count += 1;
        Ok(())
    }
    fn largest(&self, alignment: u64) -> crate::memory::Result<u64> {
        self.memory.largest_free_aligned(self.tier, alignment)
    }
}
pub(crate) fn allocate_extents<const O: usize, const R: usize>(
    memory: &mut crate::memory::ObjectMemory<O, R>,
    tier: Tier,
    kind: crate::memory::Kind,
    bytes: u64,
    alignment: u64,
) -> crate::memory::Result<(
    [Option<ObjectId>; crate::memory::state::kv::KV_EXTENTS],
    usize,
)> {
    let mut charge = ExtentCharge {
        memory,
        tier,
        kind,
        ids: [None; crate::memory::state::kv::KV_EXTENTS],
        count: 0,
    };
    let limit = charge.ids.len();
    match crate::memory::state::kv::split(&mut charge, bytes, alignment, limit) {
        Ok(()) => Ok((charge.ids, charge.count)),
        Err(error) => {
            for id in charge.ids.into_iter().flatten() {
                charge.memory.free(id)?;
            }
            Err(error)
        }
    }
}
