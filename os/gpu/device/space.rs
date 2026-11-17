// SPDX-License-Identifier: MIT
//! The actual post-bootstrap private GPU domain. Reuse original Memory,
//! AddressReservations, PageTables and MMU owners; no model facts, device code,
//! shadow allocator, copied PTEs or initialized-model grant is defined here.
use super::Restore;
use crate::{
    disk::BlockQueue,
    gpu::{
        bootstrap::{
            domain::Domain,
            execution::Owner,
            ports::{ArenaRam, Shared},
        },
        page_tables::{mmu::Mmu, Mapping, PageTables, PendingMap, Quiescent},
    },
    memory::{self, AddressLease, AddressReservations, Kind, Location, ObjectId, Range, Tier},
    platform::objects::{self, RamBuffer},
};
use core::{
    mem::{align_of, size_of},
};
type ActualMmu<'a> = Mmu<'a, ArenaRam<'a>, Shared<'a>>;
// These are the SAME actual physical-object/range budgets as platform Memory,
// never a model, batch, prompt or compiled-kernel count.
struct State<'a> {
    mmu: Option<ActualMmu<'a>>,
    tables: Option<PageTables<{ objects::OBJECTS }>>,
    addresses: Option<AddressReservations<{ objects::RANGES }>>,
    domain: Domain,
    owner: Owner,
    failed: Option<memory::Error>,
}
/// Charged retained GPU address-space owner issued only from actual Booted.
/// No automatic destructor unpins tables, frees objects or reclaims a VA.
#[must_use = "Retain the original GPU domain and MMU owner through every mapped user"]
pub struct Space<'a> {
    metadata: RamBuffer,
    state: *mut State<'a>,
}
impl<'a> Space<'a> {
    /// Prepare the exact live private domain and original physical grant.
    /// Read inherited mappings before issuing any VA lease, exclude protected
    /// and live intervals in the original address broker, then admit VRAM in
    /// the SAME global Memory table. No model memory is initialized here.
    /// # Safety
    /// Serialized boot/activation owner, before model work starts, with all
    /// original Restore/System resources retained and the actual original
    /// private-VAS/root/VRAM grant still owned. No other VA/PTE allocator or
    /// GPU writer operates on this domain. Failure keeps partial MMU ownership.
    pub unsafe fn new<S: BlockQueue>(
        restore: &mut Restore<'a, S>,
    ) -> core::result::Result<Self, (memory::Error, Option<Self>)> {
        let Some(booted) = restore.booted() else {
            return Err((memory::Error::Busy, None));
        };
        let domain = booted.domain();
        let owner = booted.owner();
        let metadata =
            RamBuffer::allocate(4, size_of::<State>() as u64, align_of::<State>() as u64)
                .map_err(|e| (e, None))?;
        let state = metadata.pointer().cast::<State>();
        state.write(State {
            mmu: None,
            tables: None,
            addresses: None,
            domain,
            owner,
            failed: None,
        });
        let mut space = Self { metadata, state };
        let result = space.prepare(restore);
        match result {
            Ok(()) => Ok(space),
            Err(e) => {
                (*space.state).failed = Some(e);
                Err((e, Some(space)))
            }
        }
    }
    unsafe fn prepare<S: BlockQueue>(
        &mut self,
        restore: &mut Restore<'a, S>,
    ) -> memory::Result<()> {
        let s = &mut *self.state;
        s.mmu = Some(restore.take_mmu().map_err(|_| memory::Error::Busy)?);
        let root = s.domain.root();
        let root = Location {
            tier: if root.1 == 0 { Tier::Ram } else { Tier::Vram },
            address: root.0,
        };
        s.tables = Some(PageTables::new(root, s.domain.extent())?);
        let mut addresses = AddressReservations::new(s.domain.extent())?;
        addresses.exclude(s.domain.protected())?;
        // The actual root is walked through the SAME MMU/PRAMIN port. A
        // metadata expectation never clears PTEs or grants inherited VA reuse.
        s.tables.as_ref().unwrap().inherited_ranges(
            s.mmu.as_mut().unwrap(),
            &[s.domain.protected()],
            |range| addresses.exclude(range),
        )?;
        s.addresses = Some(addresses);
        objects::with_memory(|memory| memory.add_range(Tier::Vram, s.owner.vram()))?;
        Ok(())
    }
    fn live(&self) -> memory::Result<&State<'a>> {
        let s = unsafe { &*self.state };
        if let Some(e) = s.failed {
            return Err(e);
        }
        if s.tables.as_ref().is_none_or(|t| t.uncertain())
            || s.mmu.as_ref().is_none_or(|m| m.uncertain())
            || s.addresses.is_none()
        {
            return Err(memory::Error::Uncertain);
        }
        Ok(s)
    }
    /// The actual acknowledged private root/identity, not a model-ready flag.
    /// The managed user-VA interval this Space's page tables serve, which is
    /// the domain's own extent. A reservation outside it can be granted by
    /// the address broker and still be unmappable, so a caller that maps a
    /// fresh object wants to see both numbers.
    pub fn managed(&self) -> memory::Result<Range> {
        Ok(self.live()?.domain.extent())
    }
    pub fn domain(&self) -> memory::Result<Domain> {
        Ok(self.live()?.domain)
    }
    /// Reserve in the original VA broker; no physical memory or PTE changes.
    pub fn reserve(&mut self, bytes: u64, alignment: u64) -> memory::Result<Reservation> {
        self.live()?;
        let lease = unsafe {
            (*self.state)
                .addresses
                .as_mut()
                .unwrap()
                .reserve(bytes, alignment)
        }?;
        Ok(Reservation {
            lease,
            owner: self.metadata.object(),
        })
    }
    /// Reserve the exact VA range the Image names, in the same broker.
    ///
    /// A graph Image's alias table is the layout its own modules were built
    /// for, so a bank's mapping must land on that address, not on whichever
    /// range the broker would hand out. The broker refuses an overlapping or
    /// unaligned request, which is the same admission a fresh reserve gets.
    pub fn reserve_at(
        &mut self,
        range: memory::Range,
        alignment: u64,
    ) -> memory::Result<Reservation> {
        self.live()?;
        if range.address & (alignment - 1) != 0 {
            return Err(memory::Error::Invalid);
        }
        let lease = unsafe {
            (*self.state)
                .addresses
                .as_mut()
                .unwrap()
                .reserve_at(range, alignment)
        }?;
        Ok(Reservation {
            lease,
            owner: self.metadata.object(),
        })
    }
    /// Allocate physical backing in the SAME Memory table, with page-rounded
    /// size. No data, mapping, upload or model readiness follows allocation.
    pub fn allocate(
        &mut self,
        kind: Kind,
        tier: Tier,
        bytes: u64,
        alignment: u64,
    ) -> memory::Result<ObjectId> {
        self.live()?;
        if tier == Tier::Disk || bytes == 0 || !alignment.is_power_of_two() || alignment < 4096 {
            return Err(memory::Error::Invalid);
        }
        let bytes = bytes.checked_add(4095).ok_or(memory::Error::Invalid)? & !4095;
        unsafe {
            objects::with_memory(|m| {
                let result = m.allocate(kind, tier, bytes, alignment);
                #[cfg(all(feature = "kernel", target_os = "none"))]
                if let Err(error) = result {
                    use crate::log::{role_hex, write_str};
                    let stats = m.stats(tier);
                    write_str(c"ROLE_OBJECT_ALLOCATION_REFUSED".as_ptr().cast());
                    for (label, value) in [
                        (c" tier=", tier as u64),
                        (c" kind=", kind as u64),
                        (c" bytes=", bytes),
                        (c" alignment=", alignment),
                        (c" total=", stats.total_bytes),
                        (c" free=", stats.free_bytes),
                        (
                            c" largest_aligned=",
                            m.largest_free_aligned(tier, alignment).unwrap_or(0),
                        ),
                        (c" live_objects=", m.objects().count() as u64),
                        (c" object_capacity=", objects::OBJECTS as u64),
                        (c" code=", error as u64),
                    ] {
                        write_str(label.as_ptr().cast());
                        role_hex(value);
                    }
                    write_str(c"; original_owners_retained\n".as_ptr().cast());
                }
                result
            })
        }
    }
    /// Post original PTE writes/invalidation for this fresh reservation. The
    /// pending value retains the same physical Object pin and VA ownership.
    /// # Safety
    /// No accepted work may use this affected VA until its MMU fence. A fresh
    /// exclusive reservation has no users and excludes inherited/live ranges.
    /// Reused affected ranges require their prior real work fence; another
    /// Image's old bootstrap fence is not a proof for them. Unrelated mappings
    /// remain retained and unchanged. Allocation/nonempty pointers alone are
    /// never a proof that an already used range has drained.
    pub unsafe fn map(
        &mut self,
        id: ObjectId,
        reservation: Reservation,
    ) -> core::result::Result<Pending, (memory::Error, Reservation)> {
        if let Err(e) = self.live() {
            return Err((e, reservation));
        }
        if reservation.owner != self.metadata.object() {
            return Err((memory::Error::Stale, reservation));
        }
        let object = match objects::with_memory(|m| m.get(id)) {
            Ok(o) => o,
            Err(e) => return Err((e, reservation)),
        };
        if object.bytes != reservation.lease.range.bytes {
            return Err((memory::Error::Invalid, reservation));
        }
        let s = &mut *self.state;
        let quiet = Quiescent::after_work_fence();
        match objects::with_memory(|m| {
            s.tables.as_mut().unwrap().map(
                m,
                s.mmu.as_mut().unwrap(),
                id,
                reservation.lease.range.address,
                &quiet,
            )
        }) {
            Ok(mapping) => Ok(Pending {
                mapping,
                reservation,
            }),
            Err(e) => Err((e, reservation)),
        }
    }
    /// Map part of an Object: the reservation's bytes, starting `offset`
    /// bytes into the Object (`PageTables::map_part`).
    /// # Safety
    /// As for `map`.
    pub unsafe fn map_part(
        &mut self,
        id: ObjectId,
        offset: u64,
        reservation: Reservation,
    ) -> core::result::Result<Pending, (memory::Error, Reservation)> {
        if let Err(e) = self.live() {
            return Err((e, reservation));
        }
        if reservation.owner != self.metadata.object() {
            return Err((memory::Error::Stale, reservation));
        }
        let object = match objects::with_memory(|m| m.get(id)) {
            Ok(o) => o,
            Err(e) => return Err((e, reservation)),
        };
        if offset > object.bytes || reservation.lease.range.bytes > object.bytes - offset {
            return Err((memory::Error::Invalid, reservation));
        }
        let s = &mut *self.state;
        let quiet = Quiescent::after_work_fence();
        match objects::with_memory(|m| {
            s.tables.as_mut().unwrap().map_part(
                m,
                s.mmu.as_mut().unwrap(),
                id,
                offset,
                reservation.lease.range.bytes,
                reservation.lease.range.address,
                &quiet,
            )
        }) {
            Ok(mapping) => Ok(Pending {
                mapping,
                reservation,
            }),
            Err(e) => Err((e, reservation)),
        }
    }
}
/// One original VA ticket, bound to its original charged Space generation.
/// Its private fields cannot be forged by an unrelated safe caller.
#[must_use = "Retain original VA ownership through mapping/recovery"]
pub struct Reservation {
    lease: AddressLease,
    owner: ObjectId,
}
impl Reservation {
    /// Reserved actual VA interval, not physical RAM or a Mapping grant.
    pub fn range(&self) -> Range {
        self.lease.range
    }
}
/// Original pending MMU fence and its original VA owner.
#[must_use = "A pending MMU update grants no device-visible Mapping"]
pub struct Pending {
    mapping: PendingMap<u64>,
    reservation: Reservation,
}
impl Pending {
    /// Finish only this exact Space/root's original MMU ticket. Busy/unknown
    /// returns the same pending resources and never releases their pins.
    pub fn finish(
        self,
        space: &mut Space<'_>,
    ) -> core::result::Result<Mapped, (memory::Error, Self)> {
        if let Err(e) = space.live() {
            return Err((e, self));
        }
        if self.reservation.owner != space.metadata.object() {
            return Err((memory::Error::Stale, self));
        }
        let s = unsafe { &mut *space.state };
        match self
            .mapping
            .finish(s.tables.as_mut().unwrap(), s.mmu.as_mut().unwrap())
        {
            Ok(mapping) => Ok(Mapped {
                mapping,
                reservation: self.reservation,
            }),
            Err((e, mapping)) => Err((
                e,
                Self {
                    mapping,
                    reservation: self.reservation,
                },
            )),
        }
    }
}
/// A fenced original Mapping and original VA ticket, without initialized data.
#[must_use = "Keep Mapping and VA owners through all device readers or reset"]
pub struct Mapped {
    mapping: Mapping,
    reservation: Reservation,
}
impl Mapped {
    /// The SAME original PTE Mapping used by model bindings/CE/Programs.
    pub fn mapping(&self) -> &Mapping {
        &self.mapping
    }
    /// Original reserved range, including only its real retained backing.
    pub fn range(&self) -> Range {
        self.reservation.lease.range
    }
}

impl Mapped {
    /// Hand the original mapping and VA reservation to its retirement owner.
    /// The caller places `Unmap::op()` in its own Step and returns this VA
    /// reservation only after that exact device fence completes.
    /// # Safety
    /// Every compiler, CPU view and accepted user has drained and will not
    /// run again. Keep physical backing through retirement or recovery.
    pub unsafe fn into_unmap(self)->(crate::gpu::retirement::Unmap<u64>,Reservation){
        (crate::gpu::retirement::Unmap::after_work_fence(self.mapping),self.reservation)
    }
}
impl Space<'_>{
    /// Return an unmapped original VA capability to the same address owner.
    pub fn release(&mut self,reservation:Reservation)->core::result::Result<(),(memory::Error,Reservation)>{
        let result=(||{
            self.live()?;
            if reservation.owner!=self.metadata.object(){return Err(memory::Error::Stale)}
            unsafe{(*self.state).addresses.as_mut().unwrap().release(reservation.lease.ticket)}
        })();result.map_err(|e|(e,reservation))
    }
    /// Borrow the original unmap Device for one serialized owner pass.
    /// The caller owns scheduling and exact completion routing in its Step;
    /// this mechanism neither builds a graph nor publishes VA retirement.
    pub fn with_unmap_device<T>(&mut self,unmap:&mut crate::gpu::retirement::Unmap<u64>,
        action:impl FnOnce(&mut dyn crate::resources::Device)->crate::Result<T>)->crate::Result<T>{
        self.live().map_err(|_|crate::Error::Quarantined)?;
        let state=unsafe{&mut*self.state};
        unsafe{objects::with_memory(|memory|{
            let mut device=unmap.device(memory,state.tables.as_mut().unwrap(),state.mmu.as_mut().unwrap());
            action(&mut device)
        })}
    }
    /// Free only the original unpinned backing after its users/MMU fenced.
    pub fn free(&mut self,id:ObjectId)->memory::Result<()>{self.live()?;unsafe{objects::with_memory(|m|m.free(id))}}
}
