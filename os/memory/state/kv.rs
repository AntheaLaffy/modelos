// SPDX-License-Identifier: MIT
//! Private append-only KV reservations on the KV's own ObjectMemory extents.
//! A KV backing is up to `KV_EXTENTS` same-tier KvBlock Objects in VA order:
//! one when the tier has a free extent of the full size, else 2 MiB-aligned
//! pieces, each at most the tier's largest free extent. The GPU owner maps
//! them into one contiguous VA range (`Space::reserve_run`), so the KV reads
//! as one range while its physical memory is several extents. Logical spans
//! reuse AddressReservations, and publication reuses the canonical Commit.
//! There is no second allocator, page map, cache, transport or device loop.
use super::{commit_batch, initialize, Commit, Version};
use crate::memory::{
    AddressLease, AddressReservations, Error, Kind, Lease, Object, ObjectId, ObjectMemory, Range,
    Result, Stats, Tier,
};
use crate::{model::program::CompletedStep, resources::Handle};
use core::cell::{Cell, UnsafeCell};

/// The most physical extents one KV backing holds.
pub const KV_EXTENTS: usize = 16;

fn geometry(bytes: u64, tokens: u32, granule: u32) -> Result<()> {
    if tokens == 0
        || !granule.is_power_of_two()
        || granule > tokens
        || tokens % granule != 0
        || bytes < u64::from(tokens)
    {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// Free extents of one tier as KV bytes are split over them (`split`): the
/// live ObjectMemory a reservation charges (`Charge`), or a room check's
/// copy of it (`ObjectMemory::needs_room_for_asks` with `Ask::kv`).
pub(crate) trait Free {
    /// Take one extent of `bytes`; NoSpace when no free extent holds it.
    fn take(&mut self, bytes: u64, alignment: u64) -> Result<()>;
    /// The largest free extent at `alignment`.
    fn largest(&self, alignment: u64) -> Result<u64>;
}

/// The one rule for where KV bytes go in a tier (quote 464): one extent of
/// `bytes` when a free one holds it, else pieces, each the largest free
/// aligned extent left, until `bytes` is covered within the nonzero `limit`.
/// A reservation (`Extents::reserve`), a first-touch extent
/// of a declared tail (`KvPool::place`) and the room check before a cold
/// activation all take KV bytes by it, so the check counts what the
/// reservation takes. On error, the caller returns any extents already taken.
pub(crate) fn split(free: &mut impl Free, bytes: u64, alignment: u64, limit: usize) -> Result<()> {
    match free.take(bytes, alignment) {
        Err(Error::NoSpace) => {}
        taken => return taken,
    }
    let mut left = bytes;
    let mut count = 0;
    while left != 0 {
        if count == limit {
            return Err(Error::NoSpace);
        }
        let piece = left.min(free.largest(alignment)? & !(alignment - 1));
        if piece == 0 {
            return Err(Error::NoSpace);
        }
        free.take(piece, alignment)?;
        left -= piece;
        count += 1;
    }
    Ok(())
}

/// The live tier a reservation charges: each extent it takes is a KvBlock,
/// kept in VA order.
struct Charge<'m, const O: usize, const A: usize> {
    memory: &'m mut ObjectMemory<O, A>,
    tier: Tier,
    extents: Option<Extents>,
}
impl<const O: usize, const A: usize> Free for Charge<'_, O, A> {
    fn take(&mut self, bytes: u64, alignment: u64) -> Result<()> {
        if self
            .extents
            .is_some_and(|extents| extents.count == KV_EXTENTS)
        {
            return Err(Error::NoSpace);
        }
        let id = self
            .memory
            .allocate(Kind::KvBlock, self.tier, bytes, alignment)?;
        let object = self.memory.get(id)?;
        match self.extents.as_mut() {
            Some(extents) => {
                extents.objects[extents.count] = object;
                extents.count += 1;
            }
            None => self.extents = Some(Extents::one(object)),
        }
        Ok(())
    }
    fn largest(&self, alignment: u64) -> Result<u64> {
        self.memory.largest_free_aligned(self.tier, alignment)
    }
}
impl<const O: usize, const A: usize> Charge<'_, O, A> {
    /// The extents taken; on `result`'s error none: fresh, unpinned and
    /// unmapped, nothing else saw them, so they go back at once.
    fn finish(self, result: Result<()>) -> Result<Extents> {
        match (result, self.extents) {
            (Ok(()), Some(extents)) => Ok(extents),
            (result, extents) => {
                if let Some(mut extents) = extents {
                    let _ = extents.free(self.memory);
                }
                Err(result.err().unwrap_or(Error::Invalid))
            }
        }
    }
}

/// The KV's charged extents in the order they appear in its one VA range.
/// Every extent is a KvBlock in one tier; all but the last are a multiple of
/// the alignment, so each starts aligned in that range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Extents {
    objects: [Object; KV_EXTENTS],
    count: usize,
}
impl Extents {
    fn one(object: Object) -> Self {
        Self {
            objects: [object; KV_EXTENTS],
            count: 1,
        }
    }
    fn as_slice(&self) -> &[Object] {
        &self.objects[..self.count]
    }
    fn bytes(&self) -> u64 {
        self.as_slice().iter().map(|object| object.bytes).sum()
    }
    /// `bytes` in `tier` by the one rule (`split`): one extent when the
    /// tier has one, else pieces. A refusal frees what it took.
    fn reserve<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        tier: Tier,
        bytes: u64,
        alignment: u64,
        limit: usize,
    ) -> Result<Self> {
        let mut charge = Charge {
            memory,
            tier,
            extents: None,
        };
        let result = split(&mut charge, bytes, alignment, limit);
        charge.finish(result)
    }
    /// `reserve` in `first`, else in RAM, which stays directly
    /// GPU-addressable: the one fallback a KV that may leave VRAM takes.
    fn reserve_from<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        first: Tier,
        bytes: u64,
        alignment: u64,
    ) -> Result<Self> {
        match Self::reserve(memory, first, bytes, alignment, KV_EXTENTS) {
            Err(Error::NoSpace) if first == Tier::Vram => {
                Self::reserve(memory, Tier::Ram, bytes, alignment, KV_EXTENTS)
            }
            result => result,
        }
    }
    /// Each extent is the exact Object this backing charged.
    fn current<const O: usize, const A: usize>(&self, memory: &ObjectMemory<O, A>) -> Result<()> {
        for object in self.as_slice() {
            if memory.get(object.id)? != *object {
                return Err(Error::Stale);
            }
        }
        Ok(())
    }
    /// Preflight split backing while Memory is exclusively borrowed so a
    /// pinned or mapped extent leaves the entire VA layout charged.
    fn free<const O: usize, const A: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, A>,
    ) -> Result<()> {
        if self.count > 1 {
            for object in self.as_slice().iter().rev() {
                memory.releasable(object.id)?;
            }
        }
        while self.count != 0 {
            memory.free(self.objects[self.count - 1].id)?;
            self.count -= 1;
        }
        Ok(())
    }
}

/// One pin per extent, held by a live Request reservation.
struct Pins {
    leases: [Option<Lease>; KV_EXTENTS],
}
impl Pins {
    fn take<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        extents: &Extents,
    ) -> Result<Self> {
        let mut pins = Self {
            leases: [const { None }; KV_EXTENTS],
        };
        for (k, object) in extents.as_slice().iter().enumerate() {
            match memory.pin(object.id) {
                Ok(lease) => pins.leases[k] = Some(lease),
                Err(error) => {
                    // This call's own pins only; no user saw them.
                    let _ = pins.release(memory);
                    return Err(error);
                }
            }
        }
        Ok(pins)
    }
    fn held(&self) -> bool {
        self.leases[0].is_some()
    }
    /// Unpin from the last extent back; a refusal keeps that pin and those
    /// before it.
    fn release<const O: usize, const A: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, A>,
    ) -> Result<()> {
        for slot in self.leases.iter_mut().rev() {
            if let Some(lease) = slot.take() {
                if let Err((error, lease)) = memory.try_unpin(lease) {
                    *slot = Some(lease);
                    return Err(error);
                }
            }
        }
        Ok(())
    }
}

/// Reserved physical KV bytes, with no logical users or initialization claim.
/// Growth holds this capability while the original active pool drains. It is
/// turned into the same KvPool only during the next fenced activation.
#[derive(Debug)]
#[must_use = "Retain the reserved Objects or explicitly retire them before publication"]
pub struct KvBacking {
    extents: Extents,
    tokens: u32,
    granule: u32,
}
impl KvBacking {
    /// Charge the original ObjectMemory now: one extent when `tier` has a
    /// free extent of `bytes`, else pieces (`Extents::reserve`). No mapping,
    /// copy or second pool. NoSpace when the tier cannot cover `bytes`.
    pub fn reserve<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        tier: Tier,
        bytes: u64,
        alignment: u64,
        tokens: u32,
        granule: u32,
    ) -> Result<Self> {
        geometry(bytes, tokens, granule)?;
        Ok(Self {
            extents: Extents::reserve(memory, tier, bytes, alignment, KV_EXTENTS)?,
            tokens,
            granule,
        })
    }
    /// `reserve` from `first`, else in RAM (`Extents::reserve_from`): a
    /// growth or a cold activation whose KV no VRAM extent or pieces hold.
    /// Keep a KV in one tier pending a mixed-tier GPU check with a client
    /// receipt. The axprobe on f72582d3c did not establish a completed-round
    /// count after rebind: deferred MTP records were lost, and the stopped
    /// load generator left no client receipt. Host mixed-tier cases pass;
    /// they do not prove device execution (see docs/todo.md).
    pub fn reserve_from<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        first: Tier,
        bytes: u64,
        alignment: u64,
        tokens: u32,
        granule: u32,
    ) -> Result<Self> {
        geometry(bytes, tokens, granule)?;
        Ok(Self {
            extents: Extents::reserve_from(memory, first, bytes, alignment)?,
            tokens,
            granule,
        })
    }
    /// Charge exactly the extent sizes `sizes`, in order, each in its tier
    /// of `tiers`: a parked KV's split, so its restore allocates what its
    /// room check counted.
    pub fn reserve_split<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        tiers: &[Tier],
        sizes: &[u64],
        alignment: u64,
        tokens: u32,
        granule: u32,
    ) -> Result<Self> {
        let bytes = sizes
            .iter()
            .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes));
        geometry(bytes.unwrap_or(u64::MAX), tokens, granule)?;
        if sizes.is_empty()
            || sizes.len() > KV_EXTENTS
            || sizes.contains(&0)
            || tiers.len() != sizes.len()
        {
            return Err(Error::Invalid);
        }
        bytes.ok_or(Error::Capacity)?;
        let mut charge = Charge {
            memory,
            tier: tiers[0],
            extents: None,
        };
        let result = sizes.iter().zip(tiers).try_for_each(|(&bytes, &tier)| {
            charge.tier = tier;
            charge.take(bytes, alignment)
        });
        Ok(Self {
            extents: charge.finish(result)?,
            tokens,
            granule,
        })
    }
    /// The first extent's Object, which names this backing: its mapping
    /// starts the KV's VA range.
    pub fn object(&self) -> ObjectId {
        self.extents.objects[0].id
    }
    /// Every charged extent in VA order, without an initialization proof.
    pub fn extents(&self) -> &[Object] {
        self.extents.as_slice()
    }
    /// The charged backing's actual tier, retained through activation/park.
    pub fn tier(&self) -> Tier {
        self.extents.objects[0].location.tier
    }
    /// Physical byte charge retained across drainage, over every extent.
    pub fn bytes(&self) -> u64 {
        self.extents.bytes()
    }
    /// Usable token capacity selected by the model layout.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
    /// Explicitly return an unused, unmapped reservation; Busy retains the
    /// entire backing.
    pub fn retire<const O: usize, const A: usize>(
        mut self,
        memory: &mut ObjectMemory<O, A>,
    ) -> core::result::Result<(), (Error, Self)> {
        match self.extents.free(memory) {
            Ok(()) => Ok(()),
            Err(error) => Err((error, self)),
        }
    }
    /// The bytes a growth adds past a held KV of `held` extents
    /// (`Resources::reserve_extension`), in `tier` by the one rule
    /// (`Extents::reserve`), with room left for those extents (`KV_EXTENTS`
    /// in all). It backs no layout until `adopt` puts the held extents
    /// before its own.
    pub fn reserve_extension<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        tier: Tier,
        bytes: u64,
        alignment: u64,
        held: usize,
    ) -> Result<Self> {
        if bytes == 0 || held == 0 || held >= KV_EXTENTS {
            return Err(Error::Invalid);
        }
        Ok(Self {
            extents: Extents::reserve(memory, tier, bytes, alignment, KV_EXTENTS - held)?,
            tokens: 0,
            granule: 0,
        })
    }
    /// An extension (`reserve_extension`) with the held KV's extents `held`
    /// put before its own, in VA order, backing `tokens` of `granule`: the
    /// held pool's retirement unmapped them, retired their VA and left them
    /// charged (`Allocation::keep_backing`). The held and added extents
    /// belong to the same tier and each Object appears once. On error the
    /// caller keeps the held extents and receives the original extension.
    pub fn adopt<const O: usize, const A: usize>(
        mut self,
        memory: &ObjectMemory<O, A>,
        held: &[ObjectId],
        alignment: u64,
        tokens: u32,
        granule: u32,
    ) -> core::result::Result<Self, (Error, Self)> {
        if held.is_empty()
            || self.extents.count == 0
            || held.len() > KV_EXTENTS - self.extents.count
            || !alignment.is_power_of_two()
        {
            return Err((Error::Invalid, self));
        }
        let count = held.len() + self.extents.count;
        let tier = self.tier();
        let mut objects = [self.extents.objects[0]; KV_EXTENTS];
        for (k, &id) in held.iter().enumerate() {
            let object = match memory.get(id) {
                Ok(object) => object,
                Err(error) => return Err((error, self)),
            };
            // Every held extent is followed by another. Repeating an Object
            // could map stale state twice and leave retirement with two owners.
            if object.kind != Kind::KvBlock
                || object.location.tier != tier
                || object.bytes % alignment != 0
                || held[..k].contains(&id)
                || self.extents.as_slice().iter().any(|added| added.id == id)
            {
                return Err((Error::Invalid, self));
            }
            objects[k] = object;
        }
        objects[held.len()..count].copy_from_slice(self.extents.as_slice());
        let extents = Extents { objects, count };
        if let Err(error) = geometry(extents.bytes(), tokens, granule) {
            return Err((error, self));
        }
        self.extents = extents;
        self.tokens = tokens;
        self.granule = granule;
        Ok(self)
    }
}

/// The original logical broker's reason for declining a span. These are
/// observations, not another admission policy or physical-memory counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitCause {
    Tokens = 1,
    Fragmented = 2,
    Broker = 3,
}
fn wait_cause(stats: crate::memory::Stats, wanted: u64) -> WaitCause {
    if stats.free_bytes < wanted {
        WaitCause::Tokens
    } else if stats.largest_free < wanted {
        WaitCause::Fragmented
    } else {
        WaitCause::Broker
    }
}
#[derive(Default)]
struct ReservationWait {
    refused: u64,
    by_cause: [u64; 3],
    cause: Option<WaitCause>,
}
impl ReservationWait {
    fn refused(&mut self, cause: WaitCause) -> bool {
        self.refused = self.refused.saturating_add(1);
        let count = &mut self.by_cause[cause as usize - 1];
        *count = count.saturating_add(1);
        self.cause = Some(cause);
        count.is_power_of_two()
    }
    fn resumed(&mut self) -> bool {
        self.cause.take().is_some()
    }
}
/// Owns the real KV extents and the existing logical range/ticket broker.
/// R is caller-charged deployment metadata capacity, not a model/Request limit.
/// The caller keeps this non-Copy owner through retirement, including recovery.
#[must_use = "Retire or retain the actual KV Object owner; dropping is not a device fence"]
pub struct KvPool<const R: usize> {
    extents: Extents,
    bytes: u64,
    tokens: u32,
    granule: u32,
    ranges: AddressReservations<R>,
    wait: ReservationWait,
}
impl<const R: usize> KvPool<R> {
    /// Consume a pre-reserved backing without allocating or claiming Ready.
    /// Failure returns the exact original owner. Pool initialization/MMU fences
    /// remain the activation caller's responsibility before creating a Source.
    pub fn from_backing<const O: usize, const A: usize>(
        memory: &ObjectMemory<O, A>,
        backing: KvBacking,
    ) -> core::result::Result<Self, (Error, KvBacking)> {
        let ranges = match AddressReservations::new(Range {
            address: 0,
            bytes: u64::from(backing.tokens),
        }) {
            Ok(ranges) => ranges,
            Err(error) => return Err((error, backing)),
        };
        if let Err(error) = backing.extents.current(memory) {
            return Err((error, backing));
        }
        Ok(Self {
            extents: backing.extents,
            bytes: backing.extents.bytes(),
            tokens: backing.tokens,
            granule: backing.granule,
            ranges,
            wait: ReservationWait::default(),
        })
    }
    /// The first extent's Object generation, which names this pool: its
    /// mapping starts the KV's VA range. Mapping remains the GPU owner's task.
    pub fn object(&self) -> ObjectId {
        self.extents.objects[0].id
    }
    /// Every physical extent in VA order.
    pub fn extents(&self) -> &[Object] {
        self.extents.as_slice()
    }
    /// The tier this pool's extents are in.
    pub fn tier(&self) -> Tier {
        self.extents.objects[0].location.tier
    }
    /// One first-touch extent of this pool's declared tail
    /// (`gpu::page_tables::demand::Declared::place`): `bytes` from the
    /// pool's tier, else RAM, by the rule every extent of the pool follows
    /// (`split`, `Extents::reserve_from`), owned by the Instance the owner
    /// acts for. A touch is at most one 2 MiB chunk, so it is one extent;
    /// a split into pieces goes back and is NoSpace.
    pub fn place<const O: usize, const A: usize>(
        &self,
        memory: &mut ObjectMemory<O, A>,
        bytes: u64,
        alignment: u64,
    ) -> Result<ObjectId> {
        let mut extents = Extents::reserve_from(memory, self.tier(), bytes, alignment)?;
        if extents.count != 1 {
            // Fresh, unpinned and unmapped: nothing else saw them.
            let _ = extents.free(memory);
            return Err(Error::NoSpace);
        }
        Ok(extents.objects[0].id)
    }
    /// Physical byte footprint held by this owner, over every extent.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Usable logical tokens, excluding native slot-zero sentinel.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
    /// Logical token accounting; this is NOT physical byte accounting.
    pub fn token_stats(&self) -> Stats {
        self.ranges.stats()
    }
    /// Reserve a private Request span for known prompt plus output budget.
    /// Its pins on every extent prevent their reuse/move while the span is live.
    pub fn reserve<const O: usize, const A: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, A>,
        handle: Handle,
        demand: KvDemand,
    ) -> Result<KvReservation> {
        if handle.generation == 0 {
            return Err(Error::Invalid);
        }
        let KvDemand { request, tokens } = demand;
        let rounded = u64::from(tokens)
            .checked_add(u64::from(self.granule) - 1)
            .ok_or(Error::Capacity)?
            & !(u64::from(self.granule) - 1);
        for extent in self.extents.as_slice() {
            let object = memory.get(extent.id)?;
            if object.kind != Kind::KvBlock || object.bytes != extent.bytes {
                return Err(Error::Stale);
            }
        }
        let span = match self.ranges.reserve(rounded, u64::from(self.granule)) {
            Ok(span) => span,
            Err(error) => {
                let stats = self.token_stats();
                let cause = wait_cause(stats, rounded);
                if self.wait.refused(cause) {
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    crate::log::note(
                        b"ROLE_KV_RESERVATION_WAIT instance=",
                        &[
                            (b"", memory.owner(self.object()).unwrap_or(0)),
                            (b" now_ns=", unsafe {
                                crate::platform::envelope::role_now_ns()
                            }),
                            (b" object=", u64::from(self.object().slot)),
                            (b" handle=", u64::from(handle.slot)),
                            (b" generation=", u64::from(handle.generation)),
                            (b" request=", u64::from(request)),
                            (b" need=", rounded),
                            (b" free_tokens=", stats.free_bytes),
                            (b" largest_tokens=", stats.largest_free),
                            (b" refusals=", self.wait.refused),
                            (b" error=", error as u64),
                            (b" cause=", cause as u64),
                        ],
                    );
                }
                return Err(error);
            }
        };
        let pins = match Pins::take(memory, &self.extents) {
            Ok(pins) => pins,
            Err(error) => {
                // Serialized metadata only: no GPU Op was submitted or accepted.
                self.ranges
                    .release(span.ticket)
                    .expect("new private KV span must remain owned");
                return Err(error);
            }
        };
        if self.wait.resumed() {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            crate::log::note(
                b"ROLE_KV_RESERVATION resumed instance=",
                &[
                    (b"", memory.owner(self.object()).unwrap_or(0)),
                    (b" now_ns=", unsafe {
                        crate::platform::envelope::role_now_ns()
                    }),
                    (b" object=", u64::from(self.object().slot)),
                    (b" handle=", u64::from(handle.slot)),
                    (b" generation=", u64::from(handle.generation)),
                    (b" request=", u64::from(request)),
                    (b" need=", rounded),
                    (b" refusals=", self.wait.refused),
                ],
            );
        }
        Ok(KvReservation {
            object: self.object(),
            span,
            pins,
            handle,
            request,
            demand: tokens,
            granule: self.granule,
            version: UnsafeCell::new(Version::default()),
            writer: Cell::new(None),
            readers: Cell::new(0),
        })
    }
    /// Return a drained Request reservation. Pending writers retain the exact
    /// owner on error; a timeout supplies neither drain proof nor reusable KV.
    pub fn release<const O: usize, const A: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, A>,
        mut reservation: KvReservation,
    ) -> core::result::Result<(), (Error, KvReservation)> {
        let valid = (|| {
            if reservation.object != self.object() || !reservation.pins.held() {
                return Err(Error::Stale);
            }
            if reservation.writer.get().is_some() || reservation.readers.get() != 0 {
                return Err(Error::Busy);
            }
            if self.ranges.get(reservation.span.ticket)? != reservation.span.range {
                return Err(Error::Stale);
            }
            for extent in self.extents.as_slice() {
                memory.get(extent.id)?;
            }
            Ok(())
        })();
        if let Err(error) = valid {
            return Err((error, reservation));
        }
        if let Err(error) = reservation.pins.release(memory) {
            return Err((error, reservation));
        }
        self.ranges
            .release(reservation.span.ticket)
            .expect("validated private KV span must remain owned");
        Ok(())
    }
    /// Retire after all logical users and all actual mappings have drained.
    /// Busy returns this owner with the entire backing.
    pub fn retire<const O: usize, const A: usize>(
        mut self,
        memory: &mut ObjectMemory<O, A>,
    ) -> core::result::Result<(), (Error, Self)> {
        if !self.ranges.is_empty() {
            return Err((Error::Busy, self));
        }
        match self.extents.free(memory) {
            Ok(()) => Ok(()),
            Err(error) => Err((error, self)),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Writer {
    step: u64,
    position: u32,
    rows: u32,
}
/// Non-Copy Memory reservation, exact extent pins, append progress and
/// Version. Dropping it is NOT a release: Memory deliberately retains the
/// backing pins until this owner is explicitly returned after every
/// accepted user drains.
#[must_use = "Return these exact pins to KvPool only after all accepted users drain"]
pub struct KvReservation {
    object: ObjectId,
    span: AddressLease,
    pins: Pins,
    handle: Handle,
    request: u32,
    demand: u32,
    granule: u32,
    version: UnsafeCell<Version>,
    writer: Cell<Option<Writer>>,
    readers: Cell<u32>,
}
/// Validated context capacity for one Request, excluding the pool's padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvDemand {
    request: u32,
    tokens: u32,
}

impl KvDemand {
    pub fn new(request: u32, prompt: u32, output: u32) -> Result<Self> {
        if request == 0 || prompt == 0 || output == 0 {
            return Err(Error::Invalid);
        }
        let tokens = prompt.checked_add(output).ok_or(Error::Capacity)?;
        Ok(Self { request, tokens })
    }
}

/// Request token slots and the original contiguous VA over the held
/// allocations. Physical extent boundaries do not renumber kernel slots.
pub struct KvView<'lease, 'mapping> {
    lease: &'lease KvReservation,
    range: super::transfer::MappedRange<'mapping>,
}

impl<'lease, 'mapping> KvView<'lease, 'mapping> {
    /// The range keeps its original Mapping pins for its own lifetime.
    pub fn range(&self) -> super::transfer::MappedRange<'mapping> {
        self.range
    }

    /// One logical page as the original kernel's slot table addresses it.
    /// Its borrowed reservation keeps every backing extent pinned.
    pub fn page(&self, index: u32) -> Result<KvPage<'lease>> {
        let first = index
            .checked_mul(self.lease.granule)
            .ok_or(Error::Capacity)?;
        let first_slot = self.lease.slot(first)?;
        Ok(KvPage {
            lease: self.lease,
            first_slot,
            tokens: (self.lease.capacity() - first).min(self.lease.granule),
        })
    }

    /// Borrow a committed page for a reader that may outlive admission for
    /// another Request. Its Mapping and reservation stay held. Writers can
    /// reserve a separate private span while these readers remain.
    pub fn read_page(&self, index: u32) -> Result<KvPageReader<'lease, 'mapping>> {
        let mut page = self.page(index)?;
        if self.lease.writer().is_some() {
            return Err(Error::Busy);
        }
        let version = self
            .lease
            .version()
            .checkpoint()
            .map_err(|_| Error::Stale)?;
        let start = u64::from(index) * u64::from(self.lease.granule);
        let committed = version
            .position
            .checked_sub(start)
            .filter(|&n| n != 0)
            .ok_or(Error::Stale)?;
        page.tokens = committed.min(u64::from(page.tokens)) as u32;
        let readers = self
            .lease
            .readers
            .get()
            .checked_add(1)
            .ok_or(Error::Capacity)?;
        self.lease.readers.set(readers);
        Ok(KvPageReader {
            page,
            version,
            range: self.range,
        })
    }
}

/// One counted reader of committed token slots. A submitted reader keeps this
/// object in its Flight until actual drainage so the source stays immutable.
#[must_use]
pub struct KvPageReader<'lease, 'mapping> {
    page: KvPage<'lease>,
    version: Version,
    range: super::transfer::MappedRange<'mapping>,
}

impl<'lease, 'mapping> KvPageReader<'lease, 'mapping> {
    pub fn page(&self) -> &KvPage<'lease> {
        &self.page
    }

    pub fn version(&self) -> Version {
        self.version
    }

    pub fn range(&self) -> super::transfer::MappedRange<'mapping> {
        self.range
    }
}

impl Drop for KvPageReader<'_, '_> {
    fn drop(&mut self) {
        let readers = &self.page.lease.readers;
        readers.set(readers.get() - 1);
    }
}

pub struct KvPage<'lease> {
    lease: &'lease KvReservation,
    first_slot: u32,
    tokens: u32,
}

impl KvPage<'_> {
    pub fn first_slot(&self) -> u32 {
        self.first_slot
    }

    pub fn tokens(&self) -> u32 {
        self.tokens
    }

    pub fn handle(&self) -> Handle {
        self.lease.handle()
    }
}

impl KvReservation {
    /// Borrow the exact ordered Mappings of this reservation's held extents.
    /// The supplied range retains the original VA, including sparse tails.
    pub fn view<'lease, 'mapping>(
        &'lease self,
        range: super::transfer::MappedRange<'mapping>,
    ) -> crate::gpu::Result<KvView<'lease, 'mapping>> {
        if !self.extents().eq(range.mappings().map(|mapping| mapping.object())) {
            return Err(crate::gpu::Error::Invalid);
        }
        Ok(KvView { lease: self, range })
    }

    /// Locate this pool in the runtime's retained Mapping table. A copy uses
    /// one contiguous VA range and refuses ambiguous aliases.
    pub fn mapped_range<'a>(
        &self,
        live: &'a [&'a crate::gpu::page_tables::Mapping],
    ) -> crate::gpu::Result<super::transfer::MappedRange<'a>> {
        use crate::gpu::{Error, Result};
        let only = |id: ObjectId| -> Result<usize> {
            let mut found = None;
            for (i, m) in live.iter().enumerate() {
                if m.object() == id {
                    if found.is_some() {
                        return Err(Error::Invalid);
                    }
                    found = Some(i);
                }
            }
            found.ok_or(Error::Missing)
        };
        let mut extents = self.extents();
        let first = live[only(extents.next().ok_or(Error::Missing)?)?];
        let mut more: &'a [&'a crate::gpu::page_tables::Mapping] = &[];
        if let Some(second) = extents.next() {
            let start = only(second)?;
            let mut stop = start + 1;
            for id in extents {
                if only(id)? != stop {
                    return Err(Error::Missing);
                }
                stop += 1;
            }
            more = &live[start..stop];
        }
        let bytes = more.iter().try_fold(first.bytes(), |sum, m| {
            sum.checked_add(m.bytes()).ok_or(Error::Bounds)
        })?;
        super::transfer::MappedRange::over(first, more, 0, bytes)
    }

    /// The pool's first extent, which names it; every extent is pinned.
    pub fn object(&self) -> ObjectId {
        self.object
    }
    /// The pool's extents in VA order, each pinned by this reservation; the
    /// first names the pool.
    pub fn extents(&self) -> impl Iterator<Item = ObjectId> + '_ {
        self.pins.leases.iter().flatten().map(Lease::object)
    }
    /// Exact Request capability for which this private span was reserved.
    pub fn handle(&self) -> Handle {
        self.handle
    }
    /// Owning Request ID within this Instance.
    pub fn request(&self) -> u32 {
        self.request
    }
    /// Demand excludes alignment padding, which remains reserved privately.
    pub fn capacity(&self) -> u32 {
        self.demand
    }
    /// Reserved token count includes required original page granularity.
    pub fn reserved_tokens(&self) -> u64 {
        self.span.range.bytes
    }
    /// One actual reserved logical token, not a device/physical address.
    pub fn slot(&self, position: u32) -> Result<u32> {
        if !self.pins.held() || position >= self.demand {
            return Err(Error::Invalid);
        }
        self.span
            .range
            .address
            .checked_add(1)
            .and_then(|n| n.checked_add(u64::from(position)))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(Error::Capacity)
    }
    /// Copy only the admitted token IDs into caller-charged metadata. All
    /// validation precedes writes; zero is never emitted as a native slot.
    pub fn write_slots(&self, out: &mut [u32]) -> Result<()> {
        if !self.pins.held() || out.len() != self.demand as usize {
            return Err(Error::Invalid);
        }
        let start = self
            .span
            .range
            .address
            .checked_add(1)
            .ok_or(Error::Capacity)?;
        if start
            .checked_add(u64::from(self.demand) - 1)
            .is_none_or(|end| end > u32::MAX as u64)
        {
            return Err(Error::Capacity);
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = (start + i as u64) as u32;
        }
        Ok(())
    }
    /// Borrow-free metadata observation, never a live checkpoint/data lease.
    pub fn version(&self) -> Version {
        unsafe { *self.version.get() }
    }
    /// Whether a producing Step still owns the append region.
    pub fn writer(&self) -> Option<u64> {
        self.writer.get().map(|w| w.step)
    }
    /// Publish the initial logical empty state only after actual initialization.
    /// # Safety
    /// The physical KV pool/initialization and mapping fences have completed;
    /// no writer, consumer or snapshot can observe/reuse this reservation yet.
    pub unsafe fn initialize_after_fence(&self) -> Result<()> {
        if !self.pins.held() || self.writer.get().is_some() || self.version().epoch != 0 {
            return Err(Error::Busy);
        }
        match initialize(self.version.get()) {
            0 => Ok(()),
            _ => Err(Error::Invalid),
        }
    }
    /// Claim a contiguous append before posting. This changes NO Version and
    /// cannot make any prefix reusable or free any reservation.
    pub fn check_begin(&self, step: u64, position: u32, rows: u32) -> Result<()> {
        if !self.pins.held() || step == 0 || rows == 0 {
            return Err(Error::Invalid);
        }
        if self.writer.get().is_some() || self.readers.get() != 0 {
            return Err(Error::Busy);
        }
        let v = self.version();
        v.checkpoint().map_err(|_| Error::Invalid)?;
        if v.epoch == u64::MAX {
            return Err(Error::Capacity);
        }
        if v.position != u64::from(position) {
            return Err(Error::Stale);
        }
        if position
            .checked_add(rows)
            .is_none_or(|end| end > self.demand)
        {
            return Err(Error::NoSpace);
        }
        Ok(())
    }
    /// Claim an already validated contiguous writer, without publication.
    pub fn begin_write(&self, step: u64, position: u32, rows: u32) -> Result<()> {
        self.check_begin(step, position, rows)?;
        self.writer.set(Some(Writer {
            step,
            position,
            rows,
        }));
        Ok(())
    }
    /// Validate one item for the canonical whole-batch Commit. The caller retains
    /// the original token view until that unsafe publication completes.
    pub fn commit_item(&self, step: u64, tokens: &[i32], keep: u32) -> Result<Commit> {
        let w = self.writer.get().ok_or(Error::Stale)?;
        if w.step != step {
            return Err(Error::Stale);
        }
        if tokens.len() != w.rows as usize || keep > w.rows {
            return Err(Error::Invalid);
        }
        let item = Commit {
            version: self.version.get(),
            tokens: tokens.as_ptr(),
            rows: w.rows,
            keep,
            position: u64::from(w.position),
        };
        // `validate` reports its own error class now; the caller maps it.
        if let Err(rc) = unsafe { super::commit::validate(&item, 1) } {
            return Err(if rc == -75 {
                Error::Capacity
            } else {
                Error::Invalid
            });
        }
        Ok(item)
    }
    /// Adopt an already copied known-input prefix into a fresh private span.
    /// # Safety
    /// The completed copy Step restored these exact consumed rows into this
    /// reservation. Its data/MMU/visibility fences cover every write. The
    /// source is the frozen Version of those rows.
    pub unsafe fn restore_after_fence(
        &self,
        done: &CompletedStep<'_>,
        source: &Version,
    ) -> Result<()> {
        if !done.was_accepted() || !done.batch().is_empty() {
            return Err(Error::Invalid);
        }
        if !self.pins.held()
            || self.writer.get().is_some()
            || self.readers.get() != 0
            || self.version().position != 0
        {
            return Err(Error::Busy);
        }
        source.checkpoint().map_err(|_| Error::Invalid)?;
        if source.position > u64::from(self.demand) {
            return Err(Error::NoSpace);
        }
        match super::copy_version(self.version.get(), source) {
            0 => Ok(()),
            -75 => Err(Error::Capacity),
            _ => Err(Error::Invalid),
        }
    }
    /// Canonical Commit(n_keep) over CONSUMED known inputs, after the exact Step.
    /// Failure leaves pending ownership/version unchanged. Output tokens are
    /// never used here, and keep-zero does not advance lineage.
    /// # Safety
    /// ALL GPU/CPU/transfer producers and readers for this exact Step drained
    /// successfully. tokens is that Step's immutable consumed-input sequence;
    /// no snapshot or other writer may race publication. No timeout/cursor flag
    /// can substitute for the actual device completion and cache visibility.
    pub unsafe fn commit_after_fence(&self, step: u64, tokens: &[i32], keep: u32) -> Result<()> {
        let item = self.commit_item(step, tokens, keep)?;
        let rc = commit_batch(&item, 1);
        if rc != 0 {
            return Err(if rc == -75 {
                Error::Capacity
            } else {
                Error::Invalid
            });
        }
        self.release_writer_after_fence(step)
    }
    /// Release this exact writer once publication or recovery is settled.
    /// # Safety
    /// All accepted users have drained or an actual reset ended their ownership.
    /// The owner has published the whole committed batch, preserved the original
    /// committed bytes, or restored those bytes after an in-place write.
    pub unsafe fn release_writer_after_fence(&self, step: u64) -> Result<()> {
        if self.writer.get().is_none_or(|w| w.step != step) {
            return Err(Error::Stale);
        }
        self.writer.set(None);
        Ok(())
    }
}

/// Admission/release use the SAME Memory pool; this is no execution callback,
/// allocator implementation or separate Request owner loop.
/// # Safety
/// Every returned reservation matches the requested Handle/request/demand and
/// this pool's extents, starts at a fenced initialized empty Version, and
/// retains its exact original pins. Calls serialize access to the sole Memory
/// table; release refusal returns the same owner without losing its pins.
pub unsafe trait ReservationSource {
    /// The first extent's Object generation, which names the pool it owns.
    fn object(&self) -> ObjectId;
    /// Reserve and initialize one private logical context after pool init.
    fn reserve(
        &mut self,
        handle: Handle,
        demand: KvDemand,
    ) -> Result<KvReservation>;
    /// Return the exact pins after all accepted users drain; preserve on refusal.
    fn release(
        &mut self,
        reservation: KvReservation,
    ) -> core::result::Result<(), (Error, KvReservation)>;
}
/// Borrow bridge to one EXISTING ObjectMemory and one exclusive pool broker.
/// No reference to the global Memory is held between these short methods.
pub struct PoolSource<'a, const O: usize, const A: usize, const R: usize> {
    memory: *mut ObjectMemory<O, A>,
    pool: &'a mut KvPool<R>,
}
impl<'a, const O: usize, const A: usize, const R: usize> PoolSource<'a, O, A, R> {
    /// # Safety
    /// memory is the SAME stable owner table that allocated pool and remains
    /// alive here. Only its serialized owner invokes these methods; exclude
    /// reentrant/concurrent table access during each method. The pool's actual
    /// initialization/MMU/visibility fences completed. A fresh private context
    /// has zero consumed rows; old tail bytes are never read as committed KV.
    pub unsafe fn after_pool_init(
        memory: *mut ObjectMemory<O, A>,
        pool: &'a mut KvPool<R>,
    ) -> Result<Self> {
        if memory.is_null() {
            return Err(Error::Invalid);
        }
        for extent in pool.extents() {
            if (*memory).get(extent.id)?.kind != Kind::KvBlock {
                return Err(Error::Invalid);
            }
        }
        Ok(Self { memory, pool })
    }
}
unsafe impl<const O: usize, const A: usize, const R: usize> ReservationSource
    for PoolSource<'_, O, A, R>
{
    fn object(&self) -> ObjectId {
        self.pool.object()
    }
    fn reserve(
        &mut self,
        handle: Handle,
        demand: KvDemand,
    ) -> Result<KvReservation> {
        let reservation = self.pool.reserve(unsafe { &mut *self.memory }, handle, demand)?;
        // Fresh, exclusive Version only: no device Op or external callback can
        // intervene. The provider retains the actual initialized-pool proof.
        unsafe { reservation.initialize_after_fence() }
            .expect("fresh private KV Version is initialized once");
        Ok(reservation)
    }
    fn release(
        &mut self,
        reservation: KvReservation,
    ) -> core::result::Result<(), (Error, KvReservation)> {
        self.pool.release(unsafe { &mut *self.memory }, reservation)
    }
}

#[cfg(test)]
mod extent_tests {
    use super::*;
    const MIB: u64 = 1 << 20;

    #[test]
    fn a_growth_extension_takes_only_the_added_bytes_and_puts_the_held_extents_first() {
        // RQ1-large count-2 on 3516b06f9: the 27B held 8.28 GB of state (a
        // fixed GDN prefix before its K/V planes) and its growth to 48,150
        // tokens asked for 8.95 GB whole with 1.97 GB of RAM free. Scaled:
        // 12 MiB held, 6 MiB free; growing to 16 MiB takes 4 MiB.
        let mut memory = ObjectMemory::<32, 64>::new(211);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 32 * MIB,
                },
            )
            .unwrap();
        let held = KvBacking::reserve(&mut memory, Tier::Ram, 12 * MIB, 2 * MIB, 8192, 1).unwrap();
        let filler = memory
            .allocate(Kind::Tensor, Tier::Ram, 14 * MIB, 2 * MIB)
            .unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 6 * MIB);
        assert_eq!(
            KvBacking::reserve(&mut memory, Tier::Ram, 16 * MIB, 2 * MIB, 16384, 1).err(),
            Some(Error::NoSpace)
        );
        let extra =
            KvBacking::reserve_extension(&mut memory, Tier::Ram, 4 * MIB, 2 * MIB, 1).unwrap();
        assert_eq!(extra.bytes(), 4 * MIB);
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 2 * MIB);
        // The held pool's retirement left its extent charged.
        let ids: alloc::vec::Vec<ObjectId> = held.extents().iter().map(|e| e.id).collect();
        let grown = extra.adopt(&memory, &ids, 2 * MIB, 16384, 1).ok().unwrap();
        assert_eq!((grown.bytes(), grown.tokens()), (16 * MIB, 16384));
        assert_eq!(grown.extents()[0].id, ids[0]);
        assert_eq!(sizes(grown.extents()), [12 * MIB, 4 * MIB]);
        // It is the one pool the wake builds from.
        let pool = KvPool::<32>::from_backing(&memory, grown).ok().unwrap();
        assert_eq!(
            (pool.bytes(), pool.tokens(), pool.extents().len()),
            (16 * MIB, 16384, 2)
        );
        pool.retire(&mut memory).ok().unwrap();
        memory.free(filler).unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 32 * MIB);
        // No room for the held extents beside it: no extension.
        assert_eq!(
            KvBacking::reserve_extension(&mut memory, Tier::Ram, 4 * MIB, 2 * MIB, KV_EXTENTS)
                .err(),
            Some(Error::Invalid)
        );
        // An extent that is not KV is never adopted, and nothing changes.
        let other = memory
            .allocate(Kind::Tensor, Tier::Ram, 2 * MIB, 2 * MIB)
            .unwrap();
        let extra =
            KvBacking::reserve_extension(&mut memory, Tier::Ram, 4 * MIB, 2 * MIB, 1).unwrap();
        let (error, extra) = extra
            .adopt(&memory, &[other], 2 * MIB, 16384, 1)
            .err()
            .unwrap();
        assert_eq!((error, extra.bytes()), (Error::Invalid, 4 * MIB));
        extra.retire(&mut memory).ok().unwrap();
        memory.free(other).unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 32 * MIB);
    }
    #[test]
    fn growth_adoption_keeps_the_same_delta_on_invalid_held_extents() {
        let mut memory = ObjectMemory::<16, 16>::new(211);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: 2 * MIB,
                        bytes: 16 * MIB,
                    },
                )
                .unwrap();
        }
        let held = KvBacking::reserve(&mut memory, Tier::Ram, 4 * MIB, 2 * MIB, 4096, 1).unwrap();
        let foreign =
            KvBacking::reserve(&mut memory, Tier::Vram, 4 * MIB, 2 * MIB, 4096, 1).unwrap();
        let mut extra =
            KvBacking::reserve_extension(&mut memory, Tier::Ram, 2 * MIB, 2 * MIB, 1).unwrap();
        let (old, added) = (held.object(), extra.object());
        let before = (
            memory.stats(Tier::Ram),
            memory.stats(Tier::Vram),
            memory.occupancy(),
        );

        for (objects, alignment) in [
            (&[old, old][..], 2 * MIB),
            (&[added][..], 2 * MIB),
            (&[foreign.object()][..], 2 * MIB),
            (&[old][..], 0),
        ] {
            let (error, returned) = extra
                .adopt(&memory, objects, alignment, 8192, 1)
                .unwrap_err();
            assert_eq!(error, Error::Invalid);
            assert_eq!((returned.object(), returned.bytes()), (added, 2 * MIB));
            assert_eq!(
                (
                    memory.stats(Tier::Ram),
                    memory.stats(Tier::Vram),
                    memory.occupancy()
                ),
                before
            );
            extra = returned;
        }

        let grown = extra.adopt(&memory, &[old], 2 * MIB, 8192, 1).unwrap();
        assert_eq!((grown.extents()[0].id, grown.extents()[1].id), (old, added));
        assert_eq!(grown.bytes(), 6 * MIB);
        grown.retire(&mut memory).unwrap();
        foreign.retire(&mut memory).unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 16 * MIB);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 16 * MIB);
    }
    /// VRAM whose 48 MiB free is three 16 MiB holes between live neighbours.
    fn fragmented() -> ObjectMemory<64, 64> {
        let mut memory = ObjectMemory::<64, 64>::new(93);
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 2 * MIB,
                    bytes: 64 * MIB,
                },
            )
            .unwrap();
        let mut held = [None; 6];
        for (slot, bytes) in held.iter_mut().zip([16, 2, 16, 2, 16, 12]) {
            *slot = Some(
                memory
                    .allocate(Kind::Tensor, Tier::Vram, bytes * MIB, 2 * MIB)
                    .unwrap(),
            );
        }
        for hole in [0, 2, 4] {
            memory.free(held[hole].unwrap()).unwrap();
        }
        memory
    }
    fn sizes(extents: &[Object]) -> alloc::vec::Vec<u64> {
        extents.iter().map(|extent| extent.bytes).collect()
    }
    #[test]
    fn kv_backing_takes_pieces_when_no_free_extent_holds_it() {
        let mut memory = fragmented();
        let before = memory.stats(Tier::Vram);
        assert_eq!(before.free_bytes, 48 * MIB);
        assert_eq!(
            KvBacking::reserve_extension(&mut memory, Tier::Vram, 40 * MIB, 2 * MIB, KV_EXTENTS - 2)
                .unwrap_err(),
            Error::NoSpace
        );
        assert_eq!(memory.stats(Tier::Vram), before);
        let backing =
            KvBacking::reserve(&mut memory, Tier::Vram, 40 * MIB, 2 * MIB, 8192, 1).unwrap();
        assert_eq!(sizes(backing.extents()), [16 * MIB, 16 * MIB, 8 * MIB]);
        assert!(backing
            .extents()
            .iter()
            .all(|extent| extent.kind == Kind::KvBlock
                && extent.location.tier == Tier::Vram
                && extent.location.address % (2 * MIB) == 0));
        assert_eq!(
            (backing.bytes(), backing.tier(), backing.tokens()),
            (40 * MIB, Tier::Vram, 8192)
        );
        assert_eq!(backing.object(), backing.extents()[0].id);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 8 * MIB);
        // More than the tier holds: the pieces it took are returned.
        let charged = memory.stats(Tier::Vram);
        assert_eq!(
            KvBacking::reserve(&mut memory, Tier::Vram, 10 * MIB, 2 * MIB, 8192, 1).err(),
            Some(Error::NoSpace)
        );
        assert_eq!(memory.stats(Tier::Vram), charged);
        backing.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Vram), before);
    }
    #[test]
    fn a_kv_vram_cannot_hold_whole_is_one_tier_in_ram_and_a_split_keeps_its_tiers() {
        let mut memory = fragmented();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 256 * MIB,
                    bytes: 128 * MIB,
                },
            )
            .unwrap();
        // 48 MiB of VRAM in three 16 MiB holes, 64 MiB asked from VRAM: the
        // whole KV goes to RAM, one tier.
        let backing =
            KvBacking::reserve_from(&mut memory, Tier::Vram, 64 * MIB, 2 * MIB, 8192, 1).unwrap();
        assert!(backing
            .extents()
            .iter()
            .all(|extent| extent.location.tier == Tier::Ram));
        assert_eq!((backing.bytes(), backing.tier()), (64 * MIB, Tier::Ram));
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 48 * MIB);
        backing.retire(&mut memory).ok().unwrap();
        // A parked split still comes back with each extent in the tier it names.
        let tiers = [Tier::Vram, Tier::Vram, Tier::Vram, Tier::Ram];
        let shape = [16 * MIB; 4];
        let again =
            KvBacking::reserve_split(&mut memory, &tiers, &shape, 2 * MIB, 8192, 1).unwrap();
        let back: alloc::vec::Vec<Tier> = again
            .extents()
            .iter()
            .map(|extent| extent.location.tier)
            .collect();
        assert_eq!(
            (sizes(again.extents()), back),
            (shape.to_vec(), tiers.to_vec())
        );
        again.retire(&mut memory).ok().unwrap();
        // With no VRAM free at all the whole KV is in RAM, as before.
        let fill = KvBacking::reserve(&mut memory, Tier::Vram, 48 * MIB, 2 * MIB, 8192, 1).unwrap();
        let ram =
            KvBacking::reserve_from(&mut memory, Tier::Vram, 20 * MIB, 2 * MIB, 8192, 1).unwrap();
        assert!(ram
            .extents()
            .iter()
            .all(|extent| extent.location.tier == Tier::Ram));
        assert_eq!(ram.tier(), Tier::Ram);
        ram.retire(&mut memory).ok().unwrap();
        fill.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 48 * MIB);
        // Mismatched tiers and sizes are refused.
        assert!(matches!(
            KvBacking::reserve_split(
                &mut memory,
                &[Tier::Vram],
                &[2 * MIB, 2 * MIB],
                2 * MIB,
                8192,
                1
            ),
            Err(Error::Invalid)
        ));
        let before = (
            memory.stats(Tier::Vram),
            memory.stats(Tier::Ram),
            memory.occupancy(),
        );
        assert_eq!(
            KvBacking::reserve_split(
                &mut memory,
                &[Tier::Vram, Tier::Ram],
                &[16 * MIB, 512 * MIB],
                2 * MIB,
                8192,
                1,
            )
            .unwrap_err(),
            Error::NoSpace
        );
        assert_eq!(
            (memory.stats(Tier::Vram), memory.stats(Tier::Ram), memory.occupancy()),
            before
        );
    }
    #[test]
    fn kv_backing_keeps_one_extent_when_one_holds_it() {
        let mut memory = fragmented();
        let backing =
            KvBacking::reserve(&mut memory, Tier::Vram, 16 * MIB, 2 * MIB, 8192, 1).unwrap();
        assert_eq!(sizes(backing.extents()), [16 * MIB]);
        let pool_backing =
            KvBacking::reserve(&mut memory, Tier::Vram, 16 * MIB, 2 * MIB, 8192, 1).unwrap();
        let pool = KvPool::<4>::from_backing(&memory, pool_backing).unwrap();
        assert_eq!(sizes(pool.extents()), [16 * MIB]);
        assert_eq!(pool.object(), pool.extents()[0].id);
        pool.retire(&mut memory).ok().unwrap();
        backing.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 48 * MIB);
    }
    #[test]
    fn more_pieces_than_kv_extents_charge_nothing() {
        let mut memory = ObjectMemory::<64, 64>::new(94);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 80 * MIB,
                },
            )
            .unwrap();
        let mut ids = alloc::vec::Vec::new();
        for _ in 0..40 {
            ids.push(
                memory
                    .allocate(Kind::Tensor, Tier::Ram, 2 * MIB, 2 * MIB)
                    .unwrap(),
            );
        }
        for id in ids.iter().step_by(2) {
            memory.free(*id).unwrap();
        }
        let before = memory.stats(Tier::Ram);
        assert_eq!(before.free_bytes, 40 * MIB);
        // Twenty 2 MiB holes: 34 MiB needs 17 extents, one past KV_EXTENTS.
        assert_eq!(
            KvBacking::reserve(&mut memory, Tier::Ram, 34 * MIB, 2 * MIB, 8192, 1).err(),
            Some(Error::NoSpace)
        );
        assert_eq!(memory.stats(Tier::Ram), before);
        let backing =
            KvBacking::reserve(&mut memory, Tier::Ram, 32 * MIB, 2 * MIB, 8192, 1).unwrap();
        assert_eq!(backing.extents().len(), KV_EXTENTS);
        backing.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Ram), before);
    }
    #[test]
    fn a_reservation_pins_every_extent_and_a_split_comes_back_in_its_shape() {
        let mut memory = fragmented();
        let backing =
            KvBacking::reserve(&mut memory, Tier::Vram, 40 * MIB, 2 * MIB, 8192, 1).unwrap();
        let shape = sizes(backing.extents());
        let mut pool = KvPool::<4>::from_backing(&memory, backing).ok().unwrap();
        assert_eq!(pool.bytes(), 40 * MIB);
        let reservation = pool
            .reserve(
                &mut memory,
                Handle {
                    slot: 0,
                    generation: 1,
                },
                KvDemand::new(1, 7, 1).unwrap(),
            )
            .unwrap();
        assert_eq!(reservation.object(), pool.object());
        for extent in pool.extents() {
            assert_eq!(memory.free(extent.id), Err(Error::Busy));
        }
        let (error, mut pool) = pool.retire(&mut memory).err().unwrap();
        assert_eq!(error, Error::Busy);
        pool.release(&mut memory, reservation).ok().unwrap();

        // A pin on the first extent can outlive the logical users. Failed
        // retirement leaves even the unpinned tail in the original layout.
        let pin = memory.pin(pool.object()).unwrap();
        let before = memory.stats(Tier::Vram);
        let (error, pool) = pool.retire(&mut memory).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(sizes(pool.extents()), shape);
        assert_eq!(memory.stats(Tier::Vram), before);
        memory.unpin(pin).unwrap();
        pool.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 48 * MIB);
        // A parked KV comes back in its own split, each extent first-fit.
        let split =
            KvBacking::reserve_split(&mut memory, &[Tier::Vram; 3], &shape, 2 * MIB, 8192, 1)
                .unwrap();
        assert_eq!(sizes(split.extents()), shape);
        assert!(matches!(
            KvBacking::reserve_split(&mut memory, &[Tier::Vram], &[16 * MIB], 2 * MIB, 8192, 1),
            Err(Error::NoSpace)
        ));
        split.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 48 * MIB);
    }
}

#[cfg(test)]
mod reservation_wait_tests {
    use super::*;
    fn memory() -> ObjectMemory<16, 32> {
        let mut m = ObjectMemory::new(198);
        m.add_range(
            Tier::Ram,
            Range {
                address: 4096,
                bytes: 65536,
            },
        )
        .unwrap();
        m
    }
    fn handle(slot: u32) -> Handle {
        Handle {
            slot,
            generation: 1,
        }
    }
    #[test]
    fn logical_fragmentation_and_total_exhaustion_preserve_the_same_grants_and_resume_on_release() {
        let mut m = memory();
        let pool_backing = KvBacking::reserve(&mut m, Tier::Ram, 4096, 4096, 32, 1).unwrap();
        let mut pool = KvPool::<8>::from_backing(&m, pool_backing).unwrap();
        let mut leases = alloc::vec::Vec::new();
        for slot in 0..4 {
            leases.push(Some(
                pool.reserve(&mut m, handle(slot), KvDemand::new(slot + 1, 4, 4).unwrap()).unwrap(),
            ));
        }
        let physical = (m.stats(Tier::Ram), m.occupancy());
        assert_eq!(
            pool.reserve(&mut m, handle(4), KvDemand::new(5, 4, 4).unwrap()).err(),
            Some(Error::NoSpace)
        );
        assert_eq!(pool.wait.cause, Some(WaitCause::Tokens));
        for slot in [0, 2] {
            pool.release(&mut m, leases[slot].take().unwrap())
                .ok()
                .unwrap();
        }
        let logical = pool.token_stats();
        assert_eq!((logical.free_bytes, logical.largest_free), (16, 8));
        let version = leases[1].as_ref().unwrap().version();
        for _ in 0..7 {
            assert_eq!(
                pool.reserve(&mut m, handle(4), KvDemand::new(5, 6, 6).unwrap()).err(),
                Some(Error::NoSpace)
            );
            assert_eq!(pool.token_stats(), logical);
            assert_eq!((m.stats(Tier::Ram), m.occupancy()), physical);
        }
        assert_eq!(pool.wait.refused, 8);
        assert_eq!(pool.wait.cause, Some(WaitCause::Fragmented));
        assert_eq!(leases[1].as_ref().unwrap().version(), version);
        pool.release(&mut m, leases[1].take().unwrap())
            .ok()
            .unwrap();
        let admitted = pool.reserve(&mut m, handle(4), KvDemand::new(5, 6, 6).unwrap()).unwrap();
        assert!(pool.wait.cause.is_none());
        assert_eq!(admitted.capacity(), 12);
        pool.release(&mut m, admitted).ok().unwrap();
        pool.release(&mut m, leases[3].take().unwrap())
            .ok()
            .unwrap();
        pool.retire(&mut m).ok().unwrap();
        assert_eq!(m.stats(Tier::Ram).free_bytes, 65536);
    }
    #[test]
    fn a_full_ticket_table_is_distinct_from_free_token_shortage_and_observation_is_bounded() {
        let mut m = memory();
        let pool_backing = KvBacking::reserve(&mut m, Tier::Ram, 4096, 4096, 32, 1).unwrap();
        let mut pool = KvPool::<1>::from_backing(&m, pool_backing).unwrap();
        let first = pool.reserve(&mut m, handle(0), KvDemand::new(1, 4, 4).unwrap()).unwrap();
        let before = (pool.token_stats(), m.stats(Tier::Ram), m.occupancy());
        assert_eq!(
            pool.reserve(&mut m, handle(1), KvDemand::new(2, 1, 1).unwrap()).err(),
            Some(Error::Capacity)
        );
        assert_eq!(pool.wait.cause, Some(WaitCause::Broker));
        assert_eq!(
            (pool.token_stats(), m.stats(Tier::Ram), m.occupancy()),
            before
        );
        pool.release(&mut m, first).ok().unwrap();
        let next = pool.reserve(&mut m, handle(1), KvDemand::new(2, 1, 1).unwrap()).unwrap();
        assert!(pool.wait.cause.is_none());
        pool.release(&mut m, next).ok().unwrap();
        pool.retire(&mut m).ok().unwrap();
        let mut observer = ReservationWait::default();
        let observed: alloc::vec::Vec<_> = (1..=16)
            .filter(|_| observer.refused(WaitCause::Tokens))
            .collect();
        assert_eq!(observed, alloc::vec![1, 2, 4, 8, 16]);
        assert!(observer.refused(WaitCause::Fragmented));
        assert!(observer.resumed());
        assert!(!observer.resumed());
        assert!(!observer.refused(WaitCause::Tokens));
        let mut alternating = ReservationWait::default();
        let printed = (0..128)
            .filter(|i| {
                alternating.refused(if i % 2 == 0 {
                    WaitCause::Tokens
                } else {
                    WaitCause::Fragmented
                })
            })
            .count();
        assert_eq!(
            printed, 14,
            "two independent 1,2,4,8,16,32,64 series, not128 changes"
        );
        assert_eq!(alternating.refused, 128);
    }
}
