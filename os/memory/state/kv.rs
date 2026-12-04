// SPDX-License-Identifier: MIT
//! Private append-only KV reservations on the KV's own ObjectMemory extents.
//! A KV backing is up to `KV_EXTENTS` same-tier KvBlock Objects in VA order:
//! one when the tier has a free extent of the full size, else 2 MiB-aligned
//! pieces, each at most the tier's largest free extent. The GPU owner maps
//! them into one contiguous VA range (`Space::reserve_run`), so the KV reads
//! as one range while its physical memory is several extents. Logical spans
//! reuse AddressReservations, and publication reuses the canonical Commit.
//! There is no second allocator, page map, cache, transport or device loop.
use super::{initialize, Commit, Version};
use alloc::{rc::Rc, vec::Vec};
use crate::memory::{
    AddressLease, AddressReservations, Error, Kind, Lease, Object, ObjectId, ObjectMemory, Range,
    Result, Tier,
};
use crate::{model::program::CompletedStep, resources::Handle};
use core::{cell::{Cell, UnsafeCell}, ptr, sync::atomic::{fence, Ordering}};

/// The most physical extents one KV backing holds.
pub const KV_EXTENTS: usize = 16;

/// The one rule for where KV bytes go in a tier (quote 464): one extent of
/// `bytes` when a free one holds it, else pieces, each the largest free
/// aligned extent left, until `bytes` is covered within the nonzero `limit`.
/// A reservation (`Extents::reserve`), a first-touch extent
/// of a declared tail (`KvPool::place`) and the room check before a cold
/// activation all take KV bytes by it, so the check counts what the
/// reservation takes. On error, the caller returns any extents already taken.
pub(crate) fn split<T>(
    free: &mut T, bytes: u64, alignment: u64, limit: usize,
    mut take: impl FnMut(&mut T, u64) -> Result<()>,
    largest: impl Fn(&T) -> Result<u64>,
) -> Result<()> {
    match take(free, bytes) {
        Err(Error::NoSpace) if limit > 1 => {}
        taken => return taken,
    }
    let mut left = bytes;
    let mut count = 0;
    while left != 0 {
        if count == limit {
            return Err(Error::NoSpace);
        }
        let piece = left.min(largest(free)? & !(alignment - 1));
        if piece == 0 {
            return Err(Error::NoSpace);
        }
        take(free, piece)?;
        left -= piece;
        count += 1;
    }
    Ok(())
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
    /// `bytes` of `kind` in `tier` by the one rule (`split`): one extent when the
    /// tier has one, else pieces. A refusal frees what it took.
    fn reserve<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        tier: Tier,
        kind: Kind,
        bytes: u64,
        alignment: u64,
        limit: usize,
    ) -> Result<Self> {
        let mut extents = None;
        let result = split(
            memory, bytes, alignment, limit,
            |memory, bytes| Self::take(&mut extents, memory, kind, tier, bytes, alignment),
            |memory| memory.largest_free_aligned(tier, alignment),
        );
        Self::finish(extents, memory, result)
    }
    fn take<const O: usize, const A: usize>(
        extents: &mut Option<Self>, memory: &mut ObjectMemory<O, A>,
        kind: Kind, tier: Tier, bytes: u64, alignment: u64,
    ) -> Result<()> {
        let id = memory.allocate(kind, tier, bytes, alignment)?;
        let object = memory.get(id)?;
        match extents {
            Some(extents) => {
                extents.objects[extents.count] = object;
                extents.count += 1;
            }
            None => *extents = Some(Self::one(object)),
        }
        Ok(())
    }
    /// A refused reservation returns every fresh, unpinned extent at once.
    fn finish<const O: usize, const A: usize>(
        extents: Option<Self>, memory: &mut ObjectMemory<O, A>, result: Result<()>,
    ) -> Result<Self> {
        match (result, extents) {
            (Ok(()), Some(extents)) => Ok(extents),
            (result, extents) => {
                if let Some(mut extents) = extents {
                    let _ = extents.free(memory);
                }
                Err(result.err().unwrap_or(Error::Invalid))
            }
        }
    }
    /// `reserve` in `first`, else in RAM, which stays directly
    /// GPU-addressable: the one fallback a KV that may leave VRAM takes.
    fn reserve_from<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        first: Tier,
        bytes: u64,
        alignment: u64,
        limit: usize,
    ) -> Result<Self> {
        match Self::reserve(memory, first, Kind::KvBlock, bytes, alignment, limit) {
            Err(Error::NoSpace) if first == Tier::Vram => {
                Self::reserve(memory, Tier::Ram, Kind::KvBlock, bytes, alignment, limit)
            }
            result => result,
        }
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

/// `bytes` of `kind` Objects in `tier` by the one rule (`split`), for a
/// target that is not a KV (native tensors, shader-local memory): their ids
/// in VA order and their count. A refusal frees what it took.
pub(crate) fn reserve_extents<const O: usize, const A: usize>(
    memory: &mut ObjectMemory<O, A>,
    tier: Tier,
    kind: Kind,
    bytes: u64,
    alignment: u64,
) -> Result<([Option<ObjectId>; KV_EXTENTS], usize)> {
    let extents = Extents::reserve(memory, tier, kind, bytes, alignment, KV_EXTENTS)?;
    let mut ids = [None; KV_EXTENTS];
    for (slot, object) in ids.iter_mut().zip(extents.as_slice()) {
        *slot = Some(object.id);
    }
    Ok((ids, extents.count))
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
        Ok(Self {
            extents: Extents::reserve(memory, tier, Kind::KvBlock, bytes, alignment, KV_EXTENTS)?,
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
        Ok(Self {
            extents: Extents::reserve_from(memory, first, bytes, alignment, KV_EXTENTS)?,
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
        let mut extents = None;
        let result = sizes.iter().zip(tiers).try_for_each(|(&bytes, &tier)| {
            Extents::take(&mut extents, memory, Kind::KvBlock, tier, bytes, alignment)
        });
        Ok(Self {
            extents: Extents::finish(extents, memory, result)?,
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
        Ok(Self {
            extents: Extents::reserve(memory, tier, Kind::KvBlock, bytes, alignment, KV_EXTENTS - held)?,
            tokens: 0,
            granule: 0,
        })
    }
    /// An extension (`reserve_extension`) with the held KV's extents `held`
    /// put before its own, in VA order, backing `tokens` of `granule`: the
    /// held pool's retirement unmapped them, retired their VA and left them
    /// charged (`Allocation::keep_backing`). The held and added extents
    /// belong to the same tier. On error the
    /// caller keeps the held extents and receives the original extension.
    pub fn adopt<const O: usize, const A: usize>(
        mut self,
        memory: &ObjectMemory<O, A>,
        held: &[ObjectId],
        tokens: u32,
        granule: u32,
    ) -> core::result::Result<Self, (Error, Self)> {
        let count = held.len() + self.extents.count;
        let mut objects = [self.extents.objects[0]; KV_EXTENTS];
        for (k, &id) in held.iter().enumerate() {
            let object = match memory.get(id) {
                Ok(object) => object,
                Err(error) => return Err((error, self)),
            };
            objects[k] = object;
        }
        objects[held.len()..count].copy_from_slice(self.extents.as_slice());
        let extents = Extents { objects, count };
        self.extents = extents;
        self.tokens = tokens;
        self.granule = granule;
        Ok(self)
    }
}

/// Owns the real KV extents and the existing logical range/ticket broker.
/// R is caller-charged deployment metadata capacity, not a model/Request limit.
/// The caller keeps this non-Copy owner through retirement, including recovery.
#[must_use = "Retire or retain the actual KV Object owner; dropping is not a device fence"]
pub struct KvPool<const R: usize> {
    extents: Extents,
    granule: u32,
    ranges: AddressReservations<R>,
    spans: Vec<Rc<Span>>,
}
impl<const R: usize> KvPool<R> {
    /// Consume a pre-reserved backing without allocating or claiming Ready.
    /// Failure returns the exact original owner. Pool initialization/MMU fences
    /// remain the activation caller's responsibility before creating a Source.
    pub fn from_backing(
        backing: KvBacking,
    ) -> core::result::Result<Self, (Error, KvBacking)> {
        let ranges = match AddressReservations::new(Range {
            address: 0,
            bytes: u64::from(backing.tokens),
        }) {
            Ok(ranges) => ranges,
            Err(error) => return Err((error, backing)),
        };
        Ok(Self {
            extents: backing.extents,
            granule: backing.granule,
            ranges,
            spans: Vec::new(),
        })
    }
    /// The first extent's Object id, which names this pool: its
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
    /// (`gpu::page_tables::demand::Tail::fault`): `bytes` from the
    /// pool's tier, else RAM, by the rule every extent of the pool follows
    /// (`split`, `Extents::reserve_from`), limited to one extent per touch.
    pub fn place<const O: usize, const A: usize>(
        &self,
        memory: &mut ObjectMemory<O, A>,
        bytes: u64,
        alignment: u64,
    ) -> Result<ObjectId> {
        Ok(Extents::reserve_from(memory, self.tier(), bytes, alignment, 1)?.objects[0].id)
    }
    /// Physical byte footprint held by this owner, over every extent.
    pub fn bytes(&self) -> u64 {
        self.extents.bytes()
    }
    /// Reserve a private Request span for known prompt plus output budget.
    /// Its pins on every extent prevent their reuse/move while the span is live.
    pub fn reserve<const O: usize, const A: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, A>,
        handle: Handle,
        demand: KvDemand,
    ) -> Result<KvReservation> {
        self.reclaim(memory);
        self.spans.try_reserve(1).map_err(|_| Error::Capacity)?;
        let KvDemand { request, tokens } = demand;
        let rounded = u64::from(tokens)
            .checked_next_multiple_of(u64::from(self.granule))
            .ok_or(Error::Capacity)?;
        // Live spans and released holes are granule multiples from zero.
        let span = self.ranges.reserve(rounded, 1)?;
        let mut pins = [const { None }; KV_EXTENTS];
        for (k, object) in self.extents.as_slice().iter().enumerate() {
            match memory.pin(object.id) {
                Ok(lease) => pins[k] = Some(lease),
                Err(error) => {
                    // Nothing was posted: return only this reservation's pins and span.
                    for lease in pins.into_iter().rev().flatten() {
                        memory.unpin(lease);
                    }
                    self.ranges.release(span.ticket).unwrap();
                    return Err(error);
                }
            }
        }
        let span = Rc::new(Span { range: span, pins });
        self.spans.push(span.clone());
        Ok(KvReservation {
            span,
            prefix: UnsafeCell::new(None),
            handle,
            request,
            demand: tokens,
            version: UnsafeCell::new(Version::default()),
            writer: Cell::new(None),
        })
    }
    /// Return the original pins and span after the owner drains every user.
    pub fn release<const O: usize, const A: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, A>,
        reservation: KvReservation,
    ) {
        drop(reservation);
        self.reclaim(memory);
    }
    fn reclaim<const O: usize, const A: usize>(&mut self, memory: &mut ObjectMemory<O, A>) {
        let mut i = 0;
        while i < self.spans.len() {
            if Rc::strong_count(&self.spans[i]) == 1 {
                let span = Rc::try_unwrap(self.spans.swap_remove(i)).ok().unwrap();
                for pin in span.pins.into_iter().rev().flatten() { memory.unpin(pin); }
                self.ranges.release(span.range.ticket).unwrap();
            } else { i += 1; }
        }
    }
    /// Retire after all logical users and all actual mappings have drained.
    /// Busy returns this owner with the entire backing.
    pub fn retire<const O: usize, const A: usize>(
        mut self,
        memory: &mut ObjectMemory<O, A>,
    ) -> core::result::Result<(), (Error, Self)> {
        self.reclaim(memory);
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
}
struct Span {
    range: AddressLease,
    pins: [Option<Lease>; KV_EXTENTS],
}
/// Immutable committed ranges. Their original extent pins and logical leases
/// stay live with radix entries and every Request that borrows their slots.
pub struct KvPrefix {
    ranges: Vec<(u32, Rc<Span>)>,
    pub version: Version,
}
impl KvPrefix {
    pub(crate) fn bytes(&self) -> u64 {
        (core::mem::size_of::<Self>() + self.ranges.capacity() * core::mem::size_of::<(u32, Rc<Span>)>()) as u64
    }
    fn slot(&self, position: u32) -> u32 {
        self.ranges.iter().find(|(end, _)| position < *end).unwrap().1.range.range.address as u32 + 1 + position
    }
}
/// Non-Copy writer, canonical Version and shared original range leases.
/// Return it after accepted users drain; cached/read-only ranges retain their
/// pins until the pool reclaims the last drained owner.
#[must_use = "Return these exact pins to KvPool only after all accepted users drain"]
pub struct KvReservation {
    span: Rc<Span>,
    prefix: UnsafeCell<Option<Rc<KvPrefix>>>,
    handle: Handle,
    request: u32,
    demand: u32,
    version: UnsafeCell<Version>,
    writer: Cell<Option<Writer>>,
}
/// Admitted context capacity for one Request, excluding the pool's padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvDemand {
    pub request: u32,
    pub tokens: u32,
}

/// Request token slots and the original contiguous VA over the held
/// allocations. Physical extent boundaries do not renumber kernel slots.
impl KvReservation {
    /// The pool's first extent, which names it; every extent is pinned.
    pub fn object(&self) -> ObjectId {
        self.span.pins[0]
            .as_ref()
            .expect("a live reservation holds its first extent")
            .object()
    }
    /// The pool's extents in VA order, each pinned by this reservation; the
    /// first names the pool.
    pub fn extents(&self) -> impl Iterator<Item = ObjectId> + '_ {
        self.span.pins.iter().flatten().map(Lease::object)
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
    /// One actual reserved logical token, not a device/physical address.
    pub fn slot(&self, position: u32) -> u32 {
        match unsafe { &*self.prefix.get() } {
            Some(prefix) if u64::from(position) < prefix.version.position => prefix.slot(position),
            _ => self.span.range.range.address as u32 + 1 + position,
        }
    }
    /// Retain only committed slots; the producing Step has already published
    /// its Version. Appends keep using this Request's private tail.
    pub fn prefix(&self, tokens: u32, consumed: &[u32]) -> Rc<KvPrefix> {
        let mut ranges = Vec::new();
        if let Some(prefix) = unsafe { &*self.prefix.get() } {
            for (end, span) in &prefix.ranges {
                ranges.push((tokens.min(*end), span.clone()));
                if *end >= tokens { break; }
            }
        }
        if ranges.last().is_none_or(|(end, _)| *end < tokens) {
            ranges.push((tokens, self.span.clone()));
        }
        let n = tokens as usize;
        Rc::new(KvPrefix { ranges, version: Version {
            position: u64::from(tokens),
            history: [if n < 2 { -1 } else { consumed[n - 2] as i32 }, consumed[n - 1] as i32],
            ..self.version()
        } })
    }
    /// Bind immutable, already committed ranges to a fresh writer. No device
    /// write or new fence is introduced; later Steps retain these same leases.
    /// # Safety
    /// The serialized owner binds a fresh reservation in the same KV pool,
    /// before preparing any reader or writer. The source Version is committed.
    pub unsafe fn borrow_prefix(&self, prefix: Rc<KvPrefix>) {
        self.version.get().write(prefix.version);
        *self.prefix.get() = Some(prefix);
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
    pub unsafe fn initialize_after_fence(&self) {
        initialize(self.version.get());
    }
    /// The serialized owner claims its constructed append before posting.
    pub fn begin_write(&self, step: u64, position: u32) {
        self.writer.set(Some(Writer { step, position }));
    }
    /// Form a Commit after the owner approves the writer's successful Step.
    /// The caller retains the admitted token view through commit_batch.
    pub fn commit_item(&self, _done: &CompletedStep<'_>, tokens: &[i32], keep: u32) -> Commit {
        let w = self.writer.get().unwrap();
        Commit {
            version: self.version.get(),
            tokens: tokens.as_ptr(),
            keep,
            position: u64::from(w.position),
        }
    }
    /// Adopt an already copied known-input prefix into a fresh private span.
    /// # Safety
    /// The completed copy Step restored these exact consumed rows into this
    /// reservation. Its data/MMU/visibility fences cover every write. The
    /// source is the frozen Version of those rows.
    pub unsafe fn restore_after_fence(
        &self,
        _done: &CompletedStep<'_>,
        source: &Version,
    ) {
        ptr::write(self.version.get(), *source);
        fence(Ordering::Release);
    }
    /// Release this exact writer once publication or recovery is settled.
    /// # Safety
    /// All accepted users have drained or an actual reset ended their ownership.
    /// The owner has published the whole committed batch, preserved the original
    /// committed bytes, or restored those bytes after an in-place write.
    pub unsafe fn release_writer_after_fence(&self) {
        self.writer.set(None);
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
        let grown = extra.adopt(&memory, &ids, 16384, 1).ok().unwrap();
        assert_eq!((grown.bytes(), grown.tokens), (16 * MIB, 16384));
        assert_eq!(grown.extents()[0].id, ids[0]);
        assert_eq!(sizes(grown.extents()), [12 * MIB, 4 * MIB]);
        // It is the one pool the wake builds from.
        let pool = KvPool::<32>::from_backing(grown).ok().unwrap();
        assert_eq!(
            (pool.bytes(), pool.ranges.stats().total_bytes, pool.extents().len()),
            (16 * MIB, 16384, 2)
        );
        pool.retire(&mut memory).ok().unwrap();
        memory.free(filler).unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 32 * MIB);
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 32 * MIB);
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
            (backing.bytes(), backing.tier(), backing.tokens),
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
    fn a_reservation_pins_every_extent_and_a_split_comes_back_in_its_shape() {
        let mut memory = fragmented();
        let backing =
            KvBacking::reserve(&mut memory, Tier::Vram, 40 * MIB, 2 * MIB, 8192, 1).unwrap();
        let shape = sizes(backing.extents());
        let mut pool = KvPool::<4>::from_backing(backing).ok().unwrap();
        assert_eq!(pool.bytes(), 40 * MIB);
        let reservation = pool
            .reserve(
                &mut memory,
                Handle {
                    slot: 0,
                },
                KvDemand { request: 1, tokens: 7 + 1 },
            )
            .unwrap();
        assert_eq!(reservation.object(), pool.object());
        for extent in pool.extents() {
            assert_eq!(memory.free(extent.id), Err(Error::Busy));
        }
        let (error, mut pool) = pool.retire(&mut memory).err().unwrap();
        assert_eq!(error, Error::Busy);
        pool.release(&mut memory, reservation);

        // A pin on the first extent can outlive the logical users. Failed
        // retirement leaves even the unpinned tail in the original layout.
        let pin = memory.pin(pool.object()).unwrap();
        let before = memory.stats(Tier::Vram);
        let (error, pool) = pool.retire(&mut memory).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(sizes(pool.extents()), shape);
        assert_eq!(memory.stats(Tier::Vram), before);
        memory.unpin(pin);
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
        }
    }
    #[test]
    fn logical_fragmentation_and_total_exhaustion_preserve_the_same_grants_and_resume_on_release() {
        let mut m = memory();
        let pool_backing = KvBacking::reserve(&mut m, Tier::Ram, 4096, 4096, 32, 1).unwrap();
        let mut pool = KvPool::<8>::from_backing(pool_backing).unwrap();
        let mut leases = alloc::vec::Vec::new();
        for slot in 0..4 {
            leases.push(Some(
                pool.reserve(&mut m, handle(slot), KvDemand { request: slot + 1, tokens: 4 + 4 }).unwrap(),
            ));
        }
        let physical = (m.stats(Tier::Ram), m.occupancy());
        assert_eq!(
            pool.reserve(&mut m, handle(4), KvDemand { request: 5, tokens: 4 + 4 }).err(),
            Some(Error::NoSpace)
        );
        for slot in [0, 2] {
            pool.release(&mut m, leases[slot].take().unwrap());
        }
        let logical = pool.ranges.stats();
        assert_eq!((logical.free_bytes, logical.largest_free), (16, 8));
        let version = leases[1].as_ref().unwrap().version();
        for _ in 0..7 {
            assert_eq!(
                pool.reserve(&mut m, handle(4), KvDemand { request: 5, tokens: 6 + 6 }).err(),
                Some(Error::NoSpace)
            );
            assert_eq!(pool.ranges.stats(), logical);
            assert_eq!((m.stats(Tier::Ram), m.occupancy()), physical);
        }
        assert_eq!(leases[1].as_ref().unwrap().version(), version);
        pool.release(&mut m, leases[1].take().unwrap());
        let admitted = pool.reserve(&mut m, handle(4), KvDemand { request: 5, tokens: 6 + 6 }).unwrap();
        assert_eq!(admitted.capacity(), 12);
        pool.release(&mut m, admitted);
        pool.release(&mut m, leases[3].take().unwrap());
        pool.retire(&mut m).ok().unwrap();
        assert_eq!(m.stats(Tier::Ram).free_bytes, 65536);
    }
}
