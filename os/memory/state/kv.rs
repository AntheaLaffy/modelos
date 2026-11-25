// SPDX-License-Identifier: MIT
//! Private append-only KV reservations on ONE ObjectMemory allocation. Logical
//! spans reuse AddressReservations, and publication reuses the canonical Commit.
//! There is no second allocator, page map, cache, transport or device loop.
use super::{commit_batch, initialize, Commit, Version};
use crate::memory::{
    AddressLease, AddressReservations, Error, Kind, Lease, ObjectId, ObjectMemory, Range, Result,
    Stats, Tier,
};
use crate::resources::Handle;
use core::cell::{Cell, UnsafeCell};

/// The most physical extents one KV backing holds.
pub const KV_EXTENTS: usize = 16;

/// Reserved physical KV bytes, with no logical users or initialization claim.
/// Growth holds this capability while the original active pool drains. It is
/// turned into the same KvPool only during the next fenced activation.
#[derive(Debug)]
#[must_use = "Retain the reserved Object or explicitly retire it before publication"]
pub struct KvBacking {
    object: crate::resources::Object,
    tokens: u32,
    granule: u32,
}
impl KvBacking {
    /// Charge the original ObjectMemory now; no mapping, copy or second pool.
    pub fn reserve<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        tier: Tier,
        bytes: u64,
        alignment: u64,
        tokens: u32,
        granule: u32,
    ) -> Result<Self> {
        if tokens == 0
            || !granule.is_power_of_two()
            || granule > tokens
            || tokens % granule != 0
            || bytes < u64::from(tokens)
        {
            return Err(Error::Invalid);
        }
        let id = memory.allocate(Kind::KvBlock, tier, bytes, alignment)?;
        Ok(Self {
            object: memory.get(id)?,
            tokens,
            granule,
        })
    }
    /// Exact already-charged allocation, without an initialization proof.
    pub fn object(&self) -> ObjectId {
        self.object.id
    }
    /// The charged backing's actual tier, retained through activation/park.
    pub fn tier(&self) -> Tier {
        self.object.location.tier
    }
    /// Physical byte charge retained across drainage.
    pub fn bytes(&self) -> u64 {
        self.object.bytes
    }
    /// Usable token capacity selected by the model layout.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
    /// Explicitly return an unused, unmapped reservation; Busy retains it.
    pub fn retire<const O: usize, const A: usize>(
        self,
        memory: &mut ObjectMemory<O, A>,
    ) -> core::result::Result<(), (Error, Self)> {
        match memory.free(self.object.id) {
            Ok(()) => Ok(()),
            Err(error) => Err((error, self)),
        }
    }
}

/// Owns one real KV Object and the existing logical range/ticket broker.
/// R is caller-charged deployment metadata capacity, not a model/Request limit.
/// The caller keeps this non-Copy owner through retirement, including recovery.
#[must_use = "Retire or retain the actual KV Object owner; dropping is not a device fence"]
pub struct KvPool<const R: usize> {
    object: ObjectId,
    bytes: u64,
    tokens: u32,
    granule: u32,
    ranges: AddressReservations<R>,
}
impl<const R: usize> KvPool<R> {
    /// Allocate the sole physical pool in existing ObjectMemory. Geometry comes
    /// from the selected model; bytes must cover its full layer/K/V layout.
    /// This reserves backing ONLY, without initializing data or claiming Ready.
    pub fn allocate<const O: usize, const A: usize>(
        memory: &mut ObjectMemory<O, A>,
        tier: Tier,
        bytes: u64,
        alignment: u64,
        tokens: u32,
        granule: u32,
    ) -> Result<Self> {
        if tokens == 0
            || !granule.is_power_of_two()
            || granule > tokens
            || tokens % granule != 0
            || bytes < u64::from(tokens)
        {
            return Err(Error::Invalid);
        }
        let ranges = AddressReservations::new(Range {
            address: 0,
            bytes: u64::from(tokens),
        })?;
        let object = memory.allocate(Kind::KvBlock, tier, bytes, alignment)?;
        Ok(Self {
            object,
            bytes,
            tokens,
            granule,
            ranges,
        })
    }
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
        match memory.get(backing.object.id) {
            Ok(object) if object == backing.object => {}
            Ok(_) => return Err((Error::Stale, backing)),
            Err(error) => return Err((error, backing)),
        }
        Ok(Self {
            object: backing.object.id,
            bytes: backing.object.bytes,
            tokens: backing.tokens,
            granule: backing.granule,
            ranges,
        })
    }
    /// Exact physical Object generation; mapping remains the GPU owner's task.
    pub fn object(&self) -> ObjectId {
        self.object
    }
    /// Physical byte footprint held by this owner.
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
    /// The original pin prevents Object reuse/move while the span is live.
    pub fn reserve<const O: usize, const A: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, A>,
        handle: Handle,
        request: u32,
        prompt: u32,
        output: u32,
    ) -> Result<KvReservation> {
        if handle.generation == 0 || request == 0 || prompt == 0 || output == 0 {
            return Err(Error::Invalid);
        }
        let demand = prompt.checked_add(output).ok_or(Error::Capacity)?;
        let rounded = u64::from(demand)
            .checked_add(u64::from(self.granule) - 1)
            .ok_or(Error::Capacity)?
            & !(u64::from(self.granule) - 1);
        let object = memory.get(self.object)?;
        if object.kind != Kind::KvBlock || object.bytes != self.bytes {
            return Err(Error::Stale);
        }
        let span = self.ranges.reserve(rounded, u64::from(self.granule))?;
        let pin = match memory.pin(self.object) {
            Ok(pin) => pin,
            Err(error) => {
                // Serialized metadata only: no GPU Op was submitted or accepted.
                self.ranges
                    .release(span.ticket)
                    .expect("new private KV span must remain owned");
                return Err(error);
            }
        };
        Ok(KvReservation {
            object: self.object,
            span,
            pin: Some(pin),
            handle,
            request,
            demand,
            version: UnsafeCell::new(Version::default()),
            writer: Cell::new(None),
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
            if reservation.object != self.object || reservation.pin.is_none() {
                return Err(Error::Stale);
            }
            if reservation.writer.get().is_some() {
                return Err(Error::Busy);
            }
            if self.ranges.get(reservation.span.ticket)? != reservation.span.range {
                return Err(Error::Stale);
            }
            memory.get(self.object)?;
            Ok(())
        })();
        if let Err(error) = valid {
            return Err((error, reservation));
        }
        let pin = reservation.pin.take().unwrap();
        if let Err((error, pin)) = memory.try_unpin(pin) {
            reservation.pin = Some(pin);
            return Err((error, reservation));
        }
        self.ranges
            .release(reservation.span.ticket)
            .expect("validated private KV span must remain owned");
        Ok(())
    }
    /// Retire after all logical users and all actual mappings have drained.
    /// Refusal returns this owner; no allocation or uncertain backing is lost.
    pub fn retire<const O: usize, const A: usize>(
        self,
        memory: &mut ObjectMemory<O, A>,
    ) -> core::result::Result<(), (Error, Self)> {
        if !self.ranges.is_empty() {
            return Err((Error::Busy, self));
        }
        match memory.free(self.object) {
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
/// Non-Copy Memory reservation, exact Object pin, append progress and Version.
/// Dropping it is NOT a release: Memory deliberately retains the backing pin
/// until this owner is explicitly returned after every accepted user drains.
#[must_use = "Return this exact pin to KvPool only after all accepted users drain"]
pub struct KvReservation {
    object: ObjectId,
    span: AddressLease,
    pin: Option<Lease>,
    handle: Handle,
    request: u32,
    demand: u32,
    version: UnsafeCell<Version>,
    writer: Cell<Option<Writer>>,
}
impl KvReservation {
    /// The parent Object generation held by the original Memory pin.
    pub fn object(&self) -> ObjectId {
        self.object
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
        if self.pin.is_none() || position >= self.demand {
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
        if self.pin.is_none() || out.len() != self.demand as usize {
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
        if self.pin.is_none() || self.writer.get().is_some() || self.version().epoch != 0 {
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
        if self.pin.is_none() || step == 0 || rows == 0 {
            return Err(Error::Invalid);
        }
        if self.writer.get().is_some() {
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
    /// Release this writer after canonical WHOLE-batch publication succeeded.
    /// # Safety
    /// The matching producing/visibility fences and the complete canonical batch
    /// publication have succeeded. No accepted reader may observe an early release.
    pub unsafe fn finish_commit(&self, step: u64) -> Result<()> {
        if self.writer.get().is_none_or(|writer| writer.step != step) {
            return Err(Error::Stale);
        }
        self.writer.set(None);
        Ok(())
    }
    /// Adopt an already copied known-input prefix into a fresh private span.
    /// # Safety
    /// The actual state copy/init/MMU/visibility fences have drained. source is
    /// the immutable frozen Version of those EXACT consumed rows, with no
    /// concurrent writer. This method copies metadata, never physical KV.
    pub unsafe fn restore_after_fence(&self, source: &Version) -> Result<()> {
        if self.pin.is_none() || self.writer.get().is_some() || self.version().position != 0 {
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
        self.finish_commit(step)
    }
    /// Cancel only after ALL accepted users have drained or actual reset proves
    /// ownership ended. Append-only writes never touched committed prefix rows.
    /// # Safety
    /// Same complete drain/visibility/exclusive-owner proof as commit_after_fence.
    pub unsafe fn abort_after_fence(&self, step: u64) -> Result<()> {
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
/// this Object generation, starts at a fenced initialized empty Version, and
/// retains its exact original pin. Calls serialize access to the sole Memory
/// table; release refusal returns the same owner without losing its pin.
pub unsafe trait ReservationSource {
    /// Exact parent Object generation this source owns.
    fn object(&self) -> ObjectId;
    /// Reserve and initialize one private logical context after pool init.
    fn reserve(
        &mut self,
        handle: Handle,
        request: u32,
        prompt: u32,
        output: u32,
    ) -> Result<KvReservation>;
    /// Return the exact pin after all accepted users drain; preserve on refusal.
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
        if memory.is_null() || (*memory).get(pool.object())?.kind != Kind::KvBlock {
            return Err(Error::Invalid);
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
        request: u32,
        prompt: u32,
        output: u32,
    ) -> Result<KvReservation> {
        let reservation = self.pool.reserve(
            unsafe { &mut *self.memory },
            handle,
            request,
            prompt,
            output,
        )?;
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
