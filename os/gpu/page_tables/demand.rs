// SPDX-License-Identifier: MIT
//! First-touch translation and one replay for a batch of declared KV/N-gram
//! targets. Faulted work is still active: no work-fence/Quiescent is fabricated.
//! Storage initialization and tier Moves remain existing Memory/Step work.
use super::*;
use crate::gpu::fault::{Binding, Fault};
use crate::memory::state::kv::KvPool;
use crate::memory::Object;
#[must_use = "Retain every pending mapping and initialized Object until replay/recovery"]
pub struct Demand<F> {
    fault: Fault,
    pending: PendingMap<F>,
    replayed: bool,
}
impl<const T: usize> PageTables<T> {
    /// Only absent translations are written. The SAME map_backing validates
    /// every leaf before publication, retains table Objects, and fences MMU
    /// updates. Existing valid/owned leaf entries are never overwritten.
    /// # Safety
    /// The selected Image declares this exact VA/Object extent as demand KV or
    /// N-gram data with no CPU alternative. This serialized owner exclusively
    /// installs mappings there. All faulted users are held by the real replay
    /// engine; caller does not treat them as quiescent or complete. The backing
    /// has its required contents after its producer fence, with no remaining writer.
    /// The binding names the actual channel using this retained PageTables root.
    pub unsafe fn first_touch<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        binding: &Binding,
        fault: Fault,
        id: ObjectId,
        offset: u64,
        bytes: u64,
        va: u64,
    ) -> Result<Demand<H::Fence>, Error> {
        binding.accepts(&fault)?;
        if fault.address < va || fault.address - va >= bytes { return Err(Error::Invalid); }
        let pending = self.map_part(memory, hw, id, offset, bytes, va)?;
        Ok(Demand { fault, pending, replayed: false })
    }
}
impl<F> Demand<F> {
    pub fn into_mapping(self) -> Result<Mapping, Self> {
        if self.replayed {
            Ok(self.pending.mapping)
        } else {
            Err(self)
        }
    }

}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Pending,
    Replayed,
}
#[derive(Clone, Copy)]
enum Phase {
    Maps,
    Post,
    Wait,
    Done,
}
/// One replay's progress across owner passes: the phase its demands are in
/// and the replay's fence. The owner of a declared tail keeps it beside the demands it holds (`Tail`).
pub struct Replays<F> {
    phase: Phase,
    fence: Option<F>,
}
impl<F> Replays<F> {
    pub fn new() -> Self {
        Self {
            phase: Phase::Maps,
            fence: None,
        }
    }
    pub fn poll<'d, const T: usize, H: Hardware<Fence = F>>(
        &mut self,
        demands: impl Iterator<Item = &'d mut Demand<F>>,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Progress, Error>
    where
        F: 'd,
    {
        match self.phase {
            Phase::Maps => {
                let mut ready = true;
                for demand in demands {
                    ready &= match demand.pending.update.poll(hw) { Err(Error::Busy) => false, result => result? };
                }
                if ready {
                    self.phase = Phase::Post;
                }
            }
            Phase::Post => match hw.replay(tables.root) {
                Ok(fence) => {
                    self.fence = Some(fence);
                    self.phase = Phase::Wait;
                }
                Err(Error::Busy) => {}
                Err(error) => return Err(error),
            },
            Phase::Wait => match hw.completed(self.fence.as_ref().unwrap()) {
                Ok(true) => {
                    for demand in demands {
                        demand.replayed = true;
                    }
                    self.phase = Phase::Done;
                    return Ok(Progress::Replayed);
                }
                Ok(false) | Err(Error::Busy) => {}
                Err(error) => return Err(error),
            },
            Phase::Done => return Ok(Progress::Replayed),
        }
        Ok(Progress::Pending)
    }
}

/// Smallest first-touch extent: one 2 MiB leaf; larger ranges batch leaves.
pub const KV_CHUNK: u64 = LARGE;

/// The Image's fixed state followed by K/V planes at their envelope stride.
/// Each plane's startup rows are backed; its remaining pages are placed on
/// first touch. Plane zero's head includes the fixed prefix, and a shared
/// boundary page belongs to the following head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTail {
    va: u64,
    stride: u64,
    planes: u64,
    prefix: u64,
    bytes: u64,
    rows: u64,
    chunk: u64,
    /// Irregular fixed ranges, such as Flash's recurrent/history and index
    /// state between append-owned payloads. Offsets are relative to `va`.
    heads: Option<[crate::memory::Range; 256]>,
}
/// One first-touch extent inside a declared range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Touch {
    pub va: u64,
    pub bytes: u64,
    /// Position over every plane's extents, for the owner's placed set.
    pub index: u64,
}
/// One part of a plane's head: `bytes` of the pool extent `id` from
/// `offset`, mapped at `va` (`KvTail::pieces`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub id: ObjectId,
    pub offset: u64,
    pub bytes: u64,
    pub va: u64,
}
impl KvTail {
    /// Both layouts come from the same Image; only the plane stride grows.
    /// Fixed banks keep the same stride and retain full backing.
    pub fn from_layouts(
        va: u64,
        startup: &crate::model::StateLayout,
        envelope: &crate::model::StateLayout,
        chunk: u64,
    ) -> Option<Self> {
        let (stride, rows) = (envelope.kv_stride, startup.kv_stride);
        if rows == 0
            || stride <= rows
            || envelope.kv_bytes == envelope.kv_prefix
            || stride - rows < 2 * PAGE
        {
            return None;
        }
        Some(Self {
            va,
            stride,
            planes: (envelope.kv_bytes - envelope.kv_prefix) / stride,
            prefix: envelope.kv_prefix,
            bytes: envelope.kv_bytes,
            rows,
            chunk,
            heads: None,
        })
    }
    /// Fixed initialized spans in VA order; everything between them is
    /// append-owned and gets backing on its first GPU write.
    pub fn from_heads(
        bytes: u64,
        spans: impl Iterator<Item = crate::memory::Range>,
        chunk: u64,
    ) -> Option<Self> {
        let mut heads = [crate::memory::Range { address: 0, bytes: 0 }; 256];
        let mut count = 0;
        for span in spans.filter(|s| s.bytes != 0) {
            let start = span.address & !(PAGE - 1);
            let end = (span.address + span.bytes).next_multiple_of(PAGE);
            if count != 0 && start <= heads[count - 1].address + heads[count - 1].bytes {
                let head = &mut heads[count - 1];
                head.bytes = end.max(head.address + head.bytes) - head.address;
            } else {
                *heads.get_mut(count)? = crate::memory::Range { address: start, bytes: end - start };
                count += 1;
            }
        }
        (count != 0).then_some(Self {
            va: 0, stride: 0, planes: count as u64, prefix: 0, bytes, rows: 0,
            chunk, heads: Some(heads),
        })
    }
    /// The same tail at `va`: the KV's VA once the activation reserved it.
    pub fn at(self, va: u64) -> Self {
        Self { va, ..self }
    }
    pub fn virtual_address(&self) -> u64 {
        self.va
    }
    /// The whole pool's VA, backed heads included.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn planes(&self) -> u64 {
        self.planes
    }
    /// The pages plane `plane`'s head spans: from the page its first row is
    /// in to the page past its last backed row.
    pub fn head(&self, plane: u64) -> (u64, u64) {
        if let Some(heads) = &self.heads {
            let head = heads[plane as usize];
            return (self.va + head.address, self.va + head.address + head.bytes);
        }
        let start = self.va + self.prefix + plane * self.stride;
        (
            if plane == 0 { self.va } else { start & !(PAGE - 1) },
            (start + self.rows + PAGE - 1) & !(PAGE - 1),
        )
    }
    /// Plane `plane`'s tail: from its head's end to the next plane's head,
    /// the last plane's to the page past the pool.
    fn tail(&self, plane: u64) -> (u64, u64) {
        let end = if plane + 1 < self.planes {
            self.head(plane + 1).0
        } else {
            (self.va + self.bytes() + PAGE - 1) & !(PAGE - 1)
        };
        (self.head(plane).1, end)
    }
    /// The bytes every plane's head takes: what the activation backs.
    pub fn head_bytes(&self) -> u64 {
        (0..self.planes)
            .map(|plane| {
                let (start, end) = self.head(plane);
                end - start
            })
            .sum()
    }
    /// The most Mappings the heads take over a pool in `extents` extents:
    /// one a plane, and one more where a head crosses from one extent into
    /// the next (`pieces`).
    pub fn head_pieces(&self, extents: usize) -> u64 {
        self.planes + extents.saturating_sub(1) as u64
    }
    /// The heads over the pool's `extents` in VA order: each plane's head
    /// is backed where the one before it ends, one piece an extent it
    /// crosses.
    pub fn pieces<'e>(&self, extents: &'e [Object]) -> impl Iterator<Item = Piece> + 'e {
        let tail = *self;
        let (mut plane, mut inside, mut extent, mut within) = (0u64, 0u64, 0usize, 0u64);
        core::iter::from_fn(move || loop {
            if plane >= tail.planes {
                return None;
            }
            let (start, end) = tail.head(plane);
            if inside == end - start {
                plane += 1;
                inside = 0;
                continue;
            }
            let object = extents.get(extent)?;
            if within == object.bytes {
                extent += 1;
                within = 0;
                continue;
            }
            let bytes = (end - start - inside).min(object.bytes - within);
            let piece = Piece {
                id: object.id,
                offset: within,
                bytes,
                va: start + inside,
            };
            inside += bytes;
            within += bytes;
            return Some(piece);
        })
    }
    fn per_plane(&self) -> u64 {
        (0..self.planes).map(|plane| {
            let (start, end) = self.tail(plane);
            (end - (start & !(self.chunk - 1))).div_ceil(self.chunk)
        }).max().unwrap_or(0)
    }
    /// Every extent a fault can place.
    pub fn extents(&self) -> u64 {
        self.planes * self.per_plane()
    }
    /// The extent holding `address`, clipped at head/tail boundaries. Interior
    /// extents align to their size so the MMU can use its original large leaves.
    pub fn touch(&self, address: u64) -> Option<Touch> {
        let offset = address.checked_sub(self.va + self.prefix)?;
        let plane = if self.heads.is_some() {
            (0..self.planes).find(|&plane| {
                let (start, end) = self.tail(plane);
                address >= start && address < end
            })?
        } else {
            (offset / self.stride).min(self.planes.checked_sub(1)?)
        };
        let (start, end) = self.tail(plane);
        if address < start || address >= end {
            return None;
        }
        let base = start & !(self.chunk - 1);
        let index = (address - base) / self.chunk;
        let at = base + index * self.chunk;
        Some(Touch {
            va: at.max(start),
            bytes: (at + self.chunk).min(end) - at.max(start),
            index: plane * self.per_plane() + index,
        })
    }
}
/// Demands one replay serves at most: an owner pass drains at most this
/// many faults from the ring (`gpu::device::events::PER_PASS`).
pub const PER_REPLAY: usize = 64;

/// What one drained fault did against a declared tail (`Tail::fault`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Served {
    /// A fresh extent was placed and mapped; the next replay serves it.
    Mapped,
    /// Its extent was placed already; that extent's replay serves it.
    Repeated,
    /// Outside the declared tail: the Step's own failure.
    Outside,
}

/// An initialized coherent input, mapped at a reserved alias on its first GPU
/// read. The producer's semaphore precedes that read; retirement keeps the
/// original source and alias until replay and unmap have both fenced.
pub struct Input {
    source: crate::memory::state::transfer::MappedRange<'static>,
    va: u64,
    demand: Option<Demand<u64>>,
    replay: Option<Replays<u64>>,
    mapping: Option<Mapping>,
    unmapping: Option<PendingMap<u64>>,
}
impl Input {
    pub fn new(source: crate::memory::state::transfer::MappedRange<'static>, va: u64) -> Self {
        Self { source, va, demand: None, replay: None, mapping: None, unmapping: None }
    }
    /// # Safety
    /// The faulting read is ordered after the original CPU producer's release.
    pub unsafe fn fault<const T: usize, const O: usize, const R: usize, H: Hardware<Fence = u64>>(
        &mut self, tables: &mut PageTables<T>, memory: &mut ObjectMemory<O, R>,
        hw: &mut H, binding: &Binding, fault: Fault,
    ) -> Result<Served, Error> {
        if fault.address < self.va || fault.address - self.va >= self.source.bytes() { return Ok(Served::Outside); }
        if self.demand.is_some() || self.mapping.is_some() {
            binding.accepts(&fault)?;
            return Ok(Served::Repeated);
        }
        let offset = self.source.mapping().object_offset() + self.source.address() - self.source.mapping().virtual_address();
        self.demand = Some(tables.first_touch(memory, hw, binding, fault,
            self.source.mapping().object(), offset, self.source.bytes(), self.va)?);
        self.replay = Some(Replays::new());
        Ok(Served::Mapped)
    }
    pub fn poll<const T: usize, H: Hardware<Fence = u64>>(
        &mut self, tables: &mut PageTables<T>, hw: &mut H,
    ) -> Result<usize, Error> {
        let Some(replay) = self.replay.as_mut() else { return Ok(0); };
        if replay.poll(self.demand.iter_mut(), tables, hw)? == Progress::Pending { return Ok(0); }
        let demand = self.demand.take().unwrap();
        match demand.into_mapping() {
            Ok(mapping) => { self.mapping = Some(mapping); self.replay = None; Ok(1) }
            Err(demand) => { self.demand = Some(demand); Err(Error::Uncertain) }
        }
    }
    /// # Safety
    /// All readers and the CPU producer drained, including cancelled Steps.
    pub unsafe fn release<const T: usize, const O: usize, const R: usize, H: Hardware<Fence = u64>>(
        &mut self, tables: &mut PageTables<T>, memory: &mut ObjectMemory<O, R>, hw: &mut H,
    ) -> Result<bool, Error> {
        if self.demand.is_some() { self.poll(tables, hw)?; return Ok(false); }
        if let Some(pending) = self.unmapping.take() {
            match pending.finish(tables, hw) {
                Ok(mapping) => mapping.release(memory),
                Err((error, pending)) => { self.unmapping = Some(pending); return if error == Error::Busy { Ok(false) } else { Err(error) }; }
            }
        }
        if let Some(mapping) = self.mapping.take() {
            match tables.unmap(memory, hw, mapping, &Quiescent::after_work_fence()) {
                Ok(pending) => self.unmapping = Some(pending),
                Err((error, mapping)) => { self.mapping = Some(mapping); return Err(error); }
            }
            return Ok(false);
        }
        Ok(true)
    }
}

/// What the owner keeps for one declared tail: the declaration and its
/// placed bitmap, the heads' Mappings over the pool's extents
/// (`heads`, `map_heads`), the demands mapped since the replay in flight
/// was posted (`next`), the demands that replay serves (`flight`) and its
/// progress, each replayed extent's Mapping at its index (`Touch::index`),
/// and every kept Mapping in the order it was kept (`run`, the KV's range:
/// `mappings`), all in caller-charged storage, kept until the tail is
/// released (`release`) as the activation retires or parks.
/// The owner drains the GPU's fault ring each pass, hands each fault of the
/// tail's channel to `fault`, then advances the replay with `poll`. A replay
/// that fails keeps every demand and Mapping and serves no further fault.
pub struct Tail<const WORDS: usize> {
    range: KvTail,
    placed: [u64; WORDS],
    next: [Option<Demand<u64>>; PER_REPLAY],
    flight: [Option<Demand<u64>>; PER_REPLAY],
    replays: Option<Replays<u64>>,
    mapped: &'static mut [Option<Mapping>],
    heads: &'static mut [Option<Mapping>],
    run: &'static mut [Option<&'static Mapping>],
    listed: usize,
    /// A head or drained Snapshot destination waiting for its MMU fence.
    pending: Option<(Option<Touch>, PendingMap<u64>)>,
    /// The unmap in flight while the tail is released, and the placed
    /// extent it frees once it fences (`release`).
    unmapping: Option<(PendingMap<u64>, Option<ObjectId>)>,
    /// A placed extent whose free the ledger refused, tried again first.
    freeing: Option<ObjectId>,
}
impl<const WORDS: usize> Tail<WORDS> {
    /// `mapped` holds an empty slot for every extent the tail can place,
    /// `heads` one for every piece of the heads (`KvTail::head_pieces`), and
    /// `run` one for each of both.
    pub fn new(
        range: KvTail,
        mapped: &'static mut [Option<Mapping>],
        heads: &'static mut [Option<Mapping>],
        run: &'static mut [Option<&'static Mapping>],
    ) -> Result<Self, Error> {
        if range.extents() > WORDS as u64 * 64 { return Err(Error::Capacity); }
        Ok(Self {
            range,
            placed: [0; WORDS],
            next: [const { None }; PER_REPLAY],
            flight: [const { None }; PER_REPLAY],
            replays: None,
            mapped,
            heads,
            run,
            listed: 0,
            pending: None,
            unmapping: None,
            freeing: None,
        })
    }
    pub fn range(&self) -> KvTail {
        self.range
    }
    pub(super) fn is_placed(&self, address: u64) -> bool {
        self.range.touch(address).is_some_and(|touch|
            self.placed[(touch.index / 64) as usize] & (1 << (touch.index % 64)) != 0)
    }
    /// The replayed Mapping of the extent holding `address`.
    pub fn mapping(&self, address: u64) -> Option<&Mapping> {
        let touch = self.range.touch(address)?;
        self.mapped.get(touch.index as usize)?.as_ref()
    }
    /// Every Mapping the tail keeps: the heads' in VA order, then each
    /// placed extent's as its replay finished. The KV's range is the pool's
    /// VA over these (`MappedRange::over`); a later placement appends, so
    /// a run taken earlier stays valid until the tail is released.
    pub fn mappings(&self) -> &'static [&'static Mapping] {
        // `Option<&T>` has `&T`'s representation, the first `listed`
        // entries are `Some`, and the storage is the declaring activation's
        // until its tail is released, which first empties the run.
        unsafe {
            core::slice::from_raw_parts(self.run.as_ptr().cast::<&'static Mapping>(), self.listed)
        }
    }
    /// The placed extents' Mappings.
    pub fn placed(&self) -> impl Iterator<Item = &Mapping> {
        self.mapped.iter().flatten()
    }
    /// How many heads' Mappings are kept: the first entries of `mappings`.
    pub fn head_count(&self) -> usize {
        self.heads.iter().take_while(|head| head.is_some()).count()
    }
    /// Keep `mapping` in the run. # Safety: `mapping` is in this tail's
    /// storage and stays there until `release` empties the run.
    unsafe fn list(&mut self, mapping: *const Mapping) -> Result<(), Error> {
        let slot = self.run.get_mut(self.listed).ok_or(Error::Capacity)?;
        *slot = Some(&*mapping);
        self.listed += 1;
        Ok(())
    }
    /// Nothing mapped: no head or placed extent's Mapping kept, no map or
    /// unmap in flight and no demand waiting for a replay.
    pub fn is_empty(&self) -> bool {
        self.next.iter().chain(&self.flight).all(Option::is_none)
            && self
                .mapped
                .iter()
                .chain(self.heads.iter())
                .all(Option::is_none)
            && self.pending.is_none()
            && self.unmapping.is_none()
    }
    fn finish_mapping<const T: usize, H: Hardware<Fence = u64>>(
        &mut self, tables: &mut PageTables<T>, hw: &mut H,
    ) -> Result<bool, Error> {
        let Some((touch, pending)) = self.pending.take() else { return Ok(true); };
        match pending.finish(tables, hw) {
            Ok(mapping) => {
                let slot = if let Some(touch) = touch {
                    self.placed[(touch.index / 64) as usize] |= 1 << (touch.index % 64);
                    &mut self.mapped[touch.index as usize]
                } else {
                    let done = self.head_count();
                    &mut self.heads[done]
                };
                let kept = slot.insert(mapping) as *const Mapping;
                unsafe { self.list(kept)?; }
                Ok(true)
            }
            Err((error, pending)) => {
                self.pending = Some((touch, pending));
                if error == Error::Busy { Ok(false) } else { Err(error) }
            }
        }
    }
    /// Back absent destination pages while the original runtime is drained.
    /// COPY then produces their contents; no fault or replay is fabricated.
    /// # Safety
    /// No Step uses this tail; retain the mapped destinations through COPY.
    pub unsafe fn back<const T: usize, const O: usize, const R: usize, const P: usize,
        H: Hardware<Fence = u64>>(
        &mut self, pool: &KvPool<P>, tables: &mut PageTables<T>,
        memory: &mut ObjectMemory<O, R>, hw: &mut H, address: u64, bytes: u64,
    ) -> Result<bool, Error> {
        if !self.finish_mapping(tables, hw)? { return Ok(false); }
        let range = self.range();
        for plane in 0..range.planes() {
            let (start, end) = range.tail(plane);
            let mut at = start.max(address);
            let end = end.min(address + bytes);
            while at < end {
                let touch = range.touch(at).unwrap();
                if !self.is_placed(at) {
                    let alignment = if touch.bytes >= LARGE && touch.va & (LARGE - 1) == 0 { LARGE } else { PAGE };
                    let id = pool.place(memory, touch.bytes, alignment)?;
                    match tables.map_part(memory, hw, id, 0, touch.bytes, touch.va) {
                        Ok(pending) => self.pending = Some((Some(touch), pending)),
                        Err(error) => { let _ = memory.free(id); return Err(error); }
                    }
                    if !self.finish_mapping(tables, hw)? { return Ok(false); }
                }
                at = touch.va + touch.bytes;
            }
        }
        Ok(true)
    }
    /// Map the heads from `pool`'s extents (`KvTail::pieces`) through the
    /// same MMU owner a placed extent goes through, one map and its fence at
    /// a time: `Ok(true)` once every head's Mapping is fenced and kept.
    /// # Safety
    /// The heads' VA is this tail's, reserved by its activation for the
    /// pool, and nothing uses it until this returns true.
    pub unsafe fn map_heads<
        const T: usize,
        const O: usize,
        const R: usize,
        const P: usize,
        H: Hardware<Fence = u64>,
    >(
        &mut self,
        pool: &KvPool<P>,
        tables: &mut PageTables<T>,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
    ) -> Result<bool, Error> {
        let range = self.range;
        loop {
            if !self.finish_mapping(tables, hw)? { return Ok(false); }
            let done = self.head_count();
            let Some(piece) = range.pieces(pool.extents()).nth(done) else {
                return Ok(true);
            };
            if done == self.heads.len() {
                return Err(Error::Capacity);
            }
            self.pending = Some((None, tables.map_part(
                memory, hw, piece.id, piece.offset, piece.bytes, piece.va)?));
        }
    }
    /// Release everything this tail maps: each placed extent's Mapping and
    /// then each head's is unmapped through the same MMU owner, and each
    /// placed extent is freed once its unmap fences, through the one ledger
    /// (`ObjectMemory::free`); the heads' backing is the pool's, freed with
    /// it. A demand still waiting for its replay is driven to it first.
    /// `Ok(true)` once nothing is mapped, with the placed set clear, so the
    /// same range starts empty if its pool is mapped again.
    /// # Safety
    /// Every user of the KV's VA has drained: its activation retires or
    /// parks, and no run from `mappings` is read again.
    pub unsafe fn release<
        const T: usize,
        const O: usize,
        const R: usize,
        H: Hardware<Fence = u64>,
    >(
        &mut self,
        tables: &mut PageTables<T>,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
    ) -> Result<bool, Error> {
        if !self.finish_mapping(tables, hw)? { return Ok(false); }
        if self.next.iter().chain(&self.flight).any(Option::is_some) {
            self.poll(tables, hw)?;
            return Ok(false);
        }
        // Nothing reads the run once release starts; its entries go next.
        for entry in self.run.iter_mut() {
            *entry = None;
        }
        self.listed = 0;
        loop {
            if let Some(id) = self.freeing {
                memory.free(id)?;
                self.freeing = None;
            }
            if let Some((unmap, free)) = self.unmapping.take() {
                match unmap.finish(tables, hw) {
                    Ok(mapping) => {
                        mapping.release(memory);
                        self.freeing = free;
                    }
                    Err((error, unmap)) => {
                        self.unmapping = Some((unmap, free));
                        return if error == Error::Busy {
                            Ok(false)
                        } else {
                            Err(error)
                        };
                    }
                }
                continue;
            }
            let placed = self.mapped.iter().position(Option::is_some);
            let (slot, free) = match placed {
                Some(index) => {
                    let slot = &mut self.mapped[index];
                    let id = slot.as_ref().map(Mapping::object);
                    (slot, id)
                }
                None => match self.heads.iter().rposition(Option::is_some) {
                    Some(index) => (&mut self.heads[index], None),
                    None => {
                        self.placed.fill(0);
                        return Ok(true);
                    }
                },
            };
            // `placed` and `rposition` both found a Some slot.
            let mapping = slot.take().unwrap();
            let quiet = Quiescent::after_work_fence();
            match tables.unmap(memory, hw, mapping, &quiet) {
                Ok(unmap) => self.unmapping = Some((unmap, free)),
                Err((error, mapping)) => {
                    *slot = Some(mapping);
                    return Err(error);
                }
            }
        }
    }
    /// Serve one drained fault: a fresh extent of the tail is placed into
    /// `pool` and mapped and waits for the next replay
    /// (`poll`); a placed one and a fault outside the tail map nothing.
    /// More fresh extents than one replay serves wait in the ring's next
    /// pass: Capacity, before anything is placed.
    /// # Safety
    /// The tail belongs to `pool`; `binding` names the actual channel on these tables.
    /// Faulted users remain held by the actual replay engine through completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fault<
        const T: usize,
        const O: usize,
        const R: usize,
        const P: usize,
        H: Hardware<Fence = u64>,
    >(
        &mut self,
        pool: &KvPool<P>,
        tables: &mut PageTables<T>,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        binding: &Binding,
        fault: Fault,
    ) -> Result<Served, Error> {
        let Some(touch) = self.range.touch(fault.address) else { return Ok(Served::Outside); };
        binding.accepts(&fault)?;
        let (word, bit) = ((touch.index / 64) as usize, 1u64 << (touch.index % 64));
        if self.placed[word] & bit != 0 { return Ok(Served::Repeated); }
        let slot = self.next.iter().position(Option::is_none).ok_or(Error::Capacity)?;
        let alignment = if touch.bytes >= LARGE && touch.va & (LARGE - 1) == 0 { LARGE } else { PAGE };
        let id = pool.place(memory, touch.bytes, alignment)?;
        // Attention reads only rows its own Steps wrote: the faulting Step
        // produces this fresh block's contents, with no initialization COPY.
        match tables.first_touch(memory, hw, binding, fault, id, 0, touch.bytes, touch.va) {
            Ok(demand) => {
                self.placed[word] |= bit;
                self.next[slot] = Some(demand);
                Ok(Served::Mapped)
            }
            Err(error) => { let _ = memory.free(id); Err(error) }
        }
    }
    /// One step of the replay a pass: the replay in flight advances (its
    /// mappings fence, then one replay is posted and fenced); once done,
    /// its extents' Mappings are kept and the demands mapped since start
    /// the next one. Returns how many extents a finished replay served; a
    /// failure is returned once, and the tail then holds what it has.
    pub fn poll<const T: usize, H: Hardware<Fence = u64>>(
        &mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<usize, Error> {
        if self.replays.is_none() {
            if self.next.iter().all(Option::is_none) { return Ok(0); }
            core::mem::swap(&mut self.next, &mut self.flight);
            self.replays = Some(Replays::new());
        }
        let replays = self.replays.as_mut().unwrap();
        if replays.poll(self.flight.iter_mut().flatten(), tables, hw)? == Progress::Pending {
            return Ok(0);
        }
        self.replays = None;
        let range = self.range;
        let mut served = 0;
        for slot in &mut self.flight {
            let Some(demand) = slot.take() else {
                continue;
            };
            // `fault` placed this demand at its own extent, once.
            let touch = range.touch(demand.fault.address).unwrap();
            let kept = &mut self.mapped[touch.index as usize];
            match demand.into_mapping() {
                Ok(mapping) => {
                    let kept = kept.insert(mapping) as *const Mapping;
                    // The run has a slot for every head and extent, and each
                    // is listed once until `release` empties it.
                    if let Some(entry) = self.run.get_mut(self.listed) {
                        *entry = Some(unsafe { &*kept });
                        self.listed += 1;
                    }
                    served += 1;
                }
                Err(demand) => {
                    *slot = Some(demand);
                    return Err(Error::Uncertain);
                }
            }
        }
        Ok(served)
    }
}

#[cfg(test)]
mod tests {
    //! The owner's side of a declared tail (`Tail`), over the host tests'
    //! simulated MMU: what `Space::place_fault` and `replay_faults` run.
    extern crate std;
    use super::*;
    use crate::gpu::simulated::Mmu;
    use crate::memory::state::transfer::MappedRange;
    use crate::model::StateLayout;
    use std::vec::Vec;
    const VA: u64 = 0x4000000;
    const ROOT: Location = Location {
        tier: Tier::Vram,
        address: 0x80000,
    };
    static BINDING: Binding = Binding {
        version: 1,
        channel: 9,
        instance: 0x400000,
        bytes: 4096,
        aperture: 0,
        roots: 1,
        owned: 1,
        reserved: 0,
    };
    // Two planes (one layer's K and V): 255 tokens at the envelope (64 KiB
    // planes), 32 backed (a 12 KiB head each), placed 16 KiB at a time.
    fn layout(tokens: u32, stride: u64) -> StateLayout {
        StateLayout {
            kv_tokens: tokens,
            kv_stride: stride,
            kv_prefix: 0,
            kv_bytes: stride * 2,
            input_bytes: 0,
            metadata_bytes: 0,
            metadata_source_bytes: 0,
            page_tokens: 1,
        }
    }
    struct Fixture {
        memory: ObjectMemory<32, 64>,
        tables: PageTables<16>,
        mmu: Mmu,
        pool: KvPool<4>,
        tail: Tail<1>,
    }
    fn fixture() -> Fixture {
        let mut memory = ObjectMemory::new(78);
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 0x100000,
                    bytes: 0x100000,
                },
            )
            .unwrap();
        let tables = PageTables::new(
            ROOT,
            Range {
                address: VA,
                bytes: 0x800000,
            },
        );
        // The pool's backed part: the two heads.
        let pool_backing =
            crate::memory::KvBacking::reserve(&mut memory, Tier::Vram, 0x6000, PAGE, 64, 1)
                .unwrap();
        let pool = KvPool::from_backing(pool_backing).unwrap();
        let range = KvTail::from_heads(0x20000, [Range { address: 0, bytes: 0x2100 },
            Range { address: 0x10000, bytes: 0x2100 }].into_iter(), 0x4000).unwrap().at(VA);
        let tail = tail(range, pool.extents().len());
        Fixture {
            memory,
            tables,
            mmu: Mmu::default(),
            pool,
            tail,
        }
    }
    /// A declared `range` in leaked storage, as the activation's tail
    /// buffer holds it, over a pool in `extents` extents.
    fn tail(range: KvTail, extents: usize) -> Tail<1> {
        let slots = |count: u64| (0..count).map(|_| None).collect::<Vec<Option<Mapping>>>();
        let mapped = slots(range.extents()).leak();
        let heads = slots(range.head_pieces(extents)).leak();
        let run = (0..mapped.len() + heads.len())
            .map(|_| None)
            .collect::<Vec<Option<&'static Mapping>>>()
            .leak();
        Tail::new(range, mapped, heads, run).unwrap()
    }
    fn fault(address: u64) -> Fault {
        Fault {
            address,
            instance: BINDING.instance,
            instance_aperture: BINDING.aperture,
            info: 0xc0000082,
            ..Fault::default()
        }
    }
    impl Fixture {
        fn fault(&mut self, address: u64) -> Result<Served, Error> {
            unsafe {
                let context = &BINDING;
                self.tail.fault(
                    &self.pool,
                    &mut self.tables,
                    &mut self.memory,
                    &mut self.mmu,
                    context,
                    fault(address),
                )
            }
        }
        /// Owner passes until the replay in flight is done.
        fn replay(&mut self) -> usize {
            (0..4)
                .map(|_| self.tail.poll(&mut self.tables, &mut self.mmu).unwrap())
                .sum()
        }
        fn blocks(&self) -> Vec<Object> {
            self.memory
                .objects()
                .filter(|o| o.kind == Kind::KvBlock)
                .filter(|o| self.pool.extents().iter().all(|e| e.id != o.id))
                .collect()
        }
        /// Owner passes until every head is mapped (`Space::map_tail_heads`).
        fn map_heads(&mut self) {
            for _ in 0..16 {
                let done = unsafe {
                    self.tail
                        .map_heads(
                            &self.pool,
                            &mut self.tables,
                            &mut self.memory,
                            &mut self.mmu,
                        )
                        .unwrap()
                };
                if done {
                    return;
                }
            }
            panic!("heads still mapping");
        }
        /// Owner passes until the tail is released (`Space::release_tail`).
        fn release(&mut self) {
            for _ in 0..64 {
                let done = unsafe {
                    self.tail
                        .release(&mut self.tables, &mut self.memory, &mut self.mmu)
                        .unwrap()
                };
                if done {
                    return;
                }
            }
            panic!("tail still releasing");
        }
        fn translate(&self, va: u64) -> Option<Location> {
            self.mmu.translate(ROOT, va)
        }
    }
    #[test]
    fn the_heads_map_from_the_pool_and_a_placed_extent_joins_the_kv_range() {
        let mut f = fixture();
        f.map_heads();
        // Plane 0's head at the pool's start, plane 1's after it in the
        // pool's backing; the tails between them map nothing.
        let pool = f.pool.extents()[0];
        let at = |offset: u64| {
            Some(Location {
                tier: pool.location.tier,
                address: pool.location.address + offset,
            })
        };
        assert_eq!(f.translate(VA), at(0));
        assert_eq!(f.translate(VA + 0x2000), at(0x2000));
        assert_eq!(f.translate(VA + 0x10000), at(0x3000));
        assert_eq!(f.translate(VA + 0x12000), at(0x5000));
        for unplaced in [VA + 0x3000, VA + 0xf000, VA + 0x13000, VA + 0x1f000] {
            assert_eq!(f.translate(unplaced), None);
        }
        assert_eq!(f.memory.free(pool.id), Err(Error::Busy));
        let heads = f.tail.mappings();
        assert_eq!(
            heads
                .iter()
                .map(|m| (m.virtual_address(), m.object_offset(), m.bytes()))
                .collect::<Vec<_>>(),
            [(VA, 0, 0x3000), (VA + 0x10000, 0x3000, 0x3000)]
        );
        // The KV's range spans the pool's VA; a region in an unplaced tail
        // resolves to nothing, a head's to its Mapping.
        let range = MappedRange::over(heads[0], &heads[1..], 0, f.tail.range().bytes());
        assert_eq!((range.address(), range.bytes()), (VA, 0x20000));
        assert_eq!(f.translate(VA + 0x18123), None);
        assert_eq!(f.translate(VA + 0x10010), at(0x3010));
        // A fault in plane 1's tail is placed and replayed, and the range
        // taken afterwards covers it.
        assert_eq!(f.fault(VA + 0x18123), Ok(Served::Mapped));
        assert_eq!(f.replay(), 1);
        let [block] = f.blocks()[..] else {
            panic!("one block");
        };
        let run = f.tail.mappings();
        assert_eq!(run.len(), 3);
        let range = MappedRange::over(run[0], &run[1..], 0, f.tail.range().bytes());
        let placed = range.mappings().find(|m| m.object() == block.id).unwrap();
        assert_eq!(
            (placed.object(), placed.virtual_address(), placed.bytes()),
            (block.id, VA + 0x18000, 0x4000)
        );
        // The run taken before the fault still names the heads.
        assert_eq!(heads.len(), 2);
        assert_eq!(heads[1].virtual_address(), VA + 0x10000);
    }
    #[test]
    fn a_released_tail_frees_its_placed_extents_and_unmaps_its_heads() {
        let mut f = fixture();
        f.memory.act_for(7);
        f.map_heads();
        for address in [VA + 0x4000, VA + 0x18123] {
            assert_eq!(f.fault(address), Ok(Served::Mapped));
        }
        assert_eq!(f.replay(), 2);
        let blocks = f.blocks();
        assert_eq!(blocks.len(), 2);
        let before = f.memory.stats(Tier::Vram);
        assert_eq!(f.memory.free(f.pool.extents()[0].id), Err(Error::Busy));
        // A retire or park of the activation: every Mapping is unmapped and
        // each placed extent is freed through the ledger.
        f.release();
        assert!(f.tail.is_empty() && f.tail.mappings().is_empty());
        assert!(f.blocks().is_empty());
        for block in &blocks {
            assert!(f.memory.get(block.id).is_err());
        }
        assert_eq!(
            f.memory.stats(Tier::Vram).free_bytes,
            before.free_bytes + 0x8000
        );
        for va in [VA, VA + 0x4000, VA + 0x10000, VA + 0x18000] {
            assert_eq!(f.translate(va), None);
        }
        assert!(f.tail.mapping(VA + 0x4000).is_none());
        f.release();
        f.map_heads();
        assert_eq!(f.tail.mappings().len(), 2);
        while !unsafe { f.tail.back(&f.pool, &mut f.tables, &mut f.memory,
            &mut f.mmu, VA + 0x18123, 4096) }.unwrap() {}
        assert!(f.translate(VA + 0x18123).is_some());
        assert_eq!(f.fault(VA + 0x18123), Ok(Served::Repeated));
        assert_eq!(f.blocks().len(), 1);
        f.release();
        let Fixture {
            mut memory, pool, ..
        } = f;
        assert!(pool.retire(&mut memory).is_ok());
        assert!(memory.objects().all(|o| o.kind != Kind::KvBlock));
    }
    #[test]
    fn a_head_across_two_pool_extents_maps_in_two_pieces() {
        let mut memory = ObjectMemory::<32, 64>::new(79);
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 0x100000,
                    bytes: 0x100000,
                },
            )
            .unwrap();
        let a = memory
            .allocate(Kind::KvBlock, Tier::Vram, 0x4000, PAGE)
            .unwrap();
        let b = memory
            .allocate(Kind::KvBlock, Tier::Vram, 0x2000, PAGE)
            .unwrap();
        let extents = [memory.get(a).unwrap(), memory.get(b).unwrap()];
        let range = KvTail::from_layouts(VA, &layout(32, 0x2100), &layout(255, 0x10000), 0x4000)
            .unwrap();
        assert_eq!((range.head_bytes(), range.head_pieces(2)), (0x6000, 3));
        assert_eq!(
            range.pieces(&extents).collect::<Vec<_>>(),
            [
                Piece {
                    id: a,
                    offset: 0,
                    bytes: 0x3000,
                    va: VA
                },
                Piece {
                    id: a,
                    offset: 0x3000,
                    bytes: 0x1000,
                    va: VA + 0x10000
                },
                Piece {
                    id: b,
                    offset: 0,
                    bytes: 0x2000,
                    va: VA + 0x11000
                },
            ]
        );
    }
    #[test]
    fn a_fault_on_the_declared_tail_is_placed_in_the_pool_mapped_and_replayed() {
        let mut f = fixture();
        f.memory.act_for(7);
        // Plane 1's aligned extent: VA + 0x18000, 16 KiB.
        assert_eq!(f.fault(VA + 0x18123), Ok(Served::Mapped));
        let [block] = f.blocks()[..] else {
            panic!("one block");
        };
        assert_eq!((block.location.tier, block.bytes), (f.pool.tier(), 0x4000));
        // The Instance owns the block, which cannot be freed while mapped.
        assert_eq!(f.memory.owner(block.id), Ok(7));
        assert_eq!(f.memory.free(block.id), Err(Error::Busy));
        // Mapped, and one replay serves the faulted work.
        assert_eq!(f.replay(), 1);
        assert_eq!(f.mmu.replays, 1);
        for page in 0..4 {
            assert_eq!(
                f.mmu.translate(ROOT, VA + 0x18000 + page * PAGE),
                Some(Location {
                    tier: block.location.tier,
                    address: block.location.address + page * PAGE,
                })
            );
        }
        let mapping = f.tail.mapping(VA + 0x18123).unwrap();
        assert_eq!(
            (mapping.object(), mapping.virtual_address(), mapping.bytes()),
            (block.id, VA + 0x18000, 0x4000)
        );
        // The same extent again places, maps and replays nothing.
        assert_eq!(f.fault(VA + 0x1a000), Ok(Served::Repeated));
        assert_eq!(f.replay(), 0);
        assert_eq!((f.blocks().len(), f.mmu.replays), (1, 1));
        assert!(!f.tail.is_empty());
    }
    #[test]
    fn faults_keep_their_declared_owner_and_initialized_input_alias() {
        let mut f = fixture();
        for address in [VA - PAGE, VA + 0x1000, VA + 0x12000, VA + 0x20000] {
            assert_eq!(f.fault(address), Ok(Served::Outside));
        }
        let context = &BINDING;
        let other = Fault { instance: BINDING.instance + 0x1000, ..fault(VA + 0x4000) };
        assert_eq!(unsafe { f.tail.fault(&f.pool, &mut f.tables, &mut f.memory,
            &mut f.mmu, context, other) }, Err(Error::Missing));
        assert!(f.blocks().is_empty() && f.mmu.words.is_empty() && f.tail.is_empty());
        f.map_heads();
        let source = MappedRange::new(f.tail.mappings()[0], PAGE, PAGE);
        let id = source.mapping().object();
        let alias = VA + 0x60000;
        let mut input = Input::new(source, alias);
        assert_eq!(f.translate(alias), None);
        assert_eq!(unsafe { input.fault(&mut f.tables, &mut f.memory,
            &mut f.mmu, context, fault(alias)) }, Ok(Served::Mapped));
        assert_eq!(unsafe { input.fault(&mut f.tables, &mut f.memory,
            &mut f.mmu, context, fault(alias + 8)) }, Ok(Served::Repeated));
        assert_eq!((0..4).map(|_| input.poll(&mut f.tables, &mut f.mmu).unwrap()).sum::<usize>(), 1);
        assert_eq!(f.translate(alias), f.translate(VA + PAGE));
        assert_eq!(input.mapping.as_ref().unwrap().object_offset(), PAGE);
        while !unsafe { input.release(&mut f.tables, &mut f.memory, &mut f.mmu) }.unwrap() {}
        assert_eq!(f.translate(alias), None);
        assert!(f.translate(VA + PAGE).is_some() && f.memory.get(id).is_ok());
        assert_eq!(f.memory.free(id), Err(Error::Busy));
        f.release();
        assert!(f.pool.retire(&mut f.memory).is_ok());
    }
}
