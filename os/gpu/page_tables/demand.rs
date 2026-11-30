// SPDX-License-Identifier: MIT
//! First-touch translation and one replay for a batch of declared KV/N-gram
//! targets. Faulted work is still active: no work-fence/Quiescent is fabricated.
//! Storage initialization and tier Moves remain existing Memory/Step work.
use super::*;
use crate::gpu::fault::{Binding, Fault};
use crate::memory::state::kv::KvPool;
use crate::memory::Object;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Kv,
    Ngram,
}
/// Exact published backing after the original data initialization/Move fence.
/// Non-Copy: a different Object/version needs a fresh producing completion.
pub struct DataReady {
    object: Object,
}
impl DataReady {
    /// # Safety
    /// Every byte of this current Object has its model-required initial value
    /// after an actual completed producing Op/Move. No writer remains; retain
    /// the owning Instance/Image/context and backing through map/replay/users.
    pub unsafe fn after_data_fence<const O: usize, const R: usize>(
        memory: &ObjectMemory<O, R>,
        id: ObjectId,
    ) -> Result<Self, Error> {
        let object = memory.get(id)?;
        if object.location.tier == Tier::Disk
            || object.bytes == 0
            || (object.bytes | object.location.address) & (PAGE - 1) != 0
        {
            return Err(Error::Invalid);
        }
        Ok(Self { object })
    }
    pub fn object(&self) -> Object {
        self.object
    }
}
#[derive(Clone, Copy)]
pub struct Context<'a> {
    binding: &'a Binding,
    root: Location,
}
impl<'a> Context<'a> {
    /// # Safety
    /// This is the actual inherited PDB bound to that channel-instance block.
    /// Binding/root/channel/context ownership remains live through every fault,
    /// mapping, replay and original work completion. INST is never guessed PDB.
    pub unsafe fn inherit(binding: &'a Binding, root: Location) -> Result<Self, Error> {
        binding.validate()?;
        if binding.roots == 0
            || root.tier == Tier::Disk
            || root.address & (PAGE - 1) != 0
            || root.address >> 52 != 0
        {
            return Err(Error::Invalid);
        }
        Ok(Self { binding, root })
    }
}
pub trait Replay: Hardware {
    fn replay(&mut self, root: Location) -> Result<Self::Fence, Error>;
}
impl<R: mmu::Ram, B: crate::gpu::gsp::Registers> Replay for mmu::Mmu<'_, R, B> {
    fn replay(&mut self, root: Location) -> Result<u64, Error> {
        mmu::Mmu::replay(self, root)
    }
}
#[must_use = "Retain every pending mapping and initialized Object until replay/recovery"]
pub struct Demand<'a, F> {
    context: Context<'a>,
    fault: Fault,
    pending: Option<PendingMap<F>>,
    mapping: Option<Mapping>,
    error: Option<Error>,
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
    /// engine; caller does not treat them as quiescent or complete.
    pub unsafe fn first_touch<'a, const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        context: Context<'a>,
        fault: Fault,
        ready: DataReady,
        va: u64,
        role: Role,
    ) -> Result<Demand<'a, H::Fence>, (Error, DataReady)> {
        let check = (|| {
            context.binding.accepts(&fault)?;
            if context.root != self.root {
                return Err(Error::Stale);
            }
            if memory.get(ready.object.id)? != ready.object {
                return Err(Error::Stale);
            }
            if !matches!(
                (role, ready.object.kind),
                (Role::Kv, Kind::KvBlock) | (Role::Ngram, Kind::Tensor)
            ) {
                return Err(Error::Invalid);
            }
            self.check(va, ready.object.bytes)?;
            if fault.address < va || fault.address >= va + ready.object.bytes {
                return Err(Error::Invalid);
            }
            Ok(())
        })();
        if let Err(error) = check {
            return Err((error, ready));
        }
        let object = ready.object;
        let mut granule = PAGE;
        let body = object.bytes & !(LARGE - 1);
        if body != 0 && (va | object.location.address) & (LARGE - 1) == 0 {
            match self.large_slots_available(memory, hw, va, body) {
                Ok(true) => granule = LARGE,
                Ok(false) => {}
                Err(error) => return Err((error, ready)),
            }
        }
        let lease = match memory.pin(object.id) {
            Ok(lease) => lease,
            Err(error) => return Err((error, ready)),
        };
        let result = self.map_backing(memory, hw, object.location, object.bytes, va, granule);
        let mapping = Mapping {
            offset: 0,
            id: object.id,
            va,
            bytes: object.bytes,
            granule,
            root: self.root,
            lease,
        };
        match result {
            Ok(fence) => {
                // The ledger keeps the physical range, as `map_part` does.
                let _ = memory.note_mapped(object.id, 0, object.bytes, va);
                Ok(Demand {
                    context,
                    fault,
                    pending: Some(PendingMap { mapping, fence }),
                    mapping: None,
                    error: None,
                    replayed: false,
                })
            }
            Err(error) => {
                if self.uncertain {
                    // partial hardware publication: reachable owner, never an unpin
                    Ok(Demand {
                        context,
                        fault,
                        pending: None,
                        mapping: Some(mapping),
                        error: Some(error),
                        replayed: false,
                    })
                } else {
                    memory
                        .unpin(mapping.lease)
                        .expect("unpublished first-touch lease");
                    Err((error, ready))
                }
            }
        }
    }
}
impl<F> Demand<'_, F> {
    pub fn fault(&self) -> Fault {
        self.fault
    }
    pub fn uncertain(&self) -> bool {
        self.error.is_some()
    }
    pub fn into_mapping(self) -> Result<Mapping, Self> {
        if self.replayed && self.error.is_none() {
            Ok(self.mapping.unwrap())
        } else {
            Err(self)
        }
    }
    fn map<const T: usize, H: Hardware<Fence = F>>(
        &mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<bool, Error> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let Some(pending) = self.pending.take() else {
            return Ok(self.mapping.is_some());
        };
        match pending.finish(tables, hw) {
            Ok(mapping) => {
                self.mapping = Some(mapping);
                Ok(true)
            }
            Err((error, pending)) => {
                self.pending = Some(pending);
                if error == Error::Busy {
                    Ok(false)
                } else {
                    self.error = Some(error);
                    Err(error)
                }
            }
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
/// The caller supplies its charged array of pending demands. One root gets
/// one replay only AFTER every initialization and MMU mapping is ready. An
/// uncertain member retains the whole batch and does not release any mapping.
pub struct Batch<'a, 'b, F> {
    demands: &'a mut [Demand<'b, F>],
    replays: Replays<F>,
}
impl<'a, 'b, F> Batch<'a, 'b, F> {
    pub fn new(demands: &'a mut [Demand<'b, F>]) -> Result<Self, Error> {
        let root = demands.first().ok_or(Error::Invalid)?.context.root;
        if demands.iter().any(|d| d.context.root != root || d.replayed) {
            return Err(Error::Stale);
        }
        Ok(Self {
            demands,
            replays: Replays::new(root),
        })
    }
    pub fn poll<const T: usize, H: Replay<Fence = F>>(
        &mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Progress, Error> {
        self.replays.poll(self.demands.iter_mut(), tables, hw)
    }
}
/// One replay's progress across owner passes: the phase its demands are in
/// and the replay's fence. `Batch` drives it over a borrowed array; the
/// owner of a declared tail keeps it beside the demands it holds (`Tail`).
struct Replays<F> {
    root: Location,
    phase: Phase,
    fence: Option<F>,
    error: Option<Error>,
}
impl<F> Replays<F> {
    fn new(root: Location) -> Self {
        Self {
            root,
            phase: Phase::Maps,
            fence: None,
            error: None,
        }
    }
    fn poll<'d, 'b: 'd, const T: usize, H: Replay<Fence = F>>(
        &mut self,
        demands: impl Iterator<Item = &'d mut Demand<'b, F>>,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Progress, Error>
    where
        F: 'd,
    {
        if let Some(error) = self.error {
            return Err(error);
        }
        if tables.root != self.root {
            return Err(Error::Stale);
        }
        let result = self.advance(demands, tables, hw);
        if let Err(error) = result {
            self.error = Some(error);
        }
        result
    }
    fn advance<'d, 'b: 'd, const T: usize, H: Replay<Fence = F>>(
        &mut self,
        demands: impl Iterator<Item = &'d mut Demand<'b, F>>,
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
                    ready &= demand.map(tables, hw)?;
                }
                if ready {
                    self.phase = Phase::Post;
                }
            }
            Phase::Post => match hw.replay(self.root) {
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

/// First-touch extents of a declared range: 2 MiB, one large leaf.
pub const KV_CHUNK: u64 = LARGE;

/// The demand range a native Image's activation declares: its KV pool laid
/// out at the Image's envelope, `planes` K and V planes of `stride` bytes
/// from `va`. The first `rows` bytes of every plane, slot zero and the
/// tokens the activation backs, are backed at activation by the pool's own
/// extents: the plane's head, the whole pages holding those rows (`head`).
/// The rest of each plane, up to the next plane's head, is its tail: no
/// backing until a GPU fault touches it, then one `chunk` at a time from
/// the tail's start. A stride need not be a whole number of pages (a model's
/// planes hold `kv_slots` rows): the page a plane ends in starts the next
/// plane's head, so it is backed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTail {
    va: u64,
    stride: u64,
    planes: u64,
    rows: u64,
    chunk: u64,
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
    /// The tail of a KV pool laid out at `envelope` whose `startup` tokens
    /// are backed; both layouts are the same model's. `None` when the KV is
    /// not whole K/V planes (each layout's `kv_bytes` a whole number of its
    /// stride, with as many planes in both: state that does not grow with
    /// the tokens, such as Qwen3.5's recurrent prefix, breaks this), or when
    /// a plane keeps less than two pages beyond its startup rows: such a pool
    /// is backed whole.
    pub fn from_layouts(
        va: u64,
        startup: &crate::model::StateLayout,
        envelope: &crate::model::StateLayout,
        chunk: u64,
    ) -> Result<Option<Self>, Error> {
        if chunk == 0
            || (va | chunk) & (PAGE - 1) != 0
            || va
                .checked_add(envelope.kv_bytes)
                .is_none_or(|end| end > 1 << 57)
        {
            return Err(Error::Invalid);
        }
        let (stride, rows) = (envelope.kv_stride, startup.kv_stride);
        if rows == 0
            || stride <= rows
            || envelope.kv_bytes == 0
            || envelope.kv_bytes % stride != 0
            || startup.kv_bytes % rows != 0
            || envelope.kv_bytes / stride != startup.kv_bytes / rows
            || stride - rows < 2 * PAGE
        {
            return Ok(None);
        }
        Ok(Some(Self {
            va,
            stride,
            planes: envelope.kv_bytes / stride,
            rows,
            chunk,
        }))
    }
    /// The same tail at `va`: the KV's VA once the activation reserved it.
    pub fn at(self, va: u64) -> Result<Self, Error> {
        if va & (PAGE - 1) != 0 || va.checked_add(self.bytes()).is_none_or(|end| end > 1 << 57) {
            return Err(Error::Invalid);
        }
        Ok(Self { va, ..self })
    }
    pub fn virtual_address(&self) -> u64 {
        self.va
    }
    /// The whole pool's VA, backed heads included.
    pub fn bytes(&self) -> u64 {
        self.stride * self.planes
    }
    pub fn planes(&self) -> u64 {
        self.planes
    }
    /// The pages plane `plane`'s head spans: from the page its first row is
    /// in to the page past its last backed row.
    pub fn head(&self, plane: u64) -> (u64, u64) {
        let start = self.va + plane * self.stride;
        (
            start & !(PAGE - 1),
            (start + self.rows + PAGE - 1) & !(PAGE - 1),
        )
    }
    /// Plane `plane`'s tail: from its head's end to the next plane's head,
    /// the last plane's to the page past the pool.
    fn tail(&self, plane: u64) -> (u64, u64) {
        let end = if plane + 1 < self.planes {
            (self.va + (plane + 1) * self.stride) & !(PAGE - 1)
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
        (self.stride - self.rows + PAGE).div_ceil(self.chunk)
    }
    /// Every extent a fault can place.
    pub fn extents(&self) -> u64 {
        self.planes * self.per_plane()
    }
    /// The extent holding `address`; `None` outside the pool or inside a
    /// plane's backed head, where a fault stays the Step's own failure.
    pub fn touch(&self, address: u64) -> Option<Touch> {
        let offset = address.checked_sub(self.va)?;
        let plane = (offset / self.stride).min(self.planes.checked_sub(1)?);
        let (start, end) = self.tail(plane);
        if address < start || address >= end {
            return None;
        }
        let index = (address - start) / self.chunk;
        let at = start + index * self.chunk;
        Some(Touch {
            va: at,
            bytes: core::cmp::min(self.chunk, end - at),
            index: plane * self.per_plane() + index,
        })
    }
}
/// What one replayable fault did against a declared range.
#[must_use = "A Mapped demand retains its KV block until its Batch replays"]
pub enum Placed<'a, F> {
    /// A fresh KV block from the owner's object memory, its mapping posted:
    /// retain it in a `Batch` until the replay completes.
    Mapped(Demand<'a, F>),
    /// The extent was already placed: its one replay serves this fault too,
    /// and nothing is allocated or mapped again.
    Repeated,
    /// Outside the declared tail: reported, and the Step's own failure.
    Outside,
}
/// A declared range and the extents the owner already placed, in `WORDS`
/// fixed words, so the owner's state never grows.
pub struct Declared<const WORDS: usize> {
    range: KvTail,
    placed: [u64; WORDS],
}
impl<const WORDS: usize> Declared<WORDS> {
    pub fn new(range: KvTail) -> Result<Self, Error> {
        if range.extents() > WORDS as u64 * 64 {
            return Err(Error::Capacity);
        }
        Ok(Self {
            range,
            placed: [0; WORDS],
        })
    }
    pub fn range(&self) -> KvTail {
        self.range
    }
    /// Nothing placed: the tail's extents were all freed (`Tail::release`).
    fn clear(&mut self) {
        self.placed = [0; WORDS];
    }
    /// Whether the extent holding `address` was placed.
    pub fn placed(&self, address: u64) -> bool {
        self.range
            .touch(address)
            .is_some_and(|t| self.placed[(t.index / 64) as usize] & 1 << (t.index % 64) != 0)
    }
    /// Place the extent a missing-translation fault names into the KV pool
    /// that declared this range: one KvBlock by the pool's own placement
    /// (`KvPool::place`: its tier, else RAM, as every extent of the pool),
    /// mapped by the same MMU owner (`first_touch`), which records the
    /// mapping in the memory ledger. A fault the binding does not accept is
    /// refused before any allocation; one outside the tail places nothing.
    /// # Safety
    /// As `first_touch`, and this range is the selected Image's own
    /// declaration over `pool`. A KV row has no initial value the model
    /// reads: attention reads only rows its own Steps wrote, so the faulting
    /// Step produces every byte read later and no copy initializes it.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn place<
        'a,
        const T: usize,
        const O: usize,
        const R: usize,
        const P: usize,
        H: Hardware,
    >(
        &mut self,
        pool: &KvPool<P>,
        tables: &mut PageTables<T>,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        context: Context<'a>,
        fault: Fault,
    ) -> Result<Placed<'a, H::Fence>, Error> {
        let Some(touch) = self.range.touch(fault.address) else {
            return Ok(Placed::Outside);
        };
        context.binding.accepts(&fault)?;
        let (word, bit) = ((touch.index / 64) as usize, 1u64 << (touch.index % 64));
        if self.placed[word] & bit != 0 {
            return Ok(Placed::Repeated);
        }
        if tables.uncertain() {
            return Err(Error::Uncertain);
        }
        let alignment = if touch.bytes >= LARGE && touch.va & (LARGE - 1) == 0 {
            LARGE
        } else {
            PAGE
        };
        let id = pool.place(memory, touch.bytes, alignment)?;
        let ready = match DataReady::after_data_fence(memory, id) {
            Ok(ready) => ready,
            Err(error) => {
                let _ = memory.free(id);
                return Err(error);
            }
        };
        match tables.first_touch(memory, hw, context, fault, ready, touch.va, Role::Kv) {
            Ok(demand) => {
                self.placed[word] |= bit;
                Ok(Placed::Mapped(demand))
            }
            Err((error, _)) => {
                // Unpublished: first_touch already released its lease.
                let _ = memory.free(id);
                Err(error)
            }
        }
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

/// What the owner keeps for one declared tail: the declaration and its
/// placed set (`Declared`), the heads' Mappings over the pool's extents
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
    declared: Declared<WORDS>,
    next: [Option<Demand<'static, u64>>; PER_REPLAY],
    flight: [Option<Demand<'static, u64>>; PER_REPLAY],
    replays: Option<Replays<u64>>,
    mapped: &'static mut [Option<Mapping>],
    heads: &'static mut [Option<Mapping>],
    run: &'static mut [Option<&'static Mapping>],
    listed: usize,
    /// A head's map waiting for its MMU fence (`map_heads`).
    pending: Option<PendingMap<u64>>,
    /// The unmap in flight while the tail is released, and the placed
    /// extent it frees once it fences (`release`).
    unmapping: Option<(PendingUnmap<u64>, Option<ObjectId>)>,
    /// A placed extent whose free the ledger refused, tried again first.
    freeing: Option<ObjectId>,
    failed: Option<Error>,
}
impl<const WORDS: usize> Tail<WORDS> {
    /// `mapped` holds an empty slot for every extent the tail can place,
    /// `heads` one for every piece of the heads (`KvTail::head_pieces`), and
    /// `run` one for each of both.
    pub fn new(
        declared: Declared<WORDS>,
        mapped: &'static mut [Option<Mapping>],
        heads: &'static mut [Option<Mapping>],
        run: &'static mut [Option<&'static Mapping>],
    ) -> Result<Self, Error> {
        if (mapped.len() as u64) < declared.range().extents()
            || run.len() < mapped.len() + heads.len()
            || mapped.iter().chain(heads.iter()).any(Option::is_some)
            || run.iter().any(Option::is_some)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            declared,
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
            failed: None,
        })
    }
    pub fn range(&self) -> KvTail {
        self.declared.range()
    }
    /// The replayed Mapping of the extent holding `address`.
    pub fn mapping(&self, address: u64) -> Option<&Mapping> {
        let touch = self.declared.range().touch(address)?;
        self.mapped.get(touch.index as usize)?.as_ref()
    }
    /// Every Mapping the tail keeps: the heads' in VA order, then each
    /// placed extent's as its replay finished. The KV's range is the pool's
    /// VA over these (`MappedRange::sparse`); a later placement appends, so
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
        if let Some(error) = self.failed {
            return Err(error);
        }
        let range = self.declared.range();
        if range.head_bytes() > pool.bytes() {
            return Err(Error::Invalid);
        }
        loop {
            let done = self.heads.iter().take_while(|head| head.is_some()).count();
            if let Some(pending) = self.pending.take() {
                match pending.finish(tables, hw) {
                    Ok(mapping) => {
                        let Some(slot) = self.heads.get_mut(done) else {
                            return Err(Error::Capacity);
                        };
                        let kept = slot.insert(mapping) as *const Mapping;
                        self.list(kept)?;
                        continue;
                    }
                    Err((error, pending)) => {
                        self.pending = Some(pending);
                        return if error == Error::Busy {
                            Ok(false)
                        } else {
                            Err(error)
                        };
                    }
                }
            }
            let Some(piece) = range.pieces(pool.extents()).nth(done) else {
                return Ok(true);
            };
            if done == self.heads.len() {
                return Err(Error::Capacity);
            }
            let quiet = Quiescent::after_work_fence();
            self.pending = Some(tables.map_part(
                memory,
                hw,
                piece.id,
                piece.offset,
                piece.bytes,
                piece.va,
                &quiet,
            )?);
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
        H: Replay<Fence = u64>,
    >(
        &mut self,
        tables: &mut PageTables<T>,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
    ) -> Result<bool, Error> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.next.iter().chain(&self.flight).any(Option::is_some) {
            self.poll(tables, hw)?;
            return Ok(false);
        }
        if let Some(pending) = self.pending.take() {
            match pending.finish(tables, hw) {
                Ok(mapping) => {
                    let done = self.heads.iter().take_while(|head| head.is_some()).count();
                    *self.heads.get_mut(done).ok_or(Error::Capacity)? = Some(mapping);
                }
                Err((error, pending)) => {
                    self.pending = Some(pending);
                    return if error == Error::Busy {
                        Ok(false)
                    } else {
                        Err(error)
                    };
                }
            }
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
                match unmap.finish(memory, tables, hw) {
                    Ok(()) => self.freeing = free,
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
                        self.declared.clear();
                        return Ok(true);
                    }
                },
            };
            let Some(mapping) = slot.take() else {
                return Err(Error::Invalid);
            };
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
    /// `pool` and mapped (`Declared::place`) and waits for the next replay
    /// (`poll`); a placed one and a fault outside the tail map nothing.
    /// More fresh extents than one replay serves wait in the ring's next
    /// pass: Capacity, before anything is placed.
    /// # Safety
    /// As `Declared::place`; `context` is the Space's own binding and root.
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
        context: Context<'static>,
        fault: Fault,
    ) -> Result<Served, Error> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        let fresh = self.declared.range().touch(fault.address).is_some()
            && !self.declared.placed(fault.address);
        let free = self.next.iter().position(Option::is_none);
        if fresh && free.is_none() {
            return Err(Error::Capacity);
        }
        if self
            .next
            .iter()
            .chain(&self.flight)
            .flatten()
            .any(|waiting| waiting.context.root != context.root)
        {
            return Err(Error::Stale);
        }
        match self
            .declared
            .place(pool, tables, memory, hw, context, fault)?
        {
            Placed::Mapped(demand) => {
                // Only a fresh extent maps, so `free` names an empty slot.
                let slot = free.unwrap_or(0);
                debug_assert!(self.next[slot].is_none());
                self.next[slot] = Some(demand);
                Ok(Served::Mapped)
            }
            Placed::Repeated => Ok(Served::Repeated),
            Placed::Outside => Ok(Served::Outside),
        }
    }
    /// One step of the replay a pass: the replay in flight advances (its
    /// mappings fence, then one replay is posted and fenced); once done,
    /// its extents' Mappings are kept and the demands mapped since start
    /// the next one. Returns how many extents a finished replay served; a
    /// failure is returned once, and the tail then holds what it has.
    pub fn poll<const T: usize, H: Replay<Fence = u64>>(
        &mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<usize, Error> {
        if self.failed.is_some() {
            return Ok(0);
        }
        let result = self.advance(tables, hw);
        if let Err(error) = result {
            self.failed = Some(error);
        }
        result
    }
    fn advance<const T: usize, H: Replay<Fence = u64>>(
        &mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<usize, Error> {
        if self.replays.is_none() {
            let Some(root) = self.next.iter().flatten().map(|d| d.context.root).next() else {
                return Ok(0);
            };
            core::mem::swap(&mut self.next, &mut self.flight);
            self.replays = Some(Replays::new(root));
        }
        let Some(replays) = self.replays.as_mut() else {
            return Ok(0);
        };
        if replays.poll(self.flight.iter_mut().flatten(), tables, hw)? == Progress::Pending {
            return Ok(0);
        }
        self.replays = None;
        let range = self.declared.range();
        let mut served = 0;
        for slot in &mut self.flight {
            let Some(demand) = slot.take() else {
                continue;
            };
            let kept = range
                .touch(demand.fault().address)
                .and_then(|touch| self.mapped.get_mut(touch.index as usize))
                .filter(|kept| kept.is_none());
            let Some(kept) = kept else {
                *slot = Some(demand);
                return Err(Error::Stale);
            };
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
        )
        .unwrap();
        // The pool's backed part: the two heads.
        let pool_backing = crate::memory::KvBacking::reserve(
            &mut memory,
            Tier::Vram,
            0x6000,
            PAGE,
            64,
            1,
        )
        .unwrap();
        let pool = KvPool::from_backing(&memory, pool_backing).unwrap();
        let range = KvTail::from_layouts(VA, &layout(32, 0x2100), &layout(255, 0x10000), 0x4000)
            .unwrap()
            .unwrap();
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
        Tail::new(Declared::new(range).unwrap(), mapped, heads, run).unwrap()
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
                let context = Context::inherit(&BINDING, ROOT).unwrap();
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
        assert_eq!(f.memory.ledger(pool.id), Ok((2, 0)));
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
        let range = MappedRange::sparse(heads[0], &heads[1..], f.tail.range().bytes()).unwrap();
        assert_eq!((range.address(), range.bytes()), (VA, 0x20000));
        assert!(range.mapping_at(VA + 0x18123).is_none());
        assert_eq!(
            range.mapping_at(VA + 0x10010).map(Mapping::virtual_address),
            Some(VA + 0x10000)
        );
        // A fault in plane 1's tail is placed and replayed, and the range
        // taken afterwards covers it.
        assert_eq!(f.fault(VA + 0x18123), Ok(Served::Mapped));
        assert_eq!(f.replay(), 1);
        let [block] = f.blocks()[..] else {
            panic!("one block");
        };
        let run = f.tail.mappings();
        assert_eq!(run.len(), 3);
        let range = MappedRange::sparse(run[0], &run[1..], f.tail.range().bytes()).unwrap();
        let placed = range.mapping_at(VA + 0x18123).unwrap();
        assert_eq!(
            (placed.object(), placed.virtual_address(), placed.bytes()),
            (block.id, VA + 0x17000, 0x4000)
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
        assert_eq!(f.memory.ledger(f.pool.extents()[0].id), Ok((0, 0)));
        for va in [VA, VA + 0x4000, VA + 0x10000, VA + 0x17000] {
            assert_eq!(f.translate(va), None);
        }
        assert!(f.tail.mapping(VA + 0x4000).is_none());
        // Released again: nothing left to do.
        f.release();
        // Its pool maps again, as a restore does, and the tail starts empty:
        // the same fault places a fresh extent.
        f.map_heads();
        assert_eq!(f.tail.mappings().len(), 2);
        assert_eq!(f.fault(VA + 0x18123), Ok(Served::Mapped));
        assert_eq!(f.replay(), 1);
        assert_eq!(f.blocks().len(), 1);
        // And the pool retires once the tail lets it go.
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
            .unwrap()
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
        // Plane 1's second extent: VA + 0x17000, 16 KiB.
        assert_eq!(f.fault(VA + 0x18123), Ok(Served::Mapped));
        let [block] = f.blocks()[..] else {
            panic!("one block");
        };
        assert_eq!((block.location.tier, block.bytes), (f.pool.tier(), 0x4000));
        // The ledger: owned by the Instance the owner acts for, one live
        // mapping, no DMA (a KV row needs no initial copy).
        assert_eq!(f.memory.owner(block.id), Ok(7));
        assert_eq!(f.memory.ledger(block.id), Ok((1, 0)));
        // Mapped, and one replay serves the faulted work.
        assert_eq!(f.replay(), 1);
        assert_eq!(f.mmu.replays, 1);
        for page in 0..4 {
            assert_eq!(
                f.mmu.translate(ROOT, VA + 0x17000 + page * PAGE),
                Some(Location {
                    tier: block.location.tier,
                    address: block.location.address + page * PAGE,
                })
            );
        }
        let mapping = f.tail.mapping(VA + 0x18123).unwrap();
        assert_eq!(
            (mapping.object(), mapping.virtual_address(), mapping.bytes()),
            (block.id, VA + 0x17000, 0x4000)
        );
        // The same extent again places, maps and replays nothing.
        assert_eq!(f.fault(VA + 0x1a000), Ok(Served::Repeated));
        assert_eq!(f.replay(), 0);
        assert_eq!((f.blocks().len(), f.mmu.replays), (1, 1));
        assert!(!f.tail.is_empty());
    }
    #[test]
    fn a_fault_outside_the_declared_tail_is_refused() {
        let mut f = fixture();
        // Below the pool, in plane 0's and plane 1's backed heads, and past
        // the pool: the Step's own failure.
        for address in [VA - PAGE, VA + 0x1000, VA + 0x12000, VA + 0x20000] {
            assert_eq!(f.fault(address), Ok(Served::Outside));
        }
        // Inside the tail, but another channel's instance: refused before
        // anything is placed.
        let other = Fault {
            instance: BINDING.instance + 0x1000,
            ..fault(VA + 0x4000)
        };
        let refused = unsafe {
            let context = Context::inherit(&BINDING, ROOT).unwrap();
            f.tail.fault(
                &f.pool,
                &mut f.tables,
                &mut f.memory,
                &mut f.mmu,
                context,
                other,
            )
        };
        assert_eq!(refused, Err(Error::Stale));
        assert_eq!(f.replay(), 0);
        assert!(f.blocks().is_empty());
        assert!(f.mmu.words.is_empty() && f.mmu.replays == 0);
        assert!(f.tail.is_empty() && f.tail.mapping(VA + 0x4000).is_none());
    }
}
