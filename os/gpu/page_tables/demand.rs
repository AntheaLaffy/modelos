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
/// out at the Image's envelope (`Model::state_layout`), `planes` K and V
/// planes of `stride` bytes. Each plane's first `head` bytes, slot zero and
/// the startup tokens (`state_layout_for_tokens`), are backed at activation;
/// the rest of every plane, the tokens beyond startup, has no backing until a
/// GPU fault touches it, and then gets it one `chunk` at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTail {
    va: u64,
    stride: u64,
    planes: u64,
    head: u64,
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
impl KvTail {
    /// The tail beyond `startup`; both layouts are the same model's. A
    /// startup plane that, rounded up to a page, fills the envelope's plane
    /// declares nothing.
    pub fn from_layouts(
        va: u64,
        startup: &crate::model::StateLayout,
        envelope: &crate::model::StateLayout,
        chunk: u64,
    ) -> Result<Option<Self>, Error> {
        let stride = envelope.kv_stride;
        if stride == 0
            || chunk == 0
            || startup.kv_stride == 0
            || startup.kv_stride > stride
            || startup.kv_tokens > envelope.kv_tokens
            || (va | stride | chunk) & (PAGE - 1) != 0
            || envelope.kv_bytes % stride != 0
            || startup.kv_bytes % startup.kv_stride != 0
            || envelope.kv_bytes / stride != startup.kv_bytes / startup.kv_stride
            || va
                .checked_add(envelope.kv_bytes)
                .is_none_or(|end| end > 1 << 57)
        {
            return Err(Error::Invalid);
        }
        let head = (startup.kv_stride + PAGE - 1) & !(PAGE - 1);
        if head >= stride {
            return Ok(None);
        }
        Ok(Some(Self {
            va,
            stride,
            planes: envelope.kv_bytes / stride,
            head,
            chunk,
        }))
    }
    pub fn virtual_address(&self) -> u64 {
        self.va
    }
    /// The whole pool's VA, backed heads included.
    pub fn bytes(&self) -> u64 {
        self.stride * self.planes
    }
    fn per_plane(&self) -> u64 {
        (self.stride - self.head).div_ceil(self.chunk)
    }
    /// Every extent a fault can place.
    pub fn extents(&self) -> u64 {
        self.planes * self.per_plane()
    }
    /// The extent holding `address`; `None` outside the pool or inside a
    /// plane's backed head, where a fault stays the Step's own failure.
    pub fn touch(&self, address: u64) -> Option<Touch> {
        let offset = address.checked_sub(self.va)?;
        let plane = offset / self.stride;
        if plane >= self.planes {
            return None;
        }
        let index = (offset % self.stride).checked_sub(self.head)? / self.chunk;
        let start = self.head + index * self.chunk;
        Some(Touch {
            va: self.va + plane * self.stride + start,
            bytes: core::cmp::min(self.chunk, self.stride - start),
            index: plane * self.per_plane() + index,
        })
    }
}
/// The range a native Image's activation declares with the `demand-faults`
/// feature, from the layouts it chose for its KV pool: the pool at `va`,
/// laid out at `laid_out` (its planes and their stride), of which the
/// tokens of `backed` are backed at activation. A pool that backs every
/// token of the layout it is laid out at declares nothing. Off by default,
/// so current boots declare nothing.
#[cfg(feature = "demand-faults")]
pub fn declare_kv_tail(
    va: u64,
    laid_out: &crate::model::StateLayout,
    backed: &crate::model::StateLayout,
) -> Result<Option<KvTail>, Error> {
    KvTail::from_layouts(va, backed, laid_out, KV_CHUNK)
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
/// placed set (`Declared`), the demands mapped since the replay in flight
/// was posted (`next`), the demands that replay serves (`flight`) and its
/// progress, and each replayed extent's Mapping at its index
/// (`Touch::index`) in caller-charged storage, kept until the tail retires.
/// The owner drains the GPU's fault ring each pass, hands each fault of the
/// tail's channel to `fault`, then advances the replay with `poll`. A replay
/// that fails keeps every demand and Mapping and serves no further fault.
pub struct Tail<const WORDS: usize> {
    declared: Declared<WORDS>,
    next: [Option<Demand<'static, u64>>; PER_REPLAY],
    flight: [Option<Demand<'static, u64>>; PER_REPLAY],
    replays: Option<Replays<u64>>,
    mapped: &'static mut [Option<Mapping>],
    failed: Option<Error>,
}
impl<const WORDS: usize> Tail<WORDS> {
    /// `mapped` holds an empty slot for every extent the tail can place.
    pub fn new(
        declared: Declared<WORDS>,
        mapped: &'static mut [Option<Mapping>],
    ) -> Result<Self, Error> {
        if (mapped.len() as u64) < declared.range().extents() || mapped.iter().any(Option::is_some)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            declared,
            next: [const { None }; PER_REPLAY],
            flight: [const { None }; PER_REPLAY],
            replays: None,
            mapped,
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
    /// Nothing placed: no Mapping kept and no demand waiting for a replay.
    pub fn is_empty(&self) -> bool {
        self.next.iter().chain(&self.flight).all(Option::is_none)
            && self.mapped.iter().all(Option::is_none)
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
                    *kept = Some(mapping);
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
        let pool = KvPool::allocate(&mut memory, Tier::Vram, 0x6000, PAGE, 64, 1).unwrap();
        let range = KvTail::from_layouts(VA, &layout(32, 0x2100), &layout(255, 0x10000), 0x4000)
            .unwrap()
            .unwrap();
        let mapped = (0..range.extents())
            .map(|_| None)
            .collect::<Vec<Option<Mapping>>>()
            .leak();
        let tail = Tail::new(Declared::new(range).unwrap(), mapped).unwrap();
        Fixture {
            memory,
            tables,
            mmu: Mmu::default(),
            pool,
            tail,
        }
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
