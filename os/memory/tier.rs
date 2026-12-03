// SPDX-License-Identifier: MIT
//! One memory tier service for retained model state and Expert banks.
//!
//! Prefix Store owns Snapshot frames, tier migration and original transfer
//! Steps here; Engine borrows its port and supplies its Model/MMU capabilities.
//! The existing Expert bank pool retains blobs by (layer, Expert). Both use
//! the same canonical ObjectMemory and original owner passes.
//!
//! The Expert pool moved from `models/src/flash/walk.rs` with G5 (docs/todo.md:46): the
//! pool, its key tables and its eviction policy are `os`'s, not one model's.
//! `model::experts::source` owns the request channel and its disk progress;
//! this tier owns chunks, fenced GPU addresses, tables and key assignments.
mod migration;
mod placement;
mod prefix;
pub mod resident;
pub mod seed;
pub use migration::Migration;
pub(crate) use placement::{bank_groups, holds_all, place_in_share, share_room, within_room};
pub(crate) use prefix::{Medium, Store};

use crate::memory::{CoherentRam, MemoryRegion};
use crate::engine::policy::abi::{Join, JOIN_BITS};
use core::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{AtomicU32, AtomicU64, Ordering},
};
/// Slots per chunk and total charged address-table capacity. Given chunks
/// can join the free suffix; owned RAM uses the same capacity and reserve.
pub const POOL_CHUNK: usize = 256;
pub const POOL_CHUNKS: usize = 64;
pub const MAX_POOL: usize = POOL_CHUNK * POOL_CHUNKS;
/// RAM the tier leaves free for the other Instances' activations.
///
/// 1 GiB, not 2: with 2.148 GB free on a Flash-only measurement a 2 GiB
/// reserve left no slot past the `minimum` (0x100-0x400); at 1 GiB it left 403.
pub const POOL_RESERVE: u64 = 1 << 30;
/// The slots a pool takes from C7's `room`: the free RAM less the
/// tier's own reserve and the RAM held back for other Images' wakes, within
/// its Instance's RAM share, never below the Image's maximum miss set and
/// never past the address tables.
///
/// The held-back RAM is the ledger's holds (`ObjectMemory::hold`), which the
/// activation owner writes for evicted Images and wakes in flight, and the
/// share is the RAM budget's (`Retained::write_ram_shares`): the RAM side of
/// one budget across models. design.md: "each Instance has its own VRAM and
/// RAM budget, so one model cannot take memory" another needs. Without it a
/// Flash pool adopted every free byte, and the 27B's wake beside it waited
/// out its 120 s RAM admission (`q27-shared-agent-full-context-functional`,
/// R5).
fn pool_slots(sizing: &Sizing, room: u64) -> usize {
    let mut used = 0;
    let fit = (0..MAX_POOL)
        .take_while(|&slot| {
            used += sizing.slot_bytes(slot) + 4096;
            used <= room
        })
        .count();
    fit.max(sizing.minimum_slots as usize).min(MAX_POOL)
}
// Keep the original clock classes in the low bits. A profile-resident blob
// stays in the same slot through ordinary assignment/release, until unload.
const CLASS: u8 = 3;
const KEPT: u8 = 4;

/// How many leading chunks a live pool keeps: whole chunks in order while
/// they fit `target` slots, at least those that hold the Image's `minimum`
/// miss set (and chunk 0), and every chunk up to the last one a reader
/// holds (`busy`: a slot the request being served pins, or a kept blob).
fn kept_chunks(chunk_slots: &[usize], target: usize, minimum: usize, busy: usize) -> usize {
    let mut kept = 0usize;
    let mut slots = 0usize;
    for &n in chunk_slots {
        if n == 0 {
            break;
        }
        if kept >= busy && slots >= minimum.max(1) && slots.saturating_add(n) > target {
            break;
        }
        slots = slots.saturating_add(n);
        kept += 1;
    }
    kept
}

/// One step of giving back a live pool's chunks past `keep`. The tier first
/// stops naming them (`RamTier::detach`, between the Instance's Steps);
/// then each chunk's GPU mapping is retired and fenced, newest first as
/// `Residency::retire` goes; only then is any chunk's RAM freed
/// (`RamTier::give_back`), from the top, so the chunks left stay a prefix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shrink {
    /// Stop naming chunks `keep..`.
    Detach,
    /// Retire chunk `index`'s GPU mapping through its MMU Step.
    Unmap(usize),
    /// Free chunk `index`'s RAM: no GPU mapping of it remains.
    Free(usize),
    Done,
}
/// The next step for a pool keeping `keep` chunks, of which the GPU still
/// maps the first `mapped` and `present` still hold RAM. A chunk is freed
/// only once no mapping at or above it remains.
pub fn shrink_step(keep: usize, detached: bool, mapped: usize, present: usize) -> Shrink {
    if !detached {
        Shrink::Detach
    } else if mapped > keep {
        Shrink::Unmap(mapped - 1)
    } else if present > keep {
        Shrink::Free(present - 1)
    } else {
        Shrink::Done
    }
}

pub const MAX_LAYERS: usize = 64;
/// What a model's tier is sized from: each layer's Expert blob and the
/// (layer, Expert) grid its keys are named in. A slot is one layer's blob
/// size, the layers following one another down the pool; the leading
/// `minimum_slots` slots are the largest, so any miss set fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizing {
    pub blobs: [u32; MAX_LAYERS],
    pub layers: u32,
    pub experts: u32,
    /// Image plan's maximum simultaneous miss set (plan.cap).
    pub minimum_slots: u32,
}
impl Sizing {
    pub(crate) const NONE: Self = Self { blobs: [0; MAX_LAYERS], layers: 0, experts: 0, minimum_slots: 0 };
    /// `layer`'s blob in bytes, rounded up to a 4 KiB sector.
    pub fn blob(&self, layer: u32) -> u64 {
        (u64::from(self.blobs[layer as usize % MAX_LAYERS]) + 4095) & !4095
    }
    /// The bytes of pool slot `slot`.
    pub fn slot_bytes(&self, slot: usize) -> u64 {
        let layers = self.layers.max(1);
        if slot < self.minimum_slots as usize {
            (0..layers).map(|layer| self.blob(layer)).max().unwrap_or(0)
        } else {
            self.blob(slot as u32 % layers)
        }
    }
    /// Each slot reserves a page for sector neighbours, keeping payloads disjoint.
    /// Name the offsets in one chunk of the slots from `first`, one
    /// `offsets` entry each; returns the bytes they take, the chunk's Object.
    fn lay_out(&self, first: usize, offsets: &mut [u64]) -> u64 {
        let mut at = 0;
        for (slot, offset) in (first..).zip(offsets) {
            *offset = at + crate::disk::weights::FRONT;
            at += self.slot_bytes(slot) + 4096;
        }
        at
    }
    /// The keys the grid names; `None` when this sizing names no pool.
    fn keys(&self) -> Option<usize> {
        let keys = (self.layers as usize).checked_mul(self.experts as usize)?;
        (self.layers as usize <= MAX_LAYERS
            && self.slot_bytes(0) != 0
            && keys != 0
            && self.minimum_slots != 0)
            .then_some(keys)
    }
    /// C7's slot count for this room, bounded by the Image's miss set and tables.
    pub fn slots_at(&self, room: u64) -> u32 {
        self.keys().map_or(0, |_| pool_slots(self, room) as u32)
    }
}

struct Tables {
    key_offset: usize,
    clock_offset: usize,
    usage_offset: usize,
    bytes: usize,
}
impl Tables {
    fn new(keys: usize) -> Option<Self> {
        let map_bytes = keys.checked_mul(core::mem::size_of::<u32>())?;
        let alignment = core::mem::align_of::<usize>();
        let key_offset = map_bytes.checked_next_multiple_of(alignment)?;
        let clock_offset =
            key_offset.checked_add(MAX_POOL.checked_mul(core::mem::size_of::<usize>())?)?;
        let usage_offset = clock_offset.checked_add(MAX_POOL)?.checked_add(3)? & !3;
        let bytes = usage_offset
            .checked_add(keys.checked_mul(core::mem::size_of::<f32>())?)?
            .checked_add(4095)?
            & !4095;
        Some(Self {
            key_offset,
            clock_offset,
            usage_offset,
            bytes,
        })
    }
}

impl crate::model::experts::ExpertRequirements {
    /// C7's chosen shape, retaining every existing Object on attach or wake.
    pub fn new(staging: u32, sizing: &Sizing, room: u64, held: Option<&RamTier>) -> crate::Result<Self> {
        use crate::{model::experts::{Backing, POOL_BACKINGS}, resources::Tier};
        let layout = Tables::new(sizing.keys().ok_or(crate::Error::Invalid)?).ok_or(crate::Error::Capacity)?;
        let slots = sizing.slots_at(room).max(held.map_or(0, RamTier::slots));
        let count = (slots as usize).div_ceil(POOL_CHUNK);
        let mut backings = [Backing { tier: Tier::Ram, bytes: 0, alignment: 2 << 20, object: None }; POOL_BACKINGS];
        for (index, backing) in backings[..=count].iter_mut().enumerate() {
            if index == count {
                backing.bytes = layout.bytes as u64;
                backing.alignment = 4096;
            } else {
                let n = (slots as usize - index * POOL_CHUNK).min(POOL_CHUNK);
                backing.bytes = sizing.lay_out(index * POOL_CHUNK, &mut [0; POOL_CHUNK][..n]);
            }
            if let Some((object, bytes)) = held.and_then(|tier| tier.chunk(if index == count { POOL_CHUNKS } else { index })) {
                backing.object = Some(object);
                backing.bytes = bytes;
            }
        }
        Ok(Self { staging, sizing: *sizing, slots, backings, len: count + 1 })
    }
}

/// The RAM tier: the pool, the slot tables and the policy that picks a
/// victim. Interior mutability throughout, because the walk, the owner's
/// fill pass and the CPU helpers all run on different cores.
pub struct RamTier {
    pool: UnsafeCell<[Option<MemoryRegion<CoherentRam>>; POOL_CHUNKS]>,
    sizing: Cell<Sizing>,
    /// Each slot's byte offset in its chunk.
    offsets: UnsafeCell<[u64; MAX_POOL]>,
    pool_slots: Cell<u32>,
    /// `map`, `keys` and `clock`, in the tables backing C7 granted.
    tables: UnsafeCell<Option<MemoryRegion<CoherentRam>>>,
    hand: Cell<u32>,
    held: Cell<u64>,
    /// Whether a victim is taken in cursor order over the clock instead of by
    /// the random draw: the `lru` policy the two-model scene posts. The draw
    /// is the default because a sweep longer than the pool keeps nothing
    /// either way, and a random sample beats a scan's empty set there.
    lru: Cell<bool>,
    evictions: Cell<u64>,
    /// Each pool chunk's GPU address once the activation mapped it (0: none).
    gpu: [AtomicU64; POOL_CHUNKS],
    sources: UnsafeCell<[u8; JOIN_BITS]>,
}

impl RamTier {
    pub const fn new() -> Self {
        Self {
            pool: UnsafeCell::new([const { None }; POOL_CHUNKS]),
            sizing: Cell::new(Sizing::NONE),
            offsets: UnsafeCell::new([0; MAX_POOL]),
            pool_slots: Cell::new(0),
            tables: UnsafeCell::new(None),
            hand: Cell::new(0),
            lru: Cell::new(false),
            evictions: Cell::new(0),
            held: Cell::new(0),
            gpu: [const { AtomicU64::new(0) }; POOL_CHUNKS],
            sources: UnsafeCell::new([0; JOIN_BITS]),
        }
    }
    /// Return the Expert tier's own RAM after all model readers and held
    /// slots drained. Given staging ranges are borrowed, never freed here.
    /// # Safety
    /// The Instance stopped its CPU workers and fenced its last GPU Step.
    pub unsafe fn retire(&self) -> crate::Result<()> {
        if self
            .tier()
            .is_some_and(|(_, _, clock)| clock.iter().any(|state| *state & CLASS == 2))
        {
            return Err(crate::Error::State);
        }
        for chunk in (&mut *self.pool.get())
            .iter_mut()
            .chain(core::iter::once(&mut *self.tables.get()))
        {
            MemoryRegion::retire_slot(chunk)?;
        }
        (*self.sources.get()).fill(0);
        self.pool_slots.set(0);
        self.sizing.set(Sizing::NONE);
        self.hand.set(0);
        self.held.set(0);
        self.evictions.set(0);
        Ok(())
    }
    pub fn ready(&self) -> bool {
        unsafe { (*self.pool.get())[0].is_some() }
    }
    /// The slots the pool names in its tables: the last claimed slot plus
    /// one, chunk rounded. This is the clock's addressable span and can be
    /// larger than what adoption holds — for the held count, read the
    /// chunk extents (`chunk`), or publish with `Sizing::slots_at`.
    pub fn slots(&self) -> u32 {
        self.pool_slots.get()
    }
    pub fn slot_offset(&self, slot: u32) -> u64 {
        unsafe { (*self.offsets.get())[slot as usize] }
    }
    pub fn slot_bytes(&self, slot: u32) -> u64 {
        self.sizing.get().slot_bytes(slot as usize)
    }
    pub fn experts(&self) -> u32 {
        self.sizing.get().experts
    }
    pub fn held(&self) -> u64 {
        self.held.get()
    }
    /// Consume exactly the chunks and tables C7 reserved. Missing grants never
    /// allocate another pool or choose a second capacity.
    /// # Safety
    /// Exclusive activation owner before workers run; granted pins transfer here.
    pub unsafe fn adopt(
        &self,
        grant: &crate::model::experts::ExpertRequirements,
        granted: &mut [Option<MemoryRegion<CoherentRam>>],
    ) -> Option<u32> {
        let layout = Tables::new(grant.sizing.keys()?)?;
        let tables = granted.get_mut(grant.len - 1)?.take()?;
        core::ptr::write_bytes(tables.pointer(), 0, layout.bytes);
        self.sizing.set(grant.sizing);
        *self.tables.get() = Some(tables);
        let have = self.grow(grant, granted);
        if have < grant.slots {
            let _ = self.retire();
            return None;
        }
        Some(self.slots())
    }
    /// Attach C7's newly granted suffix between Steps. Detached chunks retain
    /// their pins until their mappings fence and cannot be replaced here.
    /// # Safety
    /// Exclusive owner at a Step boundary, with no readers of these tables.
    pub unsafe fn grow(
        &self,
        grant: &crate::model::experts::ExpertRequirements,
        granted: &mut [Option<MemoryRegion<CoherentRam>>],
    ) -> u32 {
        let have = self.pool_slots.get() as usize;
        let first = have.div_ceil(POOL_CHUNK);
        let chunks = &mut *self.pool.get();
        if chunks[first..].iter().any(Option::is_some) { return 0; }
        let mut added = 0;
        for index in first..(grant.slots as usize).div_ceil(POOL_CHUNK) {
            let Some(buffer) = granted[index].take() else { break };
            let start = index * POOL_CHUNK;
            let slots = (grant.slots as usize - start).min(POOL_CHUNK);
            grant.sizing.lay_out(start, &mut (&mut *self.offsets.get())[start..start + slots]);
            chunks[index] = Some(buffer);
            if let Some((_, _, clock)) = self.tier() {
                clock[start..start + slots].fill(0);
                clock[start + slots..start + POOL_CHUNK].fill(3);
            }
            added += slots;
            self.pool_slots.set((start + POOL_CHUNK) as u32);
        }
        added as u32
    }
    /// Leading chunks retained within C7's room, never below the Image's miss
    /// set or a chunk a reader holds. `None` means nothing to give back.
    pub fn surplus(&self, room: u64) -> Option<usize> {
        let sizing = self.sizing.get();
        if !self.ready() {
            return None;
        }
        let (_, _, clock) = self.tier()?;
        let chunks = unsafe { &*self.pool.get() };
        let attached = (self.pool_slots.get() as usize).div_ceil(POOL_CHUNK);
        let mut slots = [0usize; POOL_CHUNKS];
        let mut busy = 0usize;
        for (index, chunk) in chunks.iter().enumerate().take(attached) {
            let Some(_) = chunk else {
                break;
            };
            let states = &clock[index * POOL_CHUNK..(index + 1) * POOL_CHUNK];
            slots[index] = states.iter().filter(|&&state| state != 3).count();
            if states
                .iter()
                .any(|&state| state & CLASS == 2 || state & KEPT != 0)
            {
                busy = index + 1;
            }
        }
        let minimum = sizing.minimum_slots as usize;
        let target = sizing.slots_at(room) as usize;
        let present = slots.iter().take_while(|&&n| n != 0).count();
        let keep = kept_chunks(&slots[..present], target, minimum, busy);
        (keep < present).then_some(keep)
    }
    /// Stop naming chunks `keep..`: their keys leave the tables, their slots
    /// become unavailable, and the GPU mapping addresses are cleared, so
    /// no Step compiled from here on reads them. Returns false, detaching
    /// nothing, when a reader holds a slot there.
    ///
    /// # Safety
    /// Owner core with no Step of this Instance in flight: nothing reads the
    /// pool while this runs, as for `grow`.
    pub unsafe fn detach(&self, keep: usize) -> bool {
        let have = self.pool_slots.get() as usize;
        let first = keep.saturating_mul(POOL_CHUNK);
        if keep == 0 || first >= have {
            return false;
        }
        let Some((map, keys, clock)) = self.tier() else {
            return false;
        };
        if clock[first..have]
            .iter()
            .any(|&state| state & CLASS == 2 || state & KEPT != 0)
        {
            return false;
        }
        for slot in first..have {
            if keys[slot] != 0 {
                if let Some(held) = map.get_mut(keys[slot] - 1) {
                    *held = 0;
                }
                keys[slot] = 0;
            }
            clock[slot] = 3;
        }
        for address in &self.gpu[keep..] {
            address.store(0, Ordering::Release);
        }
        self.pool_slots.set(first as u32);
        true
    }
    /// Free detached chunk `index`'s RAM; a chunk the tier still names is
    /// refused.
    ///
    /// # Safety
    /// Its GPU mapping, if it had one, was retired and fenced (`shrink_step`).
    pub unsafe fn give_back(&self, index: usize) -> crate::Result<()> {
        Ok(MemoryRegion::retire_slot(&mut (&mut *self.pool.get())[index])?)
    }
    /// The CPU alias of an active slot in its original allocator region.
    /// Detach hides slots immediately, before their mappings and RAM retire.
    /// Accepted readers retain the pool unchanged until their Step drains.
    pub fn slot_address(&self, slot: u32) -> Option<*mut u8> {
        let (chunk, offset) = self.slot_buffer(slot)?;
        Some(unsafe { chunk.pointer().add(offset as usize) })
    }
    /// Retained DMA backing and payload offset for an active slot.
    pub fn slot_buffer(&self, slot: u32) -> Option<(&MemoryRegion<CoherentRam>, u64)> {
        if slot >= self.pool_slots.get() { return None; }
        let chunk = unsafe { &*self.pool.get() }[slot as usize / POOL_CHUNK].as_ref()?;
        Some((chunk, self.slot_offset(slot)))
    }
    /// The tier's tables: the slot (+ 1) each key is in, the key (+ 1) each
    /// slot holds, and each slot's clock state.
    #[allow(clippy::mut_from_ref)]
    pub fn tier(&self) -> Option<(&mut [u32], &mut [usize], &mut [u8])> {
        let base = unsafe { (*self.tables.get()).as_ref()? }.pointer();
        let keys = self.sizing.get().keys()?;
        let layout = Tables::new(keys)?;
        unsafe {
            Some((
                core::slice::from_raw_parts_mut(base.cast::<u32>(), keys),
                core::slice::from_raw_parts_mut(
                    base.add(layout.key_offset).cast::<usize>(),
                    MAX_POOL,
                ),
                core::slice::from_raw_parts_mut(base.add(layout.clock_offset), MAX_POOL),
            ))
        }
    }
    /// A slot to take for a blob the tier does not hold: one drawn at
    /// random, skipping slots the request being served pins or has just
    /// referenced.
    ///
    /// Every policy that scans slots in order is FIFO over the walk's
    /// cyclic scan, and FIFO over a cycle longer than the pool keeps
    /// *nothing*: each slot is evicted just before its key comes round
    /// again. Measured on the three-model scene (0.6B and 8B resident):
    /// `held=0` in all 34 Rounds from a 512-slot tier against ~6,300
    /// distinct keys a Round (boot-1795022692333625774), and only 112 hits
    /// from the same tier once the sweep merely started elsewhere
    /// (boot-1795029701283042523). A random slot keeps a random sample of
    /// the working set instead, which is the best a pool of 1.3 GB can do
    /// for 15.6 GB of keys.
    /// Select the eviction order: `true` takes the coldest slot in cursor
    /// order (the `lru` policy), `false` the random draw.
    /// Pool chunk `index`'s Object and bytes, for the activation to map
    /// for the GPU in place (the walk's PCIe share reads missed Experts
    /// there); `None` past the last chunk.
    pub fn chunk(&self, index: usize) -> Option<(crate::memory::ObjectId, u64)> {
        if index == POOL_CHUNKS {
            let tables = unsafe { (*self.tables.get()).as_ref() }?;
            return Some((tables.object(), tables.bytes()));
        }
        let chunks = unsafe { &*self.pool.get() };
        chunks
            .get(index)?
            .as_ref()
            .map(|buffer| (buffer.object(), buffer.bytes()))
    }
    /// Publish a chunk's GPU address after its mapping fence; clear it before
    /// unmapping. The owner retains the mapped chunk until Step readers drain.
    pub fn set_gpu(&self, index: usize, va: u64) {
        if let Some(chunk) = self.gpu.get(index) {
            chunk.store(va, Ordering::Release);
            if let Some((_, keys, clock)) = self.tier() {
                for slot in index * POOL_CHUNK..((index + 1) * POOL_CHUNK).min(self.slots() as usize) {
                    self.publish_source(keys[slot], clock[slot] & KEPT != 0 && va != 0);
                }
            }
        }
    }
    /// Chunk `index`'s GPU address, 0 before its map fenced.
    pub fn gpu(&self, index: usize) -> u64 {
        self.gpu.get(index).map_or(0, |chunk| chunk.load(Ordering::Acquire))
    }
    /// The GPU address of (`layer`, `expert`)'s blob when the GPU may read
    /// it in place. Strata's share over PCIe and its adaptive fetch take
    /// only a blob its source pinned (`d.src->pinned(layer, e)`,
    /// `expert_source.cpp`): only a blob the tier keeps (`RamTier::kept`,
    /// the profile's ranked set) in a chunk the activation mapped. A slot
    /// the clock can hand to another key is the CPU's: its blob can be
    /// replaced by a later read while a GPU reader still names its address.
    pub fn kept_gpu(&self, layer: u32, expert: u32) -> Option<(u64, u64)> {
        let slot = self.slot_of(layer, expert)?;
        if !self.kept(slot) {
            return None;
        }
        let base = self.gpu(slot as usize / POOL_CHUNK);
        (base != 0).then(|| (base + self.slot_offset(slot), self.slot_bytes(slot)))
    }
    /// The slot that holds (`layer`, `expert`)'s blob now, with no read and
    /// no claim; `None` when the pool does not hold it. The walk reads it
    /// between its own fill requests, when no assignment runs.
    pub fn slot_of(&self, layer: u32, expert: u32) -> Option<u32> {
        let (map, _, _) = self.tier()?;
        let key = (layer as usize)
            .checked_mul(self.experts() as usize)?
            .checked_add(expert as usize)?;
        let held = *map.get(key)?;
        (held != 0).then(|| held - 1)
    }
    /// Retain an already landed profile-selected blob. The existing fill
    /// release must have completed; this metadata call supplies no I/O fence.
    pub fn keep(&self, slot: u32) {
        let (_, keys, clock) = self.tier().unwrap();
        clock[slot as usize] |= KEPT;
        self.publish_source(keys[slot as usize], self.gpu(slot as usize / POOL_CHUNK) != 0);
    }
    /// Owner-published source eligibility; readers retain it through their Step.
    pub fn sources(&self) -> &[u8; JOIN_BITS] { unsafe { &*self.sources.get() } }
    fn publish_source(&self, key: usize, held: bool) {
        if let Some(key) = key.checked_sub(1) {
            let experts = self.experts() as usize;
            unsafe { Join::set_fact(&mut *self.sources.get(), (key / experts) as u32, (key % experts) as u32, held); }
        }
    }
    pub fn kept(&self, slot: u32) -> bool {
        slot < self.pool_slots.get()
            && self
                .tier()
                .is_some_and(|(_, _, c)| c[slot as usize] & KEPT != 0)
    }
    /// The adaptive tier's decayed routing counts, one a (layer, Expert)
    /// key, zero at adoption (`docs/algorithms.md` F2).
    #[allow(clippy::mut_from_ref)]
    pub fn usage(&self) -> Option<&mut [f32]> {
        let base = unsafe { (*self.tables.get()).as_ref()? }.pointer();
        let keys = self.sizing.get().keys()?;
        let layout = Tables::new(keys)?;
        Some(unsafe {
            core::slice::from_raw_parts_mut(
                base.add(layout.usage_offset).cast::<f32>(),
                keys,
            )
        })
    }
    pub fn set_lru(&self, lru: bool) {
        self.lru.set(lru);
    }
    /// Actual occupied keys replaced, not cold slot allocations or hits.
    pub fn evictions(&self) -> u64 {
        self.evictions.get()
    }
    /// The slot is the class `want` and holds `bytes`.
    fn takes(&self, clock: &[u8], at: usize, want: u8, bytes: u64) -> bool {
        clock[at] == want && self.sizing.get().slot_bytes(at) >= bytes
    }
    pub fn victim(&self, clock: &mut [u8], bytes: u64) -> Option<u32> {
        let slots = self.pool_slots.get();
        if slots == 0 {
            return None;
        }
        // Draw from unused(0), then previously released(1) slots. A current
        // assignment's pins(2) remain excluded. Measured on the window path
        // (bench-flash-sharegpt-1client-...2921 through ...89712): a round
        // touches ~980 distinct keys against 1,024 slots, and a draw that
        // did not separate the classes evicted the just-used ones, leaving
        // `held` at ~166 a round — within-round duplicates only — and
        // re-reading ~2,900 parts from the disk every round. Adjacent rows
        // of one prompt share most of their experts, so the round the tier
        // just served is the one worth keeping.
        let mut h = self.hand.get();
        let draws = if self.lru.get() { 0 } else { 2 * slots + 1 };
        for want in 0..2u8 {
            for _ in 0..draws {
                // xorshift32: no allocator, one multiply-free step.
                h ^= h << 13;
                h ^= h >> 17;
                h ^= h << 5;
                let at = h % slots;
                if self.takes(clock, at as usize, want, bytes) {
                    self.hand.set(h);
                    clock[at as usize] = 0;
                    return Some(at);
                }
            }
        }
        // The `lru` policy takes the coldest slot in cursor order: unused,
        // then released. A bounded random draw can miss the last available
        // slot, especially in a partially allocated chunk whose suffix is
        // unavailable(3); this scan finds a remaining unpinned slot before
        // exhaustion is reported. Class 2 is pinned by the current
        // assignment and is never a replacement destination.
        for want in 0..2u8 {
            for offset in 0..slots {
                let at = (h.wrapping_add(offset) % slots) as usize;
                if self.takes(clock, at, want, bytes) {
                    self.hand.set(at as u32 + 1);
                    clock[at] = 0;
                    return Some(at as u32);
                }
            }
        }
        self.hand.set(h);
        None
    }
    /// Seed the draw: a request's own number, so no two requests walk the
    /// same slot order.
    pub fn reshuffle(&self, request: u32) {
        self.hand.set(request.wrapping_mul(2_654_435_761) | 1);
    }
    /// Slots a request may take right now, reading only the clock: unused
    /// and released slots, never one a profile keeps or another assignment
    /// pins, and never the class-3 tail of the last chunk (a slot no chunk
    /// allocates). At most `slots` and at most the held extents' sum.
    /// C6 publishes this per Step; C7 holds the granted capacity and never
    /// infers current free from it.
    pub fn available(&self) -> u32 {
        match self.tier() {
            Some((_, _, clock)) => clock[..self.pool_slots.get() as usize]
                .iter()
                .filter(|&&state| state & KEPT == 0 && state & CLASS < 2)
                .count() as u32,
            None => 0,
        }
    }
    /// Largest ordered prefix of distinct Experts held without replacing a
    /// profile-kept blob or another assignment's live pin. This reads only
    /// metadata; assign() still claims the slots and provides no I/O fence.
    pub fn claimable_prefix(&self, layer: u32, entries: &[u32]) -> Result<usize, crate::Error> {
        let (map, _, clock) = self.tier().ok_or(crate::Error::State)?;
        let mut room = self.available() as usize;
        for (at, &expert) in entries.iter().enumerate() {
            let slot = map[layer as usize * self.experts() as usize + expert as usize];
            let kept = slot != 0 && clock[slot as usize - 1] & KEPT != 0;
            if !kept && room == 0 {
                return Ok(at);
            }
            room -= usize::from(!kept);
        }
        Ok(entries.len())
    }
    /// Give each global Expert key its slot: the one holding its blob already,
    /// or one the clock frees, needing a read. `entries` are keys of the form
    /// `layer * experts + expert`; `slots` retains their assigned slots.
    /// The caller publishes completion after assignment and payload fences.
    /// Returns, into `need`, the entry indexes that need a read and how many.
    pub fn assign(
        &self,
        entries: impl Iterator<Item = u32>,
        slots: &[AtomicU32],
        need: &mut [usize],
    ) -> Result<usize, crate::Error> {
        let (map, keys, clock) = self.tier().ok_or(crate::Error::State)?;
        let experts = self.experts() as usize;
        let mut needed = 0usize;
        for (k, key) in entries.enumerate() {
            let key = key as usize;
            let slot = if map[key] != 0 {
                self.held.set(self.held.get() + 1);
                map[key] - 1
            } else {
                let slot = (needed < need.len())
                    .then(|| self.victim(clock, self.sizing.get().blob((key / experts) as u32)))
                    .flatten();
                let Some(slot) = slot else {
                    self.release(&slots[..k], &need[..needed], true);
                    return Err(crate::Error::Capacity);
                };
                let old = keys[slot as usize];
                if old != 0 {
                    self.evictions.set(self.evictions.get().saturating_add(1));
                    map[old - 1] = 0;
                }
                keys[slot as usize] = key + 1;
                map[key] = slot + 1;
                need[needed] = k;
                needed += 1;
                slot
            };
            clock[slot as usize] = (clock[slot as usize] & KEPT) | 2;
            slots[k].store(slot, Ordering::Relaxed);
        }
        Ok(needed)
    }
    /// The request is served: its slots stay as referenced, or, after a
    /// failed read, the slots it was reading hold nothing.
    pub fn release(&self, slots: &[AtomicU32], need: &[usize], failed: bool) {
        let Some((map, keys, clock)) = self.tier() else {
            return;
        };
        for slot in slots {
            let slot = slot.load(Ordering::Relaxed) as usize;
            if slot < MAX_POOL {
                clock[slot] = (clock[slot] & KEPT) | 1;
            }
        }
        if failed {
            for &k in need {
                let slot = slots.get(k).map_or(0, |slot| slot.load(Ordering::Relaxed)) as usize;
                if slot < MAX_POOL && keys[slot] != 0 {
                    clock[slot] = 0;
                    self.publish_source(keys[slot], false);
                    map[keys[slot] - 1] = 0;
                    keys[slot] = 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::objects;

    unsafe fn grant(sizing: Sizing, room: u64) -> (crate::model::experts::ExpertRequirements, [Option<MemoryRegion<CoherentRam>>; POOL_CHUNKS + 1]) {
        let grant = crate::model::experts::ExpertRequirements::new(0, &sizing, room, None).unwrap();
        let mut pins = [const { None }; POOL_CHUNKS + 1];
        for (pin, backing) in pins.iter_mut().zip(grant.backings()) {
            *pin = MemoryRegion::allocate(crate::memory::Kind::Expert, backing.bytes, backing.alignment).ok();
        }
        (grant, pins)
    }

    #[test]
    fn image_grid_and_miss_capacity_size_the_actual_ram_tier() {
        let _pool = objects::HostPool::new(8 << 20);
        unsafe {
            let tier = RamTier::new();
            let free = objects::free_bytes();
            // A minimum larger than available RAM cannot leak unpublished pins.
            let sizing = Sizing {
                blobs: [4096; MAX_LAYERS],
                layers: 64,
                experts: 512,
                minimum_slots: 4096,
            };
            let (missing, mut pins) = grant(sizing, 0);
            assert_eq!(tier.adopt(&missing, &mut pins), None);
            for pin in &mut pins { MemoryRegion::retire_slot(pin).unwrap(); }
            assert_eq!(objects::free_bytes(), free);
            assert!(tier.slot_address(0).is_none());
            let (admitted, mut pins) = grant(Sizing { minimum_slots: 3, ..sizing }, 0);
            assert_eq!(tier.adopt(&admitted, &mut pins), Some(POOL_CHUNK as u32));
            tier.reshuffle(1);
            // A refused source claim cannot retain unpublished assignment pins.
            let refused = [500, 501, 502, 503];
            assert_eq!(
                tier.assign(refused.into_iter().map(|expert| 63 * 512 + expert), &[const { AtomicU32::new(0) }; 4], &mut [0; 4]),
                Err(crate::Error::Capacity)
            );
            assert_eq!(tier.available(), 3, "refused claims must release their pins");
            assert!(refused.iter().all(|&expert| tier.slot_of(63, expert).is_none()));
            assert_eq!(tier.claimable_prefix(63, &refused), Ok(3));
            let slots = [AtomicU32::new(0)];
            let mut need = [0];
            assert_eq!(tier.assign([511].into_iter().map(|expert| 63 * 512 + expert), &slots, &mut need), Ok(1));
            let hot = slots[0].load(Ordering::Relaxed);
            tier.release(&slots, &need, false);
            tier.keep(hot);
            assert!(tier.kept(hot));
            assert_eq!(tier.assign([511].into_iter().map(|expert| 63 * 512 + expert), &slots, &mut need), Ok(0));
            assert_eq!(
                tier.retire(),
                Err(crate::Error::State),
                "a kept blob's current reader still pins it"
            );
            tier.release(&slots, &[], false);
            assert_eq!(tier.claimable_prefix(63, &[511, 510, 509, 508]), Ok(3));
            for expert in [510, 509] {
                assert_eq!(tier.assign([expert].into_iter().map(|expert| 63 * 512 + expert), &slots, &mut need), Ok(1));
                tier.release(&slots, &need, false);
            }
            tier.set_lru(true);
            assert_eq!(tier.assign([508].into_iter().map(|expert| 63 * 512 + expert), &slots, &mut need), Ok(1));
            assert_eq!(tier.evictions(), 1);
            tier.release(&slots, &need, false);
            for lru in [false, true] {
                tier.set_lru(lru);
                for expert in 480..508 {
                    assert_eq!(tier.assign([expert].into_iter().map(|expert| 63 * 512 + expert), &slots, &mut need), Ok(1));
                    // A failed transient read cannot evict the kept blob.
                    tier.release(&slots, &need, expert % 2 == 0);
                    assert_eq!(tier.slot_of(63, 511), Some(hot));
                    assert!(tier.kept(hot));
                }
                assert_eq!(tier.assign([511].into_iter().map(|expert| 63 * 512 + expert), &slots, &mut need), Ok(0));
                tier.release(&slots, &[], false);
            }
            tier.retire().unwrap();
            assert_eq!(objects::free_bytes(), free);
            // A prompt can miss all 512 Experts. In particular entry 511
            // must identify its own slot on failure, without u8 truncation.
            let (admitted, mut pins) = grant(Sizing { minimum_slots: 512, ..sizing }, 0);
            assert!(tier.adopt(&admitted, &mut pins).unwrap() >= 512);
            let entries = core::array::from_fn::<_, 512, _>(|i| i as u32);
            let slots = [const { AtomicU32::new(0) }; 512];
            let mut need = [0usize; 512];
            assert_eq!(tier.assign(entries.into_iter().map(|expert| 63 * 512 + expert), &slots, &mut need), Ok(512));
            assert_eq!(need[255], 255);
            assert_eq!(need[256], 256);
            assert_eq!(need[511], 511);
            assert_eq!(tier.retire(), Err(crate::Error::State));
            tier.release(&slots, &need, true);
            assert!(entries.iter().all(|&e| tier.slot_of(63, e).is_none()));
            tier.retire().unwrap();
            assert_eq!(objects::free_bytes(), free);
        }
    }
    #[test]
    fn slots_follow_the_layers_blob_sizes_and_hold_more_than_the_largest_stride() {
        let mut blobs = [0u32; MAX_LAYERS];
        blobs[..4].copy_from_slice(&[4096, 8192, 12288, 16384]);
        let sizing = Sizing { blobs, layers: 4, experts: 8, minimum_slots: 4 };
        let room = 40 * 16384;
        assert_eq!(sizing.slots_at(room), 4 + (room - 4 * 20480) as u32 / 57344 * 4);
        assert!(sizing.slots_at(room) > (room / 16384) as u32);
        let _pool = objects::HostPool::new(POOL_RESERVE as usize + room as usize);
        unsafe {
            let tier = RamTier::new();
            let (admitted, mut pins) = grant(sizing, room);
            tier.adopt(&admitted, &mut pins).unwrap();
            // The floor is the largest blob; then the layers' sizes in turn.
            let sizes: std::vec::Vec<u64> = (0..8).map(|slot| tier.slot_bytes(slot)).collect();
            assert_eq!(sizes, [16384, 16384, 16384, 16384, 4096, 8192, 12288, 16384]);
            assert_eq!(tier.slot_offset(5), 512 + 20480 * 4 + 8192);
            assert_eq!(tier.slot_address(5).unwrap() as u64 - tier.slot_address(0).unwrap() as u64, 20480 * 4 + 8192);
            tier.reshuffle(1);
            // A layer-3 blob only ever takes a slot of 16 KiB.
            let (slots, mut need) = ([AtomicU32::new(0)], [0; 1]);
            for expert in 0..8 {
                assert_eq!(tier.assign([expert].into_iter().map(|expert| 3 * 8 + expert), &slots, &mut need), Ok(1));
                assert!(tier.slot_bytes(slots[0].load(Ordering::Relaxed)) >= 16384);
                tier.release(&slots, &need, false);
            }
            tier.retire().unwrap();
        }
    }
    #[test]
    fn grants_shrink_and_grow_keep_the_original_pool_ownership() {
        let _pool = objects::HostPool::new(16 << 20);
        unsafe {
            objects::with_memory(|m| m.act_for(7));
            let free = objects::free_bytes();
            let borrowed = MemoryRegion::allocate(crate::memory::Kind::Expert, 4096, 4096).unwrap();
            let borrowed_id = borrowed.object();
            let tier = RamTier::new();
            let sizing = Sizing {
                blobs: [4096; MAX_LAYERS], layers: 4, experts: 512,
                minimum_slots: 2 * POOL_CHUNK as u32 + 17,
            };
            let (admitted, mut grants) = grant(sizing, 0);
            let grant_id = grants[1].as_ref().unwrap().object();
            let tables_id = grants[admitted.len - 1].as_ref().unwrap().object();
            let charged = objects::free_bytes();
            tier.adopt(&admitted, &mut grants).unwrap();
            assert_eq!(objects::free_bytes(), charged);
            assert_eq!(tier.chunk(POOL_CHUNKS).unwrap().0, tables_id);
            let retained = crate::model::experts::ExpertRequirements::new(0, &sizing, 0, Some(&tier)).unwrap();
            assert!(retained.backings().iter().all(|b| b.object.is_some()));
            assert_eq!(retained.backings()[2].bytes, tier.chunk(2).unwrap().1);
            assert!(grants.iter().all(Option::is_none));
            assert_eq!(tier.chunk(1).unwrap().0, grant_id);
            assert_eq!(tier.available(), 2 * POOL_CHUNK as u32 + 17);
            assert_eq!(objects::with_memory(|m| m.owner(grant_id)), Ok(7));
            let (chunk, bytes) = tier.chunk(1).unwrap();
            let va = 0x7f00_0000_0000;
            objects::with_memory(|m| m.note_mapped(chunk)).unwrap();
            tier.set_gpu(1, va);
            tier.sizing.set(Sizing { minimum_slots: 1, ..tier.sizing.get() });
            tier.tier().unwrap().2[2 * POOL_CHUNK] = 2;
            assert_eq!(tier.surplus(0), None);
            assert!(!tier.detach(1));
            tier.tier().unwrap().2[2 * POOL_CHUNK] = 0;
            assert_eq!(tier.surplus(0), Some(1));
            assert_eq!(shrink_step(1, false, 2, 3), Shrink::Detach);
            assert!(tier.detach(1));
            assert!(tier.slot_address(POOL_CHUNK as u32).is_none());
            assert!(tier.chunk(1).is_some(), "detached RAM waits for its mapping fence");
            assert_eq!(tier.gpu(1), 0);
            assert_eq!(tier.grow(&admitted, &mut grants), 0);
            assert_eq!(shrink_step(1, true, 2, 3), Shrink::Unmap(1));
            assert_eq!(tier.chunk(1).unwrap().0, chunk);
            objects::with_memory(|m| m.note_unmapped(chunk, 0, va));
            assert_eq!(shrink_step(1, true, 1, 3), Shrink::Free(2));
            tier.give_back(2).unwrap();
            tier.give_back(1).unwrap();
            assert_eq!(shrink_step(1, true, 1, 1), Shrink::Done);
            tier.sizing.set(Sizing { minimum_slots: POOL_CHUNK as u32 + 17, ..tier.sizing.get() });
            let (expanded, mut grants) = grant(tier.sizing.get(), 0);
            grants[0].take().unwrap().retire().ok().unwrap();
            grants[expanded.len - 1].take().unwrap().retire().ok().unwrap();
            assert_eq!(tier.grow(&expanded, &mut grants), 17);
            assert_eq!(tier.available(), POOL_CHUNK as u32 + 17);
            assert!(tier.tier().unwrap().2[POOL_CHUNK + 17..2 * POOL_CHUNK]
                .iter().all(|&state| state == 3));
            tier.retire().unwrap();
            assert!(objects::with_memory(|m| m.get(grant_id)).is_err());
            assert!(objects::with_memory(|m| m.get(borrowed_id)).is_ok());
            borrowed.retire().ok().unwrap();
            assert_eq!(objects::free_bytes(), free);
        }
    }
    #[test]
    fn slot_offsets_preserve_the_part_of_a_chunk_above_four_gib() {
        let sizing = Sizing { blobs: [32 << 20; MAX_LAYERS], layers: 1, experts: 256, minimum_slots: 1 };
        let mut offsets = [0; POOL_CHUNK];
        let bytes = sizing.lay_out(0, &mut offsets);
        assert_eq!(bytes, (8u64 << 30) + POOL_CHUNK as u64 * 4096);
        assert_eq!(offsets[128], (4u64 << 30) + 128 * 4096 + 512);
        assert_eq!(offsets[255] + sizing.slot_bytes(255) + 3584, bytes);
    }
}
