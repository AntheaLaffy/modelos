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
//! The walk keeps the request channel (`Fills`) and the pool chunks' GPU
//! addresses, because its kernels read them; this tier owns the chunks'
//! RAM, the tables, and which slot a key is in.
mod migration;
#[cfg(feature = "kernel")]
mod placement;
mod prefix;
pub mod resident;
pub mod seed;
pub use migration::Migration;
#[cfg(feature = "kernel")]
pub(crate) use placement::{bank_groups, holds_all, place_in_share, share_room, within_room};
#[cfg(feature = "kernel")]
pub(crate) use prefix::CopyEngine;
pub(crate) use prefix::{Medium, Store};

use crate::platform::objects::{self, RamBuffer};
use core::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{AtomicU64, Ordering},
};
/// The RAM a pool of `owner` holding `pool` bytes may hold in all, by the
/// one ledger's rule for every RAM cache (`ObjectMemory::cache_room`, which
/// a prefix store sizes by too): the free RAM and the pool, less the tier's
/// own reserve and every wake's hold, within `owner`'s RAM share.
///
/// # Safety
/// The owner core, as every `objects::with_memory` call.
unsafe fn ram_room(owner: u64, pool: u64) -> u64 {
    objects::with_memory(|m| m.cache_room(owner, POOL_RESERVE, pool))
}

/// Slots per chunk and total charged address-table capacity. Given chunks
/// can join the free suffix; owned RAM uses the same capacity and reserve.
pub const POOL_CHUNK: usize = 256;
pub const POOL_CHUNKS: usize = 64;
pub const MAX_POOL: usize = POOL_CHUNK * POOL_CHUNKS;
/// RAM the tier leaves free for the other Instances' activations.
///
/// 1 GiB, not 2: on a Flash-only measurement the guest's free RAM is
/// 2.148 GB, so a 2 GiB reserve left `(free - reserve) / stride` = **0
/// slots** and every tier was at its `minimum` (0x100-0x400) whatever the
/// RAM would allow. At 1 GiB the same measurement yields 403 slots besides
/// the minimum, and the fill each round pays for comes from that.
pub const POOL_RESERVE: u64 = 1 << 30;
/// The slots a pool takes from `room` (`ram_room`: the free RAM less the
/// tier's own reserve and the RAM held back for other Images' wakes, within
/// its Instance's RAM share), never below the Image's maximum miss set and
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
/// The stride every pool Object is allocated at: the largest blob rounded
/// up to a 4 KiB sector, as `adopt`, `grow`, `slots_at` and `chunks_at`
/// all use it. `None` when the rounding overflows.
fn sector_stride(stride: u64) -> Option<u64> {
    stride.checked_add(4095).map(|n| n & !4095)
}
fn pool_slots(room: u64, stride: u64, minimum: usize) -> usize {
    ((room / stride) as usize).max(minimum).min(MAX_POOL)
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

/// What a model's tier is sized from: its largest Expert blob, sector
/// rounded, and the (layer, Expert) grid its keys are named in.
#[derive(Clone, Copy)]
pub struct Sizing {
    pub stride: u64,
    pub layers: u32,
    pub experts: u32,
    /// Image plan's maximum simultaneous miss set (plan.cap).
    pub minimum_slots: u32,
}
impl Sizing {
    /// The key, clock and usage tables the pool names its slots in.
    fn tables(&self) -> crate::Result<u64> {
        let keys = (self.layers as usize)
            .checked_mul(self.experts as usize)
            .ok_or(crate::Error::Capacity)?;
        if keys == 0 {
            return Err(crate::Error::Invalid);
        }
        Ok(Tables::new(keys).ok_or(crate::Error::Capacity)?.bytes as u64)
    }
    /// The slots a pool at this sizing guarantees: the Image's own maximum
    /// miss set, up to the address tables' bound (`MAX_POOL`).
    pub fn slots(&self) -> u32 {
        (self.minimum_slots as usize).min(MAX_POOL) as u32
    }
    /// The slots `adopt` takes from `room`: every slot the room pays for,
    /// never below a pool's guaranteed `slots` and never past its tables.
    /// `adopt` sizes its pool with this, at the same sector-rounded stride
    /// and floor `grow` uses (`pool_slots`), so a room check before
    /// activation sees the count adoption will take.
    pub fn slots_at(&self, room: u64) -> u32 {
        let stride = sector_stride(self.stride).unwrap_or(0);
        match (stride, self.minimum_slots) {
            (0, _) | (_, 0) => 0,
            _ => pool_slots(room, stride, self.slots() as usize) as u32,
        }
    }
    /// The chunks `adopt` allocates at this sizing and `room`: each a
    /// 2 MiB-aligned Object of `stride × slots`, never past `POOL_CHUNK`
    /// slots, plus one page-aligned Object for the key/clock/usage tables.
    /// This is the shape adoption actually holds, so a room check that charges
    /// it sees the same Objects rather than one merged extent.
    pub fn chunks_at(
        &self,
        room: u64,
    ) -> crate::Result<(
        [crate::model::experts::Backing; POOL_CHUNKS + 1],
        usize,
        [crate::model::experts::Region; POOL_CHUNKS + 1],
        usize,
    )> {
        use crate::model::experts::{Backing, Region};
        let stride = sector_stride(self.stride).ok_or(crate::Error::Capacity)?;
        let keys = (self.layers as usize)
            .checked_mul(self.experts as usize)
            .ok_or(crate::Error::Capacity)?;
        if stride == 0 || keys == 0 || self.minimum_slots == 0 {
            return Err(crate::Error::Invalid);
        }
        let layout = Tables::new(keys).ok_or(crate::Error::Capacity)?;
        let want = self.slots_at(room) as usize;
        let blobs = Backing {
            tier: crate::resources::Tier::Ram,
            bytes: 0,
            alignment: 2 << 20,
            object: None,
            version: 0,
        };
        let mut backings = [blobs; POOL_CHUNKS + 1];
        let mut regions = [Region {
            backing: 0,
            offset: 0,
            bytes: 0,
        }; POOL_CHUNKS + 1];
        let mut have = 0usize;
        let mut count = 0usize;
        while have < want && count < POOL_CHUNKS {
            let slots = (want - have).min(POOL_CHUNK);
            let bytes = stride
                .checked_mul(slots as u64)
                .ok_or(crate::Error::Capacity)?;
            backings[count].bytes = bytes;
            regions[count].backing = count as u32;
            regions[count].bytes = bytes;
            have += slots;
            count += 1;
        }
        // The tables the pool names its slots in, in their own page-aligned
        // Object exactly as adoption allocates them.
        let mut tables = blobs;
        tables.bytes = layout.bytes as u64;
        tables.alignment = 4096;
        backings[count] = tables;
        regions[count].backing = count as u32;
        regions[count].bytes = layout.bytes as u64;
        let used = count + 1;
        Ok((backings, used, regions, used))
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
        let key_offset = map_bytes.checked_add(alignment - 1)? & !(alignment - 1);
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

/// The cluster of state a walk's kernels read: each chunk's CPU address and
/// the GPU address its cache copy was given at (0: none). Shared with the
/// tier rather than copied, so one store is seen by both.
pub struct ChunkAddresses<'a> {
    pub cpu: &'a [AtomicU64; POOL_CHUNKS],
    pub gpu: &'a [AtomicU64; POOL_CHUNKS],
}

/// The RAM tier: the pool, the slot tables and the policy that picks a
/// victim. Interior mutability throughout, because the walk, the owner's
/// fill pass and the CPU helpers all run on different cores.
pub struct RamTier {
    pool: UnsafeCell<[Option<RamBuffer>; POOL_CHUNKS]>,
    /// Bytes between pool slots: the largest blob any layer has.
    stride: Cell<u64>,
    pool_slots: Cell<u32>,
    experts: Cell<u32>,
    key_count: Cell<usize>,
    minimum_slots: Cell<usize>,
    /// `map`, `keys` and `clock`, in one RAM buffer the adoption allocates.
    tables: UnsafeCell<Option<RamBuffer>>,
    hand: Cell<u32>,
    held: Cell<u64>,
    /// Whether a victim is taken in cursor order over the clock instead of by
    /// the random draw: the `lru` policy the two-model scene posts. The draw
    /// is the default because a sweep longer than the pool keeps nothing
    /// either way, and a random sample beats a scan's empty set there.
    lru: Cell<bool>,
    selection_ns: Cell<u64>,
    selection_calls: Cell<u64>,
    evictions: Cell<u64>,
}

impl RamTier {
    pub const fn new() -> Self {
        Self {
            pool: UnsafeCell::new([const { None }; POOL_CHUNKS]),
            stride: Cell::new(0),
            pool_slots: Cell::new(0),
            experts: Cell::new(0),
            key_count: Cell::new(0),
            minimum_slots: Cell::new(0),
            tables: UnsafeCell::new(None),
            hand: Cell::new(0),
            lru: Cell::new(false),
            selection_ns: Cell::new(0),
            selection_calls: Cell::new(0),
            evictions: Cell::new(0),
            held: Cell::new(0),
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
        for chunk in &mut *self.pool.get() {
            objects::retire_buffer(chunk).map_err(|_| crate::Error::State)?;
        }
        objects::retire_buffer(&mut *self.tables.get()).map_err(|_| crate::Error::State)?;
        self.pool_slots.set(0);
        self.stride.set(0);
        self.experts.set(0);
        self.key_count.set(0);
        self.minimum_slots.set(0);
        self.hand.set(0);
        self.held.set(0);
        self.selection_ns.set(0);
        self.selection_calls.set(0);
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
    pub fn stride(&self) -> u64 {
        self.stride.get()
    }
    pub fn experts(&self) -> u32 {
        self.experts.get()
    }
    pub fn held(&self) -> u64 {
        self.held.get()
    }
    /// The Instance whose RAM this pool is in the ledger: chunk 0's holder,
    /// or, before the pool exists, the Instance the owner acts for.
    ///
    /// # Safety
    /// The owner core, as every `objects::with_memory` call.
    unsafe fn owner(&self) -> u64 {
        let first = (*self.pool.get())[0].as_ref().map(RamBuffer::object);
        objects::with_memory(|m| match first {
            Some(id) => m.owner(id).unwrap_or(0),
            None => m.acting(),
        })
    }
    /// Size the pool from current RAM and the Image's own maximum miss set, and
    /// publish each chunk's address to the walk. Returns the slots it got,
    /// or `None` when the model's own grid cannot be named at all.
    ///
    /// `granted`, when it names a chunk, is the Object the activation
    /// already charged for it (in pool order): the pool takes that exact
    /// pin instead of allocating again, so the RAM a room check charged is
    /// the RAM the pool holds. A `None` entry lets the pool allocate.
    ///
    /// # Safety
    /// Boot core, once, before any walk reads a chunk. A granted entry is
    /// the chunk's own RAM extent, unpinned by anyone else, and the caller
    /// hands its ownership over.
    pub unsafe fn adopt(
        &self,
        sizing: Sizing,
        granted: &mut [Option<RamBuffer>],
        addresses: &ChunkAddresses<'_>,
    ) -> Option<u32> {
        let stride = sector_stride(sizing.stride)?;
        let experts = sizing.experts;
        let keys = (sizing.layers as usize).checked_mul(experts as usize)?;
        let minimum = sizing.minimum_slots as usize;
        if stride == 0 || keys == 0 || minimum == 0 {
            return None;
        }
        let layout = Tables::new(keys)?;
        let want = sizing.slots_at(ram_room(self.owner(), 0)) as usize;
        // Every granted entry must be the exact whole extent of a chunk this
        // adoption would take. Check them all before taking one, so a grant
        // can never leave a chunk pair and its destination out of step.
        let mut at = 0usize;
        for (index, held) in granted.iter().enumerate() {
            let Some(held) = held else { continue };
            if at >= want || index != at / POOL_CHUNK {
                return None;
            }
            let slots = (want - at).min(POOL_CHUNK);
            if held.physical().bytes != stride * slots as u64 {
                return None;
            }
            at += slots;
        }
        let chunks = &mut *self.pool.get();
        let mut have = 0usize;
        for chunk in chunks.iter_mut() {
            if have >= want {
                break;
            }
            let slots = (want - have).min(POOL_CHUNK);
            let bytes = stride * slots as u64;
            let taken = match granted.get_mut(have / POOL_CHUNK) {
                Some(held) => Ok(held.take().unwrap()),
                None => RamBuffer::allocate(2, bytes, 2 << 20),
            };
            match taken {
                Ok(buffer) => *chunk = Some(buffer),
                Err(_) => break,
            }
            have += slots;
        }
        let mut tables = RamBuffer::allocate(2, layout.bytes as u64, 4096).ok();
        if have < minimum || tables.is_none() {
            // No address was published and no reader exists yet. Return these
            // actual pins instead of dropping owner handles and leaking RAM.
            for chunk in chunks.iter_mut() {
                let _ = objects::retire_buffer(chunk);
            }
            let _ = objects::retire_buffer(&mut tables);
            return None;
        }
        if let Some(tables) = tables {
            core::ptr::write_bytes(tables.pointer(), 0, layout.bytes);
            *self.tables.get() = Some(tables);
        }
        self.key_count.set(keys);
        self.minimum_slots.set(minimum);
        let used = chunks.iter().take_while(|c| c.is_some()).count();
        for (c, chunk) in chunks.iter().enumerate().take(used) {
            if let Some(chunk) = chunk {
                addresses.cpu[c].store(chunk.pointer() as u64, Ordering::Release);
            }
        }
        if let Some((_, _, clock)) = self.tier() {
            for state in &mut clock[have..used * POOL_CHUNK] {
                *state = 3;
            }
        }
        let have = used * POOL_CHUNK;
        self.pool_slots.set(have as u32);
        self.experts.set(experts);
        self.stride.set(stride);
        Some(have as u32)
    }
    /// Take more of the RAM that has become free since adoption. Returns the
    /// slots added.
    ///
    /// # Safety
    /// Owner core, between Rounds: nothing reads the pool while this runs.
    pub unsafe fn grow(&self, addresses: &ChunkAddresses<'_>) -> u32 {
        let stride = self.stride.get();
        if stride == 0 || !self.ready() {
            return 0;
        }
        let want = pool_slots(ram_room(self.owner(), 0), stride, self.minimum_slots.get());
        let have = self.pool_slots.get() as usize;
        if want <= have {
            return 0;
        }
        let chunks = &mut *self.pool.get();
        // Chunks a shrink detached keep their RAM until their GPU mappings
        // retired (`detach`, `give_back`); the pool grows only after that.
        if chunks[have.div_ceil(POOL_CHUNK).min(POOL_CHUNKS)..]
            .iter()
            .any(Option::is_some)
        {
            return 0;
        }
        let used = have / POOL_CHUNK;
        let mut added = 0usize;
        let mut next = have;
        while next < want && used + added / POOL_CHUNK < chunks.len() {
            let chunk_index = next / POOL_CHUNK;
            if chunks[chunk_index].is_none() {
                let slots = (want - next).min(POOL_CHUNK);
                match RamBuffer::allocate(2, stride * slots as u64, 2 << 20) {
                    Ok(buffer) => {
                        let at = buffer.pointer() as u64;
                        chunks[chunk_index] = Some(buffer);
                        addresses.cpu[chunk_index].store(at, Ordering::Release);
                        if let Some((_, _, clock)) = self.tier() {
                            let chunk = &mut clock
                                [chunk_index * POOL_CHUNK..(chunk_index + 1) * POOL_CHUNK];
                            chunk[..slots].fill(0);
                            chunk[slots..].fill(3);
                        }
                        added += slots;
                        self.pool_slots
                            .set((chunk_index * POOL_CHUNK + slots) as u32);
                    }
                    Err(_) => break,
                }
            }
            next = (next / POOL_CHUNK + 1) * POOL_CHUNK;
        }
        added as u32
    }
    /// The leading chunks a live pool keeps when it holds more than its share
    /// of RAM now: the size `adopt` would take from the free RAM plus the
    /// pool's own chunks, less the RAM held back for wakes (`held`), within
    /// what its Instance's RAM share leaves plus those chunks, never below
    /// the Image's miss set and never past a chunk a reader holds. `None`:
    /// nothing to give back.
    pub fn surplus(&self) -> Option<usize> {
        let stride = self.stride.get();
        if stride == 0 || !self.ready() {
            return None;
        }
        let (_, _, clock) = self.tier()?;
        let chunks = unsafe { &*self.pool.get() };
        let attached = (self.pool_slots.get() as usize).div_ceil(POOL_CHUNK);
        let mut slots = [0usize; POOL_CHUNKS];
        let mut held = 0u64;
        let mut busy = 0usize;
        for (index, chunk) in chunks.iter().enumerate().take(attached) {
            let Some(buffer) = chunk else {
                break;
            };
            let bytes = buffer.physical().bytes;
            held = held.saturating_add(bytes);
            slots[index] = ((bytes / stride) as usize).min(POOL_CHUNK);
            let states = &clock[index * POOL_CHUNK..(index + 1) * POOL_CHUNK];
            if states
                .iter()
                .any(|&state| state & CLASS == 2 || state & KEPT != 0)
            {
                busy = index + 1;
            }
        }
        let minimum = self.minimum_slots.get();
        let target = pool_slots(unsafe { ram_room(self.owner(), held) }, stride, minimum);
        let present = slots.iter().take_while(|&&n| n != 0).count();
        let keep = kept_chunks(&slots[..present], target, minimum, busy);
        (keep < present).then_some(keep)
    }
    /// Stop naming chunks `keep..`: their keys leave the tables, their slots
    /// become unavailable, and the walk loses their CPU and GPU addresses, so
    /// no Step compiled from here on reads them. Returns false, detaching
    /// nothing, when a reader holds a slot there.
    ///
    /// # Safety
    /// Owner core with no Step of this Instance in flight: nothing reads the
    /// pool while this runs, as for `grow`.
    pub unsafe fn detach(&self, keep: usize, addresses: &ChunkAddresses<'_>) -> bool {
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
        for index in keep..POOL_CHUNKS {
            addresses.cpu[index].store(0, Ordering::Release);
            addresses.gpu[index].store(0, Ordering::Release);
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
        let chunks = &mut *self.pool.get();
        let chunk = chunks.get_mut(index).ok_or(crate::Error::Invalid)?;
        if index == 0 || index.saturating_mul(POOL_CHUNK) < self.pool_slots.get() as usize {
            return Err(crate::Error::State);
        }
        objects::retire_buffer(chunk).map_err(|_| crate::Error::State)
    }
    /// The CPU address of pool slot `slot`.
    pub fn slot_address(&self, slot: u32, addresses: &ChunkAddresses<'_>) -> Option<*mut u8> {
        let base = addresses
            .cpu
            .get(slot as usize / POOL_CHUNK)?
            .load(Ordering::Acquire);
        (base != 0)
            .then(|| (base + (slot as u64 % POOL_CHUNK as u64) * self.stride.get()) as *mut u8)
    }
    /// The tier's tables: the slot (+ 1) each key is in, the key (+ 1) each
    /// slot holds, and each slot's clock state.
    #[allow(clippy::mut_from_ref)]
    pub fn tier(&self) -> Option<(&mut [u32], &mut [usize], &mut [u8])> {
        let base = unsafe { (*self.tables.get()).as_ref()? }.pointer();
        let layout = Tables::new(self.key_count.get())?;
        unsafe {
            Some((
                core::slice::from_raw_parts_mut(base.cast::<u32>(), self.key_count.get()),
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
        let chunks = unsafe { &*self.pool.get() };
        chunks
            .get(index)?
            .as_ref()
            .map(|buffer| (buffer.object(), buffer.physical().bytes))
    }
    /// The pool's held Objects in `chunks_at` order (one per chunk, then the
    /// tables), each with its own placement version. `None` before adoption.
    /// PoolGeometry names these so a requirement states the real Objects the
    /// pool holds rather than a shape still to be reserved.
    ///
    /// # Safety
    /// Owner core, as every `objects::with_memory` call.
    #[cfg(test)]
    pub unsafe fn held_objects(&self) -> [Option<crate::memory::Object>; POOL_CHUNKS + 1] {
        if !self.ready() {
            return [None; POOL_CHUNKS + 1];
        }
        let chunks = unsafe { &*self.pool.get() };
        let tables = unsafe { (*self.tables.get()).as_ref().map(RamBuffer::object) };
        // One ledger borrow for the whole shape: each lookup is a slot
        // generation check, and taking the table once keeps a reentrant
        // borrow from slipping between chunks.
        objects::with_memory(|memory| {
            core::array::from_fn(|index| {
                let buffer = if index == POOL_CHUNKS {
                    tables
                } else {
                    chunks
                        .get(index)
                        .and_then(|chunk| chunk.as_ref().map(RamBuffer::object))
                };
                buffer.and_then(|id| memory.get(id).ok())
            })
        })
    }
    /// The tables' own Object: the pool names every slot in them, and C7
    /// charges them as the pool's last backing. `None` before adoption.
    ///
    /// # Safety
    /// Owner core, as every `objects::with_memory` call.
    pub unsafe fn tables_object(&self) -> Option<crate::memory::Object> {
        let tables = unsafe { (*self.tables.get()).as_ref().map(RamBuffer::object) }?;
        objects::with_memory(|memory| memory.get(tables).ok())
    }
    /// The slot that holds (`layer`, `expert`)'s blob now, with no read and
    /// no claim; `None` when the pool does not hold it. The walk reads it
    /// between its own fill requests, when no assignment runs.
    pub fn slot_of(&self, layer: u32, expert: u32) -> Option<u32> {
        let (map, _, _) = self.tier()?;
        let key = (layer as usize)
            .checked_mul(self.experts.get() as usize)?
            .checked_add(expert as usize)?;
        let held = *map.get(key)?;
        (held != 0).then(|| held - 1)
    }
    /// Retain an already landed profile-selected blob. The existing fill
    /// release must have completed; this metadata call supplies no I/O fence.
    pub fn keep(&self, slot: u32) -> crate::Result<()> {
        if slot >= self.pool_slots.get() {
            return Err(crate::Error::Invalid);
        }
        let (_, keys, clock) = self.tier().ok_or(crate::Error::State)?;
        let at = slot as usize;
        if keys[at] == 0 || clock[at] & CLASS != 1 {
            return Err(crate::Error::State);
        }
        clock[at] |= KEPT;
        Ok(())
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
        let layout = Tables::new(self.key_count.get())?;
        Some(unsafe {
            core::slice::from_raw_parts_mut(
                base.add(layout.usage_offset).cast::<f32>(),
                self.key_count.get(),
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
    /// Cumulative owner-side selection cost, excluding disk/copy work.
    pub fn selection_cost(&self) -> (u64, u64) {
        (self.selection_ns.get(), self.selection_calls.get())
    }
    pub fn victim(&self, clock: &mut [u8]) -> Option<u32> {
        let start = selection_now_ns();
        let selected = self.choose_victim(clock);
        self.selection_ns.set(
            self.selection_ns
                .get()
                .saturating_add(selection_now_ns().saturating_sub(start)),
        );
        self.selection_calls
            .set(self.selection_calls.get().saturating_add(1));
        selected
    }
    fn choose_victim(&self, clock: &mut [u8]) -> Option<u32> {
        let slots = self.pool_slots.get();
        if slots == 0 {
            return None;
        }
        if self.lru.get() {
            // Cursor order: unused, then released. Class2 is pinned by the
            // current assignment and cannot be a replacement destination.
            // Exact class matches also exclude the independent kept flag.
            for want in 0..2u8 {
                for offset in 0..slots as usize {
                    let at = (self.hand.get() as usize + offset) % slots as usize;
                    if clock[at] == want {
                        self.hand.set(at as u32 + 1);
                        clock[at] = 0;
                        return Some(at as u32);
                    }
                }
            }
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
        for want in 0..2u8 {
            for _ in 0..2 * slots + 1 {
                // xorshift32: no allocator, one multiply-free step.
                h ^= h << 13;
                h ^= h >> 17;
                h ^= h << 5;
                let at = h % slots;
                if clock[at as usize] == want {
                    self.hand.set(h);
                    clock[at as usize] = 0;
                    return Some(at);
                }
            }
        }
        // A bounded random draw can miss the last available slot, especially
        // in a partially allocated chunk whose suffix is unavailable(3).
        // Find a remaining unpinned slot before reporting exhaustion.
        for want in 0..2u8 {
            for offset in 0..slots {
                let at = (h.wrapping_add(offset) % slots) as usize;
                if clock[at] == want {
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
    /// The slots a Step may take now, for a grant that admitted `granted`
    /// slots: `None` when this pool is not the one that grant charged (fewer
    /// slots than it admits, or no pool at all). C7 seals the generation and
    /// the granted span; C6 publishes the free count inside it, never a count
    /// C7 could infer for itself.
    pub fn available_within(&self, granted: u32) -> Option<u32> {
        if !self.ready() || self.pool_slots.get() < granted {
            return None;
        }
        Some(self.available())
    }
    /// Largest ordered source prefix that can be held without replacing a
    /// profile-kept blob or another assignment's live pin. This reads only
    /// metadata; assign() still claims the slots and provides no I/O fence.
    pub fn claimable_prefix(&self, layer: u32, entries: &[u32]) -> Result<usize, crate::Error> {
        let (map, _, clock) = self.tier().ok_or(crate::Error::State)?;
        let mut room = self.available() as usize;
        for (at, &expert) in entries.iter().enumerate() {
            if expert >= self.experts.get() {
                return Err(crate::Error::Invalid);
            }
            let key = (layer as usize)
                .checked_mul(self.experts.get() as usize)
                .and_then(|key| key.checked_add(expert as usize))
                .ok_or(crate::Error::Capacity)?;
            let slot = *map.get(key).ok_or(crate::Error::Invalid)?;
            let kept = slot != 0 && clock[slot as usize - 1] & KEPT != 0;
            if !kept && !entries[..at].contains(&expert) {
                if room == 0 {
                    return Ok(at);
                }
                room -= 1;
            }
        }
        Ok(entries.len())
    }
    /// Give each entry of a request its slot: the one that holds its blob
    /// already, or one the clock frees, which then needs a read. `entries`
    /// is the request's missed Experts and `slots` receives their slots.
    /// Returns, into `need`, the entry indexes that need a read and how many.
    pub fn assign(
        &self,
        layer: u32,
        entries: &[u32],
        slots: &mut [u32],
        need: &mut [usize],
    ) -> Result<usize, crate::Error> {
        let (map, keys, clock) = self.tier().ok_or(crate::Error::State)?;
        let mut needed = 0usize;
        for (k, &expert) in entries.iter().enumerate() {
            if expert >= self.experts.get() {
                return Err(crate::Error::Invalid);
            }
            let key = (layer as usize)
                .checked_mul(self.experts.get() as usize)
                .and_then(|key| key.checked_add(expert as usize))
                .ok_or(crate::Error::Capacity)?;
            if key >= map.len() {
                return Err(crate::Error::Invalid);
            }
            let slot = if map[key] != 0 {
                self.held.set(self.held.get() + 1);
                map[key] - 1
            } else {
                let slot = self.victim(clock).ok_or(crate::Error::Capacity)?;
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
            if let Some(slot_out) = slots.get_mut(k) {
                *slot_out = slot;
            }
        }
        Ok(needed)
    }
    /// The request is served: its slots stay as referenced, or, after a
    /// failed read, the slots it was reading hold nothing.
    pub fn release(&self, slots: &[u32], need: &[usize], failed: bool) {
        let Some((map, keys, clock)) = self.tier() else {
            return;
        };
        for &slot in slots {
            let slot = slot as usize;
            if slot < MAX_POOL {
                clock[slot] = (clock[slot] & KEPT) | 1;
            }
        }
        if failed {
            for &k in need {
                let slot = slots.get(k as usize).copied().unwrap_or(0) as usize;
                if slot < MAX_POOL && keys[slot] != 0 {
                    map[keys[slot] - 1] = 0;
                    keys[slot] = 0;
                    clock[slot] = 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod sizing_tests {
    use super::{Sizing, MAX_POOL, POOL_CHUNK};

    #[test]
    fn a_sizing_states_the_floor_its_pool_never_goes_below() {
        let sizing = Sizing {
            stride: 4096,
            layers: 4,
            experts: 8,
            minimum_slots: 16,
        };
        // The floor: 16 slots at a page each, plus its tables.
        let (backings, used, _, _) = sizing.chunks_at(0).unwrap();
        let ram: u64 = backings[..used].iter().map(|b| b.bytes).sum();
        assert!(ram >= 16 * 4096, "the blobs themselves: {ram}");
        assert_eq!(sizing.slots(), 16);
    }

    #[test]
    fn room_above_the_floor_sizes_the_pool_a_room_check_predicted() {
        let sizing = Sizing {
            stride: 4096,
            layers: 4,
            experts: 8,
            minimum_slots: 16,
        };
        // Exactly the floor: no extra slot, whatever the room.
        assert_eq!(
            sizing.slots_at(16 * 4096),
            sizing.slots(),
            "a floor-sized room adds nothing"
        );
        // Room for the floor plus 403 slots is the pool `adopt` takes.
        assert_eq!(sizing.slots_at((16 + 403) * 4096), 16 + 403);
        // No room at all still cannot go below the Image's miss set.
        assert_eq!(sizing.slots_at(0), 16);
        // A stride, not a page, is the unit: 3 slots of room is one slot.
        let wide = Sizing {
            stride: 3 * 4096,
            minimum_slots: 1,
            ..sizing
        };
        assert_eq!(wide.slots_at(3 * 4096), 1);
        assert_eq!(wide.slots_at(6 * 4096), 2);
    }

    #[test]
    fn the_published_chunks_are_exactly_the_slots_adopt_takes() {
        for (stride, minimum, room) in [
            (4096u64, 16u32, 0u64),
            (4096, 16, (16 + 403) * 4096),
            (4096, 1, 600 * 4096),
            (256 * 4096, 1, 1000 * 4096),
        ] {
            let sizing = Sizing {
                stride,
                layers: 4,
                experts: 8,
                minimum_slots: minimum,
            };
            let (backings, used, regions, regions_used) = sizing.chunks_at(room).unwrap();
            assert_eq!(used, regions_used, "one range per backing");
            let slots = sizing.slots_at(room) as usize;
            let chunk_bytes: u64 = backings[..used - 1].iter().map(|b| b.bytes).sum();
            let slots_declared: u64 = backings[..used - 1]
                .iter()
                .map(|b| b.bytes / (stride.div_ceil(4096) * 4096))
                .sum();
            assert_eq!(slots_declared, slots as u64, "the chunks are the slots");
            assert_eq!(chunk_bytes, slots as u64 * stride.div_ceil(4096) * 4096);
            // Every chunk is exactly `POOL_CHUNK` slots but a last partial one.
            for (index, backing) in backings[..used - 1].iter().enumerate() {
                let count = backing.bytes / (stride.div_ceil(4096) * 4096);
                if index + 1 < used - 1 {
                    assert_eq!(count, POOL_CHUNK as u64, "a whole chunk");
                }
            }
            for (index, region) in regions[..regions_used].iter().enumerate() {
                assert_eq!(region.backing as usize, index);
                assert_eq!(region.bytes, backings[index].bytes);
            }
        }
    }

    #[test]
    fn a_minimum_past_the_address_tables_is_bounded_by_them() {
        let sizing = Sizing {
            stride: 4096,
            layers: 1,
            experts: 1,
            minimum_slots: u32::MAX,
        };
        assert_eq!(sizing.slots(), MAX_POOL as u32);
        let (backings, used, _, _) = sizing.chunks_at(0).unwrap();
        let ram: u64 = backings[..used].iter().map(|b| b.bytes).sum();
        assert!(ram >= MAX_POOL as u64 * 4096);
    }

    #[test]
    fn absent_geometry_is_invalid_not_a_zero_sized_pool() {
        let base = Sizing {
            stride: 4096,
            layers: 1,
            experts: 1,
            minimum_slots: 1,
        };
        for bad in [
            Sizing { stride: 0, ..base },
            Sizing { layers: 0, ..base },
            Sizing {
                minimum_slots: 0,
                ..base
            },
        ] {
            assert_eq!(bad.chunks_at(0).unwrap_err(), crate::Error::Invalid);
        }
        assert!(POOL_CHUNK >= 1);
    }
}

#[cfg(test)]
mod retirement_tests {
    extern crate std;
    use super::*;
    use crate::memory::Tier;
    #[test]
    fn a_wake_reserve_holds_ram_back_from_the_pool() {
        use crate::memory::{ObjectMemory, Range};
        let gib = 1u64 << 30;
        let stride = 4u64 << 20;
        let mut m = ObjectMemory::<16, 32>::new(9);
        m.add_range(
            Tier::Ram,
            Range {
                address: 1 << 40,
                bytes: 4 * gib,
            },
        )
        .unwrap();
        // The pool of Instance 1, sized by the ledger's one cache rule.
        let slots =
            |m: &ObjectMemory<16, 32>| pool_slots(m.cache_room(1, POOL_RESERVE, 0), stride, 16);
        // 4 GiB free, the tier's own 1 GiB reserve: 3 GiB of 4 MiB slots.
        assert_eq!(slots(&m), 768);
        // A parked neighbour's 2 GiB comes off the same RAM.
        m.hold(2, 2 * gib).unwrap();
        assert_eq!(slots(&m), 256);
        // More held back than is free: the Image's own miss set still fits.
        m.hold(2, 8 * gib).unwrap();
        assert_eq!(slots(&m), 16);
        m.hold(2, 0).unwrap();
        // Its Instance's RAM share leaves 1 GiB: the pool stays within it,
        // and its miss set still fits a share that leaves nothing.
        m.set_ram_share(1, gib).unwrap();
        assert_eq!(slots(&m), 256);
        m.set_ram_share(1, 0).unwrap();
        assert_eq!(slots(&m), 16);
        assert_eq!(pool_slots(u64::MAX, 4096, 16), MAX_POOL);
    }
    #[test]
    fn live_assignment_pins_are_not_eviction_candidates() {
        for lru in [false, true] {
            for generation in 1..=16 {
                let tier = RamTier::new();
                tier.pool_slots.set(256);
                tier.set_lru(lru);
                tier.reshuffle(generation);
                let mut clock = [3; 256];
                clock[..16].fill(0);
                let mut selected = [false; 16];
                for _ in 0..16 {
                    let slot = tier.victim(&mut clock).unwrap() as usize;
                    assert!(slot < 16);
                    assert!(
                        !selected[slot],
                        "assignment pin must survive the whole request"
                    );
                    selected[slot] = true;
                    clock[slot] = 2;
                }
                assert_eq!(tier.victim(&mut clock), None);
                clock[7] = 1;
                assert_eq!(tier.victim(&mut clock), Some(7));
            }
        }
    }
    #[test]
    fn image_grid_and_miss_capacity_size_the_actual_ram_tier() {
        unsafe {
            use crate::memory::{ObjectMemory, Range};
            struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.0.take().unwrap());
                    }
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64;(8<<20)/8].into_boxed_slice();
            let _restore = Restore(Some(objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            })));
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let cpu = core::array::from_fn(|_| AtomicU64::new(0));
            let gpu = core::array::from_fn(|_| AtomicU64::new(0));
            let addresses = ChunkAddresses {
                cpu: &cpu,
                gpu: &gpu,
            };
            let tier = RamTier::new();
            let free = objects::free_bytes();
            // A minimum larger than available RAM cannot leak unpublished pins.
            let sizing = Sizing {
                stride: 4096,
                layers: 129,
                experts: 512,
                minimum_slots: 4096,
            };
            assert_eq!(tier.adopt(sizing, &mut [], &addresses), None);
            assert_eq!(objects::free_bytes(), free);
            assert!(cpu.iter().all(|a| a.load(Ordering::Acquire) == 0));
            assert_eq!(
                tier.adopt(
                    Sizing {
                        minimum_slots: 3,
                        ..sizing
                    },
                    &mut [],
                    &addresses
                ),
                Some(POOL_CHUNK as u32)
            );
            assert!(tier.tier().unwrap().2[3..POOL_CHUNK]
                .iter()
                .all(|&state| state == 3));
            assert_eq!(tier.tier().unwrap().0.len(), 129 * 512);
            tier.reshuffle(1);
            let mut slots = [0];
            let mut need = [0];
            assert_eq!(tier.assign(128, &[511], &mut slots, &mut need), Ok(1));
            assert!(slots[0] < 3);
            let hot = slots[0];
            assert_eq!(tier.keep(hot), Err(crate::Error::State));
            assert_eq!(tier.keep(POOL_CHUNK as u32), Err(crate::Error::Invalid));
            assert_eq!(tier.tier().unwrap().1[slots[0] as usize], 129 * 512);
            tier.release(&slots, &need, false);
            tier.keep(hot).unwrap();
            assert!(tier.kept(hot));
            assert_eq!(tier.assign(128, &[511], &mut slots, &mut need), Ok(0));
            assert_eq!(
                tier.retire(),
                Err(crate::Error::State),
                "a kept blob's current reader still pins it"
            );
            tier.release(&slots, &[], false);
            assert!(tier.kept(hot));
            assert_eq!(
                tier.evictions(),
                0,
                "a hit and cold slot do not replace an occupied key"
            );
            for expert in [510, 509] {
                assert_eq!(tier.assign(128, &[expert], &mut slots, &mut need), Ok(1));
                tier.release(&slots, &need, false);
            }
            assert_eq!(tier.evictions(), 0);
            tier.set_lru(true);
            assert_eq!(tier.assign(128, &[508], &mut slots, &mut need), Ok(1));
            assert_eq!(tier.evictions(), 1);
            tier.release(&slots, &need, false);
            for lru in [false, true] {
                tier.set_lru(lru);
                for expert in 480..508 {
                    assert_eq!(tier.assign(128, &[expert], &mut slots, &mut need), Ok(1));
                    // A failed transient read cannot evict the kept blob.
                    tier.release(&slots, &need, expert % 2 == 0);
                    assert_eq!(tier.slot_of(128, 511), Some(hot));
                    assert!(tier.kept(hot));
                }
                assert_eq!(tier.assign(128, &[511], &mut slots, &mut need), Ok(0));
                tier.release(&slots, &[], false);
            }
            tier.retire().unwrap();
            assert_eq!(tier.evictions(), 0);
            assert_eq!(objects::free_bytes(), free);
            // A prompt can miss all 512 Experts. In particular entry 511
            // must identify its own slot on failure, without u8 truncation.
            assert!(
                tier.adopt(
                    Sizing {
                        minimum_slots: 512,
                        ..sizing
                    },
                    &mut [],
                    &addresses
                )
                .unwrap()
                    >= 512
            );
            let entries = core::array::from_fn::<_, 512, _>(|i| i as u32);
            let mut slots = [0; 512];
            let mut need = [0usize; 512];
            assert_eq!(tier.assign(128, &entries, &mut slots, &mut need), Ok(512));
            assert_eq!(need[255], 255);
            assert_eq!(need[256], 256);
            assert_eq!(need[511], 511);
            assert_eq!(tier.retire(), Err(crate::Error::State));
            tier.release(&slots, &need, true);
            assert!(entries.iter().all(|&e| tier.slot_of(128, e).is_none()));
            tier.retire().unwrap();
            assert_eq!(objects::free_bytes(), free);
        }
    }
    #[test]
    fn expert_ram_retirement_waits_for_held_slots_and_releases_only_its_owners() {
        unsafe {
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let backing = std::boxed::Box::leak(std::vec![0u64;(8<<20)/8].into_boxed_slice());
            objects::add_ram(crate::memory::Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let tier = RamTier::new();
            let own = RamBuffer::allocate(2, 4096, 4096).unwrap();
            let own_id = own.object();
            let borrowed = RamBuffer::allocate(2, 4096, 4096).unwrap();
            let borrowed_id = borrowed.object();
            (*tier.pool.get())[0] = Some(own);
            tier.pool_slots.set(1);
            tier.key_count.set(3);
            let bytes = Tables::new(3).unwrap().bytes;
            let tables = RamBuffer::allocate(2, bytes as u64, 4096).unwrap();
            core::ptr::write_bytes(tables.pointer(), 0, bytes);
            let table_id = tables.object();
            *tier.tables.get() = Some(tables);
            let (_, _, clock) = tier.tier().unwrap();
            clock[0] = 2;
            assert_eq!(tier.retire(), Err(crate::Error::State));
            assert!(objects::with_memory(|m| m.get(own_id)).is_ok());
            tier.tier().unwrap().2[0] = 1;
            tier.held.set(9); // cumulative hit receipt, not a live reservation
            tier.retire().unwrap();
            assert!(!tier.ready());
            assert_eq!(tier.slots(), 0);
            assert_eq!(
                objects::with_memory(|m| m.get(own_id)),
                Err(crate::memory::Error::Stale)
            );
            assert_eq!(
                objects::with_memory(|m| m.get(table_id)),
                Err(crate::memory::Error::Stale)
            );
            assert!(objects::with_memory(|m| m.get(borrowed_id)).is_ok());
            borrowed.retire().ok().unwrap();
            tier.retire().unwrap();
        }
    }
}

#[cfg(test)]
mod shrink_tests {
    extern crate std;
    use super::*;
    use crate::memory::Tier;
    #[test]
    fn whole_chunks_past_the_share_go_back_and_a_held_chunk_stays() {
        // Chunks of 256 slots: a 300-slot share keeps one.
        assert_eq!(kept_chunks(&[256, 256, 256, 100], 300, 16, 0), 1);
        // A chunk a reader holds stays, with every chunk before it.
        assert_eq!(kept_chunks(&[256, 256, 256, 100], 300, 16, 3), 3);
        // The Image's own miss set stays whatever RAM is free, and chunk 0.
        assert_eq!(kept_chunks(&[256, 256], 0, 300, 0), 2);
        assert_eq!(kept_chunks(&[256, 256], 0, 0, 0), 1);
        assert_eq!(kept_chunks(&[256, 256], 10_000, 16, 0), 2);
    }
    #[test]
    fn every_gpu_mapping_retires_before_any_chunk_is_freed() {
        let (keep, mut detached, mut mapped, mut present) = (1usize, false, 3usize, 5usize);
        let mut order = std::vec::Vec::new();
        loop {
            let step = shrink_step(keep, detached, mapped, present);
            match step {
                Shrink::Detach => {
                    assert!(order.is_empty(), "the tier stops naming chunks first");
                    detached = true;
                }
                Shrink::Unmap(index) => {
                    assert!(index >= keep && index + 1 == mapped);
                    mapped -= 1;
                }
                Shrink::Free(index) => {
                    assert!(index >= mapped, "never free memory the GPU may still read");
                    assert!(index >= keep);
                    present -= 1;
                }
                Shrink::Done => break,
            }
            order.push(step);
        }
        assert_eq!(
            order,
            [
                Shrink::Detach,
                Shrink::Unmap(2),
                Shrink::Unmap(1),
                Shrink::Free(4),
                Shrink::Free(3),
                Shrink::Free(2),
                Shrink::Free(1),
            ]
        );
        // Chunks `grow` added past the maps go back the same way.
        assert_eq!(shrink_step(2, true, 1, 3), Shrink::Free(2));
        assert_eq!(shrink_step(2, true, 1, 2), Shrink::Done);
        assert_eq!(shrink_step(2, false, 1, 3), Shrink::Detach);
    }
    #[test]
    fn a_live_pool_gives_back_detached_chunks_and_keeps_a_held_one() {
        unsafe {
            use crate::memory::{ObjectMemory, Range};
            struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.0.take().unwrap());
                    }
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (32 << 20) / 8].into_boxed_slice();
            let _restore = Restore(Some(objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            })));
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let cpu = core::array::from_fn(|_| AtomicU64::new(0));
            let gpu = core::array::from_fn(|_| AtomicU64::new(0));
            let addresses = ChunkAddresses {
                cpu: &cpu,
                gpu: &gpu,
            };
            let tier = RamTier::new();
            let free = objects::free_bytes();
            let sizing = Sizing {
                stride: 4096,
                layers: 4,
                experts: 512,
                minimum_slots: 3 * POOL_CHUNK as u32,
            };
            assert_eq!(
                tier.adopt(sizing, &mut [], &addresses),
                Some(3 * POOL_CHUNK as u32)
            );
            // Every slot starts unused, so the published free count is the
            // whole pool; a pin and a keep each take one away, and a released
            // slot comes back.
            assert_eq!(tier.available(), 3 * POOL_CHUNK as u32);
            {
                let clock = tier.tier().unwrap().2;
                clock[5] = 2;
                clock[6] = 1 | KEPT;
            }
            assert_eq!(tier.available(), 3 * POOL_CHUNK as u32 - 2);
            tier.tier().unwrap().2[5] = 1;
            assert_eq!(tier.available(), 3 * POOL_CHUNK as u32 - 1);
            tier.tier().unwrap().2[5] = 0;
            tier.tier().unwrap().2[6] = 2;
            assert_eq!(tier.available(), 3 * POOL_CHUNK as u32 - 1);
            tier.tier().unwrap().2[6] = 0;
            assert_eq!(tier.available(), 3 * POOL_CHUNK as u32);
            // The GPU addresses the activation publishes once its maps fenced.
            for (index, chunk) in gpu.iter().enumerate().take(3) {
                chunk.store(0x1000_0000 * (index as u64 + 1), Ordering::Release);
            }
            // Blobs held in chunks 1 and 2.
            let (map, keys, _) = tier.tier().unwrap();
            for (key, slot) in [(7usize, POOL_CHUNK + 4), (9, 2 * POOL_CHUNK + 1)] {
                keys[slot] = key + 1;
                map[key] = slot as u32 + 1;
            }
            assert_eq!(tier.slot_of(0, 9), Some(2 * POOL_CHUNK as u32 + 1));
            // A share of the Image's miss set alone: all past chunk 0 can go.
            tier.minimum_slots.set(1);
            assert_eq!(tier.surplus(), Some(1));
            // A slot the request being served pins keeps its chunk and every
            // chunk before it.
            tier.tier().unwrap().2[2 * POOL_CHUNK + 1] = 2;
            assert_eq!(tier.surplus(), None);
            assert!(
                !tier.detach(1, &addresses),
                "a chunk in use is never given back"
            );
            assert_eq!(tier.slots(), 3 * POOL_CHUNK as u32);
            // So does a kept blob.
            tier.tier().unwrap().2[2 * POOL_CHUNK + 1] = 1;
            tier.tier().unwrap().2[POOL_CHUNK + 4] = 1 | KEPT;
            assert_eq!(tier.surplus(), Some(2));
            tier.tier().unwrap().2[POOL_CHUNK + 4] = 1;
            assert_eq!(tier.surplus(), Some(1));
            // RAM the tier still names is never freed.
            assert_eq!(tier.give_back(2), Err(crate::Error::State));
            assert!(tier.detach(1, &addresses));
            assert_eq!(tier.slots(), POOL_CHUNK as u32);
            assert_eq!(tier.slot_of(0, 7), None);
            assert_eq!(tier.slot_of(0, 9), None);
            assert!((1..POOL_CHUNKS).all(|index| {
                cpu[index].load(Ordering::Acquire) == 0 && gpu[index].load(Ordering::Acquire) == 0
            }));
            assert_ne!(cpu[0].load(Ordering::Acquire), 0);
            assert_ne!(gpu[0].load(Ordering::Acquire), 0);
            // No victim comes from a detached chunk.
            tier.reshuffle(3);
            let clock = tier.tier().unwrap().2;
            for _ in 0..POOL_CHUNK {
                let slot = tier.victim(clock).unwrap() as usize;
                assert!(slot < POOL_CHUNK);
                clock[slot] = 2;
            }
            assert_eq!(tier.victim(clock), None);
            clock[..POOL_CHUNK].fill(0);
            // While a detached chunk still holds RAM the pool does not grow.
            tier.minimum_slots.set(3 * POOL_CHUNK);
            assert_eq!(tier.grow(&addresses), 0);
            tier.minimum_slots.set(1);
            let before = objects::free_bytes();
            tier.give_back(2).unwrap();
            tier.give_back(1).unwrap();
            assert_eq!(tier.give_back(0), Err(crate::Error::State));
            assert!(tier.chunk(1).is_none() && tier.chunk(2).is_none());
            assert!(objects::free_bytes() >= before + (2 << 20));
            // Once they are given back, the pool grows into free RAM again.
            tier.minimum_slots.set(2 * POOL_CHUNK);
            assert_eq!(tier.grow(&addresses), POOL_CHUNK as u32);
            tier.retire().unwrap();
            assert_eq!(objects::free_bytes(), free);
        }
    }
    #[test]
    fn a_granted_chunk_is_pinned_in_place_not_allocated_again() {
        unsafe {
            use crate::memory::{ObjectMemory, Range};
            struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.0.take().unwrap());
                    }
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (16 << 20) / 8].into_boxed_slice();
            let _restore = Restore(Some(objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            })));
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let cpu = core::array::from_fn(|_| AtomicU64::new(0));
            let gpu = core::array::from_fn(|_| AtomicU64::new(0));
            let addresses = ChunkAddresses {
                cpu: &cpu,
                gpu: &gpu,
            };
            objects::with_memory(|m| m.act_for(7));
            let sizing = Sizing {
                stride: 4096,
                layers: 4,
                experts: 512,
                minimum_slots: POOL_CHUNK as u32,
            };
            // The activation charged this chunk's RAM before adoption ran.
            let granted = RamBuffer::allocate(2, POOL_CHUNK as u64 * 4096, 2 << 20).unwrap();
            let id = granted.object();
            let before = objects::free_bytes();
            let tier = RamTier::new();
            let mut grants = [Some(granted)];
            assert_eq!(
                tier.adopt(sizing, &mut grants, &addresses),
                Some(POOL_CHUNK as u32)
            );
            assert!(grants[0].is_none(), "the pool took the grant");
            // No new chunk allocation: the pool took the granted Object, and
            // its published address is that Object's own CPU alias.
            let (chunk, bytes) = tier.chunk(0).unwrap();
            assert_eq!(chunk, id);
            assert_eq!(bytes, POOL_CHUNK as u64 * 4096);
            assert_eq!(
                cpu[0].load(Ordering::Acquire),
                objects::with_memory(|m| m.get(id))
                    .map(|o| (o.location.address + 0))
                    .unwrap_or(0)
            );
            // Only the tables are new: the chunk itself cost no RAM.
            let tables = Sizing {
                stride: 4096,
                ..sizing
            }
            .tables()
            .unwrap();
            assert_eq!(objects::free_bytes(), before - tables, "no chunk allocated");
            // The pool holds its own pin on the granted Object; the grant's
            // own pin is the caller's to retire.
            tier.retire().unwrap();
        }
    }
    #[test]
    fn a_grant_that_is_not_the_chunk_extent_is_refused_before_anything_is_taken() {
        unsafe {
            use crate::memory::{ObjectMemory, Range};
            struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.0.take().unwrap());
                    }
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (16 << 20) / 8].into_boxed_slice();
            let _restore = Restore(Some(objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            })));
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let cpu = core::array::from_fn(|_| AtomicU64::new(0));
            let gpu = core::array::from_fn(|_| AtomicU64::new(0));
            let addresses = ChunkAddresses {
                cpu: &cpu,
                gpu: &gpu,
            };
            let sizing = Sizing {
                stride: 4096,
                layers: 4,
                experts: 512,
                minimum_slots: POOL_CHUNK as u32,
            };
            // A grant one slot short of the chunk it claims to be.
            let tier = RamTier::new();
            let mut short = [Some(
                RamBuffer::allocate(2, (POOL_CHUNK as u64 - 1) * 4096, 2 << 20).unwrap(),
            )];
            assert_eq!(tier.adopt(sizing, &mut short, &addresses), None);
            assert!(short[0].is_some(), "a refused grant stays with its owner");
            assert!(!tier.ready() && tier.slots() == 0);
            assert!(short[0].take().unwrap().retire().is_ok());
            // A grant of the right size but at an index adoption never
            // reaches: the pool would otherwise take it for the wrong chunk.
            let tier = RamTier::new();
            tier.minimum_slots.set(1);
            let mut far = [Some(
                RamBuffer::allocate(2, POOL_CHUNK as u64 * 4096, 2 << 20).unwrap(),
            )];
            let small = Sizing {
                minimum_slots: 1,
                ..sizing
            };
            assert_eq!(tier.adopt(small, &mut far, &addresses), None);
            assert!(far[0].is_some());
            assert!(far[0].take().unwrap().retire().is_ok());
        }
    }
    #[test]
    fn a_grown_pool_takes_exactly_the_slots_its_chunks_hold() {
        unsafe {
            use crate::memory::{ObjectMemory, Range};
            struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.0.take().unwrap());
                    }
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (16 << 20) / 8].into_boxed_slice();
            let _restore = Restore(Some(objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            })));
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let cpu = core::array::from_fn(|_| AtomicU64::new(0));
            let gpu = core::array::from_fn(|_| AtomicU64::new(0));
            let addresses = ChunkAddresses {
                cpu: &cpu,
                gpu: &gpu,
            };
            let sizing = Sizing {
                stride: 4096,
                layers: 4,
                experts: 512,
                minimum_slots: 1,
            };
            let tier = RamTier::new();
            let first = tier.adopt(sizing, &mut [], &addresses).unwrap();
            // Force the floor up so `grow` takes whole chunks from the RAM
            // that is actually free, whatever the reserve leaves.
            tier.minimum_slots
                .set(first as usize + 3 * (POOL_CHUNK - 1));
            assert!(tier.grow(&addresses) > 0, "three chunks must fit");
            // Every slot a request may take is a slot some held chunk owns:
            // the adopt chunk's own remainder is unavailable, not free RAM.
            let held: u64 = (0..POOL_CHUNKS)
                .map_while(|index| tier.chunk(index))
                .map(|(_, bytes)| bytes / tier.stride())
                .sum();
            assert_eq!(u64::from(tier.available()), held);
            assert!(tier.slots() >= tier.available());
            tier.retire().unwrap();
        }
    }
    #[test]
    fn a_step_sees_no_free_count_for_a_span_this_pool_never_charged() {
        unsafe {
            use crate::memory::{ObjectMemory, Range};
            struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.0.take().unwrap());
                    }
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (16 << 20) / 8].into_boxed_slice();
            let _restore = Restore(Some(objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            })));
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let cpu = core::array::from_fn(|_| AtomicU64::new(0));
            let gpu = core::array::from_fn(|_| AtomicU64::new(0));
            let addresses = ChunkAddresses {
                cpu: &cpu,
                gpu: &gpu,
            };
            let sizing = Sizing {
                stride: 4096,
                layers: 4,
                experts: 512,
                minimum_slots: 1,
            };
            let tier = RamTier::new();
            assert_eq!(tier.available_within(1), None, "no pool answers nothing");
            let slots = tier.adopt(sizing, &mut [], &addresses).unwrap();
            // The grant's own span answers with the live count; a wider span
            // is another pool's, so it gets no number rather than a clamped one.
            assert_eq!(tier.available_within(slots), Some(tier.available()));
            assert!(tier.available() > 0);
            assert_eq!(tier.available_within(slots + 1), None);
            tier.retire().unwrap();
            assert_eq!(
                tier.available_within(slots),
                None,
                "a retired pool answers nothing"
            );
        }
    }
    #[test]
    fn one_pool_cycles_adopt_shrink_and_rename() {
        unsafe {
            use crate::memory::{ObjectMemory, Range};
            struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.0.take().unwrap());
                    }
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (16 << 20) / 8].into_boxed_slice();
            let _restore = Restore(Some(objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            })));
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let cpu = core::array::from_fn(|_| AtomicU64::new(0));
            let gpu = core::array::from_fn(|_| AtomicU64::new(0));
            let addresses = ChunkAddresses {
                cpu: &cpu,
                gpu: &gpu,
            };
            let sizing = Sizing {
                stride: 4096,
                layers: 4,
                experts: 512,
                minimum_slots: 1,
            };
            let tier = RamTier::new();
            assert!(tier.held_objects().iter().all(Option::is_none));
            assert_eq!(tier.available(), 0, "no pool, nothing to take");
            let slots = tier.adopt(sizing, &mut [], &addresses).unwrap();

            // The floor's own shape: one chunk of the room's slots and the
            // tables. `slots()` is the clock's addressable span, which is
            // chunk-rounded and so larger.
            let (backings, used, _, _) = sizing.chunks_at(0).unwrap();
            assert_eq!(used, 2, "one chunk and the tables");
            let held = tier.held_objects();
            assert_eq!(held[0].map(|o| o.bytes), Some(backings[0].bytes));
            assert!(held[1..POOL_CHUNKS].iter().all(Option::is_none));
            assert_eq!(
                held[POOL_CHUNKS].map(|o| o.bytes),
                Some(backings[1].bytes),
                "the tables' own Object"
            );
            assert!(tier.slots() >= slots);

            // A shrunk pool keeps naming what it holds: shrink to the floor
            // and give back whatever it can, then the free count is exactly
            // the slots held chunks own.
            tier.minimum_slots.set(1);
            if let Some(keep) = tier.surplus() {
                for index in (keep..POOL_CHUNKS).rev() {
                    if tier.chunk(index).is_some() && tier.detach(keep, &addresses) {
                        assert!(tier.give_back(index).is_ok());
                    }
                }
            }
            let held_slots: u64 = (0..POOL_CHUNKS)
                .map_while(|index| tier.chunk(index))
                .map(|(_, bytes)| bytes / tier.stride())
                .sum();
            assert_eq!(u64::from(tier.available()), held_slots);
            assert!(tier.held_objects()[0].is_some());

            tier.retire().unwrap();
            assert!(tier.held_objects().iter().all(Option::is_none));
            assert_eq!(tier.available(), 0);
        }
    }
    #[test]
    fn a_mapped_chunk_stays_until_its_mapping_retires_and_holds_come_off_free_ram() {
        unsafe {
            use crate::memory::{Breach, ObjectMemory, Range};
            struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.0.take().unwrap());
                    }
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (16 << 20) / 8].into_boxed_slice();
            let _restore = Restore(Some(objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            })));
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
            let cpu = core::array::from_fn(|_| AtomicU64::new(0));
            let gpu = core::array::from_fn(|_| AtomicU64::new(0));
            let addresses = ChunkAddresses {
                cpu: &cpu,
                gpu: &gpu,
            };
            // The pool's chunks belong to the Instance the owner acts for.
            objects::with_memory(|m| m.act_for(7));
            let tier = RamTier::new();
            let sizing = Sizing {
                stride: 4096,
                layers: 4,
                experts: 512,
                minimum_slots: 2 * POOL_CHUNK as u32,
            };
            assert_eq!(
                tier.adopt(sizing, &mut [], &addresses),
                Some(2 * POOL_CHUNK as u32)
            );
            let (chunk, bytes) = tier.chunk(1).unwrap();
            assert_eq!(objects::with_memory(|m| m.owner(chunk)), Ok(7));
            // The GPU maps chunk 1 in place, through the page-table owner.
            let va = 0x7f00_0000_0000;
            objects::with_memory(|m| m.note_mapped(chunk, 0, bytes, va)).unwrap();
            tier.minimum_slots.set(1);
            assert!(tier.detach(1, &addresses));
            // Giving it back while that mapping stands is refused and named.
            assert_eq!(tier.give_back(1), Err(crate::Error::State));
            let last = objects::with_memory(|m| m.violations()).1.unwrap();
            assert_eq!(last.breach, Breach::FreeMapped);
            assert_eq!((last.object.object, last.object.owner), (chunk, 7));
            assert_eq!(last.mapping.map(|(_, at)| at), Some(va));
            // Once its unmap fenced, the chunk goes back.
            objects::with_memory(|m| m.note_unmapped(chunk, 0, va));
            tier.give_back(1).unwrap();
            assert!(tier.chunk(1).is_none());
            // Chunk 0 and the tables stay Instance 7's.
            assert_eq!(objects::with_memory(|m| m.owned(7, Tier::Ram)).0, 2);
            // A neighbour's wake hold comes off the RAM the pool sizes from.
            // (The rule without the tier's 1 GiB reserve, which exceeds
            // this test's RAM.)
            let free = objects::free_bytes();
            objects::with_memory(|m| m.hold(9, 3 << 20)).unwrap();
            assert_eq!(tier.owner(), 7);
            assert_eq!(
                objects::with_memory(|m| m.cache_room(7, 0, 0)),
                free - (3 << 20)
            );
            assert_eq!(ram_room(7, 0), 0, "the reserve");
            // Instance 7's RAM share bounds the pool: a share of what it
            // already holds leaves it nothing more.
            let holds = objects::with_memory(|m| m.owned(7, Tier::Ram)).1;
            objects::with_memory(|m| m.set_ram_share(7, holds + 4096)).unwrap();
            assert_eq!(objects::with_memory(|m| m.cache_room(7, 0, 0)), 4096);
            objects::with_memory(|m| m.set_ram_share(7, holds)).unwrap();
            assert_eq!(objects::with_memory(|m| m.cache_room(7, 0, 0)), 0);
            objects::with_memory(|m| m.clear_ram_shares());
            tier.retire().unwrap();
            assert_eq!(objects::with_memory(|m| m.owned(7, Tier::Ram)), (0, 0));
        }
    }
}

/// Host geometry checks have no guest clock.
fn selection_now_ns() -> u64 {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        unsafe { crate::platform::envelope::role_now_ns() }
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    {
        0
    }
}
