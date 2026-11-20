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
mod prefix;
mod migration;
pub(crate) use prefix::{Store,Medium};
pub use migration::Migration;

use crate::{
    memory::Tier,
    platform::objects::{self, RamBuffer},
};
use core::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{AtomicU64, Ordering},
};

/// Slots one pool chunk holds, the chunks, the chunks the adoption
/// allocates itself (given chunks come after them), and the slots in all.
pub const POOL_CHUNK: usize = 256;
pub const POOL_CHUNKS: usize = 64;
const OWN_CHUNKS: usize = 16;
/// (layer, Expert) keys the tier can name: 64 layers of 512 Experts.
pub const MAX_KEYS: usize = 64 * 512;
pub const MAX_POOL: usize = POOL_CHUNK * POOL_CHUNKS;
/// RAM the tier leaves free for the other Instances' activations.
pub const POOL_RESERVE: u64 = 2 << 30;
/// Slots a usable tier holds at least: one request's whole miss set, so a
/// tier that fits is sized for a request even when RAM is tight.
pub const MIN_SLOTS: usize = 80;

/// What a model's tier is sized from: its largest Expert blob, sector
/// rounded, and the (layer, Expert) grid its keys are named in.
#[derive(Clone, Copy)]
pub struct Sizing {
    pub stride: u64,
    pub layers: u32,
    pub experts: u32,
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
    /// `map`, `keys` and `clock`, in one RAM buffer the adoption allocates.
    tables: UnsafeCell<Option<RamBuffer>>,
    hand: Cell<u32>,
    held: Cell<u64>,
}

impl RamTier {
    pub const fn new() -> Self {
        Self {
            pool: UnsafeCell::new([const { None }; POOL_CHUNKS]),
            stride: Cell::new(0),
            pool_slots: Cell::new(0),
            experts: Cell::new(0),
            tables: UnsafeCell::new(None),
            hand: Cell::new(0),
            held: Cell::new(0),
        }
    }
    /// Return the Expert tier's own RAM after all model readers and held
    /// slots drained. Given staging ranges are borrowed, never freed here.
    /// # Safety
    /// The Instance stopped its CPU workers and fenced its last GPU Step.
    pub unsafe fn retire(&self)->crate::Result<()> {
        if self.tier().is_some_and(|(_,_,clock)|clock.iter().any(|state|*state==2)) {
            return Err(crate::Error::State);
        }
        for chunk in &mut *self.pool.get() {
            objects::retire_buffer(chunk).map_err(|_|crate::Error::State)?;
        }
        objects::retire_buffer(&mut *self.tables.get()).map_err(|_|crate::Error::State)?;
        self.pool_slots.set(0);self.stride.set(0);self.experts.set(0);self.hand.set(0);self.held.set(0);
        Ok(())
    }
    pub fn ready(&self) -> bool {
        unsafe { (*self.pool.get())[0].is_some() }
    }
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
    /// Size the pool from the RAM free now, `MAX_MISSES` slots at least, and
    /// publish each chunk's address to the walk. Returns the slots it got,
    /// or `None` when the model's own grid cannot be named at all.
    ///
    /// # Safety
    /// Boot core, once, before any walk reads a chunk.
    pub unsafe fn adopt(&self, sizing: Sizing, addresses: &ChunkAddresses<'_>) -> Option<u32> {
        let stride = (sizing.stride + 4095) & !4095;
        let experts = sizing.experts;
        if experts == 0 || (sizing.layers as usize) * (experts as usize) > MAX_KEYS {
            return None;
        }
        let free = objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
        let want = ((free.saturating_sub(POOL_RESERVE) / stride) as usize)
            .clamp(MIN_SLOTS, OWN_CHUNKS * POOL_CHUNK);
        let chunks = &mut *self.pool.get();
        let mut have = 0usize;
        for chunk in chunks.iter_mut() {
            if have >= want {
                break;
            }
            let slots = (want - have).min(POOL_CHUNK);
            match RamBuffer::allocate(2, stride * slots as u64, 2 << 20) {
                Ok(buffer) => *chunk = Some(buffer),
                Err(_) => break,
            }
            have += slots;
        }
        let table_bytes = (MAX_KEYS * 2 + MAX_POOL * 3) as u64;
        let tables = RamBuffer::allocate(2, (table_bytes + 4095) & !4095, 4096);
        if have < MIN_SLOTS || tables.is_err() {
            for chunk in chunks.iter_mut() {
                *chunk = None;
            }
            return None;
        }
        if let Ok(tables) = tables {
            core::ptr::write_bytes(tables.pointer(), 0, table_bytes as usize);
            *self.tables.get() = Some(tables);
        }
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
        let free = objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
        let want = ((free.saturating_sub(POOL_RESERVE) / stride) as usize)
            .clamp(MIN_SLOTS, OWN_CHUNKS * POOL_CHUNK);
        let have = self.pool_slots.get() as usize;
        if want <= have {
            return 0;
        }
        let chunks = &mut *self.pool.get();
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
                            let chunk = &mut clock[chunk_index * POOL_CHUNK..(chunk_index + 1) * POOL_CHUNK];
                            chunk[..slots].fill(0);
                            chunk[slots..].fill(3);
                        }
                        added += slots;
                        self.pool_slots.set((chunk_index * POOL_CHUNK + slots) as u32);
                    }
                    Err(_) => break,
                }
            }
            next = (next / POOL_CHUNK + 1) * POOL_CHUNK;
        }
        added as u32
    }
    /// The cache's VRAM chunks' RAM copies, `(address, bytes, gpu)`, join
    /// the tier: each becomes `bytes / stride` slots, never taken past what
    /// it holds.
    ///
    /// # Safety
    /// Boot core: the cache's chunks stay mapped for the Instance's life.
    pub unsafe fn give(&self, ranges: &[(*mut u8, u64, u64)], addresses: &ChunkAddresses<'_>) -> u32 {
        let stride = self.stride.get();
        if stride == 0 || !self.ready() {
            return 0;
        }
        let mut added = 0u32;
        for &(at, bytes, gpu) in ranges {
            let holds = (bytes / stride) as usize;
            if at.is_null() || holds == 0 {
                continue;
            }
            let c = self.pool_slots.get() as usize / POOL_CHUNK;
            if c >= POOL_CHUNKS {
                break;
            }
            let slots = holds.min(POOL_CHUNK);
            addresses.cpu[c].store(at as u64, Ordering::Release);
            addresses.gpu[c].store(gpu, Ordering::Release);
            if let Some((_, _, clock)) = self.tier() {
                let chunk = &mut clock[c * POOL_CHUNK..(c + 1) * POOL_CHUNK];
                chunk[..slots].fill(0);
                chunk[slots..].fill(3);
            }
            self.pool_slots.set(((c + 1) * POOL_CHUNK) as u32);
            added += slots as u32;
        }
        added
    }
    /// The CPU address of pool slot `slot`.
    pub fn slot_address(&self, slot: u32, addresses: &ChunkAddresses<'_>) -> Option<*mut u8> {
        let base = addresses.cpu.get(slot as usize / POOL_CHUNK)?.load(Ordering::Acquire);
        (base != 0).then(|| (base + (slot as u64 % POOL_CHUNK as u64) * self.stride.get()) as *mut u8)
    }
    /// The tier's tables: the slot (+ 1) each key is in, the key (+ 1) each
    /// slot holds, and each slot's clock state.
    #[allow(clippy::mut_from_ref)]
    pub fn tier(&self) -> Option<(&mut [u16], &mut [u16], &mut [u8])> {
        let base = unsafe { (*self.tables.get()).as_ref()? }.pointer();
        unsafe {
            Some((
                core::slice::from_raw_parts_mut(base.cast::<u16>(), MAX_KEYS),
                core::slice::from_raw_parts_mut(base.add(MAX_KEYS * 2).cast::<u16>(), MAX_POOL),
                core::slice::from_raw_parts_mut(base.add(MAX_KEYS * 2 + MAX_POOL * 2), MAX_POOL),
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
    pub fn victim(&self, clock: &mut [u8]) -> Option<u32> {
        let slots = self.pool_slots.get();
        if slots == 0 {
            return None;
        }
        let mut h = self.hand.get();
        for _ in 0..2 * slots + 1 {
            // xorshift32: no allocator, one multiply-free step.
            h ^= h << 13;
            h ^= h >> 17;
            h ^= h << 5;
            let at = h % slots;
            match clock[at as usize] {
                0 | 1 => {
                    self.hand.set(h);
                    clock[at as usize] = 0;
                    return Some(at);
                }
                _ => {}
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
    /// Give each entry of a request its slot: the one that holds its blob
    /// already, or one the clock frees, which then needs a read. `entries`
    /// is the request's missed Experts and `slots` receives their slots.
    /// Returns, into `need`, the entry indexes that need a read and how many.
    pub fn assign(
        &self,
        layer: u32,
        entries: &[u32],
        slots: &mut [u32],
        need: &mut [u8],
    ) -> Result<usize, crate::Error> {
        let (map, keys, clock) = self.tier().ok_or(crate::Error::State)?;
        let mut needed = 0usize;
        for (k, &expert) in entries.iter().enumerate() {
            if expert >= self.experts.get() {
                return Err(crate::Error::Invalid);
            }
            let key = (layer * self.experts.get() + expert) as usize;
            if key >= MAX_KEYS {
                return Err(crate::Error::Invalid);
            }
            let slot = if map[key] != 0 {
                self.held.set(self.held.get() + 1);
                u32::from(map[key] - 1)
            } else {
                let slot = self.victim(clock).ok_or(crate::Error::Capacity)?;
                let old = keys[slot as usize];
                if old != 0 {
                    map[old as usize - 1] = 0;
                }
                keys[slot as usize] = key as u16 + 1;
                map[key] = slot as u16 + 1;
                need[needed] = k as u8;
                needed += 1;
                slot
            };
            clock[slot as usize] = 2;
            if let Some(slot_out) = slots.get_mut(k) {
                *slot_out = slot;
            }
        }
        Ok(needed)
    }
    /// The request is served: its slots stay as referenced, or, after a
    /// failed read, the slots it was reading hold nothing.
    pub fn release(&self, slots: &[u32], need: &[u8], failed: bool) {
        let Some((map, keys, clock)) = self.tier() else { return };
        for &slot in slots {
            let slot = slot as usize;
            if slot < MAX_POOL {
                clock[slot] = 1;
            }
        }
        if failed {
            for &k in need {
                let slot = slots.get(k as usize).copied().unwrap_or(0) as usize;
                if slot < MAX_POOL && keys[slot] != 0 {
                    map[keys[slot] as usize - 1] = 0;
                    keys[slot] = 0;
                    clock[slot] = 0;
                }
            }
        }
    }
}


#[cfg(test)]
mod retirement_tests {
    extern crate std;
    use super::*;
    #[test]
    fn expert_ram_retirement_waits_for_held_slots_and_releases_only_its_owners() {unsafe {
        let _serial=objects::SERIAL.lock().unwrap_or_else(|e|e.into_inner());
        let backing=std::boxed::Box::leak(std::vec![0u64;(8<<20)/8].into_boxed_slice());
        objects::add_ram(crate::memory::Range{address:backing.as_mut_ptr() as u64,bytes:(backing.len()*8) as u64}).unwrap();
        let tier=RamTier::new();
        let own=RamBuffer::allocate(2,4096,4096).unwrap();let own_id=own.object();
        let borrowed=RamBuffer::allocate(2,4096,4096).unwrap();let borrowed_id=borrowed.object();
        (*tier.pool.get())[0]=Some(own);tier.pool_slots.set(1);
        let bytes=(MAX_KEYS*2+MAX_POOL*3+4095)&!4095;
        let tables=RamBuffer::allocate(2,bytes as u64,4096).unwrap();
        core::ptr::write_bytes(tables.pointer(),0,bytes);let table_id=tables.object();
        *tier.tables.get()=Some(tables);
        let (_,_,clock)=tier.tier().unwrap();clock[0]=2;
        assert_eq!(tier.retire(),Err(crate::Error::State));
        assert!(objects::with_memory(|m|m.get(own_id)).is_ok());
        tier.tier().unwrap().2[0]=1;
        tier.held.set(9); // cumulative hit receipt, not a live reservation
        tier.retire().unwrap();assert!(!tier.ready());assert_eq!(tier.slots(),0);
        assert_eq!(objects::with_memory(|m|m.get(own_id)),Err(crate::memory::Error::Stale));
        assert_eq!(objects::with_memory(|m|m.get(table_id)),Err(crate::memory::Error::Stale));
        assert!(objects::with_memory(|m|m.get(borrowed_id)).is_ok());
        borrowed.retire().ok().unwrap();tier.retire().unwrap();
    }}
}
