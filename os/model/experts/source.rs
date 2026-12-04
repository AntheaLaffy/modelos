// SPDX-License-Identifier: MIT
//! Expert source requests and their original disk reader, RAM slots and seed.
use crate::memory::tier::resident::SlotReads;
use crate::{
    memory::{CoherentRam, MemoryRegion},
    Error, Result, WeightReader,
};
use core::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{fence, AtomicU32, Ordering},
};
pub const MAX_MISSES: usize = 512;
const EXPERT_PART: u32 = 2;
/// CPU reader claim bit; the low bits retain the number of landed parts.
pub const READING: u32 = 1 << 31;

impl SlotReads for crate::disk::weights::WeightReader {
    unsafe fn landed(&mut self) -> Result<Option<u32>> {
        self.poll()
    }
    fn free(&self) -> bool {
        self.free()
    }
    fn busy(&self) -> bool {
        self.busy()
    }
    unsafe fn read(&mut self, source: crate::image::FileRange, to: &MemoryRegion<CoherentRam>, offset: u64, tag: u32) -> Result<bool> {
        self.read(source, to, offset, tag)
    }
}

struct Seeding {
    metadata: Option<MemoryRegion<CoherentRam>>,
    // The slice points into the retained Object, never into this movable
    // handle. Drop the cursor before retiring that Object.
    cursor: Option<crate::memory::tier::seed::Seed<'static>>,
}

pub struct Source {
    /// The walk's request number and layer, and `entries[..count]` of global
    /// Expert keys (ranked seed may span layers). Two rounds' requests
    /// for the same layer must not look answered.
    pub requested: AtomicU32,
    pub layer: AtomicU32,
    pub count: AtomicU32,
    pub entries: [AtomicU32; MAX_MISSES],
    /// The pool slot that holds each entry's blob, once filled.
    pub slots: [AtomicU32; MAX_MISSES],
    /// Landed parts per entry (three means readable), also for warm slots;
    /// READING marks the one helper that claimed the published entry.
    /// Entries and their slots stay fixed through this request's CPU readers.
    pub ready: [AtomicU32; MAX_MISSES],
    /// The request number once every requested blob is in the pool.
    pub filled: AtomicU32,
    /// The reader has no remaining writer for this request fence.
    pub quiet: AtomicU32,
    /// Nonzero once the owner failed a read; `filled` is raised with it.
    pub failed: AtomicU32,
    reader: UnsafeCell<Option<WeightReader>>,
    /// The reused reader's immutable activation preload is outside service.
    read_base: Cell<u64>,
    seed: UnsafeCell<Option<Seeding>>,
    seed_error: Cell<Option<Error>>,
    /// The share of the RAM tier's pool the profile's ranked seed may keep,
    /// as the Instance's placement table writes it (`Placement::ram_keep`):
    /// the table at activation (`adopt`), then each later one
    /// (`set_placement`). Nothing is kept before a table names a share.
    ram_keep: Cell<u16>,
    /// The RAM tier: its pool, tables and eviction policy.
    pub tier: crate::memory::tier::RamTier,
    /// The entries of the request being served that need a read.
    need: UnsafeCell<[usize; MAX_MISSES]>,
    need_count: Cell<u32>,
    /// The request being served (step + 1), and the next part of it.
    serving: Cell<u32>,
    pub cursor: Cell<u32>,
    /// The parts of the fill being served that have landed.
    landed: Cell<u32>,
}
impl Source {
    pub const fn new() -> Self {
        Self {
            requested: AtomicU32::new(0),
            layer: AtomicU32::new(0),
            count: AtomicU32::new(0),
            entries: [const { AtomicU32::new(0) }; MAX_MISSES],
            slots: [const { AtomicU32::new(0) }; MAX_MISSES],
            ready: [const { AtomicU32::new(0) }; MAX_MISSES],
            filled: AtomicU32::new(0),
            quiet: AtomicU32::new(0),
            failed: AtomicU32::new(0),
            reader: UnsafeCell::new(None),
            read_base: Cell::new(0),
            seed: UnsafeCell::new(None),
            seed_error: Cell::new(None),
            ram_keep: Cell::new(0),
            tier: crate::memory::tier::RamTier::new(),
            need: UnsafeCell::new([0; MAX_MISSES]),
            need_count: Cell::new(0),
            serving: Cell::new(0),
            cursor: Cell::new(0),
            landed: Cell::new(0),
        }
    }
    pub fn begin(&self, layer: u32, experts: &[u32]) -> Result<u32> {
        if self.failed.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        for ((cell, ready), &expert) in self.entries.iter().zip(&self.ready).zip(experts) {
            cell.store(layer * self.tier.experts() + expert, Ordering::Relaxed);
            ready.store(0, Ordering::Relaxed);
        }
        Ok(self.request(layer, experts.len() as u32))
    }
    fn request(&self, layer: u32, count: u32) -> u32 {
        self.layer.store(layer, Ordering::Relaxed);
        self.count.store(count, Ordering::Relaxed);

        let fence = self
            .requested
            .load(Ordering::Relaxed)
            .wrapping_add(1)
            .max(1);
        self.requested.store(fence, Ordering::Release);
        if count == 0 {
            self.filled.store(fence, Ordering::Release);
            self.quiet.store(fence, Ordering::Release);
        }
        fence
    }
    /// Retire only after seeding and every accepted source writer drained.
    /// # Safety
    /// Serialized activation owner, with no worker using the pool.
    pub unsafe fn release_reader(&self) -> Result<Option<WeightReader>> {
        if (*self.seed.get()).is_some() || self.busy() {
            return Err(Error::State);
        }
        self.tier.retire()?;
        self.read_base.set(0);
        Ok((*self.reader.get()).take())
    }
    pub fn busy(&self) -> bool {
        unsafe { (*self.reader.get()).as_ref().is_some_and(|r| r.busy()) }
    }
    pub fn reads(&self) -> u64 {
        unsafe {
            (*self.reader.get())
                .as_ref()
                .map_or(0, |r| r.reads().saturating_sub(self.read_base.get()))
        }
    }
    /// Adopt the activation's reader and ranked complement into the same RAM tier.
    /// # Safety
    /// Serialized owner before any source request or worker can run.
    pub unsafe fn adopt(
        &self,
        reader: WeightReader,
        grant: &crate::model::experts::ExpertRequirements,
        granted: &mut [Option<MemoryRegion<CoherentRam>>],
        keep: u16,
        rank: impl FnOnce(&mut [u32]) -> Result<usize>,
    ) -> core::result::Result<(), WeightReader> {
        if self.tier.adopt(grant, granted).is_none() {
            return Err(reader);
        }
        let sizing = grant.sizing;
        self.read_base.set(reader.reads());
        *self.reader.get() = Some(reader);
        self.failed.store(0, Ordering::Relaxed);
        self.ram_keep.set(keep);
        self.seed_error.set(
            (|| {
                let keys = (sizing.layers as usize)
                    .checked_mul(sizing.experts as usize)
                    .ok_or(Error::Capacity)?;
                let layout =
                    core::alloc::Layout::array::<u32>(keys).map_err(|_| Error::Capacity)?;
                let metadata = match MemoryRegion::allocate(crate::memory::Kind::Expert, layout.size() as u64, 4096) {
                    Ok(metadata) => metadata,
                    // As Strata's what-fits fallback, unavailable optional rank
                    // storage leaves ordinary source reads in the existing pool.
                    Err(crate::memory::Error::NoSpace | crate::memory::Error::Capacity) => {
                        crate::log::note(b"ROLE_GRAPH_RAM_SEED metadata_unavailable=", &[(b"", 1)]);
                        return Ok(());
                    }
                    Err(_) => return Err(Error::Engine),
                };
                let state = (*self.seed.get()).insert(Seeding {
                    metadata: Some(metadata),
                    cursor: None,
                });
                let metadata = state.metadata.as_ref().ok_or(Error::State)?;
                let ranked =
                    core::slice::from_raw_parts_mut(metadata.pointer().cast::<u32>(), keys);
                let count = rank(ranked)?;
                // The charged Object remains stationary through all Seed calls. No
                // read borrows metadata after its cursor has been dropped.
                let ranked = core::slice::from_raw_parts(ranked.as_ptr(), count);
                state.cursor = Some(crate::memory::tier::seed::Seed::new(
                    &self.tier,
                    ranked,
                    self.ram_keep.get(),
                )?);
                Ok(())
            })()
            .err(),
        );
        Ok(())
    }
    /// Progress the adopted reader before any serving walk posts.
    /// # Safety
    /// Activation owner, before binding execution. Retain this source through
    /// accepted reads; its request service is inactive until completion.
    pub unsafe fn poll_weights(
        &self,
        parts: impl FnMut(u32, u32) -> Result<[crate::memory::tier::resident::CachePart; 3]>,
    ) -> Result<bool> {
        if let Some(error) = self.seed_error.get() {
            return Err(error);
        }
        let Some(state) = (*self.seed.get()).as_mut() else {
            return Ok(true);
        };
        let reader = (*self.reader.get()).as_mut().ok_or(Error::State)?;
        if let Some(seed) = state.cursor.as_mut() {
            if !self.poll_seed(seed, reader, parts)? {
                return Ok(false);
            }
            crate::log::note(
                b"ROLE_GRAPH_RAM_SEED kept=",
                &[
                    (b"", u64::from(seed.kept())),
                    (b" share=", u64::from(self.ram_keep.get())),
                ],
            );
            state.cursor = None;
        }
        crate::memory::MemoryRegion::retire_slot(&mut state.metadata).map_err(|_| Error::State)?;
        *self.seed.get() = None;

        self.read_base.set(reader.reads());
        Ok(true)
    }
    /// Drain preparation before Body returns the same reader or pool backing.
    /// # Safety
    /// Same exclusive retained owners as poll_weights; no serving reader.
    pub unsafe fn drain_weights(&self) -> Result<bool> {
        let Some(state) = (*self.seed.get()).as_mut() else {
            return Ok(true);
        };
        let reader = (*self.reader.get()).as_mut().ok_or(Error::State)?;
        if state.cursor.is_some() {
            if !self.drain_reads(reader)? {
                return Ok(false);
            }
            state.cursor = None;
        }
        crate::memory::MemoryRegion::retire_slot(&mut state.metadata).map_err(|_| Error::State)?;
        *self.seed.get() = None;
        self.seed_error.set(None);
        self.failed.store(0, Ordering::Relaxed);
        Ok(true)
    }
    /// Ranked preparation uses the same request, completion and failure service.
    pub(crate) unsafe fn poll_seed(
        &self,
        seed: &mut crate::memory::tier::seed::Seed<'_>,
        reader: &mut impl SlotReads,
        parts: impl FnMut(u32, u32) -> Result<[crate::model::CachePart; 3]>,
    ) -> Result<bool> {
        if self.failed.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        if seed.remaining == 0 {
            let done = self.drain_reads(reader)?;
            self.failed.store(0, Ordering::Relaxed);
            return Ok(done);
        }
        if self.serving.get() == 0
            && self.requested.load(Ordering::Acquire) == self.filled.load(Ordering::Acquire)
        {
            let count = seed.request(&self.tier, &self.entries);
            if count == 0 {
                return Ok(true);
            }
            for ready in &self.ready[..count] {
                ready.store(0, Ordering::Relaxed);
            }
            self.request(0, count as u32);
        }
        self.poll_reads(reader, parts, |_| Ok(()), |_| Ok(false))?;
        if self.serving.get() == 0 {
            return Ok(seed.complete(
                &self.tier,
                &self.slots[..self.count.load(Ordering::Relaxed) as usize],
            ));
        }
        Ok(false)
    }
    pub(crate) unsafe fn drain_reads(&self, reader: &mut impl SlotReads) -> Result<bool> {
        self.failed.store(1, Ordering::Release);
        self.filled.store(self.requested.load(Ordering::Acquire), Ordering::Release);
        self.poll_reads(reader, |_, _| Err(Error::State), |_| Ok(()), |_| Ok(false))?;
        Ok(!reader.busy())
    }
    pub fn start(&self) -> Result<()> {
        // A failed request can publish before its remaining disk lanes drain.
        if self.busy() {
            return Err(Error::State);
        }
        self.failed.store(0, Ordering::Relaxed);
        if self.requested.load(Ordering::Acquire) != self.filled.load(Ordering::Acquire) {
            return Err(Error::State);
        }
        Ok(())
    }
    pub unsafe fn hold_keep_share(&self, share: u16, rank: impl Fn(usize) -> u32) -> u32 {
        self.ram_keep.set(share);
        let budget = crate::memory::tier::seed::budget(&self.tier, share);
        {
            if let Some(seed) = (*self.seed.get())
                .as_mut()
                .and_then(|state| state.cursor.as_mut())
            {
                seed.limit(budget);
            }
        }
        let returned = crate::memory::tier::seed::return_surplus(&self.tier, budget, rank);
        if returned != 0 {
            crate::log::note(
                b"ROLE_GRAPH_RAM_KEEP share=",
                &[
                    (b"", u64::from(share)),
                    (b" returned=", u64::from(returned)),
                ],
            );
        }
        returned
    }
    pub fn fill(&self) -> (u64, u64) {
        if let Some(reader) = unsafe { (*self.reader.get()).as_ref() } {
            let timing = reader.timing();
            return (timing.busy_ns_sum, timing.copy_ns);
        }
        (0, 0)
    }
    /// The request is served: its slots stay as referenced, or, after a
    /// failed read, the slots it was reading hold nothing.
    fn release(&self, count: u32, failed: bool) {
        let need = unsafe { &*self.need.get() };
        let slots = &self.slots[..count as usize];
        self.tier.release(slots, &[], false);
        if failed {
            for &k in &need[..self.need_count.get() as usize] {
                if self.ready[k].load(Ordering::Acquire) & !READING != 3 {
                    self.tier.release(&slots[k..k + 1], &[0], true);
                }
            }
        }
    }
    unsafe fn serve_request(
        &self,
        mut parts_of: impl FnMut(u32, u32) -> Result<[crate::memory::tier::resident::CachePart; 3]>,
        reader: &mut impl crate::memory::tier::resident::SlotReads,
    ) -> Result<()> {
        if self.serving.get() == 0 {
            let requested = self.requested.load(Ordering::Acquire);
            if requested == self.filled.load(Ordering::Relaxed) {
                return Ok(());
            }
            self.serving.set(requested);
            self.cursor.set(0);
            self.landed.set(0);
            self.need_count.set(0);
            // A new request's evictions start somewhere else: a scan
            // larger than the tier must not lose every key it just
            // filled (see `victim`).
            self.tier.reshuffle(requested);
            let count = self.count.load(Ordering::Relaxed);
            let need = unsafe { &mut *self.need.get() };
            let needed = self
                .tier
                .assign(
                    self.entries[..count as usize]
                        .iter()
                        .map(|entry| entry.load(Ordering::Relaxed)),
                    &self.slots[..count as usize],
                    need,
                )?;
            self.need_count.set(needed as u32);
            let mut next = 0;
            for k in 0..count as usize {
                if next < needed && need[next] == k { next += 1; }
                else { self.ready[k].store(3, Ordering::Release); }
            }
        }
        // Every part of every needed blob, on as many lanes as are free.
        let parts = self.need_count.get() * 3;
        while self.cursor.get() < parts && reader.free() {
            let cursor = self.cursor.get();
            let k = (*self.need.get())[(cursor / 3) as usize];
            let key = self.entries[k].load(Ordering::Relaxed);
            let slot = self.slots[k].load(Ordering::Relaxed);
            let expert_parts = parts_of(key / self.tier.experts(), key % self.tier.experts())?;
            let (to, offset) = self.tier.slot_buffer(slot).unwrap();
            for p in &expert_parts[(cursor % 3) as usize..] {
                if !reader.free() || !reader.read(
                    crate::image::FileRange {
                        offset: p.logical,
                        bytes: p.bytes,
                    },
                    to,
                    offset + p.destination,
                    EXPERT_PART | ((k as u32) << 8),
                )? {
                    return Ok(());
                }
                self.cursor.set(self.cursor.get() + 1);
            }
        }
        if self.landed.get() < parts {
            return Ok(());
        }
        self.release(self.count.load(Ordering::Relaxed), false);
        fence(Ordering::SeqCst);
        self.filled.store(self.serving.get(), Ordering::Release);
        self.serving.set(0);
        Ok(())
    }
    /// One owner pass on the original weight reader. PLE retains its model
    /// row decoder; expert assignment, I/O progress and drainage stay here.
    /// # Safety
    /// Serialized owner; model callbacks retain their row destinations through drainage.
    pub unsafe fn poll(
        &self,
        parts: impl FnMut(u32, u32) -> Result<[crate::memory::tier::resident::CachePart; 3]>,
        row_landed: impl FnMut(u32) -> Result<()>,
        rows: impl FnOnce(&mut WeightReader) -> Result<bool>,
    ) -> Result<()> {
        let Some(reader) = (*self.reader.get()).as_mut() else {
            return Ok(());
        };
        self.poll_reads(reader, parts, row_landed, rows)
    }
    unsafe fn poll_reads<R: SlotReads>(
        &self,
        reader: &mut R,
        parts: impl FnMut(u32, u32) -> Result<[crate::memory::tier::resident::CachePart; 3]>,
        mut row_landed: impl FnMut(u32) -> Result<()>,
        rows: impl FnOnce(&mut R) -> Result<bool>,
    ) -> Result<()> {
        let result = (|| {
            while let Some(tag) = reader.landed()? {
                if tag & 0xff == EXPERT_PART {
                    self.ready[(tag >> 8) as usize].fetch_add(1, Ordering::Release);
                    self.landed.set(self.landed.get() + 1);
                } else {
                    row_landed(tag)?;
                }
            }
            if self.failed.load(Ordering::Acquire) == 0 && !rows(reader)? {
                self.serve_request(parts, reader)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            crate::log::note(b"ROLE_GRAPH_SOURCE_ERROR code=", &[(b"", error as u64)]);
        }
        let busy = reader.busy();
        if result.is_err() {
            self.failed.store(1, Ordering::Release);
            self
                .filled
                .store(self.requested.load(Ordering::Acquire), Ordering::Release);
        }
        if !busy {
            if self.failed.load(Ordering::Acquire) != 0 && self.serving.get() != 0 {
                self.release(self.count.load(Ordering::Relaxed), true);
                self.serving.set(0);
            }
            self
                .quiet
                .store(self.filled.load(Ordering::Acquire), Ordering::Release);
        }

        result
    }
}

#[cfg(all(test, not(feature = "kernel")))]
#[path = "source_tests.rs"]
mod tests;
