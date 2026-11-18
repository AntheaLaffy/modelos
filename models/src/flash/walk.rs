// SPDX-License-Identifier: MIT
//! Flash's per-layer CPU walk: the host half of a window step, as the original
//! Verifier and its Expert pool run it (`src/core/verify.cpp`,
//! `src/core/expert_source.cpp`).
//!
//! The round's CPU Op for step k waits (its producer) until the GPU's doorbell
//! has published layer k's routing (`seq` reaches k + 1). The walk then writes
//! the layer's plan into the Live `plan` arrays, in the pool's own layout
//! (`counts | start | dst | tok | ptr | ptr2 | start2 | dst2`): the resident
//! Experts the routing names, as groups of entries in routing order, each
//! group's blob its residency slot in the cache. It raises flagA (plan
//! published) and flagB (no PCIe share), then computes the CPU share: every
//! pair whose Expert missed gets that Expert's output for its token in its
//! `ymiss` row, unweighted, and every hit's row is zeroed, because `ymiss` is
//! reused from layer to layer (the pool's own rule). The Op's release then
//! raises `flag`.
//!
//! A missed Expert's blob is on the weight source disk. The walk names the
//! misses in `Fills`; the owner reads their blobs into the pool from its own
//! pass (`Filler::serve`), and the walk waits for them before it computes.
//! The pool is the Expert bank's RAM tier: as many blobs as the RAM beside
//! `POOL_RESERVE` holds, kept between rounds by (layer, Expert), so the owner
//! reads only the ones the pool does not hold. A slot the round needs is
//! pinned until its walk has computed; the others are taken back in clock
//! order. Once the first round has copied the cache's VRAM chunks up, their
//! RAM copies join the tier (`Filler::give`).
//!
//! The resident Experts are the cache slots the activation filled from the
//! weight source disk (`Model::cache`) at `plan.cache_base`: in VRAM as far as
//! VRAM goes after the banks (copied up from their RAM chunks in the first
//! round), the rest a RAM cache the GPU reads in place. The Image's residency table names 12,317 slots (the
//! capturing 5090's 30.5 GiB); `bind` rewrites those past what was filled as
//! misses, and with none filled every Expert is a miss.
use modelos_core::{
    engine::worker::CpuKernels, gpu::page_tables::Mapping, platform::objects::RamBuffer, resources::Rows,
    Error, Result,
};
#[cfg(feature = "kernel")]
use modelos_core::image::{FileRange, activation::body::WeightReader};
use core::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{fence, AtomicU32, AtomicU64, Ordering},
};

/// The walk's kernel id in its own CPU ring.
pub const WALK: u64 = 0x464c_5357;
/// A round whose token a window already accepted: its Step's one Op, which
/// runs nothing (`FlashSlot::prepare_template`).
pub const HELD: u64 = 0x464c_4844;
/// A helper's Op for one round: it computes the missed Experts the walk puts
/// on the board until the walk has run the round's last step. `args` is the
/// helper's index (bits 48 up), the round (bits 16 to 47) and the round's
/// steps (bits 0 to 15).
pub const ASSIST: u64 = 0x464c_4153;
/// A round's whole walk as one Op on the walk's AP: for each step it waits
/// for the step's doorbell (`seq` reaches k + 1), runs the step and raises
/// `flag` to k + 1 itself, so no step waits for the owner's pass to post it
/// (design B: no per-layer host wait in the pass). `args` is the round (bits
/// 16 up) and the round's steps (bits 0 to 15).
pub const ROUND: u64 = 0x464c_524e;
/// Helper cores beside the walk's own: every other online AP, up to this.
pub const MAX_HELPERS: usize = 15;
/// The share over PCIe of the design's `probe` Join ("hits in VRAM, a share
/// over PCIe, the rest on CPU workers"), in eighths of a step's misses: that
/// many of the misses whose blob the RAM tier holds in GPU-visible RAM run on
/// the GPU like hits, reading their blobs across PCIe. Off: the GPU reads a
/// blob in place at about 19 GB/s against the CPU workers' 53 (4 of 8 made
/// the GPU window 110 to 123 ms a round, `graph-native-route-co19`; 1 of 8 a
/// warm first token 2.32 s against 2.09, `co22`). The share pays once a copy
/// engine moves its blobs to VRAM first.
pub const GPU_SHARE: usize = 0;
/// What a weight read in flight is for, as its tag comes back from the reader.
const TAG_PLE: u32 = 1;
const TAG_PART: u32 = 2;
const TAG_PROBE: u32 = 3;
/// Distinct Experts one layer's window can miss: its pairs (`plan.cap`).
pub const MAX_MISSES: usize = 80;
/// Tokens a window computes on the CPU at once (`plan.cap / top_k`).
pub const MAX_ROWS: usize = 8;
/// The RAM tier: slots a pool chunk holds, the chunks, and the slots in all.
const POOL_CHUNK: usize = 256;
const POOL_CHUNKS: usize = 64;
/// The chunks the adoption allocates itself; given chunks come after them.
const OWN_CHUNKS: usize = 16;
const MAX_POOL: usize = POOL_CHUNK * POOL_CHUNKS;
/// (layer, Expert) keys the tier can name: 64 layers of 512 Experts.
const MAX_KEYS: usize = 64 * 512;
/// RAM the tier leaves free for the other Instances' activations.
const POOL_RESERVE: u64 = 2 << 30;

/// The walk's request for missed Experts' blobs, and the owner's answer.
pub struct Fills {
    /// The walk's request number, its layer, and `entries[..count]`, the
    /// layer's missed Experts. A number, not the step: two rounds' requests
    /// for the same layer must not look answered.
    requested: AtomicU32,
    layer: AtomicU32,
    count: AtomicU32,
    entries: [AtomicU32; MAX_MISSES],
    /// The pool slot that holds each entry's blob, once filled.
    slots: [AtomicU32; MAX_MISSES],
    /// The CPU share's board: the generation (bits 32 up), its entry count
    /// (bits 16 to 31) and the next entry to take (bits 0 to 15), the step,
    /// tokens, pairs and entries of that generation, how many are computed,
    /// and whether one failed. The walk sets it per step; it and its helpers
    /// take entries from it.
    board: AtomicU64,
    board_step: AtomicU32,
    board_tokens: AtomicU32,
    board_pairs: AtomicU32,
    board_done: AtomicU32,
    board_error: AtomicU32,
    /// The last step the walk ran, as `(round << 16) | (step + 1)`, and
    /// nonzero once a walk failed: the helpers' signals to stop.
    walked: AtomicU64,
    abort: AtomicU32,
    /// Nanoseconds the walk spent this round planning (to flagA and flagB),
    /// waiting for its fills, and computing its CPU share.
    spent_plan: AtomicU64,
    spent_fill: AtomicU64,
    spent_compute: AtomicU64,
    /// Nanoseconds the walk waited for the GPU this round: from raising one
    /// step's `flag` to the next step's doorbell (the GPU's combine and the
    /// next layer up to its routing), and before the first doorbell.
    spent_gpu: AtomicU64,
    spent_first: AtomicU64,
    /// Each pool chunk's GPU address where the GPU maps it (a cache chunk's
    /// staging copy given to the tier), else 0.
    gpu_chunks: [AtomicU64; POOL_CHUNKS],
    /// The misses this round ran on the GPU over PCIe.
    gpu_shared: AtomicU32,
    /// Each pool chunk's CPU address (0: none), `POOL_CHUNK` slots of
    /// `stride` bytes.
    chunks: [AtomicU64; POOL_CHUNKS],
    /// The request number once every requested blob is in the pool.
    filled: AtomicU32,
    /// Nonzero once the owner failed a read; `filled` is raised with it.
    failed: AtomicU32,
    /// Where the walk is (`step << 8 | phase`) and its last refusal
    /// (`step << 16 | site << 8 | error`), for the owner's waiting line.
    progress: AtomicU32,
    refused: AtomicU32,
    /// The round's PLE rows: staged (`ple_round`) and decoded into the
    /// `ple` port (`ple_ready`). Layer 0's walk returns only once they
    /// match, because its release lets layer 1 read the port.
    ple_round: AtomicU32,
    ple_ready: AtomicU32,
    /// The table probe: 1 when row 12,345 decoded to the original's values,
    /// 2 when it did not.
    probe: AtomicU32,
    /// The first step (+ 1) whose `x` rows the walk found non-finite, and
    /// the first whose CPU `ymiss` rows were; 0 for none.
    bad_x: AtomicU32,
    bad_y: AtomicU32,
}

/// What the owner's waiting line prints about the walk and the fills.
#[derive(Clone, Copy, Debug, Default)]
pub struct FillState {
    pub requested: u32,
    pub filled: u32,
    pub layer: u32,
    pub count: u32,
    pub failed: u32,
    pub progress: u32,
    pub refused: u32,
    pub cursor: u32,
    pub reads: u64,
    pub site: u32,
    /// Missed Experts the RAM tier held (no read), and its slots.
    pub held: u64,
    pub slots: u32,
    pub bad_x: u32,
    pub bad_y: u32,
    /// This round's walk time: planning, waiting for fills, the CPU share.
    pub spent_plan: u64,
    pub spent_fill: u64,
    pub spent_compute: u64,
    pub spent_gpu: u64,
    pub spent_first: u64,
}

/// The owner half: reads the requested blobs from the weight source disk into
/// the pool, one part at a time, from the owner pass.
pub struct Filler {
    fills: Fills,
    #[cfg(feature = "kernel")]
    reader: UnsafeCell<Option<WeightReader>>,
    pool: UnsafeCell<[Option<RamBuffer>; POOL_CHUNKS]>,
    /// Bytes between pool slots: the largest blob any layer has.
    stride: Cell<u64>,
    /// The RAM tier's slots, the slot (+ 1) that holds each key, the key
    /// (+ 1) each slot holds, each slot's clock state (0 free to take, 1
    /// referenced, 2 pinned by the request being served), and the hand.
    pool_slots: Cell<u32>,
    experts: Cell<u32>,
    /// `map`, `keys` and `clock`, in one RAM buffer the adoption allocates.
    tier_tables: UnsafeCell<Option<RamBuffer>>,
    hand: Cell<u32>,
    held: Cell<u64>,
    /// Whether the cache's VRAM chunks gave their RAM copies to the tier.
    given: Cell<bool>,
    /// The entries of the request being served that need a read.
    need: UnsafeCell<[u8; MAX_MISSES]>,
    need_count: Cell<u32>,
    /// The request being served (step + 1), and the next part of it.
    serving: Cell<u32>,
    cursor: Cell<u32>,
    /// The parts of the fill being served that have landed.
    landed: Cell<u32>,
    /// The PLE table's logical offset on the weight source disk (0: none),
    /// the round's rows, how many are decoded, and where they go.
    ple_base: Cell<u64>,
    ple_rows: UnsafeCell<[u32; MAX_ROWS * super::ple::HEADS]>,
    ple_count: Cell<u32>,
    ple_cursor: Cell<u32>,
    ple_out: Cell<*mut f32>,
    /// One row's bytes in flight, and the probe's decoded row.
    ple_raw: UnsafeCell<[u8; 128]>,
    probe_out: UnsafeCell<[f32; super::ple::HEAD_DIM]>,
    probe_pending: Cell<bool>,
    /// What the read in flight is for: 1 a round's PLE row, 2 an Expert
    /// part, 3 the probe.
    inflight: Cell<u8>,
    /// The captured tables inside slot 0's ranges, kept by the first round
    /// for the ranges a Request's start resets in RAM (`reset_in_place`).
    #[cfg(feature = "kernel")]
    pub(super) tables: UnsafeCell<Option<RamBuffer>>,
}

impl Filler {
    pub const fn new() -> Self {
        Self {
            fills: Fills {
                requested: AtomicU32::new(0),
                layer: AtomicU32::new(0),
                count: AtomicU32::new(0),
                entries: [const { AtomicU32::new(0) }; MAX_MISSES],
                slots: [const { AtomicU32::new(0) }; MAX_MISSES],
                board: AtomicU64::new(0),
                board_step: AtomicU32::new(0),
                board_tokens: AtomicU32::new(0),
                board_pairs: AtomicU32::new(0),
                board_done: AtomicU32::new(0),
                board_error: AtomicU32::new(0),
                walked: AtomicU64::new(0),
                abort: AtomicU32::new(0),
                spent_plan: AtomicU64::new(0),
                spent_fill: AtomicU64::new(0),
                spent_compute: AtomicU64::new(0),
                spent_gpu: AtomicU64::new(0),
                spent_first: AtomicU64::new(0),
                chunks: [const { AtomicU64::new(0) }; POOL_CHUNKS],
                gpu_chunks: [const { AtomicU64::new(0) }; POOL_CHUNKS],
                gpu_shared: AtomicU32::new(0),
                filled: AtomicU32::new(0),
                failed: AtomicU32::new(0),
                progress: AtomicU32::new(0),
                refused: AtomicU32::new(0),
                ple_round: AtomicU32::new(0),
                ple_ready: AtomicU32::new(0),
                probe: AtomicU32::new(0),
                bad_x: AtomicU32::new(0),
                bad_y: AtomicU32::new(0),
            },
            #[cfg(feature = "kernel")]
            reader: UnsafeCell::new(None),
            pool: UnsafeCell::new([const { None }; POOL_CHUNKS]),
            stride: Cell::new(0),
            pool_slots: Cell::new(0),
            experts: Cell::new(0),
            tier_tables: UnsafeCell::new(None),
            hand: Cell::new(0),
            held: Cell::new(0),
            given: Cell::new(false),
            need: UnsafeCell::new([0; MAX_MISSES]),
            need_count: Cell::new(0),
            serving: Cell::new(0),
            cursor: Cell::new(0),
            landed: Cell::new(0),
            ple_base: Cell::new(0),
            ple_rows: UnsafeCell::new([0; MAX_ROWS * super::ple::HEADS]),
            ple_count: Cell::new(0),
            ple_cursor: Cell::new(0),
            ple_out: Cell::new(core::ptr::null_mut()),
            ple_raw: UnsafeCell::new([0; 128]),
            #[cfg(feature = "kernel")]
            tables: UnsafeCell::new(None),
            probe_out: UnsafeCell::new([0.; super::ple::HEAD_DIM]),
            probe_pending: Cell::new(false),
            inflight: Cell::new(0),
        }
    }
    /// Stage a round's PLE rows (`rows`, token-major, 16 a token) for the
    /// owner to read and decode into `out`, the `ple` port.
    pub fn begin_ple(&self, rows: &[u32], out: *mut f32) -> Result<()> {
        let staged = unsafe { &mut *self.ple_rows.get() };
        if rows.len() > staged.len() || self.inflight.get() == 1 {
            return Err(Error::Capacity);
        }
        staged[..rows.len()].copy_from_slice(rows);
        self.ple_out.set(out);
        self.ple_cursor.set(0);
        // No table: nothing to read, and the round is ready as staged.
        self.ple_count.set(if self.ple_base.get() == 0 { 0 } else { rows.len() as u32 });
        let round = self.fills.ple_round.load(Ordering::Relaxed).wrapping_add(1);
        if self.ple_count.get() == 0 {
            self.fills.ple_ready.store(round, Ordering::Release);
        }
        self.fills.ple_round.store(round, Ordering::Release);
        Ok(())
    }
    /// Keep the weight source disk and allocate the pool: as many slots of
    /// the largest blob as the RAM beside `POOL_RESERVE` holds, at least
    /// `MAX_MISSES` and at most `MAX_POOL`, in chunks of `POOL_CHUNK`.
    ///
    /// # Safety
    /// Owner core; nothing reads the pool before this returns.
    #[cfg(feature = "kernel")]
    pub unsafe fn adopt(&self, model: &super::Model<'_>, reader: WeightReader) -> core::result::Result<(), WeightReader> {
        let mut stride = 0u64;
        for layer in 0..model.live().residency.layers {
            match model.experts().format(layer) {
                Ok(f) => stride = stride.max(f.bytes),
                Err(_) => return Err(reader),
            }
        }
        let stride = (stride + 4095) & !4095;
        let experts = model.live().residency.experts;
        if experts == 0 || (model.live().residency.layers as usize) * (experts as usize) > MAX_KEYS {
            return Err(reader);
        }
        let free = modelos_core::platform::objects::with_memory(|m| {
            m.stats(modelos_core::memory::Tier::Ram).free_bytes
        });
        let want = ((free.saturating_sub(POOL_RESERVE) / stride) as usize).clamp(MAX_MISSES, OWN_CHUNKS * POOL_CHUNK);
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
        if have < MAX_MISSES || tables.is_err() {
            for chunk in chunks.iter_mut() {
                *chunk = None;
            }
            return Err(reader);
        }
        if let Ok(tables) = tables {
            core::ptr::write_bytes(tables.pointer(), 0, table_bytes as usize);
            *self.tier_tables.get() = Some(tables);
        }
        // Slot `s` is in chunk `s / POOL_CHUNK`; the last chunk's slots past
        // what it holds are never taken.
        let used = chunks.iter().take_while(|c| c.is_some()).count();
        for (c, chunk) in chunks.iter().enumerate().take(used) {
            if let Some(chunk) = chunk {
                self.fills.chunks[c].store(chunk.pointer() as u64, Ordering::Release);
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
        *self.reader.get() = Some(reader);
        self.stride.set(stride);
        super::runtime::note(b"ROLE_GRAPH_RAM_TIER slots=", &[(b"", have as u64), (b" stride=", stride),
            (b" free=", free)]);
        // The PLE table, and its first read: the original's own probe row.
        if let Ok(ple) = model.ple_object() {
            self.ple_base.set(ple.logical);
            self.probe_pending.set(true);
        }
        Ok(())
    }
    pub fn ready(&self) -> bool {
        unsafe { (*self.pool.get())[0].is_some() }
    }
    /// Take more of the RAM that has become free since adoption: the pool
    /// was sized when the other Instances still held theirs, so a model
    /// that parks hands the tier nothing otherwise. Returns the slots added.
    ///
    /// # Safety
    /// Owner core, between Rounds: nothing reads the pool while this runs.
    pub unsafe fn grow(&self) -> u32 {
        let stride = self.stride.get();
        if stride == 0 || !self.ready() {
            return 0;
        }
        let free = modelos_core::platform::objects::with_memory(|m| {
            m.stats(modelos_core::memory::Tier::Ram).free_bytes
        });
        let want = ((free.saturating_sub(POOL_RESERVE) / stride) as usize)
            .clamp(MAX_MISSES, OWN_CHUNKS * POOL_CHUNK);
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
                        self.fills.chunks[chunk_index].store(at, Ordering::Release);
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
        let slots = self.pool_slots.get();
        if added != 0 {
            super::runtime::note(b"ROLE_GRAPH_RAM_TIER grown=", &[(b"", added as u64),
                (b" slots=", u64::from(slots))]);
        }
        added as u32
    }
    /// The CPU address of pool slot `slot`.
    fn slot_address(&self, slot: u32) -> Option<*mut u8> {
        let base = self.fills.chunks.get(slot as usize / POOL_CHUNK)?.load(Ordering::Acquire);
        (base != 0).then(|| (base + (slot as u64 % POOL_CHUNK as u64) * self.stride.get()) as *mut u8)
    }
    /// The last round a walk ran a step of (the round in `walked`): a new slot's
    /// rounds go on from it.
    pub fn last_round(&self) -> u32 {
        (self.fills.walked.load(Ordering::Acquire) >> 16) as u32
    }
    /// A round's start, before its Ops exist: clear the `abort` a failed
    /// walk raised for its own round's helpers. Raised once and never
    /// cleared, it made every later round's helpers return at once, so the
    /// walk computed every miss alone for the rest of the boot.
    pub fn open_round(&self) {
        self.fills.abort.store(0, Ordering::Release);
    }
    /// Whether the cache's RAM copies are the tier's already.
    /// The misses the last round ran on the GPU over PCIe.
    pub fn gpu_shared(&self) -> u64 {
        u64::from(self.fills.gpu_shared.load(Ordering::Relaxed))
    }
    pub fn given(&self) -> bool {
        self.given.get()
    }
    /// The RAM copies of the cache's VRAM chunks, `(address, bytes)`, join
    /// the tier as chunks of their own, each with as many blobs as its bytes
    /// hold.
    ///
    /// A range need not hold a whole `POOL_CHUNK`: with the RAM tight (a
    /// bigger model resident beside Flash) each cache chunk is smaller than
    /// one tier chunk, and requiring a whole one discarded every range - the
    /// tier then kept nothing (`boot-1795013799435075370`: `given=0`, 26
    /// ranges offered, `held=0` in all 34 Rounds). A chunk's unused tail is
    /// marked never-taken, exactly as adoption marks a partial last chunk.
    ///
    /// # Safety
    /// Owner core. Each range is RAM nothing else reads or writes again; its
    /// third value is the range's GPU address (0: the GPU does not map it).
    pub unsafe fn give(&self, ranges: &[(*mut u8, u64, u64)]) -> u32 {
        self.given.set(true);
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
            self.fills.chunks[c].store(at as u64, Ordering::Release);
            self.fills.gpu_chunks[c].store(gpu, Ordering::Release);
            if let Some((_, _, clock)) = self.tier() {
                let chunk = &mut clock[c * POOL_CHUNK..(c + 1) * POOL_CHUNK];
                chunk[..slots].fill(0);
                // Past what this range holds: never taken, so `victim` never
                // hands out a slot that points past the range.
                chunk[slots..].fill(3);
            }
            self.pool_slots.set(((c + 1) * POOL_CHUNK) as u32);
            added += slots as u32;
        }
        super::runtime::note(b"ROLE_GRAPH_RAM_TIER given=", &[(b"", u64::from(added)),
            (b" slots=", u64::from(self.pool_slots.get())), (b" ranges=", ranges.len() as u64)]);
        added
    }
    /// The tier's tables: the slot (+ 1) each key is in, the key (+ 1) each
    /// slot holds, and each slot's clock state.
    #[allow(clippy::mut_from_ref)]
    fn tier(&self) -> Option<(&mut [u16], &mut [u16], &mut [u8])> {
        let base = unsafe { (*self.tier_tables.get()).as_ref()? }.pointer();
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
    fn victim(&self, clock: &mut [u8]) -> Option<u32> {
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
    fn reshuffle(&self, request: u32) {
        self.hand.set(request.wrapping_mul(2_654_435_761) | 1);
    }
    /// Give each entry of the request its slot: the one that holds its blob
    /// already, or one the clock frees, which then needs a read.
    fn assign(&self, layer: u32, count: u32) -> Result<()> {
        let (map, keys, clock) = self.tier().ok_or(Error::State)?;
        let need = unsafe { &mut *self.need.get() };
        let mut needed = 0usize;
        for k in 0..count as usize {
            let expert = self.fills.entries[k].load(Ordering::Relaxed);
            if expert >= self.experts.get() {
                return Err(Error::Invalid);
            }
            let key = (layer * self.experts.get() + expert) as usize;
            if key >= MAX_KEYS {
                return Err(Error::Invalid);
            }
            let slot = if map[key] != 0 {
                self.held.set(self.held.get() + 1);
                u32::from(map[key] - 1)
            } else {
                let slot = self.victim(clock).ok_or(Error::Capacity)?;
                let old = keys[slot as usize];
                if old != 0 {
                    map[old as usize - 1] = 0;
                }
                keys[slot as usize] = key as u16 + 1;
                map[key] = slot as u16 + 1;
                need[needed] = k as u8;
                needed += 1;
                // Counted at once: a refusal later in this request still
                // clears every slot it named.
                self.need_count.set(needed as u32);
                slot
            };
            clock[slot as usize] = 2;
            self.fills.slots[k].store(slot, Ordering::Relaxed);
        }
        self.need_count.set(needed as u32);
        Ok(())
    }
    /// The request is served: its slots stay as referenced, or, after a
    /// failed read, the slots it was reading hold nothing.
    fn release(&self, count: u32, failed: bool) {
        let Some((map, keys, clock)) = self.tier() else { return };
        let need = unsafe { &*self.need.get() };
        for k in 0..(count as usize).min(MAX_MISSES) {
            let slot = self.fills.slots[k].load(Ordering::Relaxed) as usize;
            if slot < MAX_POOL {
                clock[slot] = 1;
            }
        }
        if failed {
            for &k in &need[..self.need_count.get() as usize] {
                let slot = self.fills.slots[k as usize].load(Ordering::Relaxed) as usize;
                if slot < MAX_POOL && keys[slot] != 0 {
                    map[keys[slot] as usize - 1] = 0;
                    keys[slot] = 0;
                    clock[slot] = 0;
                }
            }
        }
    }
    pub fn state(&self) -> FillState {
        let f = &self.fills;
        #[cfg(feature = "kernel")]
        let (reads, site) = unsafe { (*self.reader.get()).as_ref().map_or((0, 0), |r| (r.reads(), u32::from(r.site()))) };
        #[cfg(not(feature = "kernel"))]
        let (reads, site) = (0, 0);
        FillState {
            requested: f.requested.load(Ordering::Relaxed),
            filled: f.filled.load(Ordering::Relaxed),
            layer: f.layer.load(Ordering::Relaxed),
            count: f.count.load(Ordering::Relaxed),
            failed: f.failed.load(Ordering::Relaxed),
            progress: f.progress.load(Ordering::Relaxed),
            refused: f.refused.load(Ordering::Relaxed),
            cursor: self.cursor.get(),
            reads,
            site,
            held: self.held.get(),
            slots: self.pool_slots.get(),
            bad_x: f.bad_x.load(Ordering::Relaxed),
            bad_y: f.bad_y.load(Ordering::Relaxed),
            spent_plan: f.spent_plan.load(Ordering::Relaxed),
            spent_fill: f.spent_fill.load(Ordering::Relaxed),
            spent_compute: f.spent_compute.load(Ordering::Relaxed),
            spent_gpu: f.spent_gpu.load(Ordering::Relaxed),
            spent_first: f.spent_first.load(Ordering::Relaxed),
        }
    }
    /// One bounded action per owner pass: finish the read in flight, or post
    /// the next part of the request, or publish the request filled.
    ///
    /// # Safety
    /// Owner core.
    #[cfg(not(feature = "kernel"))]
    pub unsafe fn serve(&self, _model: &super::Model<'_>) -> Result<()> {
        Ok(())
    }
    /// # Safety
    /// Owner core.
    #[cfg(feature = "kernel")]
    pub unsafe fn serve(&self, model: &super::Model<'_>) -> Result<()> {
        let Some(reader) = (*self.reader.get()).as_mut() else {
            return Ok(());
        };
        if !self.ready() {
            return Ok(());
        }
        let fills = &self.fills;
        let result = (|| {
            use super::ple;
            // Every read that landed since the last pass. A PLE row or the
            // probe is the only read of its kind in flight (one raw row
            // buffer); an Expert's parts go out on every free lane.
            while let Some(tag) = unsafe { reader.poll() }? {
                let raw = unsafe { &*self.ple_raw.get() };
                match tag {
                    TAG_PLE => {
                        self.inflight.set(0);
                        let at = self.ple_cursor.get() as usize;
                        let out = unsafe {
                            core::slice::from_raw_parts_mut(self.ple_out.get().add(at * ple::HEAD_DIM), ple::HEAD_DIM)
                        };
                        ple::dequant(raw, out);
                        self.ple_cursor.set(at as u32 + 1);
                    }
                    TAG_PROBE => {
                        self.inflight.set(0);
                        let out = unsafe { &mut *self.probe_out.get() };
                        ple::dequant(raw, out);
                        let matches = out[..8] == ple::PROBE_HEAD[..] && out[ple::HEAD_DIM - 8..] == ple::PROBE_TAIL[..];
                        fills.probe.store(if matches { 1 } else { 2 }, Ordering::Relaxed);
                        self.probe_pending.set(false);
                        super::runtime::note(b"ROLE_GRAPH_PLE_PROBE row=", &[(b"", u64::from(ple::PROBE_ROW)),
                            (b" match=", u64::from(matches)), (b" first_bits=", u64::from(out[0].to_bits())),
                            (b" last_bits=", u64::from(out[ple::HEAD_DIM - 1].to_bits()))]);
                    }
                    _ => self.landed.set(self.landed.get() + 1),
                }
            }
            // The PLE rows first: layer 0's walk waits on them.
            let table = self.ple_base.get();
            let raw = unsafe { (*self.ple_raw.get()).as_mut_ptr() };
            if self.inflight.get() == 0 && self.probe_pending.get() {
                let offset = table + u64::from(ple::PROBE_ROW) * ple::ROW_BYTES;
                if unsafe { reader.read(FileRange { offset, bytes: ple::ROW_BYTES }, raw, TAG_PROBE) }? {
                    self.inflight.set(3);
                }
                return Ok(());
            }
            if self.ple_cursor.get() < self.ple_count.get() {
                if self.inflight.get() == 0 {
                    let row = unsafe { (*self.ple_rows.get())[self.ple_cursor.get() as usize] };
                    let offset = table + u64::from(row) * ple::ROW_BYTES;
                    if unsafe { reader.read(FileRange { offset, bytes: ple::ROW_BYTES }, raw, TAG_PLE) }? {
                        self.inflight.set(1);
                    }
                }
                return Ok(());
            }
            if self.inflight.get() != 0 {
                return Ok(());
            }
            let round = fills.ple_round.load(Ordering::Acquire);
            if self.ple_count.get() != 0 && fills.ple_ready.load(Ordering::Relaxed) != round {
                fence(Ordering::SeqCst);
                fills.ple_ready.store(round, Ordering::Release);
            }
            if self.serving.get() == 0 {
                let requested = fills.requested.load(Ordering::Acquire);
                if requested == fills.filled.load(Ordering::Relaxed) {
                    return Ok(());
                }
                self.serving.set(requested);
                self.cursor.set(0);
                self.landed.set(0);
                self.need_count.set(0);
                // A new request's evictions start somewhere else: a scan
                // larger than the tier must not lose every key it just
                // filled (see `victim`).
                self.reshuffle(requested);
                let layer = fills.layer.load(Ordering::Relaxed);
                let count = fills.count.load(Ordering::Relaxed).min(MAX_MISSES as u32);
                self.assign(layer, count)?;
            }
            // Every part of every needed blob, on as many lanes as are free.
            let layer = fills.layer.load(Ordering::Relaxed);
            let parts = self.need_count.get() * 3;
            while self.cursor.get() < parts && reader.free() {
                let cursor = self.cursor.get();
                let (i, part) = (cursor / 3, (cursor % 3) as usize);
                let k = unsafe { (*self.need.get())[i as usize] } as usize;
                let expert = fills.entries[k].load(Ordering::Relaxed);
                let slot = fills.slots[k].load(Ordering::Relaxed);
                let expert_parts = model.expert_parts(layer, expert).map_err(|_| Error::Invalid)?;
                let p = expert_parts[part];
                let to = unsafe { self.slot_address(slot).ok_or(Error::Invalid)?.add(p.destination as usize) };
                if !unsafe { reader.read(FileRange { offset: p.logical, bytes: p.bytes }, to, TAG_PART) }? {
                    break;
                }
                self.cursor.set(cursor + 1);
            }
            if self.landed.get() < parts {
                return Ok(());
            }
            self.release(fills.count.load(Ordering::Relaxed), false);
            fence(Ordering::SeqCst);
            fills.filled.store(self.serving.get(), Ordering::Release);
            self.serving.set(0);
            Ok(())
        })();
        if result.is_err() {
            if self.serving.get() != 0 {
                self.release(fills.count.load(Ordering::Relaxed), true);
                self.serving.set(0);
            }
            fills.failed.store(1, Ordering::Release);
            fills.filled.store(fills.requested.load(Ordering::Acquire), Ordering::Release);
            fills.ple_ready.store(fills.ple_round.load(Ordering::Acquire), Ordering::Release);
        }
        result
    }
}

/// One layer's Expert format, from the Image: what the CPU kernels need.
#[derive(Clone, Copy, Default)]
struct LayerFormat {
    gate_up: u32,
    down: u32,
    bytes: u64,
}

/// The CPU kernels' per-token scratch for one Expert at a time. A Q2 down
/// projection quantizes its hidden row to 7,424 bytes (the production ABI's
/// `Q2_BYTES`; `graph-native-route-r34` refused layer 1 with 1 KiB a row), so
/// each quantized row has 8 KiB.
#[repr(C, align(64))]
pub struct Scratch {
    /// The routed tokens' MoE inputs, gathered into consecutive rows.
    input: [f32; MAX_ROWS * 4096],
    activation: [u8; MAX_ROWS * 4096],
    quantized: [u8; MAX_ROWS * 8192],
    hidden: [f32; MAX_ROWS * 1024],
    output: [f32; MAX_ROWS * 4096],
}

#[derive(Clone)]
pub struct Walk {
    ids: *const i32,
    residency: *const i32,
    counts: *mut i32,
    start: *mut i32,
    dst: *mut i32,
    tok: *mut i32,
    ptr: *mut u64,
    start2: *mut i32,
    seq: *const AtomicU32,
    flag: *const AtomicU32,
    flag_a: *const AtomicU32,
    flag_b: *const AtomicU32,
    x: *const f32,
    ymiss: *mut f32,
    top_k: u32,
    experts: u32,
    layers: u32,
    cap: u32,
    cache_base: u64,
    cache_blob: u64,
    /// Whether the resident Expert cache exists.
    cache: bool,
    /// The hidden width (`x` and `ymiss` rows) and the Experts' inner width.
    width: usize,
    inner: usize,
    formats: [LayerFormat; 64],
    fills: *const Fills,
    /// Bytes between the RAM tier's slots (`Fills::chunks`).
    stride: u64,
    scratch: *mut Scratch,
    /// This walk's last fill request number.
    ticket: u32,
    /// Helpers that compute the CPU share beside this walk (0: it computes
    /// every missed Expert itself).
    helpers: u32,
}

impl Walk {
    /// The walk over the Live ports of `model`, each a RAM bank the
    /// activation mapped in place (`mappings`).
    /// `filled` cache slots hold their Experts (the activation read them from
    /// the weight source disk); the residency table's larger slots are
    /// rewritten as misses, in its RAM bank, before the first round.
    pub fn bind(
        model: &super::Model<'_>,
        mappings: &[&Mapping],
        filled: u32,
        filler: &Filler,
        scratch: *mut Scratch,
    ) -> Result<Self> {
        let live = model.live();
        let roles = &live.roles;
        let plan = &live.plan;
        let residency = &live.residency;
        let cap = plan.cap;
        if cap == 0 || cap as usize > MAX_MISSES || live.top_k == 0 || cap / live.top_k > MAX_ROWS as u32
            || residency.experts == 0 || residency.layers == 0 || residency.layers > 64
            || residency.bytes < u64::from(residency.layers) * u64::from(residency.experts) * 4
        {
            return Err(Error::Invalid);
        }
        let mut formats = [LayerFormat::default(); 64];
        let (mut width, mut inner) = (0usize, 0usize);
        for layer in 0..residency.layers {
            let f = model.experts().format(layer).map_err(|_| Error::Invalid)?;
            if layer > 0 && (f.n as usize != width || f.ff as usize != inner) {
                return Err(Error::Invalid);
            }
            (width, inner) = (f.n as usize, f.ff as usize);
            if filler.ready() && f.bytes > filler.stride.get() {
                return Err(Error::Invalid);
            }
            formats[layer as usize] = LayerFormat { gate_up: f.gu_type, down: f.down_type, bytes: f.bytes };
        }
        if width == 0 || inner == 0 || width > 4096 || inner > 1024
            || roles.x.bytes < (MAX_ROWS * width * 4) as u64
            || roles.ymiss.bytes < u64::from(cap) * width as u64 * 4
        {
            return Err(Error::Invalid);
        }
        // No pool (no weight source disk was adopted): a miss is refused.

        // The residency table is a VRAM-tier bank: the walk reads and
        // rewrites its RAM copy, which the first round uploads.
        let view = |va: u64, bytes: u64| super::runtime::host_view(model, mappings, va, bytes);
        let array = |i: usize| view(plan.arrays[i], plan.sizes[i]);
        let table = view(residency.va, residency.bytes)?.cast::<i32>();
        for entry in 0..(residency.layers * residency.experts) as usize {
            unsafe {
                if table.add(entry).read_volatile() >= filled as i32 {
                    table.add(entry).write_volatile(-1);
                }
            }
        }
        Ok(Self {
            ids: view(roles.ids.va, u64::from(cap) * 4)?.cast(),
            residency: view(residency.va, residency.bytes)?.cast(),
            counts: array(0)?.cast(),
            start: array(1)?.cast(),
            dst: array(2)?.cast(),
            tok: array(3)?.cast(),
            ptr: array(4)?.cast(),
            start2: array(6)?.cast(),
            seq: view(roles.seq.va, 4)?.cast(),
            flag: view(roles.flag.va, 4)?.cast(),
            flag_a: view(roles.flag_a.va, 4)?.cast(),
            flag_b: view(roles.flag_b.va, 4)?.cast(),
            x: view(roles.x.va, roles.x.bytes)?.cast(),
            ymiss: view(roles.ymiss.va, roles.ymiss.bytes)?.cast(),
            top_k: live.top_k,
            experts: residency.experts,
            layers: residency.layers,
            cap,
            cache_base: plan.cache_base,
            cache_blob: plan.cache_blob,
            cache: filled != 0,
            width,
            inner,
            formats,
            fills: &filler.fills,
            stride: filler.stride.get(),
            scratch,
            ticket: filler.fills.requested.load(Ordering::Relaxed),
            helpers: 0,
        })
    }
    /// A helper's walk: the same views, its own scratch.
    pub fn helper(&self, scratch: *mut Scratch) -> Self {
        let mut walk = self.clone();
        walk.scratch = scratch;
        walk.helpers = 0;
        walk
    }
    /// How many helpers take the CPU share with this walk.
    pub fn set_helpers(&mut self, helpers: u32) {
        self.helpers = helpers;
    }
    /// Put a step's missed Experts on the board, take entries with the
    /// helpers until none are left, and wait until every one is computed.
    fn share(&self, step: u32, tokens: usize, pairs: usize, count: usize) -> Result<()> {
        let fills = unsafe { &*self.fills };
        fills.board_step.store(step, Ordering::Relaxed);
        fills.board_tokens.store(tokens as u32, Ordering::Relaxed);
        fills.board_pairs.store(pairs as u32, Ordering::Relaxed);
        fills.board_done.store(0, Ordering::Relaxed);
        fills.board_error.store(0, Ordering::Relaxed);
        if count > MAX_MISSES || count >= 1 << 16 {
            return Err(Error::Capacity);
        }
        // The count is in the board word with the generation, so an entry is
        // taken only while its own generation is open. With the count in a
        // field of its own, a helper that found the last generation fully
        // taken could read this one's larger count before the generation
        // moved, take one past the old end, compute it over a mix of the two
        // steps and count it as done for this one: rows of `ymiss` changed
        // after they were written and the walk raised `flag` while a helper
        // was still writing (`late` 18 and 23 in graph-native-route-co11
        // and co12; picks differing at 1 to 3 of 256 positions a boot).
        let generation = (fills.board.load(Ordering::Relaxed) >> 32) + 1;
        fills.board.store(generation << 32 | (count as u64) << 16, Ordering::Release);
        self.take(generation);
        while fills.board_done.load(Ordering::Acquire) < count as u32 {
            core::hint::spin_loop();
        }
        if fills.board_error.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        Ok(())
    }
    /// Take and compute the board's entries of `generation` until none are
    /// left. An entry is taken by moving the board's cursor past it, so the
    /// step, rows and slots read before the move are that generation's.
    fn take(&self, generation: u64) {
        let fills = unsafe { &*self.fills };
        loop {
            let cursor = fills.board.load(Ordering::Acquire);
            if cursor >> 32 != generation {
                return;
            }
            let step = fills.board_step.load(Ordering::Relaxed);
            let tokens = fills.board_tokens.load(Ordering::Relaxed) as usize;
            let pairs = fills.board_pairs.load(Ordering::Relaxed) as usize;
            let count = (cursor >> 16) as u32 & 0xffff;
            let entry = cursor as u32 & 0xffff;
            if entry >= count || entry as usize >= MAX_MISSES {
                return;
            }
            if fills.board.compare_exchange(cursor, cursor + 1, Ordering::AcqRel, Ordering::Acquire).is_err() {
                continue;
            }
            let expert = fills.entries[entry as usize].load(Ordering::Relaxed) as i32;
            let slot = fills.slots[entry as usize].load(Ordering::Relaxed) as usize;
            self.mark(step, 4, entry as usize);
            if self.compute(step, slot, expert, tokens, pairs).is_err() {
                fills.board_error.store(1, Ordering::Release);
            }
            fills.board_done.fetch_add(1, Ordering::AcqRel);
        }
    }
    /// A helper's round: take the board's entries as the walk puts them
    /// there, until the walk has run the round's last step or failed.
    fn assist(&self, args: u64) -> Result<()> {
        let fills = unsafe { &*self.fills };
        let until = args & ((1 << 48) - 1);
        loop {
            if fills.walked.load(Ordering::Acquire) >= until || fills.abort.load(Ordering::Acquire) != 0 {
                return Ok(());
            }
            self.take(fills.board.load(Ordering::Acquire) >> 32);
            core::hint::spin_loop();
        }
    }

    /// Ask the owner for the missed blobs and wait until they are in the pool.
    fn fill(&mut self, step: u32, misses: &[u32]) -> Result<()> {
        let fills = unsafe { &*self.fills };
        for (cell, &expert) in fills.entries.iter().zip(misses) {
            cell.store(expert, Ordering::Relaxed);
        }
        fills.layer.store(step, Ordering::Relaxed);
        fills.count.store(misses.len() as u32, Ordering::Relaxed);
        self.ticket = self.ticket.wrapping_add(1);
        self.mark(step, 3, misses.len());
        fills.requested.store(self.ticket, Ordering::Release);
        while fills.filled.load(Ordering::Acquire) != self.ticket {
            core::hint::spin_loop();
        }
        if fills.failed.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        Ok(())
    }

    /// Expert `expert` (pool slot `slot`) for every pair that routes to it:
    /// each pair's token through the production kernels, into its `ymiss` row.
    #[cfg(all(feature = "kernel", target_os = "none"))]
    fn compute(&self, step: u32, slot: usize, expert: i32, tokens: usize, pairs: usize) -> Result<()> {
        use modelos_core::engine::cpu::{Expert, Format, Kernel, ProductionKernels};
        let f = self.formats[step as usize];
        let format = Format { input: self.width, hidden: self.inner, gate_up: f.gate_up, down: f.down };
        let layout = format.layout()?;
        if layout.blob_bytes as u64 != f.bytes {
            return Err(Error::Invalid);
        }
        let scratch = unsafe { &mut *self.scratch };
        let blob = unsafe {
            let fills = &*self.fills;
            let chunk = fills.chunks.get(slot / POOL_CHUNK).ok_or(Error::Invalid)?.load(Ordering::Acquire) as *const u8;
            if chunk.is_null() {
                return Err(Error::Invalid);
            }
            core::slice::from_raw_parts(chunk.add((slot % POOL_CHUNK) * self.stride as usize), layout.blob_bytes)
        };
        if self.width > 4096 {
            return Err(Error::Invalid);
        }
        let id = |i: usize| unsafe { self.ids.add(i).read_volatile() };
        // The pairs this Expert serves, in pair order. A token routes to an
        // Expert at most once, so there are at most `MAX_ROWS` of them.
        let mut rows = [0usize; MAX_ROWS];
        let mut k = 0usize;
        for i in (0..pairs).filter(|&i| id(i) == expert) {
            *rows.get_mut(k).ok_or(Error::Capacity)? = i;
            k += 1;
        }
        if k == 0 {
            return Ok(());
        }
        // Their tokens' inputs, gathered into consecutive rows, so the
        // production kernels read the blob once for all of them, as
        // Strata's CPU worker gathers its routed tokens. One token a call
        // read the 2.66 MB blob once a token.
        for (r, &i) in rows[..k].iter().enumerate() {
            let token = i / self.top_k as usize;
            if token >= tokens {
                return Err(Error::Invalid);
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.x.add(token * self.width),
                    scratch.input.as_mut_ptr().add(r * self.width),
                    self.width,
                );
            }
        }
        let job = Expert::new(
            format,
            blob,
            &scratch.input[..k * self.width],
            &mut scratch.output,
            &mut scratch.activation,
            &mut scratch.quantized,
            &mut scratch.hidden,
        )?
        .with_routed_tokens(k)?;
        let mut jobs = [job];
        ProductionKernels::new(&mut jobs).run(Kernel::Expert as u64, 0, Rows { first: 0, count: k as u32 })?;
        for (r, &i) in rows[..k].iter().enumerate() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    jobs[0].output().as_ptr().add(r * self.width),
                    self.ymiss.add(i * self.width),
                    self.width,
                );
            }
        }
        Ok(())
    }
    /// The production CPU kernels link into the kernel image only.
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    fn compute(&self, _step: u32, _slot: usize, _expert: i32, _tokens: usize, _pairs: usize) -> Result<()> {
        Err(Error::Engine)
    }
}

impl CpuKernels for Walk {
    /// `args` is the step (the MoE layer), `rows.count` the window's tokens.
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> Result<()> {
        if kernel == ASSIST {
            return self.assist(args);
        }
        let result = self.walk(kernel, args, rows);
        if let Err(e) = result {
            let fills = unsafe { &*self.fills };
            fills.abort.store(1, Ordering::Release);
            let at = fills.progress.load(Ordering::Relaxed);
            fills.refused.store(1 << 31 | (at & !0xff) | (e as u32 & 0xff), Ordering::Relaxed);
        }
        result
    }
}

impl Walk {
    /// Where the walk is: `step << 16 | phase << 8 | slot`.
    fn mark(&self, step: u32, phase: u32, slot: usize) {
        unsafe { &*self.fills }.progress.store(step << 16 | phase << 8 | (slot as u32 & 0xff), Ordering::Relaxed);
    }
    fn walk(&mut self, kernel: u64, args: u64, rows: Rows) -> Result<()> {
        if kernel == ROUND {
            return self.walk_round(args, rows);
        }
        let result = self.walk_step(kernel, args, rows);
        if result.is_ok() && kernel == WALK {
            unsafe { &*self.fills }.walked.fetch_max(args + 1, Ordering::Release);
        }
        result
    }
    /// Every step of a round (`ROUND`): wait for its doorbell, run it, raise
    /// `flag`. A walk that fails leaves `flag` where it was; the helpers stop
    /// on `abort`.
    fn walk_round(&mut self, args: u64, rows: Rows) -> Result<()> {
        let steps = (args & 0xffff) as u32;
        let round = args & !0xffff;
        let (seq, flag) = unsafe { (&*self.seq, &*self.flag) };
        let fills = unsafe { &*self.fills };
        let mut raised = super::runtime::now_ns();
        for k in 0..steps {
            while seq.load(Ordering::Acquire) < k + 1 {
                core::hint::spin_loop();
            }
            let waited = super::runtime::now_ns().saturating_sub(raised);
            if k == 0 {
                fills.spent_gpu.store(0, Ordering::Relaxed);
                fills.spent_first.store(waited, Ordering::Relaxed);
            } else {
                fills.spent_gpu.fetch_add(waited, Ordering::Relaxed);
            }
            self.walk_step(WALK, round | u64::from(k), rows)?;
            unsafe { &*self.fills }.walked.fetch_max(round | u64::from(k + 1), Ordering::Release);
            fence(Ordering::SeqCst);
            flag.store(k + 1, Ordering::Release);
            raised = super::runtime::now_ns();
        }
        Ok(())
    }
    fn walk_step(&mut self, kernel: u64, args: u64, rows: Rows) -> Result<()> {
        if kernel == HELD {
            return Ok(());
        }
        if kernel != WALK {
            return Err(Error::Invalid);
        }
        // `args` is `(round << 16) | step`.
        let step = (args & 0xffff) as u32;
        if step >= self.layers {
            return Err(Error::Invalid);
        }
        self.mark(step, 1, 0);
        let started = super::runtime::now_ns();
        if step == 0 {
            let fills = unsafe { &*self.fills };
            for spent in [&fills.spent_plan, &fills.spent_fill, &fills.spent_compute] {
                spent.store(0, Ordering::Relaxed);
            }
        }
        let tokens = rows.count as usize;
        let n = rows.count.checked_mul(self.top_k).ok_or(Error::Capacity)?;
        if n > self.cap || tokens > MAX_ROWS {
            return Err(Error::Capacity);
        }
        let n = n as usize;
        // Where non-finite values first appear: this layer's MoE input.
        let fills = unsafe { &*self.fills };
        if step == 0 {
            fills.bad_x.store(0, Ordering::Relaxed);
            fills.bad_y.store(0, Ordering::Relaxed);
        }
        if fills.bad_x.load(Ordering::Relaxed) == 0
            && (0..tokens * self.width).any(|i| !unsafe { self.x.add(i).read_volatile() }.is_finite())
        {
            fills.bad_x.store(step + 1, Ordering::Relaxed);
        }
        let id = |i: usize| unsafe { self.ids.add(i).read_volatile() };
        let (mut groups, mut entries) = (0usize, 0usize);
        let mut misses = [0u32; MAX_MISSES];
        let mut missed = 0usize;
        for first in 0..n {
            let expert = id(first);
            if expert < 0 || expert as u32 >= self.experts {
                return Err(Error::Invalid);
            }
            if (0..first).any(|j| id(j) == expert) {
                continue;
            }
            let at = step as usize * self.experts as usize + expert as usize;
            let slot = unsafe { self.residency.add(at).read_volatile() };
            if slot < 0 || !self.cache {
                misses[missed] = expert as u32;
                missed += 1;
                continue;
            }
            unsafe {
                self.ptr.add(groups).write_volatile(self.cache_base + slot as u64 * self.cache_blob);
                self.start.add(groups).write_volatile(entries as i32);
                for i in first..n {
                    if id(i) == expert {
                        self.dst.add(entries).write_volatile(i as i32);
                        self.tok.add(entries).write_volatile((i / self.top_k as usize) as i32);
                        // A hit's row belongs to the GPU: zero, not stale.
                        core::ptr::write_bytes(self.ymiss.add(i * self.width), 0, self.width);
                        entries += 1;
                    }
                }
            }
            groups += 1;
        }
        if step == 0 {
            fills.gpu_shared.store(0, Ordering::Relaxed);
        }
        // The share over PCIe: with misses and a GPU-visible tier, the blobs
        // are in the pool before the plan is published, and up to
        // `GPU_SHARE` eighths of the misses whose slot the GPU maps become
        // groups like hits, at their slot's GPU address. The rest stay the
        // CPU's, first in the board's lists. A slot is not reused before
        // the next step's fill, which the GPU's next doorbell precedes.
        let mut cpu = missed;
        let mut fill_spent = 0u64;
        let mut filled_early = false;
        if missed != 0 && GPU_SHARE != 0 && fills.gpu_chunks.iter().any(|c| c.load(Ordering::Acquire) != 0) {
            if fills.chunks[0].load(Ordering::Acquire) == 0 {
                return Err(Error::Engine);
            }
            let before = super::runtime::now_ns();
            self.fill(step, &misses[..missed])?;
            fill_spent = super::runtime::now_ns().saturating_sub(before);
            filled_early = true;
            let budget = (missed * GPU_SHARE).div_ceil(8);
            let (mut taken, mut kept) = (0usize, 0usize);
            for k in 0..missed {
                let expert = misses[k];
                let slot = fills.slots[k].load(Ordering::Acquire);
                let base = fills.gpu_chunks.get(slot as usize / POOL_CHUNK).map_or(0, |c| c.load(Ordering::Acquire));
                if taken < budget && base != 0 {
                    unsafe {
                        self.ptr.add(groups).write_volatile(base + (slot as u64 % POOL_CHUNK as u64) * self.stride as u64);
                        self.start.add(groups).write_volatile(entries as i32);
                        for i in 0..n {
                            if unsafe { self.ids.add(i).read_volatile() } == expert as i32 {
                                self.dst.add(entries).write_volatile(i as i32);
                                self.tok.add(entries).write_volatile((i / self.top_k as usize) as i32);
                                // The GPU's row, as a hit's.
                                core::ptr::write_bytes(self.ymiss.add(i * self.width), 0, self.width);
                                entries += 1;
                            }
                        }
                    }
                    groups += 1;
                    taken += 1;
                } else {
                    misses[kept] = expert;
                    fills.entries[kept].store(expert, Ordering::Relaxed);
                    fills.slots[kept].store(slot, Ordering::Relaxed);
                    kept += 1;
                }
            }
            cpu = kept;
            fills.gpu_shared.fetch_add(taken as u32, Ordering::Relaxed);
        }
        unsafe {
            self.start.add(groups).write_volatile(entries as i32);
            self.start2.write_volatile(entries as i32);
            self.counts.write_volatile(groups as i32);
            self.counts.add(1).write_volatile(entries as i32);
            self.counts.add(2).write_volatile(0);
        }
        fence(Ordering::SeqCst);
        unsafe {
            (*self.flag_a).store(step + 1, Ordering::Release);
            (*self.flag_b).store(step + 1, Ordering::Release);
        }
        self.mark(step, 2, cpu);
        let planned = super::runtime::now_ns();
        fills.spent_plan.fetch_add(planned.saturating_sub(started).saturating_sub(fill_spent), Ordering::Relaxed);
        fills.spent_fill.fetch_add(fill_spent, Ordering::Relaxed);
        if cpu != 0 {
            if !filled_early {
                if fills.chunks[0].load(Ordering::Acquire) == 0 {
                    return Err(Error::Engine);
                }
                self.fill(step, &misses[..cpu])?;
                fills.spent_fill.fetch_add(super::runtime::now_ns().saturating_sub(planned), Ordering::Relaxed);
            }
            let filled = super::runtime::now_ns();
            if self.helpers > 0 && cpu > 1 {
                self.share(step, tokens, n, cpu)?;
            } else {
                for (k, &expert) in misses[..cpu].iter().enumerate() {
                    self.mark(step, 4, k);
                    let slot = fills.slots[k].load(Ordering::Acquire) as usize;
                    self.compute(step, slot, expert as i32, tokens, n)?;
                }
            }
            fills.spent_compute.fetch_add(super::runtime::now_ns().saturating_sub(filled), Ordering::Relaxed);
            if fills.bad_y.load(Ordering::Relaxed) == 0
                && (0..n * self.width).any(|i| !unsafe { self.ymiss.add(i).read_volatile() }.is_finite())
            {
                fills.bad_y.store(step + 1, Ordering::Relaxed);
            }
        }
        // Layer 0's release lets layer 1 copy the `ple` port: its rows first.
        if step == 0 {
            self.mark(step, 6, 0);
            let fills = unsafe { &*self.fills };
            let want = fills.ple_round.load(Ordering::Acquire);
            while fills.ple_ready.load(Ordering::Acquire) != want {
                core::hint::spin_loop();
            }
            if fills.failed.load(Ordering::Acquire) != 0 {
                return Err(Error::Engine);
            }
        }
        self.mark(step, 5, missed);
        fence(Ordering::SeqCst);
        Ok(())
    }
}
