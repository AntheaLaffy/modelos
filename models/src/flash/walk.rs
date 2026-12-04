// SPDX-License-Identifier: MIT
//! Flash's per-layer worker beside the retained GPU Program. Each layer's
//! doorbell publishes routes and input; the worker reads the policy Join,
//! writes resident/PCIe group tables, then releases `flag_a` and `flag_b`.
//! Probe prepares routed misses; Scan streams the full nonresident dictionary.
//! Both use one source scheduler, bounded by the existing RAM tier's slots.
//! Each blob's landed parts release its CPU rows while later reads continue;
//! helpers share only disjoint output rows. A batch retains its source entries
//! and slots until every CPU reader and source writer drains. The worker's
//! `flag` releases the layer's combine after all CPU rows are complete.
//!
//! Resident groups use the activation's original packed slot offsets. Kept
//! PCIe sources remain pinned through the Program's reads; prompt staging
//! reuses the declared COPY Move and StreamRing. Unrouted Scan keys prepare
//! their source without doing arithmetic or changing routed output order.
mod join;
use super::runtime::{Composition, HostBuffer};
use modelos_core::model::experts::resident::ResidentSources;
pub mod prompt;

use core::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{fence, AtomicU32, AtomicU64, Ordering},
};
use modelos_core::image::FileRange;
use modelos_core::memory::{CoherentRam, MemoryRegion};
use modelos_core::WeightReader;
use modelos_core::{
    gpu::page_tables::Mapping,
    resources::Rows,
    Error, Result,
};

/// A prompt chunk's whole worker as one Op on the walk's AP, beside the
/// chunk's one Program (`runtime::prompt_body`): for each layer it waits for
/// the layer's doorbell, plans its groups and CPU share, and raises the
/// layer's `flag_a` and `flag` itself. `args` is the body's address.
pub(crate) const PROMPT: u64 = 0x464c_5052;
/// A helper's Op for one round: it computes the missed Experts the walk puts
/// on the board until the walk completes the Step. `args` is the full Step
/// ID; `rows.first` selects the helper's ring.
pub(crate) const ASSIST: u64 = 0x464c_4153;
/// A round's whole walk as one Op on the walk's AP: for each step it waits
/// for the step's doorbell (`seq` reaches k + 1), runs the step and raises
/// `flag` to k + 1 itself, so no step waits for the owner's pass to post it
/// (design B: no per-layer host wait in the pass). `args` is the full Step
/// ID; `rows.first` is the layer count.
pub(crate) const ROUND: u64 = 0x464c_524e;
/// Helper cores beside the walk's own: every other online AP, up to this.
pub(crate) const MAX_HELPERS: usize = 15;
/// What a weight read in flight is for, as its tag comes back from the reader.
const PLE_LANES: usize = modelos_core::disk::weights::LANES;
// One row plus a sector on either side, rounded to a sector boundary.
const PLE_STRIDE: usize = 1536;
const TAG_PLE: u32 = 1;
/// Distinct sources in a Flash layer, including Scan keys without routed rows.
pub(crate) const MAX_MISSES: usize = modelos_core::model::experts::source::MAX_MISSES;
use modelos_core::engine::policy::abi::Swap;
const EMPTY_SWAP: Swap = Swap { gain: 0.0, layer: 0, incoming: 0, outgoing: 0, slot: 0, round: 0 };
/// The policy table names no PCIe share: the Image's captured one holds.
/// Tokens a window computes on the CPU at once (`plan.cap / top_k`).
pub(crate) const MAX_ROWS: usize = 8;
/// The most layers a walk plans.
pub(crate) const MAX_LAYERS: usize = 64;
/// The RAM tier's chunk layout, as the walk's kernels index its words.
const POOL_CHUNK: usize = modelos_core::memory::tier::POOL_CHUNK;
const POOL_CHUNKS: usize = modelos_core::memory::tier::POOL_CHUNKS;

/// The walk's request for missed Experts' blobs, and the owner's answer.
pub(crate) struct Fills {
    pub(crate) source: modelos_core::model::experts::source::Source,
    /// The CPU share's board: the fence (bits 32 up) and claimed row batches
    /// (bits 0 to 31), the step, its rows and completed batches. `board_jobs`
    /// holds the total shifted by one and a failure bit. The walk and helpers
    /// share only disjoint batches; every credit completes before reuse.
    board: AtomicU64,
    board_step: AtomicU32,
    board_rows: UnsafeCell<core::mem::MaybeUninit<Share>>,
    board_done: AtomicU32,
    board_jobs: AtomicU32,
    /// Completed layers of the current Step; reset by the drained owner.
    pub(crate) walked: AtomicU32,
    /// The completed Step ID, and failure signal, observed by helpers.
    pub(crate) completed: AtomicU64,
    abort: AtomicU32,
    /// The owner's placement table and the Image's captured PCIe share.
    placement: Cell<modelos_core::engine::policy::abi::Placement>,
    pub(crate) pcie_image: AtomicU32,
    /// The CPU source/compute wall time and the Experts with rows, since
    /// the Instance started (Strata's `ms_run` and `multi_misses`).
    pub(super) pool_ns: AtomicU64,
    pub(super) pool_jobs: AtomicU64,
    /// The adaptive tier (Strata's, `os/policy-default`): whether this round is
    /// a decode round (its routings count), the walk's residency table and
    /// cache geometry, the shared pending records and their publication handshake,
    /// and the decode windows so far.
    round_decode: AtomicU32,
    pub(crate) resident_view: Cell<Option<ResidentSources<'static>>>,
    pending: [Cell<Swap>; modelos_core::engine::policy::abi::SWAPS],
    /// Release/Acquire publication: 0 free, 1 pending, 2 landed in the posted round.
    pending_state: [AtomicU32; modelos_core::engine::policy::abi::SWAPS],
    windows: AtomicU32,
    /// The placement table's route tail skip rank (0: off) and this round's
    /// rank (the table's in a decode window of one Request, else 0).
    round_tail: AtomicU32,
    /// Where the walk is (`step << 8 | phase`) and its last refusal
    /// (`step << 16 | site << 8 | error`), for the owner's waiting line.
    progress: AtomicU32,
    refused: AtomicU32,
    /// The round's PLE rows: staged (`ple_round`) and decoded into the
    /// `ple` port (`ple_ready`). Layer 0's walk returns only once they
    /// match, because its release lets layer 1 read the port.
    ple_round: AtomicU32,
    ple_ready: AtomicU32,
    ple_quiet: AtomicU32,
}

impl Fills {
    /// Publish one source batch and its helper board before waiting for COPY.
    /// The preceding batch's readers and source writers have drained.
    pub(crate) fn begin_dispatch(&self, step: u32, experts: &[u32], rows: Share) -> Result<(usize, u32, u64)> {
        let n = self.source.tier.claimable_prefix(step, experts)?;
        if n == 0 { return Err(Error::Capacity); }
        // Close old claims before replacing the separate goal or row view.
        let fence = (self.board.load(Ordering::Relaxed) >> 32) + 1;
        self.board.store(fence << 32 | u64::from(u32::MAX), Ordering::Release);
        let request = self.source.begin(step, &experts[..n])?;
        let started = super::runtime::now_ns();
        self.board_step.store(step, Ordering::Relaxed);
        unsafe { (*self.board_rows.get()).write(rows); }
        self.board_done.store(0, Ordering::Relaxed);
        let jobs: u32 = experts[..n].iter().map(|&expert| unsafe {
            rows.counts.add(expert as usize).read().max(1).div_ceil(MAX_ROWS as u32)
        }).sum();
        self.board_jobs.store(jobs << 1, Ordering::Relaxed);
        // Publish the cursor and fence together: an old helper cannot claim
        // a new batch through the preceding row view.
        self.board.store(fence << 32, Ordering::Release);
        Ok((n, request, started))
    }
    /// Claim original eight-row batches of landed sources under the board
    /// fence. Helpers share one Expert without sharing output rows.
    pub(crate) fn take(&self, fence: u64, mut compute: impl FnMut(u32, usize, i32, Share, Rows) -> Result<()>) {
        use modelos_core::model::experts::source::READING;
        loop {
            let cursor = self.board.load(Ordering::Acquire);
            if cursor >> 32 != fence { return; }
            let count = (self.board_jobs.load(Ordering::Relaxed) >> 1) as usize;
            let claimed = cursor as u32 as usize;
            if claimed >= count { return; }
            let mask = if self.source.failed.load(Ordering::Acquire) == 0 { READING | 3 } else { READING };
            let entries = self.source.count.load(Ordering::Relaxed) as usize;
            let start = claimed.min(entries);
            let Some((entry, value)) = (start..entries).chain(0..start).find_map(|entry| {
                let value = self.source.ready[entry].load(Ordering::Acquire);
                (value & mask == 3 & mask).then_some((entry, value))
            }) else { return; };
            // Reserve fence credit before touching a claim bit: a late helper
            // cannot claim from a new batch through the previous row view.
            if self.board.compare_exchange(cursor, cursor + 1, Ordering::AcqRel, Ordering::Acquire).is_err() { continue; }
            let rows = unsafe { (*self.board_rows.get()).assume_init() };
            let expert = (self.source.entries[entry].load(Ordering::Relaxed) % self.source.tier.experts()) as i32;
            let total = unsafe { rows.counts.add(expert as usize).read() };
            let first = (value >> 2) * MAX_ROWS as u32;
            let count = (total - first).min(MAX_ROWS as u32);
            let next = if first + count == total { value & 3 | READING } else { value + 4 };
            if self.source.ready[entry].compare_exchange(value, next, Ordering::AcqRel, Ordering::Acquire).is_err() {
                self.board.fetch_sub(1, Ordering::AcqRel);
                continue;
            }
            let step = self.board_step.load(Ordering::Relaxed);
            self.progress.store(step << 16 | 4 << 8 | entry as u32 & 0xff, Ordering::Relaxed);
            if count != 0 {
                let slot = self.source.slots[entry].load(Ordering::Relaxed) as usize;
                if mask == READING || compute(step, slot, expert, rows, Rows { first, count }).is_err() {
                    self.board_jobs.fetch_or(1, Ordering::Release);
                }
            }
            self.board_done.fetch_add(1, Ordering::AcqRel);
        }
    }
    /// Workers observe the owner's source fence without accessing its reader,
    /// allocator or device rings, which stay on the serialized owner core.
    fn poll_ple(&self) -> core::task::Poll<Result<()>> {
        use core::task::Poll;
        if self.ple_quiet.load(Ordering::Acquire) != self.ple_round.load(Ordering::Acquire) {
            return Poll::Pending;
        }
        Poll::Ready(if self.source.failed.load(Ordering::Acquire) == 0 { Ok(()) } else { Err(Error::Engine) })
    }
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
    /// Missed Experts the RAM tier held (no read), and its slots.
    pub held: u64,
    pub slots: u32,
}

pub struct Filler {
    pub(crate) fills: Fills,
    /// Current filled residency entries, maintained by the owner at slot writes.
    pub(crate) resident: Cell<u32>,
    resident_sources: UnsafeCell<[u8; modelos_core::engine::policy::abi::JOIN_BITS]>,
    /// The PLE table's logical offset on the weight source disk (0: none),
    /// the round's rows, how many are decoded, and where they go.
    ple_base: Cell<u64>,
    /// Borrowed charged row metadata retained until the Step drains.
    ple_selected: Cell<*const u32>,
    ple_count: Cell<u32>,
    ple_cursor: Cell<u32>,
    /// Issued rows and their original output indices, one per reader lane.
    ple_next: Cell<u32>,
    ple_pending: [Cell<Option<u32>>; PLE_LANES],
    ple_out: Cell<*mut f32>,
    /// PLE row destinations reserved before optional mappings and retained through disk fences.
    ple_raw: UnsafeCell<Option<MemoryRegion<CoherentRam>>>,
}

impl Filler {
    pub const fn new() -> Self {
        Self {
            fills: Fills {
                source: modelos_core::model::experts::source::Source::new(),
                board: AtomicU64::new(0),
                board_step: AtomicU32::new(0),
                board_rows: UnsafeCell::new(core::mem::MaybeUninit::uninit()),
                board_done: AtomicU32::new(0),
                board_jobs: AtomicU32::new(0),
                walked: AtomicU32::new(0),
                completed: AtomicU64::new(0),
                abort: AtomicU32::new(0),
                placement: Cell::new(modelos_core::engine::policy::abi::Placement::NONE),
                pcie_image: AtomicU32::new(0),
                pool_ns: AtomicU64::new(0),
                pool_jobs: AtomicU64::new(0),
                round_decode: AtomicU32::new(0),
                resident_view: Cell::new(None),
                pending: [const { Cell::new(EMPTY_SWAP) }; modelos_core::engine::policy::abi::SWAPS],
                pending_state: [const { AtomicU32::new(0) };
                    modelos_core::engine::policy::abi::SWAPS],
                windows: AtomicU32::new(0),
                round_tail: AtomicU32::new(0),
                progress: AtomicU32::new(0),
                refused: AtomicU32::new(0),
                ple_round: AtomicU32::new(0),
                ple_ready: AtomicU32::new(0),
                ple_quiet: AtomicU32::new(0),
            },
            resident: Cell::new(0),
            resident_sources: UnsafeCell::new([0; modelos_core::engine::policy::abi::JOIN_BITS]),
            ple_base: Cell::new(0),
            ple_selected: Cell::new(core::ptr::null()),
            ple_count: Cell::new(0),
            ple_cursor: Cell::new(0),
            ple_next: Cell::new(0),
            ple_pending: [const { Cell::new(None) }; PLE_LANES],
            ple_out: Cell::new(core::ptr::null_mut()),
            ple_raw: UnsafeCell::new(None),
        }
    }
    /// # Safety
    /// Serialized owner, after workers and accepted disk writes drained.
    pub(crate) unsafe fn release_reader(&self) -> Result<Option<WeightReader>> {
        if self.fills.source.busy() { return Err(Error::State); }
        MemoryRegion::retire_slot(&mut *self.ple_raw.get())?;
        self.fills.source.release_reader()
    }
    pub(crate) unsafe fn adopt(&self, model: &super::Model<'_>, reader: WeightReader,
        resident: &[u32], ram_keep: u16, grant: &modelos_core::model::experts::ExpertRequirements,
        granted: &mut [Option<MemoryRegion<modelos_core::memory::CoherentRam>>],
    ) -> core::result::Result<(), WeightReader> {
        if let Ok(Some(ple)) = model.sources().find(&model.experts().ple_key()) {
            self.ple_base.set(ple.logical);
        }
        if self.ple_base.get() != 0 && (*self.ple_raw.get()).is_none() {
            let Ok(raw) = MemoryRegion::allocate(modelos_core::memory::Kind::Tensor, (PLE_LANES * PLE_STRIDE) as u64, 512) else { return Err(reader); };
            *self.ple_raw.get() = Some(raw);
        }
        self.fills.source.adopt(reader, grant, granted, ram_keep,
            |ranked| model.experts().profile_complement(resident, ranked))
    }
    /// Start reading a round's PLE rows into `out`. The round's walk (or
    /// prompt worker) waits for them at layer 0, before its release lets
    /// layer 1 read the `ple` port.
    /// # Safety
    /// Exclusive owner after prior readers drain. Keep rows and out pinned/exclusive
    /// until this Step drains, including cancel/error. Retain this Filler too.
    pub unsafe fn start_prompt_inputs(
        &self,
        rows: &[u32],
        out: &mut [f32],
    ) -> Result<()> {
        self.fills.source.start()?;
        let count = u32::try_from(rows.len()).map_err(|_| Error::Capacity)?;
        self.ple_selected.set(rows.as_ptr());
        self.ple_out.set(out.as_mut_ptr());
        self.ple_cursor.set(0);
        self.ple_next.set(0);
        // No table: nothing to read, and the round is ready as staged.
        self.ple_count
            .set(if self.ple_base.get() == 0 { 0 } else { count });
        let round = self
            .fills
            .ple_round
            .load(Ordering::Relaxed)
            .wrapping_add(1)
            .max(1);
        if self.ple_count.get() == 0 {
            self.fills.ple_ready.store(round, Ordering::Release);
            self.fills.ple_quiet.store(round, Ordering::Release);
        }
        self.fills.ple_round.store(round, Ordering::Release);
        Ok(())
    }
    /// # Safety
    /// The Step drained. Rows whose reads are still in flight keep their
    /// destination; the caller retries once the reader is quiet.
    pub unsafe fn finish_prompt_inputs(&self) -> Result<()> {
        if self.ple_count.get() != 0 {
            if self.fills.ple_quiet.load(Ordering::Acquire)
                != self.fills.ple_round.load(Ordering::Acquire)
                && self.fills.source.busy()
            {
                return Err(Error::State);
            }
            self.ple_count.set(0);
            self.ple_cursor.set(0);
            self.ple_selected.set(core::ptr::null());
        }
        Ok(())
    }
    /// A round's start, before its Ops exist: clear the `abort` a failed
    /// walk raised for its own round's helpers. Raised once and never
    /// cleared, it made every later round's helpers return at once, so the
    /// walk computed every miss alone for the rest of the boot.
    ///
    /// `alone` is whether the round is a decode window of one Request: the
    /// route tail skip applies only there, as Strata applies it only to a
    /// verify window without `--batch` slots (a slot window mixes Requests,
    /// and one's skip would follow another's tokens; prompt rows are read
    /// in full).
    /// `decode` is whether it runs decode rows, whose routings the adaptive
    /// tier counts.
    pub(crate) fn open_round(&self, alone: bool, decode: bool) {
        self.fills
            .round_decode
            .store(u32::from(decode), Ordering::Relaxed);
        self.fills.abort.store(0, Ordering::Release);
        let rank = if alone {
            self.fills.placement.get().tail_skip
        } else {
            0
        };
        self.fills.round_tail.store(rank, Ordering::Relaxed);
    }
    /// Record placement for RAM eviction and the route tail.
    pub(crate) fn set_placement(&self, table: modelos_core::engine::policy::abi::Placement) {
        self.fills.source.tier.set_lru(table.lru != 0);
        self.fills.placement.set(table);
    }
    /// After a round fenced: the swaps it fetched take their slots, since a
    /// later round must not read an outgoing Expert from a slot its fetch
    /// overwrote, and a decode round counts toward the adaptive tier's next
    /// choice, which the placement policy makes between Steps
    /// (`os/policy-default`). The outgoing Expert stays
    /// resident until its slot is overwritten. Returns the swaps landed.
    pub(crate) fn land_swaps(&self, decode: bool) -> u32 {
        let f = &self.fills;
        let Some(view) = f.resident_view.get() else { return 0; };
        let mut landed = 0u32;
        for (entry, state) in f.pending.iter().zip(&f.pending_state) {
            if state.load(Ordering::Acquire) == 2 {
                let p = entry.get();
                let replace = |expert, slot: i32| unsafe {
                    let previous = view.replace(p.layer, expert, slot);
                    self.resident.set(self.resident.get() - u32::from(previous >= 0) + u32::from(slot >= 0));
                    modelos_core::engine::policy::abi::Join::set_fact(&mut *self.resident_sources.get(), p.layer, expert, slot >= 0);
                };
                replace(p.outgoing, -1);
                replace(p.incoming, p.slot as i32);
                entry.set(EMPTY_SWAP);
                state.store(0, Ordering::Release);
                landed += 1;
            }
        }
        if decode {
            f.windows.fetch_add(1, Ordering::Relaxed);
        }
        landed
    }
    /// Decode windows since the Instance started.
    pub(crate) fn decode_windows(&self) -> u64 {
        u64::from(self.fills.windows.load(Ordering::Relaxed))
    }
    pub fn state(&self) -> FillState {
        let f = &self.fills;
        let reads = self.fills.source.reads();
        FillState {
            requested: f.source.requested.load(Ordering::Relaxed),
            filled: f.source.filled.load(Ordering::Relaxed),
            layer: f.source.layer.load(Ordering::Relaxed),
            count: f.source.count.load(Ordering::Relaxed),
            failed: f.source.failed.load(Ordering::Relaxed),
            progress: f.progress.load(Ordering::Relaxed),
            refused: f.refused.load(Ordering::Relaxed),
            cursor: self.fills.source.cursor.get(),
            reads,
            held: self.fills.source.tier.held(),
            slots: self.fills.source.tier.slots(),
        }
    }
    /// Decode one PLE completion from the shared OS reader.
    pub(crate) unsafe fn land_ple(&self, tag: u32) -> Result<()> {
        use super::ple;
        let lane = (tag >> 8) as usize;
        let at = self
            .ple_pending
            .get(lane)
            .and_then(|pending| pending.take())
            .ok_or(Error::State)? as usize;
        ple::dequant(
            (*self.ple_raw.get()).as_ref().unwrap().pointer().add(lane * PLE_STRIDE + 512),
            self.ple_out.get().add(at * ple::HEAD_DIM),
            ple::HEAD_DIM as i64,
        );
        self.ple_cursor.set(self.ple_cursor.get() + 1);
        Ok(())
    }
    /// Issue PLE rows on every free lane of the original weight reader.
    /// Each tag retains its output index, so out-of-order disk completions
    /// decode into their own row. A destination is reused only after land().
    pub(crate) unsafe fn serve_ple(
        &self,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
    ) -> Result<bool> {
        use super::ple;
        let table = self.ple_base.get();
        while self.ple_next.get() < self.ple_count.get() {
            let Some(lane) = self.ple_pending.iter().position(|p| p.get().is_none()) else {
                break;
            };
            let at = self.ple_next.get();
            let row = self.ple_selected.get().add(at as usize).read();
            if !reader.read(
                FileRange {
                    offset: table + u64::from(row) * ple::ROW_BYTES,
                    bytes: ple::ROW_BYTES,
                },
                (*self.ple_raw.get()).as_ref().unwrap(), (lane * PLE_STRIDE + 512) as u64,
                TAG_PLE | ((lane as u32) << 8),
            )? {
                break;
            }
            self.ple_pending[lane].set(Some(at));
            self.ple_next.set(at + 1);
        }
        let pending = self.ple_cursor.get() < self.ple_count.get();
        if !pending {
            self.fills.ple_ready.store(self.fills.ple_round.load(Ordering::Acquire), Ordering::Release);
        }
        Ok(pending)
    }
    /// Source failure is delivered by its original worker after all accepted
    /// writers drain; it is not a CPU-device transport failure.
    pub(crate) fn finish_ple_pass(&self, result: Result<()>, busy: bool) {
        let fills = &self.fills;
        if result.is_err() {
            fills
                .ple_ready
                .store(fills.ple_round.load(Ordering::Acquire), Ordering::Release);
        }
        if !busy {
            let round = fills.ple_round.load(Ordering::Acquire);
            if fills.ple_ready.load(Ordering::Acquire) == round {
                fills.ple_quiet.store(round, Ordering::Release);
            }
        }
    }
}

/// The CPU kernels' per-token scratch for one Expert at a time. A Q2 down
/// projection quantizes its hidden row to 7,424 bytes (the production ABI's
/// `Q2_BYTES`; `graph-native-route-r34` refused layer 1 with 1 KiB a row), so
/// each quantized row has 8 KiB.
#[repr(C, align(64))]
pub(crate) struct Scratch {
    pub(super) activation: [u8; MAX_ROWS * 4096],
    pub(super) quantized: [u8; MAX_ROWS * 8192],
    pub(super) hidden: [f32; MAX_ROWS * 1024],
}

#[derive(Clone, Copy)]
pub(crate) struct Walk<'a> {
    composition: &'a Composition<'a>,
    ids: *const i32,
    resident_view: ResidentSources<'a>,
    counts: *mut i32,
    start: *mut i32,
    dst: *mut i32,
    tok: *mut i32,
    ptr: *mut u64,
    /// The plan's second group list, the PCIe share: each group's blob
    /// address and staging destination (0: the staging ring).
    ptr2: *mut u64,
    start2: *mut i32,
    dst2: *mut u64,
    seq: *const AtomicU32,
    flag: *const AtomicU32,
    pub(super) flag_a: *const AtomicU32,
    flag_b: *const AtomicU32,
    x: *const f32,
    ymiss: *mut f32,
    top_k: u32,
    experts: u32,
    layers: u32,
    cap: u32,

    /// The hidden width (`x` and `ymiss` rows) and the Experts' inner width.
    width: usize,
    #[cfg(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor"))]
    formats: [Option<(modelos_core::engine::cpu::Format, modelos_core::engine::cpu::Layout)>; MAX_LAYERS],
    pub(crate) fills: *const Fills,
    /// The RAM tier, read for the blobs it already holds (`slot_of`).
    tier: *const modelos_core::memory::tier::RamTier,
    scratch: *mut Scratch,
    /// Whether the route tail skip may apply: some Expert is not in VRAM
    /// and fewer than 90% are (Strata's `STRATA_TAIL_SKIP_MAX_CACHED`
    /// line: with nearly every Expert cached the skip costs more draft
    /// acceptance than it saves).
    tail_eligible: bool,
    /// The plan's staging slots bound a layer's PCIe groups.
    staging_cap: usize,
}

/// Mark the residency table's entries past the cache's `filled` slots as
/// misses, in the table's RAM copy, before the activation copies the
/// VRAM-tier banks up (`Model::initial_content`): those slots hold no
/// Expert.
pub(crate) fn mark_misses(
    model: &super::Model<'_>,
    mappings: &[&Mapping],
    filled: u32,
) -> Result<()> {
    let residency = &model.live().residency;
    let entries = u64::from(residency.layers) * u64::from(residency.experts);
    let table =
        model.bind_host(mappings, super::Role { va: residency.va, bytes: residency.bytes })?.cast::<i32>();
    for entry in 0..entries as usize {
        unsafe {
            if table.add(entry).read_volatile() >= filled as i32 {
                table.add(entry).write_volatile(-1);
            }
        }
    }
    Ok(())
}

/// One CPU Expert's grouped input tokens and original output positions,
/// retained through the worker's completion fence.
#[derive(Clone, Copy)]
pub(crate) struct Share {
    pub(crate) source: *const i32,
    pub(crate) offsets: *const u32,
    pub(crate) counts: *const u32,
    pub(crate) destinations: *const i32,
    pub(crate) x: *const f32,
    pub(crate) ymiss: *mut f32,
}

impl Share {
    /// # Safety
    /// The current layer's grouped tables and ports remain initialized and
    /// retained through compute, with exclusive output rows and scratch.
    pub(crate) unsafe fn rows(&self, expert: usize) -> impl ExactSizeIterator<Item = (usize, usize)> + Clone + '_ {
        let first = self.offsets.add(expert).read() as usize;
        let end = first + self.counts.add(expert).read() as usize;
        (first..end).map(move |at| (self.source.add(at).read() as usize, self.destinations.add(at).read() as usize))
    }
}

impl<'a> Walk<'a> {
    /// The walk over the Live ports of `model`, each a RAM bank the
    /// activation mapped in place (`mappings`).
    /// `filled` cache slots hold their Experts (the activation read them from
    /// the weight source disk); the residency table's larger slots are
    /// misses (`mark_misses`).
    pub(crate) fn bind(
        model: &super::Model<'_>,
        mappings: &[&Mapping],
        resident_view: ResidentSources<'a>,
        filler: &Filler,
        scratch: *mut Scratch,
        composition: &'a Composition<'a>,
        native: &super::runtime::NativeExecutionFrame<'_>,
    ) -> Result<Self> {
        let live = model.live();
        let roles = &live.roles;
        let plan = &live.plan;
        let residency = &live.residency;
        let cap = plan.cap;
        if cap as usize > MAX_MISSES
            || live.top_k == 0
            || residency.layers > MAX_LAYERS as u32
        {
            return Err(Error::Invalid);
        }
        #[cfg(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor"))]
        if !modelos_core::engine::cpu::available() { return Err(Error::Engine); }
        #[cfg(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor"))]
        let mut formats = [None; MAX_LAYERS];
        let (mut width, mut inner) = (0usize, 0usize);
        for layer in 0..residency.layers {
            let f = model.experts().format(layer).map_err(|_| Error::Invalid)?;
            (width, inner) = (f.n as usize, f.ff as usize);
            #[cfg(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor"))]
            {
                let format = modelos_core::engine::cpu::Format {
                    input: width, hidden: inner, gate_up: f.gu_type, down: f.down_type,
                };
                let layout = format.layout()?;
                if layout.activation_bytes > 4096 || layout.hidden_bytes > 8192 {
                    return Err(Error::Capacity);
                }
                formats[layer as usize] = Some((format, layout));
            }
        }
        if width > 4096 || inner > 1024 {
            return Err(Error::Invalid);
        }
        // No pool (no weight source disk was adopted): a miss is refused.

        // The residency table is a VRAM-tier bank: the walk reads its RAM
        // copy, whose misses `mark_misses` wrote before the activation
        // copied it up.
        let view = |va: u64, bytes: u64| native.port_host(va)
            .map_or_else(|| model.bind_host(mappings, super::Role { va, bytes }), Ok);
        let array = |i: usize| view(plan.arrays[i], plan.sizes[i]);
        let mut walk = Self {
            composition,
            ids: view(roles.ids.va, u64::from(cap) * 4)?.cast(),
            resident_view,
            counts: array(0)?.cast(),
            start: array(1)?.cast(),
            dst: array(2)?.cast(),
            tok: array(3)?.cast(),
            ptr: array(4)?.cast(),
            ptr2: array(5)?.cast(),
            start2: array(6)?.cast(),
            dst2: array(7)?.cast(),
            seq: native.flags.get()[0],
            flag: native.flags.get()[1],
            flag_a: native.flags.get()[2],
            flag_b: native.flags.get()[3],
            x: view(roles.x.va, roles.x.bytes)?.cast(),
            ymiss: view(roles.ymiss.va, roles.ymiss.bytes)?.cast(),
            top_k: live.top_k,
            experts: residency.experts,
            layers: residency.layers,
            cap,

            width,
            #[cfg(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor"))]
            formats,
            fills: &filler.fills,
            tier: &filler.fills.source.tier,
            scratch,
            tail_eligible: false,
            staging_cap: plan.staging_cap as usize,
        };
        // The device plan reads each slot's offset beside the residency table.
        let offsets = view(residency.offsets_va(), u64::from(residency.layers) * u64::from(residency.experts) * 8)?
            .cast::<u64>();
        for (slot, &offset) in resident_view.offsets().iter().enumerate() {
            unsafe { offsets.add(slot).write_volatile(offset) };
        }
        super::runtime::note(
            b"ROLE_GRAPH_PCIE mode=",
            &[
                (b"", u64::from(plan.pcie_mode)),
                (b" num=", u64::from(plan.pcie_num)),
                (b" staging=", u64::from(plan.staging_cap)),
            ],
        );
        filler
            .fills
            .pcie_image
            .store(plan.pcie_num.min(256), Ordering::Relaxed);
        // The activation owns these exact views until CPU/GPU readers drain.
        unsafe { filler.fills.resident_view.set(Some(core::mem::transmute(resident_view))); }
        let total = u64::from(walk.layers) * u64::from(walk.experts);
        let mut resident = 0u64;
        let sources = unsafe { &mut *filler.resident_sources.get() };
        sources.fill(0);
        for at in 0..total as usize {
            let held = resident_view.slot(at as u32 / walk.experts, at as u32 % walk.experts).is_some();
            modelos_core::engine::policy::abi::Join::set_fact(sources,
                at as u32 / walk.experts, at as u32 % walk.experts, held);
            resident += u64::from(held);
        }
        filler.resident.set(resident as u32);
        walk.tail_eligible = resident < total && resident * 10 < total * 9;
        Ok(walk)
    }
    /// The GPU address of (`layer`, `expert`)'s blob where the pool holds it
    /// in a chunk the GPU maps and keeps it.
    pub(crate) fn pool_gpu(&self, layer: u32, expert: u32) -> Option<u64> {
        unsafe { &*self.tier }.kept_gpu(layer, expert).map(|gpu| gpu.0)
    }
    /// A helper's walk: the same views, its own scratch.
    pub(crate) fn helper(&self, scratch: *mut Scratch) -> Self {
        Self { scratch, ..*self }
    }
    /// Stream the ordered layer sources through the existing RAM tier. Each
    /// blob releases its CPU readers as its parts land, beside later reads.
    /// The next batch reuses slots only after both readers and writers drain.
    pub(crate) fn dispatch(&self, step: u32, mut experts: &[u32], rows: Share, mut prepared: Option<(usize, u32, u64)>) -> Result<()> {
        let fills = unsafe { &*self.fills };
        let source = &fills.source;
        while !experts.is_empty() {
            let (n, request, started) = prepared.take()
                .map_or_else(|| fills.begin_dispatch(step, experts, rows), Ok)?;
            self.mark(step, 3, n);
            let board = fills.board.load(Ordering::Acquire);
            let jobs = fills.board_jobs.load(Ordering::Relaxed) >> 1;
            while fills.board_done.load(Ordering::Acquire) < jobs {
                fills.take(board >> 32, |step, slot, expert, rows, batch| self.compute(step, slot, expert, rows, batch));
                unsafe { modelos_core::platform::wait::mos_role_wait_word(fills.board_done.as_ptr(), jobs, 4096); }
            }
            fills.pool_ns.fetch_add(super::runtime::now_ns().saturating_sub(started), Ordering::Relaxed);
            fills.pool_jobs.fetch_add(experts[..n].iter().filter(|&&e| unsafe { rows.counts.add(e as usize).read() } != 0).count() as u64, Ordering::Relaxed);
            while source.quiet.load(Ordering::Acquire) != request {
                unsafe { modelos_core::platform::wait::mos_role_wait_word(source.quiet.as_ptr(), request, 4096); }
            }
            if source.failed.load(Ordering::Acquire) != 0 || fills.board_jobs.load(Ordering::Acquire) & 1 != 0 {
                return Err(Error::Engine);
            }
            experts = &experts[n..];
        }
        Ok(())
    }

    /// One original eight-row CPU batch of Expert `expert` (pool slot `slot`).
    /// The complete group's cardinality still selects the singleton kernel.
    #[cfg(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor"))]
    fn compute(&self, step: u32, slot: usize, expert: i32, rows: Share, batch: Rows) -> Result<()> {
        let (format, layout) = self.formats[step as usize].unwrap();
        let blob = unsafe {
            let blob = (*self.tier)
                .slot_address(slot as u32)
                .ok_or(Error::Invalid)?;
            core::slice::from_raw_parts(blob, layout.blob_bytes)
        };
        let mut pairs = [(0, 0); MAX_ROWS];
        unsafe {
            for (pair, row) in pairs.iter_mut().zip(rows.rows(expert as usize).skip(batch.first as usize).take(batch.count as usize)) {
                *pair = row;
            }
            let scratch = &mut *self.scratch;
            modelos_core::engine::cpu::expert(format, layout, blob, rows.x, rows.ymiss,
                &pairs[..batch.count as usize], rows.counts.add(expert as usize).read() == 1,
                &mut scratch.activation, &mut scratch.quantized, &mut scratch.hidden);
        };
        Ok(())
    }
    /// Host fixtures without the production math binding cannot compute Experts.
    #[cfg(not(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor")))]
    fn compute(&self, _step: u32, _slot: usize, _expert: i32, _rows: Share, _batch: Rows) -> Result<()> {
        Err(Error::Engine)
    }
    /// The window and helpers borrow the same charged grouping tables.
    fn window(&self) -> Share {
        let pointer = |id| unsafe { self.composition.host_pointer(id) };
        Share {
            source: pointer(HostBuffer::Source).cast(), offsets: pointer(HostBuffer::Offsets).cast(),
            counts: pointer(HostBuffer::Counts).cast(), destinations: pointer(HostBuffer::Identity).cast(),
            x: self.x, ymiss: self.ymiss,
        }
    }
    /// A dispatch turn of the accepted source, arithmetic or round Op.
    pub(crate) fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
        if kernel == ASSIST {
            let fills = unsafe { &*self.fills };
            if fills.completed.load(Ordering::Acquire) == args
                || fills.abort.load(Ordering::Acquire) != 0
            {
                return core::task::Poll::Ready(Ok(()));
            }
            fills.take(fills.board.load(Ordering::Acquire) >> 32,
                |step, slot, expert, rows, batch| self.compute(step, slot, expert, rows, batch));
            return core::task::Poll::Pending;
        }
        let result = match kernel {
            PROMPT | ROUND => self.walk_round(kernel, args, rows),
            _ => core::task::Poll::Ready(Err(Error::Invalid)),
        };
        let core::task::Poll::Ready(result) = result else { return core::task::Poll::Pending; };
        if let Err(e) = result {
            let fills = unsafe { &*self.fills };
            fills.abort.store(1, Ordering::Release);
            let at = fills.progress.load(Ordering::Relaxed);
            modelos_core::log::note(b"ROLE_FLASH_WALK_ERROR progress=", &[(b"", u64::from(at)), (b" code=", e as u64)]);
            fills.refused.store(
                1 << 31 | (at & !0xff) | (e as u32 & 0xff),
                Ordering::Relaxed,
            );
            // Close all layers for drainage; the failed result forbids publication.
            fence(Ordering::SeqCst);
            for flag in [self.flag_a, self.flag_b, self.flag] {
                unsafe { &*flag }.store(self.layers, Ordering::Release);
            }
        }
        core::task::Poll::Ready(result)
    }
    /// Where the walk is: `step << 16 | phase << 8 | slot`.
    fn mark(&self, step: u32, phase: u32, slot: usize) {
        unsafe { &*self.fills }.progress.store(
            step << 16 | phase << 8 | (slot as u32 & 0xff),
            Ordering::Relaxed,
        );
    }
    /// Advance the same round ticket when its next routed layer is ready.
    /// Pending keeps the AP available to its other registered queues.
    fn walk_round(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
        use core::task::Poll;
        // Safety: the owner retains the prompt body in charged scratch until
        // this Op drains; ROUND names the Step ID and carries its layer count in rows.
        let body = (kernel == PROMPT).then(|| unsafe {
            &*(args as *const super::runtime::PromptBody<'_>)
        });
        // A prefetched source failure still owes the accepted COPY its fence.
        let copying = body.is_some_and(|body| body.groups.get().is_some());
        if !copying { core::task::ready!(unsafe { &*self.fills }.poll_ple())?; }
        let fills = unsafe { &*self.fills };
        let (round, steps) = body.map_or((args, rows.first), |body| (body.ticket.get().step, body.layers));
        let k = fills.walked.load(Ordering::Acquire);
        if k >= steps {
            fills.completed.store(round, Ordering::Release);
            return Poll::Ready(Ok(()));
        }
        if unsafe { &*self.seq }.load(Ordering::Acquire) < k + 1 {
            return Poll::Pending;
        }
        if let Some(body) = body {
            self.mark(k, 1, 0);
            if !unsafe { body.step(self, k) }? { return Poll::Pending; }
            if copying { core::task::ready!(fills.poll_ple())?; }
        } else {
            self.walk_step(k, rows)?;
        }
        fills.walked.store(k + 1, Ordering::Release);
        fence(Ordering::SeqCst);
        unsafe { &*self.flag }.store(k + 1, Ordering::Release);
        if k + 1 == steps {
            fills.completed.store(round, Ordering::Release);
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }
    fn walk_step(&mut self, step: u32, rows: Rows) -> Result<()> {
        self.mark(step, 1, 0);
        let n = rows.count as usize * self.top_k as usize;
        let id = |i: usize| unsafe { self.ids.add(i).read_volatile() };
        let fills = unsafe { &*self.fills };
        let tail = fills.round_tail.load(Ordering::Relaxed) as usize;
        let policy = unsafe { self.composition.join_bank().layer(step) };
        let (_, mut tables) = unsafe { self.composition.routing(rows.count) };
        let mut misses = [0u32; MAX_MISSES];
        let (groups, mut entries, mut missed) = unsafe {
            join::resident_rows(
                policy,
                join::ResidentRows {
                    ids: core::slice::from_raw_parts(self.ids, n),
                    width: self.width,
                    resident: self.resident_view, layer: step,
                    pointers: core::slice::from_raw_parts_mut(self.ptr, self.cap as usize),
                    starts: core::slice::from_raw_parts_mut(self.start, self.cap as usize + 1),
                    destinations: core::slice::from_raw_parts_mut(self.dst, self.cap as usize),
                    tokens: core::slice::from_raw_parts_mut(self.tok, self.cap as usize),
                    missing_output: core::slice::from_raw_parts_mut(self.ymiss, n * self.width),
                },
                &mut tables, self.top_k,
                &mut misses,
            )
        }?;
        let counts = &*tables.counts;
        // The adaptive tier's counts (Strata's `expert_pool_dispatch_multi`):
        // every routed (token, Expert) of a decode round adds one.
        if fills.round_decode.load(Ordering::Relaxed) != 0 {
            if let Some(usage) = unsafe { (*self.tier).usage() } {
                let row = step as usize * self.experts as usize;
                for i in 0..n {
                    if let Some(count) = usage.get_mut(row + id(i) as usize) {
                        *count += 1.0;
                    }
                }
            }
        }
        // The route tail skip (Strata's `expert_pool_dispatch_multi`,
        // `STRATA_ROUTE_TAIL_SKIP`): a missed Expert that every row of a
        // one-Request decode window routes at rank `tail` or lower is
        // neither read nor computed. Its rows stay zero, so it adds nothing,
        // and the other Experts keep the weights the router gave them (no
        // renormalisation).
        if policy.strategy == modelos_core::model::join::Strategy::Probe
            && tail != 0 && self.tail_eligible && missed != 0 {
            let top_k = self.top_k as usize;
            let mut kept = 0usize;
            let share = self.window();
            for k in 0..missed {
                let rows = unsafe { share.rows(misses[k] as usize) };
                if rows.clone().all(|(_, i)| i % top_k >= tail) {
                    for (_, i) in rows {
                        unsafe {
                            core::ptr::write_bytes(self.ymiss.add(i * self.width), 0, self.width)
                        };
                    }
                } else {
                    misses[kept] = misses[k];
                    kept += 1;
                }
            }
            missed = kept;
        }
        // Already-kept PCIe sources stay pinned through the Program's reads;
        // CPU source streaming cannot evict them.
        unsafe {
            self.start.add(groups).write_volatile(entries as i32);
        }
        let (cpu, fetches) = unsafe {
            join::probe_rows(
                policy,
                join::ProbeRows {
                    layer: step,
                    misses: &mut misses[..missed],
                    room: self.staging_cap.min(64),
                    pending: &fills.pending,
                    pending_state: &fills.pending_state,
                    resident: self.resident_view,
                    counts,
                },
                |expert| self.pool_gpu(step, expert),
                |q, expert, blob, into| {
                    self.ptr2.add(q).write_volatile(blob);
                    self.dst2.add(q).write_volatile(into);
                    self.start2.add(q).write_volatile(entries as i32);
                    for (token, i) in self.window().rows(expert as usize) {
                        self.dst.add(entries).write_volatile(i as i32);
                        self.tok.add(entries).write_volatile(token as i32);
                        core::ptr::write_bytes(self.ymiss.add(i * self.width), 0, self.width);
                        entries += 1;
                    }
                    Ok(())
                },
            )
        }?;
        let cpu = &misses[fetches..fetches + cpu];
        let prepared = (!cpu.is_empty()).then(|| fills.begin_dispatch(step, cpu, self.window())).transpose()?;
        unsafe {
            self.start2.add(fetches).write_volatile(entries as i32);
            self.counts.write_volatile(groups as i32);
            self.counts.add(1).write_volatile(entries as i32);
            self.counts.add(2).write_volatile(fetches as i32);
        }
        fence(Ordering::SeqCst);
        unsafe {
            (*self.flag_a).store(step + 1, Ordering::Release);
            (*self.flag_b).store(step + 1, Ordering::Release);
        }
        self.mark(step, 2, cpu.len());
        self.dispatch(step, cpu, self.window(), prepared)?;
        self.mark(step, 5, missed);
        Ok(())
    }
}

impl Filler {
    pub(super) fn sources(&self) -> (&[u8; modelos_core::engine::policy::abi::JOIN_BITS], &[u8; modelos_core::engine::policy::abi::JOIN_BITS]) {
        (unsafe { &*self.resident_sources.get() }, self.fills.source.tier.sources())
    }
    pub(super) fn read_swaps(&self, out: &mut modelos_core::engine::policy::abi::Swaps) -> bool {
        let Some(view) = self.fills.resident_view.get() else { return false; };
        let (layers, experts) = view.geometry();
        out.layers = layers;
        out.experts = experts;
        let usage = self.fills.source.tier.usage().unwrap_or(&mut []);
        out.usage = usage.as_ptr();
        out.usage_len = usage.len() as u32;
        out.decay = 1.0;
        // Cell is transparent; the owner lends records only after the Step drains.
        out.pending = self.fills.pending.as_ptr().cast();
        out.changed = [0; 2];
        true
    }
    pub(super) fn write_swaps(&self, swaps: &modelos_core::engine::policy::abi::Swaps) {
        for (word, &changed) in swaps.changed.iter().enumerate() {
            let mut changed = changed;
            while changed != 0 {
                let i = word * 64 + changed.trailing_zeros() as usize;
                changed &= changed - 1;
                // External policy output is admitted once, before worker publication.
                let Some(entry) = self.fills.pending.get(i) else { continue; };
                let mut next = swaps.updates[i];
                let state = &self.fills.pending_state[i];
                if next.round == 0 { entry.set(EMPTY_SWAP); state.store(0, Ordering::Release); continue; }
                let Some(view) = self.fills.resident_view.get() else { continue; };
                let (layers, experts) = view.geometry();
                if next.layer >= layers || next.incoming >= experts || next.outgoing >= experts { continue; }
                let Some(slot) = view.slot(next.layer, next.outgoing) else { continue; };
                next.slot = slot;
                entry.set(next);
                state.store(1, Ordering::Release);
            }
        }
        if swaps.decay != 1.0 && self.fills.resident_view.get().is_some_and(|view| view.geometry() == (swaps.layers, swaps.experts)) {
            if let Some(usage) = self.fills.source.tier.usage() {
                for count in usage { *count *= swaps.decay; }
            }
        }
    }
}

// Allocates host RAM as the boot pool, so it needs the host memory map the
// `kernel` feature replaces with the guest's direct map.
#[cfg(all(test, not(feature = "kernel")))]
mod test_sources;
#[cfg(test)]
mod round_tests;

#[cfg(test)]
mod row_tests;
