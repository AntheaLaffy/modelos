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
//! A missed Expert's blob is on the weight source disk. The walk names a
//! step's misses in `Fills` as one request; the owner reads their blobs into
//! the pool from its own pass (`Filler::serve`), on every free lane of the
//! weight reader, and the walk waits for them before it computes. A composed
//! round's source Op asks the same way (`Fills::fill`), its layer's whole CPU
//! share in one request, and one CPU Op computes that share.
//! The pool is the Expert bank's RAM tier: as many blobs as the RAM beside
//! `POOL_RESERVE` holds, kept between rounds by (layer, Expert), so the owner
//! reads only the ones the pool does not hold. A slot the round needs is
//! pinned until its walk has computed; the others are taken back in clock
//! order.
//!
//! The resident Experts use the same packed slot offsets the activation
//! fills: a VRAM prefix through one reused RAM stage, then a RAM suffix read
//! in place. Slot IDs stay the Image's original residency IDs. `mark_misses`
//! rewrites IDs past the actual filled prefix as misses before the activation
//! copies the table up; GPU group pointers use the
//! immutable offset table, not the largest blob's stride.
mod compute;
mod join;
use modelos_core::model::join::Bank;
pub mod prompt;
mod source;
pub(crate) use compute::{PromptCompute, PromptRows};
pub use source::PromptSource;

use core::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{fence, AtomicU32, AtomicU64, Ordering},
};
#[cfg(feature = "kernel")]
use modelos_core::WeightReader;
#[cfg(any(feature = "kernel", test))]
use modelos_core::image::FileRange;
use modelos_core::{
    engine::CpuKernels, gpu::page_tables::Mapping, platform::objects::RamBuffer, resources::Rows,
    model::join::{Strategy, Target},
    Error, Result,
};

/// Route policy and row grouping on the existing walk's CPU ring.
pub(crate) const PROMPT_ROUTE: u64 = 0x464c_5052;
/// Accepted source preparation on the existing walk's CPU ring.
pub(crate) const PROMPT_SOURCE: u64 = 0x464c_5053;
/// One composed CPU Expert, scattered through the frozen inverse slots.
pub(crate) const PROMPT_COMPUTE: u64 = 0x464c_5043;
/// A helper's Op for one round: it computes the missed Experts the walk puts
/// on the board until the walk has run the round's last step. `args` is the
/// helper's index (bits 48 up), the round (bits 16 to 47) and the round's
/// steps (bits 0 to 15).
pub(crate) const ASSIST: u64 = 0x464c_4153;
/// A round's whole walk as one Op on the walk's AP: for each step it waits
/// for the step's doorbell (`seq` reaches k + 1), runs the step and raises
/// `flag` to k + 1 itself, so no step waits for the owner's pass to post it
/// (design B: no per-layer host wait in the pass). `args` is the round (bits
/// 16 up) and the round's steps (bits 0 to 15).
pub(crate) const ROUND: u64 = 0x464c_524e;
/// Captured acceptance after the GPU publishes its picks.
pub(crate) const VERDICT: u64 = 0x464c_5644;
/// Helper cores beside the walk's own: every other online AP, up to this.
pub(crate) const MAX_HELPERS: usize = 15;
/// What a weight read in flight is for, as its tag comes back from the reader.
#[cfg(feature = "kernel")]
const PLE_LANES: usize = modelos_core::disk::weights::LANES;
#[cfg(not(feature = "kernel"))]
const PLE_LANES: usize = 4;
const TAG_PLE: u32 = 1;
const TAG_PART: u32 = 2;
const TAG_PROBE: u32 = 3;
/// Distinct Experts a Flash prompt layer can miss. Window lists still
/// contain only their own routed pairs (`plan.cap`).
pub(crate) const MAX_MISSES: usize = 512;
/// A pending swap of the adaptive tier, packed in one word: valid, landed
/// (its fetch is in a published round), layer, incoming and outgoing
/// Experts, and the VRAM slot the incoming one takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pending {
    layer: u32,
    incoming: u32,
    outgoing: u32,
    slot: u32,
    landed: bool,
}
const PENDING_VALID: u64 = 1 << 63;
const PENDING_LANDED: u64 = 1 << 62;
impl Pending {
    fn pack(self) -> u64 {
        PENDING_VALID
            | if self.landed { PENDING_LANDED } else { 0 }
            | u64::from(self.layer & 0xff) << 44
            | u64::from(self.incoming & 0xfff) << 32
            | u64::from(self.outgoing & 0xfff) << 20
            | u64::from(self.slot & 0xf_ffff)
    }
    fn unpack(word: u64) -> Option<Self> {
        (word & PENDING_VALID != 0).then_some(Self {
            layer: (word >> 44 & 0xff) as u32,
            incoming: (word >> 32 & 0xfff) as u32,
            outgoing: (word >> 20 & 0xfff) as u32,
            slot: (word & 0xf_ffff) as u32,
            landed: word & PENDING_LANDED != 0,
        })
    }
}
/// The policy table names no PCIe share: the Image's captured one holds.
const PCIE_IMAGE: u32 = u32::MAX;
/// Tokens a window computes on the CPU at once (`plan.cap / top_k`).
pub(crate) const MAX_ROWS: usize = 8;
/// The RAM tier's chunk layout, as the walk's kernels index its words.
const POOL_CHUNK: usize = modelos_core::memory::tier::POOL_CHUNK;
const POOL_CHUNKS: usize = modelos_core::memory::tier::POOL_CHUNKS;

/// The clock a round's times (`FillState`'s `spent_*`) are taken with: the
/// guest's calibrated TSC (`runtime::now_ns`), and under test the host's
/// monotonic clock, since `now_ns` reads 0 off the guest.
fn round_clock() -> u64 {
    #[cfg(test)]
    {
        host_clock::now()
    }
    #[cfg(not(test))]
    {
        super::runtime::now_ns()
    }
}
#[cfg(test)]
mod host_clock {
    extern crate std;
    pub(super) fn now() -> u64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_nanos() as u64
            + 1
    }
}

/// The walk's request for missed Experts' blobs, and the owner's answer.
struct Fills {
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
    /// Each pool chunk's GPU address where the GPU maps it, else 0. Nothing
    /// maps the pool for the GPU yet, so the `probe` share reads none
    /// (docs/design-status.md part 11).
    gpu_chunks: [AtomicU64; POOL_CHUNKS],
    /// The misses this round ran on the GPU over PCIe.
    gpu_shared: AtomicU32,
    /// The placement table's share over PCIe as Strata's `pcie_num` (x 256),
    /// or `PCIE_IMAGE` for the Image's own captured value.
    pcie_num: AtomicU32,
    /// The Image's captured share, the refined one for one-Request windows
    /// (`PCIE_IMAGE`: none yet), and the share this round runs.
    pcie_image: AtomicU32,
    pcie_auto: AtomicU32,
    round_pcie: AtomicU32,
    /// The CPU pool's wall time and the missed Experts it computed, since
    /// the Instance started (Strata's `ms_run` and `multi_misses`).
    pool_ns: AtomicU64,
    pool_jobs: AtomicU64,
    /// The adaptive tier (Strata's, `engine::policy::adapt`): whether this round is
    /// a decode round (its routings count), the walk's residency table and
    /// cache geometry, the pending swaps and the round each was chosen in,
    /// the decode windows so far, and the swaps that landed.
    round_decode: AtomicU32,
    residency_at: AtomicU64,
    geometry: AtomicU64,
    cache_filled: AtomicU32,
    pending: [AtomicU64; modelos_core::engine::policy::adapt::SWAPS],
    pending_round: [AtomicU32; modelos_core::engine::policy::adapt::SWAPS],
    windows: AtomicU32,
    swapped: AtomicU64,
    /// The placement table's route tail skip rank (0: off), this round's
    /// rank (the table's in a decode window of one Request, else 0), and
    /// how many missed Experts it skipped since the Instance started.
    tail_skip: AtomicU32,
    round_tail: AtomicU32,
    tail_skipped: AtomicU64,
    /// Each pool chunk's CPU address (0: none), `POOL_CHUNK` slots of
    /// `stride` bytes.
    chunks: [AtomicU64; POOL_CHUNKS],
    /// The request number once every requested blob is in the pool.
    filled: AtomicU32,
    /// The reader has no remaining writer for this request generation.
    quiet: AtomicU32,
    source: source::Task,
    compute: compute::Task,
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
    ple_quiet: AtomicU32,
    /// The table probe: 1 when row 12,345 decoded to the original's values,
    /// 2 when it did not.
    probe: AtomicU32,
    /// The first step (+ 1) whose `x` rows the walk found non-finite, and
    /// the first whose CPU `ymiss` rows were; 0 for none.
    bad_x: AtomicU32,
    bad_y: AtomicU32,
}

/// One source request, not a Step completion. Its generation distinguishes
/// successive requests for the same layer and Expert set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptFill {
    generation: u32,
    layer: u32,
    count: u32,
}
impl PromptFill {
    pub(crate) fn count(self) -> usize {
        self.count as usize
    }
}
/// The exact initialized pool blob.
pub(crate) struct PromptBlob<'a, 'image> {
    pub(crate) weights: super::expert::ExpertBlob<'a, 'image>,
}
impl Fills {
    fn begin(&self, layer: u32, experts: &[u32]) -> Result<PromptFill> {
        if experts.len() > MAX_MISSES {
            return Err(Error::Capacity);
        }
        if self.failed.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        let previous = self.requested.load(Ordering::Acquire);
        if self.filled.load(Ordering::Acquire) != previous {
            return Err(Error::State);
        }
        let generation = previous.wrapping_add(1).max(1);
        for (cell, &expert) in self.entries.iter().zip(experts) {
            cell.store(expert, Ordering::Relaxed);
        }
        self.layer.store(layer, Ordering::Relaxed);
        self.count.store(experts.len() as u32, Ordering::Relaxed);
        self.requested.store(generation, Ordering::Release);
        if experts.is_empty() {
            self.filled.store(generation, Ordering::Release);
            self.quiet.store(generation, Ordering::Release);
        }
        Ok(PromptFill {
            generation,
            layer,
            count: experts.len() as u32,
        })
    }
    fn wait_quiet(&self, request: PromptFill) -> Result<()> {
        while self.quiet.load(Ordering::Acquire) != request.generation {
            core::hint::spin_loop();
        }
        if !self.complete(request)? {
            return Err(Error::State);
        }
        Ok(())
    }
    fn complete(&self, request: PromptFill) -> Result<bool> {
        if self.requested.load(Ordering::Acquire) != request.generation {
            return Err(Error::State);
        }
        if self.filled.load(Ordering::Acquire) != request.generation {
            return Ok(false);
        }
        if self.failed.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        Ok(true)
    }
    /// The captured walk asks for its missed blobs in one request, which
    /// the owner's pass reads on every free lane of the weight reader
    /// (`Filler::serve_request`), then the wait until no read of it is left
    /// (a failed read can leave other lanes writing). The wait is the
    /// round's fill time.
    fn fill(&self, layer: u32, experts: &[u32]) -> Result<PromptFill> {
        let started = round_clock();
        let result = self
            .begin(layer, experts)
            .and_then(|request| self.wait_quiet(request).map(|()| request));
        self.spent_fill
            .fetch_add(round_clock().saturating_sub(started), Ordering::Relaxed);
        result
    }
    /// A composed round's staged CPU share (`compute::Task`): `execute` on
    /// each of its Experts in the request's order, timed as the walk's own
    /// CPU share is (`spent_compute`).
    fn run_share(
        &self,
        args: u64,
        execute: impl FnMut(&compute::Descriptor, i32, usize) -> Result<()>,
    ) -> Result<()> {
        let started = round_clock();
        let result = self.compute.run_with(args, execute);
        self.spent_compute
            .fetch_add(round_clock().saturating_sub(started), Ordering::Relaxed);
        result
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
    pub site: u32,
    /// Missed Experts the RAM tier held (no read), and its slots.
    pub held: u64,
    pub slots: u32,
    pub bad_x: u32,
    pub bad_y: u32,
    /// This round's walk time: planning, waiting for fills, the CPU share,
    /// the GPU, and before the first routing. A composed round takes the
    /// same five from its stages: the owner's planning and recording, its
    /// source Ops' waits, its CPU share Ops, its GPU stages' wall time
    /// (`Filler::stage_fenced`), and up to layer 0's routing.
    pub spent_plan: u64,
    pub spent_fill: u64,
    pub spent_compute: u64,
    pub spent_gpu: u64,
    pub spent_first: u64,
}

/// What one owner pass did with the Expert request (`Filler::serve_request`):
/// a request began (its slots assigned), and whether it was published filled.
#[cfg(any(feature = "kernel", test))]
#[derive(Clone, Copy, Default)]
struct Served {
    begun: Option<Begun>,
    published: bool,
}
/// A request's assignment, for the first fills' timing line.
#[cfg(any(feature = "kernel", test))]
#[cfg_attr(not(feature = "kernel"), allow(dead_code))]
#[derive(Clone, Copy)]
struct Begun {
    start: u64,
    assign_ns: u64,
    selection: (u64, u64),
    evictions: u64,
    replacing: bool,
}

/// The first cold fill's and the first replacing fill's timing
/// (`ROLE_GRAPH_FILL_TIMING`).
#[cfg(feature = "kernel")]
#[derive(Clone, Copy)]
struct FillTiming {
    start: u64,
    assign_ns: u64,
    selection: (u64, u64),
    evictions: u64,
    replacing: bool,
    reads: u64,
    disk: modelos_core::disk::weights::ReadTiming,
    service_ns: u64,
    owner_gap_ns: u64,
    last_service_end: u64,
    service_calls: u64,
}

#[cfg(any(feature = "kernel", test))]
struct Seeding {
    metadata: Option<RamBuffer>,
    // The slice points into the retained Object, never into this movable
    // handle. Drop the cursor before retiring that Object.
    cursor: Option<modelos_core::memory::tier::seed::Seed<'static>>,
}

pub struct Filler {
    fills: Fills,
    /// A composed prompt keeps this source request until its CPU/GPU readers
    /// drain. The captured walk uses the same channel between those rounds.
    prompt: Cell<Option<PromptFill>>,
    #[cfg(feature = "kernel")]
    reader: UnsafeCell<Option<WeightReader>>,
    /// The reused reader's immutable activation preload is outside service.
    #[cfg(feature = "kernel")]
    read_base: Cell<u64>,
    #[cfg(any(feature = "kernel", test))]
    seed: UnsafeCell<Option<Seeding>>,
    #[cfg(any(feature = "kernel", test))]
    seed_error: Cell<Option<Error>>,
    /// The share of the RAM tier's pool the profile's ranked seed may keep,
    /// as the Instance's placement table writes it (`Placement::ram_keep`):
    /// the table at activation (`adopt`), then each later one
    /// (`set_placement`). Nothing is kept before a table names a share.
    ram_keep: Cell<u16>,
    /// A composed round's owner marks for its times: when the round opened,
    /// and when the stage in flight issued its GPU Program (0: none).
    opened: Cell<u64>,
    issued: Cell<u64>,
    /// The RAM tier: its pool, tables and eviction policy.
    tier: modelos_core::memory::tier::RamTier,
    /// The entries of the request being served that need a read.
    need: UnsafeCell<[usize; MAX_MISSES]>,
    need_count: Cell<u32>,
    /// The request being served (step + 1), and the next part of it.
    serving: Cell<u32>,
    #[cfg(feature = "kernel")]
    timing: Cell<Option<FillTiming>>,
    #[cfg(feature = "kernel")]
    timing_reported: Cell<bool>,
    #[cfg(feature = "kernel")]
    replacement_timing_reported: Cell<bool>,
    cursor: Cell<u32>,
    /// The parts of the fill being served that have landed.
    landed: Cell<u32>,
    /// The PLE table's logical offset on the weight source disk (0: none),
    /// the round's rows, how many are decoded, and where they go.
    ple_base: Cell<u64>,
    /// Retained copies for legacy windows/captured prefill. Composed prompts
    /// borrow their activation's row-sized metadata instead.
    ple_rows: UnsafeCell<[u32; super::runtime::MAX_PREFILL * super::ple::HEADS]>,
    /// Composed prompts borrow the activation's charged row metadata until
    /// their source Op drains. Legacy window callers use ple_rows above.
    ple_selected: Cell<*const u32>,
    ple_count: Cell<u32>,
    ple_cursor: Cell<u32>,
    /// Issued rows and their original output indices, one per reader lane.
    ple_next: Cell<u32>,
    ple_pending: [Cell<Option<u32>>; PLE_LANES],
    ple_out: Cell<*mut f32>,
    /// Independent row destinations until each original disk Move fences.
    /// The startup probe uses lane zero before request rows are issued.
    ple_raw: UnsafeCell<[[u8; 128]; PLE_LANES]>,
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
                pcie_num: AtomicU32::new(PCIE_IMAGE),
                pcie_image: AtomicU32::new(0),
                pcie_auto: AtomicU32::new(PCIE_IMAGE),
                round_pcie: AtomicU32::new(PCIE_IMAGE),
                pool_ns: AtomicU64::new(0),
                pool_jobs: AtomicU64::new(0),
                round_decode: AtomicU32::new(0),
                residency_at: AtomicU64::new(0),
                geometry: AtomicU64::new(0),
                cache_filled: AtomicU32::new(0),
                pending: [const { AtomicU64::new(0) }; modelos_core::engine::policy::adapt::SWAPS],
                pending_round: [const { AtomicU32::new(0) };
                    modelos_core::engine::policy::adapt::SWAPS],
                windows: AtomicU32::new(0),
                swapped: AtomicU64::new(0),
                tail_skip: AtomicU32::new(0),
                round_tail: AtomicU32::new(0),
                tail_skipped: AtomicU64::new(0),
                filled: AtomicU32::new(0),
                quiet: AtomicU32::new(0),
                source: source::Task::new(),
                compute: compute::Task::new(),
                failed: AtomicU32::new(0),
                progress: AtomicU32::new(0),
                refused: AtomicU32::new(0),
                ple_round: AtomicU32::new(0),
                ple_ready: AtomicU32::new(0),
                ple_quiet: AtomicU32::new(0),
                probe: AtomicU32::new(0),
                bad_x: AtomicU32::new(0),
                bad_y: AtomicU32::new(0),
            },
            prompt: Cell::new(None),
            #[cfg(feature = "kernel")]
            reader: UnsafeCell::new(None),
            #[cfg(feature = "kernel")]
            read_base: Cell::new(0),
            #[cfg(any(feature = "kernel", test))]
            seed: UnsafeCell::new(None),
            #[cfg(any(feature = "kernel", test))]
            seed_error: Cell::new(None),
            ram_keep: Cell::new(0),
            opened: Cell::new(0),
            issued: Cell::new(0),
            tier: modelos_core::memory::tier::RamTier::new(),
            need: UnsafeCell::new([0; MAX_MISSES]),
            need_count: Cell::new(0),
            serving: Cell::new(0),
            #[cfg(feature = "kernel")]
            timing: Cell::new(None),
            #[cfg(feature = "kernel")]
            timing_reported: Cell::new(false),
            #[cfg(feature = "kernel")]
            replacement_timing_reported: Cell::new(false),
            cursor: Cell::new(0),
            landed: Cell::new(0),
            ple_base: Cell::new(0),
            ple_rows: UnsafeCell::new([0; super::runtime::MAX_PREFILL * super::ple::HEADS]),
            ple_selected: Cell::new(core::ptr::null()),
            ple_count: Cell::new(0),
            ple_cursor: Cell::new(0),
            ple_next: Cell::new(0),
            ple_pending: [const { Cell::new(None) }; PLE_LANES],
            ple_out: Cell::new(core::ptr::null_mut()),
            ple_raw: UnsafeCell::new([[0; 128]; PLE_LANES]),
            #[cfg(feature = "kernel")]
            tables: UnsafeCell::new(None),
            probe_out: UnsafeCell::new([0.; super::ple::HEAD_DIM]),
            probe_pending: Cell::new(false),
            inflight: Cell::new(0),
        }
    }
    /// Stage a round's PLE rows (`rows`, token-major, 16 a token) for the
    /// owner to read and decode into `out`, the `ple` port.
    pub(crate) fn begin_ple(&self, rows: &[u32], out: *mut f32) -> Result<()> {
        let staged = unsafe { &mut *self.ple_rows.get() };
        if rows.len() > staged.len() || self.inflight.get() == 1 {
            return Err(Error::Capacity);
        }
        staged[..rows.len()].copy_from_slice(rows);
        // Null selects the owned array without storing a pointer into self.
        unsafe { self.start_ple(core::ptr::null(), rows.len(), out) }
    }
    /// Keep the selected metadata and destination pinned through the source
    /// Op's drainage, including failure and cancellation.
    unsafe fn start_ple(&self, rows: *const u32, count: usize, out: *mut f32) -> Result<()> {
        if self.inflight.get() == 1 {
            return Err(Error::State);
        }
        let count = u32::try_from(count).map_err(|_| Error::Capacity)?;
        self.ple_selected.set(rows);
        self.ple_out.set(out);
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
    /// The pool chunks' addresses, as the walk's kernels read them.
    fn addresses(&self) -> modelos_core::memory::tier::ChunkAddresses<'_> {
        modelos_core::memory::tier::ChunkAddresses {
            cpu: &self.fills.chunks,
            gpu: &self.fills.gpu_chunks,
        }
    }
    /// Keep the weight source disk and size the tier from the model's grid.
    ///
    /// # Safety
    /// Owner core; nothing reads the pool before this returns.
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn release_reader(&self) -> modelos_core::Result<Option<WeightReader>> {
        if (*self.seed.get()).is_some()
            || self.prompt.get().is_some()
            || !self.fills.source.idle()
            || !self.fills.compute.idle()
        {
            return Err(Error::State);
        }
        if (*self.reader.get())
            .as_ref()
            .is_some_and(|reader| reader.busy())
        {
            return Err(modelos_core::Error::State);
        }
        self.tier.retire()?;
        self.read_base.set(0);
        self.timing.set(None);
        Ok((*self.reader.get()).take())
    }
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn adopt(
        &self,
        model: &super::Model<'_>,
        reader: WeightReader,
        resident: &[u32],
        ram_keep: u16,
    ) -> core::result::Result<(), WeightReader> {
        let Ok(sizing) = model.pool_sizing() else {
            return Err(reader);
        };
        let addresses = self.addresses();
        if self.tier.adopt(sizing, &mut [], &addresses).is_none() {
            return Err(reader);
        }
        self.read_base.set(reader.reads());
        self.timing_reported.set(false);
        self.replacement_timing_reported.set(false);
        *self.reader.get() = Some(reader);
        super::runtime::note(
            b"ROLE_GRAPH_RAM_TIER slots=",
            &[
                (b"", u64::from(self.tier.slots())),
                (b" stride=", self.tier.stride()),
                (
                    b" free=",
                    modelos_core::platform::objects::with_memory(|m| {
                        m.stats(modelos_core::memory::Tier::Ram).free_bytes
                    }),
                ),
            ],
        );
        // The PLE table, and its first read: the original's own probe row.
        if let Ok(ple) = model.ple_object() {
            self.ple_base.set(ple.logical);
            self.probe_pending.set(true);
        }
        // The seed keeps the share of the Instance's table at activation; a
        // later table can lower it (`hold_keep_share`).
        self.ram_keep.set(ram_keep);
        self.seed_error
            .set(self.prepare_seed(model, resident).err());
        Ok(())
    }
    #[cfg(any(feature = "kernel", test))]
    unsafe fn prepare_seed(&self, model: &super::Model<'_>, resident: &[u32]) -> Result<()> {
        let experts = model.experts();
        let keys = (experts.layers() as usize)
            .checked_mul(experts.experts() as usize)
            .ok_or(Error::Capacity)?;
        let layout = core::alloc::Layout::array::<u32>(keys).map_err(|_| Error::Capacity)?;
        let metadata = match RamBuffer::allocate(2, layout.size() as u64, 4096) {
            Ok(metadata) => metadata,
            // As Strata's what-fits fallback, unavailable optional rank
            // storage leaves ordinary source reads in the existing pool.
            Err(modelos_core::memory::Error::NoSpace | modelos_core::memory::Error::Capacity) => {
                super::runtime::note(b"ROLE_GRAPH_RAM_SEED metadata_unavailable=", &[(b"", 1)]);
                return Ok(());
            }
            Err(_) => return Err(Error::Engine),
        };
        let state = (*self.seed.get()).insert(Seeding {
            metadata: Some(metadata),
            cursor: None,
        });
        let metadata = state.metadata.as_ref().ok_or(Error::State)?;
        let ranked = core::slice::from_raw_parts_mut(metadata.pointer().cast::<u32>(), keys);
        let count = experts.profile_complement(resident, ranked)? as usize;
        // The charged Object remains stationary through all Seed calls. No
        // read borrows metadata after its cursor has been dropped.
        let ranked = core::slice::from_raw_parts(ranked.as_ptr(), count);
        state.cursor = Some(modelos_core::memory::tier::seed::Seed::new(
            &self.tier,
            ranked,
            self.ram_keep.get(),
        )?);
        Ok(())
    }
    #[cfg(any(feature = "kernel", test))]
    unsafe fn poll_seed(
        &self,
        model: &super::Model<'_>,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
    ) -> Result<bool> {
        let Some(state) = (*self.seed.get()).as_mut() else {
            return Ok(true);
        };
        if let Some(seed) = state.cursor.as_mut() {
            if !seed.poll(&self.tier, &self.addresses(), reader, |layer, expert| {
                Ok(model
                    .expert_parts(layer, expert)?
                    .map(|part| modelos_core::model::CachePart {
                        logical: part.logical,
                        bytes: part.bytes,
                        destination: part.destination,
                    }))
            })? {
                return Ok(false);
            }
            super::runtime::note(
                b"ROLE_GRAPH_RAM_SEED kept=",
                &[
                    (b"", u64::from(seed.kept())),
                    (b" share=", u64::from(self.ram_keep.get())),
                ],
            );
            state.cursor = None;
        }
        modelos_core::platform::objects::retire_buffer(&mut state.metadata)
            .map_err(|_| Error::State)?;
        *self.seed.get() = None;
        Ok(true)
    }
    #[cfg(any(feature = "kernel", test))]
    unsafe fn drain_seed(
        &self,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
    ) -> Result<bool> {
        let Some(state) = (*self.seed.get()).as_mut() else {
            return Ok(true);
        };
        if let Some(seed) = state.cursor.as_mut() {
            if !seed.cancel(&self.tier, reader)? {
                return Ok(false);
            }
            state.cursor = None;
        }
        modelos_core::platform::objects::retire_buffer(&mut state.metadata)
            .map_err(|_| Error::State)?;
        *self.seed.get() = None;
        self.seed_error.set(None);
        Ok(true)
    }
    /// Progress the adopted reader before any serving walk or probe posts.
    /// # Safety
    /// Activation owner, before binding execution. Retain the Filler through
    /// accepted reads; its ordinary serve path is inactive until completion.
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn poll_weights(&self, model: &super::Model<'_>) -> Result<bool> {
        if let Some(error) = self.seed_error.get() {
            return Err(error);
        }
        if (*self.seed.get()).is_none() {
            return Ok(true);
        }
        let reader = (*self.reader.get()).as_mut().ok_or(Error::State)?;
        if !self.poll_seed(model, reader)? {
            return Ok(false);
        }
        self.read_base.set(reader.reads());
        Ok(true)
    }
    /// Drain preparation before Body returns the same reader or pool backing.
    /// # Safety
    /// Same exclusive retained owners as poll_weights; no serving reader.
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn drain_weights(&self) -> Result<bool> {
        if (*self.seed.get()).is_none() {
            return Ok(true);
        }
        let reader = (*self.reader.get()).as_mut().ok_or(Error::State)?;
        self.drain_seed(reader)
    }
    pub(crate) fn ready(&self) -> bool {
        self.tier.ready()
    }
    unsafe fn check_prompt_sources(
        &self,
        model: &super::Model<'_>,
        layer: u32,
        experts: &[u32],
    ) -> Result<()> {
        if self.prompt.get().is_some() || !self.fills.source.idle() || !self.fills.compute.idle() {
            return Err(Error::State);
        }
        if layer >= model.experts().layers()
            || experts.iter().any(|&e| e >= model.experts().experts())
        {
            return Err(Error::Invalid);
        }
        if !experts.is_empty() && !self.ready() {
            return Err(Error::State);
        }
        // Assignment pins the whole requested set. Count only actual
        // claimable slots, allowing kept hits and duplicate entries without
        // charging them again. The table's rounded span includes unheld tails.
        if !experts.is_empty()
            && self.tier.claimable_prefix(layer, experts)? != experts.len()
        {
            return Err(Error::Capacity);
        }
        if self.fills.failed.load(Ordering::Acquire) != 0 {
            // A failure may publish before the other disk lanes drain.
            // Never reuse their pool destinations while a late write exists.
            #[cfg(feature = "kernel")]
            if (*self.reader.get())
                .as_ref()
                .is_some_and(|reader| reader.busy())
            {
                return Err(Error::State);
            }
            self.fills.failed.store(0, Ordering::Relaxed);
        }
        if self.fills.requested.load(Ordering::Acquire) != self.fills.filled.load(Ordering::Acquire)
        {
            return Err(Error::State);
        }
        Ok(())
    }
    /// Stage prepared PLE row ids/destination without starting their reads.
    /// The source Op on the same Step enables the existing reader and waits
    /// for its quiet PLE generation before completing.
    /// # Safety
    /// Exclusive owner after prior readers drain. `out` holds rows.len() *
    /// HEAD_DIM floats. Keep rows and out pinned/exclusive until this same
    /// Step drains, including cancel/error. Retain this Filler too.
    pub unsafe fn prepare_prompt_inputs(
        &self,
        model: &super::Model<'_>,
        rows: &[u32],
        out: *mut f32,
    ) -> Result<PromptSource> {
        self.check_prompt_sources(model, 0, &[])?;
        if rows.is_empty()
            || rows.len() % super::ple::HEADS != 0
            || rows.len() / super::ple::HEADS > model.execution_rows() as usize
            || out.is_null()
        {
            return Err(Error::Invalid);
        }
        #[cfg(feature = "kernel")]
        // The independent startup probe writes probe_out, not this Step's
        // destination. The existing reader serializes PLE behind that probe.
        if self.inflight.get() != 3
            && (*self.reader.get())
                .as_ref()
                .is_some_and(|reader| reader.busy())
        {
            return Err(Error::State);
        }
        self.start_ple(rows.as_ptr(), rows.len(), out)?;
        self.fills.source.stage_ple(
            self.fills.ple_round.load(Ordering::Acquire),
            (rows.len() / super::ple::HEADS) as u32,
        )
    }
    /// # Safety
    /// The prepared input's actual CPU Op completed successfully in this Step.
    /// Its state word and the reader's ready report never replace completion.
    pub unsafe fn finish_prompt_inputs(&self, source: PromptSource) -> Result<()> {
        let round = self.fills.source.ple(source)?.ok_or(Error::Invalid)?;
        let fill = self.fills.source.request(source)?;
        if !self.fills.complete(fill)?
            || self.fills.ple_ready.load(Ordering::Acquire) != round
            || self.fills.ple_quiet.load(Ordering::Acquire) != round
        {
            return Err(Error::State);
        }
        self.ple_count.set(0);
        self.ple_selected.set(core::ptr::null());
        self.fills.source.clear(source)
    }
    /// Stage the descriptor only; its accepted CPU Op starts the fill.
    /// # Safety
    /// Owner, after prior readers drain. Keep this Filler and the descriptor
    /// until the Step drains, including a cancelled or failed accepted Op.
    pub unsafe fn prepare_prompt_source(
        &self,
        model: &super::Model<'_>,
        layer: u32,
        experts: &[u32],
        rows: u32,
    ) -> Result<PromptSource> {
        self.check_prompt_sources(model, layer, experts)?;
        self.fills.source.stage(layer, experts, rows)
    }
    /// # Safety
    /// The source CPU Op has completed successfully in this same Step.
    /// A task state word alone never replaces its device completion.
    pub(crate) unsafe fn claim_prompt_source(&self, source: PromptSource) -> Result<PromptFill> {
        if self.prompt.get().is_some() || self.fills.source.ple(source)?.is_some() {
            return Err(Error::State);
        }
        let request = self.fills.source.request(source)?;
        if !self.fills.complete(request)?
            || self.fills.quiet.load(Ordering::Acquire) != request.generation
        {
            return Err(Error::State);
        }
        self.prompt.set(Some(request));
        self.fills.source.clear(source)?;
        Ok(request)
    }
    /// # Safety
    /// The Step drained. A staged descriptor that never posted starts no I/O;
    /// an accepted descriptor must have completed before it is abandoned.
    pub unsafe fn abandon_prompt_source(&self, source: PromptSource) -> Result<()> {
        if self.fills.source.ple(source)?.is_some() {
            // For an unposted descriptor this prevents a later serve pass
            // from starting its reads after the cancelled Step retired.
            #[cfg(feature = "kernel")]
            // A staged PLE cannot have started its own disk write. An
            // unrelated probe can still be in flight into probe_out.
            if !self.fills.source.ple_staged()
                && (*self.reader.get())
                    .as_ref()
                    .is_some_and(|reader| reader.busy())
            {
                return Err(Error::State);
            }
            self.ple_count.set(0);
            self.ple_cursor.set(0);
            self.ple_selected.set(core::ptr::null());
        }
        self.fills.source.clear(source)
    }
    pub(crate) fn prompt_ready(&self, request: PromptFill) -> Result<bool> {
        if self.prompt.get() != Some(request) {
            return Err(Error::State);
        }
        self.fills.complete(request)
    }
    /// Freeze one completed source through the Program's mapping lifetime.
    /// The pool's GPU alias was published by activation's real MMU fence.
    ///
    /// # Safety
    /// No pool writer or assignment until every accepted reader of this
    /// blob has drained. `end_prompt` follows those fences, including failure.
    ///
    /// The claimed blob at `index` of the request's own entry order.
    pub(crate) unsafe fn prompt_blob<'a, 'image>(
        &'a self,
        model: &'a super::Model<'image>,
        request: PromptFill,
        index: usize,
        mappings: &[&'a Mapping],
    ) -> Result<PromptBlob<'a, 'image>> {
        if !self.prompt_ready(request)? || index >= request.count as usize {
            return Err(Error::State);
        }
        let entry = self.fills.entries[index].load(Ordering::Relaxed);
        self.prompt_blob_of(model, request, entry, mappings)
    }
    /// The claimed blob of `expert` in the request, wherever its entry sits.
    /// One layer-wide claim lands every group's misses; a group then names
    /// its own Experts rather than assuming they start at entry 0.
    pub(crate) unsafe fn prompt_blob_of<'a, 'image>(
        &'a self,
        model: &'a super::Model<'image>,
        request: PromptFill,
        expert: u32,
        mappings: &[&'a Mapping],
    ) -> Result<PromptBlob<'a, 'image>> {
        if !self.prompt_ready(request)? {
            return Err(Error::State);
        }
        let index = (0..request.count as usize)
            .find(|&i| self.fills.entries[i].load(Ordering::Relaxed) == expert)
            .ok_or(Error::State)?;
        let slot = self.fills.slots[index].load(Ordering::Relaxed);
        if self.tier.slot_of(request.layer, expert) != Some(slot) {
            return Err(Error::State);
        }
        let bytes = model
            .experts()
            .format(request.layer)
            .map_err(|_| Error::Invalid)?
            .bytes;
        if bytes > self.tier.stride() {
            return Err(Error::Invalid);
        }
        let base = self.fills.gpu_chunks[slot as usize / POOL_CHUNK].load(Ordering::Acquire);
        if base == 0 {
            return Err(Error::State);
        }
        let address = base + (slot as u64 % POOL_CHUNK as u64) * self.tier.stride();
        let range = super::program::locate(mappings, address, bytes).map_err(|_| Error::Invalid)?;
        self.slot_address(slot).ok_or(Error::State)?;
        Ok(PromptBlob {
            weights: super::expert::ExpertBlob::after_transfer(model, request.layer, expert, range)
                .map_err(|_| Error::Invalid)?,
        })
    }
    /// Stage the claimed request's whole CPU share on the walk ring: one Op
    /// computes every Expert of it in the request's order, as the walk's
    /// step computes its share after its one fill. Each Expert's source is
    /// the frozen RAM-tier blob the request claimed (the same the group's
    /// GPU misses read), with no new read or upload.
    ///
    /// # Safety
    /// Owner after route/input download fences. The tables and input/output
    /// backing in `rows` remain pinned and unchanged until the same Step's
    /// actual CPU completion; supplied inverse slots (or original token/rank
    /// destinations when absent) are distinct, and no other writer
    /// touches these Experts' output rows. Retain the claimed Fill throughout.
    pub(crate) unsafe fn prepare_prompt_compute(
        &self,
        model: &super::Model<'_>,
        request: PromptFill,
        rows: PromptRows,
    ) -> Result<PromptCompute> {
        if !self.prompt_ready(request)?
            || request.count == 0
            || rows.rows == 0
            || rows.rows > model.execution_rows()
        {
            return Err(Error::State);
        }
        // Every entry still holds the slot its claim named.
        for k in 0..request.count as usize {
            self.claimed_blob(request, k)?;
        }
        #[cfg(not(all(feature = "kernel", target_os = "none")))]
        return {
            let _ = (model, rows);
            Err(Error::Engine)
        };
        #[cfg(all(feature = "kernel", target_os = "none"))]
        {
            let format = model.cpu_format(request.layer)?;
            let top_k = model
                .prompt()
                .weights()
                .geometry()
                .map_err(|_| Error::Invalid)?
                .top_k;
            self.fills.compute.stage(
                compute::Descriptor {
                    format,
                    bytes: format.layout()?.blob_bytes,
                    count: request.count,
                    ids: rows.ids as usize,
                    slots: rows.slots as usize,
                    input: rows.input as usize,
                    output: rows.output as usize,
                    rows: rows.rows,
                    top_k,
                },
                |k| self.claimed_blob(request, k),
            )
        }
    }
    /// Entry `k` of a claimed request: its Expert, and the CPU address of
    /// the pool slot that holds its blob, which must still be the slot the
    /// request was given.
    fn claimed_blob(&self, request: PromptFill, k: usize) -> Result<(i32, usize)> {
        if k >= request.count as usize {
            return Err(Error::State);
        }
        let expert = self.fills.entries[k].load(Ordering::Relaxed);
        let slot = self.fills.slots[k].load(Ordering::Relaxed);
        if self.tier.slot_of(request.layer, expert) != Some(slot) {
            return Err(Error::State);
        }
        let blob = self.slot_address(slot).ok_or(Error::State)?;
        Ok((expert as i32, blob as usize))
    }
    /// # Safety
    /// Same Step's accepted CPU Op has drained (including failure/cancel),
    /// or this descriptor never posted. Only then can its source be released.
    pub(crate) unsafe fn retire_prompt_compute(&self, task: PromptCompute) -> Result<()> {
        self.fills.compute.clear(task)
    }
    /// Release the source request after its readers and disk operations drain.
    ///
    /// # Safety
    /// Every CPU/GPU reader has fenced, even for cancellation or failure.
    pub(crate) unsafe fn end_prompt(&self, request: PromptFill) -> Result<()> {
        if self.prompt.get() != Some(request)
            || !self.fills.compute.idle()
            || self.fills.filled.load(Ordering::Acquire) != request.generation
        {
            return Err(Error::State);
        }
        #[cfg(feature = "kernel")]
        if (*self.reader.get())
            .as_ref()
            .is_some_and(|reader| reader.busy())
        {
            return Err(Error::State);
        }
        self.prompt.set(None);
        Ok(())
    }
    /// Take more of the RAM that has become free since adoption: the pool
    /// was sized when the other Instances still held theirs, so a model
    /// that parks hands the tier nothing otherwise. Returns the slots added.
    ///
    /// # Safety
    /// Owner core, between Rounds: nothing reads the pool while this runs.
    pub(crate) unsafe fn grow(&self) -> u32 {
        let addresses = self.addresses();
        let added = self.tier.grow(&addresses);
        if added != 0 {
            super::runtime::note(
                b"ROLE_GRAPH_RAM_TIER grown=",
                &[
                    (b"", u64::from(added)),
                    (b" slots=", u64::from(self.tier.slots())),
                ],
            );
        }
        added
    }
    /// The last round a walk ran a step of (the round in `walked`): a new slot's
    /// rounds go on from it.
    pub(crate) fn last_round(&self) -> u32 {
        (self.fills.walked.load(Ordering::Acquire) >> 16) as u32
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
        // The round's times start at 0: the walk's rounds take theirs in
        // `walk_round` (and clear them again at step 0), a composed round
        // from its stages (`stage_fenced`).
        for spent in [
            &self.fills.spent_plan,
            &self.fills.spent_fill,
            &self.fills.spent_compute,
            &self.fills.spent_gpu,
            &self.fills.spent_first,
        ] {
            spent.store(0, Ordering::Relaxed);
        }
        self.opened.set(round_clock());
        self.issued.set(0);
        self.fills
            .round_decode
            .store(u32::from(decode), Ordering::Relaxed);
        self.fills.abort.store(0, Ordering::Release);
        let rank = if alone {
            self.fills.tail_skip.load(Ordering::Relaxed)
        } else {
            0
        };
        self.fills.round_tail.store(rank, Ordering::Relaxed);
        // The PCIe share: the table's when it fixes one; else Strata's
        // refinement in a one-Request window, the Image's otherwise.
        let table = self.fills.pcie_num.load(Ordering::Relaxed);
        let share = if table != PCIE_IMAGE {
            table
        } else if alone {
            self.fills.pcie_auto.load(Ordering::Relaxed)
        } else {
            PCIE_IMAGE
        };
        self.fills.round_pcie.store(share, Ordering::Relaxed);
    }
    /// A composed round recorded a stage with a GPU Program: from now until
    /// the owner continues past its fence is the round's GPU time.
    pub(crate) fn stage_issued(&self) {
        self.issued.set(round_clock());
    }
    /// The owner continues a composed round after a stage fenced. A GPU
    /// stage's wall time goes to `spent_gpu`; the returned time starts the
    /// owner's own planning and recording of the next stage
    /// (`stage_planned`).
    pub(crate) fn stage_fenced(&self) -> u64 {
        let now = round_clock();
        let issued = self.issued.replace(0);
        if issued != 0 {
            self.fills
                .spent_gpu
                .fetch_add(now.saturating_sub(issued), Ordering::Relaxed);
        }
        now
    }
    /// The owner's time from `stage_fenced`'s `entered` to here: the routing
    /// split, tables and Program recording of a composed round's next stage,
    /// its share of `spent_plan`.
    pub(crate) fn stage_planned(&self, entered: u64) {
        self.fills
            .spent_plan
            .fetch_add(round_clock().saturating_sub(entered), Ordering::Relaxed);
    }
    /// A composed round reached layer 0's routing: the time before it (its
    /// inputs, prelude and first attention) is `spent_first`, as the walk's
    /// wait for its first doorbell is.
    pub(crate) fn first_routing(&self) {
        self.fills.spent_first.store(
            round_clock().saturating_sub(self.opened.get()),
            Ordering::Relaxed,
        );
    }
    /// Missed Experts the route tail skip left unread and uncomputed.
    pub(crate) fn tail_skipped(&self) -> u64 {
        self.fills.tail_skipped.load(Ordering::Relaxed)
    }
    /// Whether the cache's RAM copies are the tier's already.
    /// The misses the last round ran on the GPU over PCIe.
    pub(crate) fn gpu_shared(&self) -> u64 {
        u64::from(self.fills.gpu_shared.load(Ordering::Relaxed))
    }
    /// Read the Instance's placement table: the RAM tier's eviction order
    /// and the `probe` Join's share over PCIe (the table's fixed one, and
    /// the placement policy's for one-Request windows). The GPU reads a blob in
    /// place at about 19 GB/s against the CPU workers' 53 (4 of 8 made the
    /// GPU window 110 to 123 ms a round, `graph-native-route-co19`; 1 of 8 a
    /// warm first token 2.32 s against 2.09, `co22`), so the policies'
    /// default share is 0. The seed's keep share (`ram_keep`) is taken here
    /// and applied by `hold_keep_share`.
    pub(crate) fn set_placement(&self, table: modelos_core::engine::policy::Placement) {
        self.tier.set_lru(table.lru);
        self.fills.pcie_num.store(
            table.pcie_num.map_or(PCIE_IMAGE, |n| u32::from(n.min(256))),
            Ordering::Relaxed,
        );
        self.fills.pcie_auto.store(
            table
                .pcie_auto
                .map_or(PCIE_IMAGE, |n| u32::from(n.min(256))),
            Ordering::Relaxed,
        );
        self.fills
            .tail_skip
            .store(u32::from(table.tail_skip), Ordering::Relaxed);
        self.ram_keep.set(table.ram_keep);
    }
    /// The keep share `set_placement` took, between Steps: a seed still
    /// running stops at it (`Seed::limit`), and kept blobs past it go back
    /// to the clock, the coldest by the profile's rank first and a slot a
    /// request pins excepted (`tier::seed::return_surplus`). Returns how
    /// many went back.
    ///
    /// # Safety
    /// Owner core with no round or seed poll in flight, as the Instance
    /// writes a table between Steps.
    pub(crate) unsafe fn hold_keep_share(&self, model: &super::Model<'_>) -> u32 {
        let share = self.ram_keep.get();
        #[cfg(any(feature = "kernel", test))]
        {
            if let Some(seed) = (*self.seed.get())
                .as_mut()
                .and_then(|state| state.cursor.as_mut())
            {
                seed.limit(&self.tier, share);
            }
        }
        let experts = model.experts();
        let per = experts.experts().max(1);
        let returned = modelos_core::memory::tier::seed::return_surplus(&self.tier, share, |key| {
            let key = key as u32;
            experts
                .initial(key / per, key % per)
                .ok()
                .and_then(|initial| initial.preferred.checked_sub(1))
                .unwrap_or(u32::MAX)
        });
        if returned != 0 {
            super::runtime::note(
                b"ROLE_GRAPH_RAM_KEEP share=",
                &[
                    (b"", u64::from(share)),
                    (b" returned=", u64::from(returned)),
                ],
            );
        }
        returned
    }
    /// The current round's table-written PCIe share, with its Image default.
    pub(crate) fn prompt_pcie(&self) -> u32 {
        match self.fills.round_pcie.load(Ordering::Relaxed) {
            PCIE_IMAGE => self.fills.pcie_image.load(Ordering::Relaxed).min(256),
            share => share.min(256),
        }
    }
    /// A warm tier source already has an MMU-fenced GPU alias. This is only
    /// eligibility: the subsequent source Op pins/claims the actual slot.
    pub(crate) fn prompt_gpu_source(&self, layer: u32, expert: u32, mappings: &[&Mapping]) -> bool {
        self.tier.slot_of(layer, expert).is_some_and(|slot| {
            let base = self.fills.gpu_chunks[slot as usize / POOL_CHUNK].load(Ordering::Acquire);
            base != 0
                && super::program::locate(
                    mappings,
                    base + (slot as u64 % POOL_CHUNK as u64) * self.tier.stride(),
                    self.tier.stride(),
                )
                .is_ok()
        })
    }
    /// Bound a composed CPU source by the same pool metadata assign() uses.
    /// Kept aliases remain retained and the query claims no source or fence.
    pub(crate) fn prompt_source_prefix(&self, layer: u32, experts: &[u32]) -> Result<usize> {
        self.tier.claimable_prefix(layer, experts)
    }
    /// Actual pool backing: chunk indices are the GPU-mappable prefix;
    /// POOL_CHUNKS names its CPU tables for C7's charged grant snapshot.
    #[cfg(feature = "kernel")]
    pub(crate) fn chunk(&self, index: usize) -> Option<(modelos_core::memory::ObjectId, u64)> {
        if index == POOL_CHUNKS {
            unsafe { self.tier.tables_object() }.map(|object| (object.id, object.bytes))
        } else {
            self.tier.chunk(index)
        }
    }
    /// Chunk `index`'s GPU address once the activation mapped it (0: none).
    #[cfg(feature = "kernel")]
    pub(crate) fn set_gpu_chunk(&self, index: usize, va: u64) {
        if let Some(chunk) = self.fills.gpu_chunks.get(index) {
            chunk.store(va, Ordering::Release);
        }
    }
    /// The leading pool chunks to keep when the pool holds more than its
    /// share of RAM (`RamTier::surplus`).
    #[cfg(feature = "kernel")]
    pub(crate) fn ram_tier_surplus(&self) -> Option<usize> {
        self.tier.surplus()
    }
    /// Stop naming pool chunks `keep..` (`RamTier::detach`).
    /// # Safety
    /// Owner core, with no round in flight.
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn detach_chunks(&self, keep: usize) -> bool {
        let addresses = self.addresses();
        unsafe { self.tier.detach(keep, &addresses) }
    }
    /// Free detached pool chunk `index` (`RamTier::give_back`).
    /// # Safety
    /// Its GPU mapping, if it had one, was retired and fenced.
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn give_back_chunk(&self, index: usize) -> Result<()> {
        unsafe { self.tier.give_back(index) }
    }
    /// After a round fenced: the swaps it fetched take their slots, since a
    /// later round must not read an outgoing Expert from a slot its fetch
    /// overwrote, and a decode round counts toward the adaptive tier's next
    /// choice, which the placement policy makes between Steps
    /// (`policy::PlacementState::observe`). The outgoing Expert stays
    /// resident until its slot is overwritten. Returns the swaps landed.
    pub(crate) fn land_swaps(&self, decode: bool) -> u32 {
        let f = &self.fills;
        let table = f.residency_at.load(Ordering::Relaxed) as *mut i32;
        let experts = f.geometry.load(Ordering::Relaxed) as u32;
        if table.is_null() || experts == 0 {
            return 0;
        }
        let at = |layer: u32, expert: u32| (layer * experts + expert) as usize;
        let mut landed = 0u32;
        for entry in f.pending.iter() {
            if let Some(p) = Pending::unpack(entry.load(Ordering::Acquire)).filter(|p| p.landed) {
                unsafe {
                    *table.add(at(p.layer, p.outgoing)) = -1;
                    *table.add(at(p.layer, p.incoming)) = p.slot as i32;
                }
                entry.store(0, Ordering::Release);
                landed += 1;
            }
        }
        f.swapped.fetch_add(u64::from(landed), Ordering::Relaxed);
        if decode {
            f.windows.fetch_add(1, Ordering::Relaxed);
        }
        landed
    }
    /// The VRAM slot the residency table gives an Expert, if any.
    fn residency(&self, layer: u32, expert: u32) -> Option<u32> {
        let table = self.fills.residency_at.load(Ordering::Relaxed) as *const i32;
        let geometry = self.fills.geometry.load(Ordering::Relaxed);
        let (layers, experts) = ((geometry >> 32) as u32, geometry as u32);
        if table.is_null() || layer >= layers || expert >= experts {
            return None;
        }
        u32::try_from(unsafe { *table.add((layer * experts + expert) as usize) }).ok()
    }
    /// Swaps the adaptive tier landed since the Instance started.
    pub(crate) fn swapped(&self) -> u64 {
        self.fills.swapped.load(Ordering::Relaxed)
    }
    /// The CPU pool's wall time and missed Experts since the Instance started.
    pub(crate) fn pool_counters(&self) -> (u64, u64) {
        (
            self.fills.pool_ns.load(Ordering::Relaxed),
            self.fills.pool_jobs.load(Ordering::Relaxed),
        )
    }
    /// The Image's captured PCIe share, as `pcie_num`.
    pub(crate) fn pcie_image(&self) -> u32 {
        self.fills.pcie_image.load(Ordering::Relaxed)
    }
    /// Decode windows since the Instance started.
    pub(crate) fn decode_windows(&self) -> u64 {
        u64::from(self.fills.windows.load(Ordering::Relaxed))
    }
    /// An Expert blob's bytes: the pool's stride.
    pub(crate) fn blob_bytes(&self) -> u64 {
        self.tier.stride()
    }
    /// The CPU address of pool slot `slot`.
    fn slot_address(&self, slot: u32) -> Option<*mut u8> {
        let addresses = self.addresses();
        self.tier.slot_address(slot, &addresses)
    }
    /// Give each entry of the request its slot; `need` receives the entry
    /// indexes that need a read, and its length count is the return.
    fn assign(&self, layer: u32, count: u32) -> Result<()> {
        let fills = &self.fills;
        let entries: [u32; MAX_MISSES] =
            core::array::from_fn(|k| fills.entries[k].load(Ordering::Relaxed));
        let mut slots = [0u32; MAX_MISSES];
        let need = unsafe { &mut *self.need.get() };
        let needed = self
            .tier
            .assign(
                layer,
                &entries[..count as usize],
                &mut slots[..count as usize],
                need,
            )
            .map_err(|_| Error::State)?;
        for k in 0..count as usize {
            fills.slots[k].store(slots[k], Ordering::Relaxed);
        }
        self.need_count.set(needed as u32);
        Ok(())
    }
    /// The request is served: its slots stay as referenced, or, after a
    /// failed read, the slots it was reading hold nothing.
    fn release(&self, count: u32, failed: bool) {
        let fills = &self.fills;
        let slots: [u32; MAX_MISSES] =
            core::array::from_fn(|k| fills.slots[k].load(Ordering::Relaxed));
        let need = unsafe { &*self.need.get() };
        self.tier.release(
            &slots[..count as usize],
            &need[..self.need_count.get() as usize],
            failed,
        );
    }
    /// Owner-side observation only; the accepted source and disk completions
    /// still determine readiness. Values need not describe one atomic instant.
    pub(crate) fn prompt_input_state(&self) -> [u64; 8] {
        [
            u64::from(self.fills.source.state()),
            u64::from(self.fills.ple_round.load(Ordering::Acquire)),
            u64::from(self.fills.ple_ready.load(Ordering::Acquire)),
            u64::from(self.fills.ple_quiet.load(Ordering::Acquire)),
            u64::from(self.ple_cursor.get()),
            u64::from(self.ple_count.get()),
            u64::from(self.inflight.get()),
            u64::from(self.ready()),
        ]
    }
    pub fn state(&self) -> FillState {
        let f = &self.fills;
        #[cfg(feature = "kernel")]
        let (reads, site) = unsafe {
            (*self.reader.get()).as_ref().map_or((0, 0), |r| {
                (
                    r.reads().saturating_sub(self.read_base.get()),
                    u32::from(r.site()),
                )
            })
        };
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
            held: self.tier.held(),
            slots: self.tier.slots(),
            bad_x: f.bad_x.load(Ordering::Relaxed),
            bad_y: f.bad_y.load(Ordering::Relaxed),
            spent_plan: f.spent_plan.load(Ordering::Relaxed),
            spent_fill: f.spent_fill.load(Ordering::Relaxed),
            spent_compute: f.spent_compute.load(Ordering::Relaxed),
            spent_gpu: f.spent_gpu.load(Ordering::Relaxed),
            spent_first: f.spent_first.load(Ordering::Relaxed),
        }
    }
    /// Entry `k` of the request last begun, in the order it named them.
    #[cfg(test)]
    pub(crate) fn test_entry(&self, k: usize) -> u32 {
        self.fills.entries[k].load(Ordering::Relaxed)
    }
    /// One bounded owner pass: land the reads that finished, then post the
    /// next PLE row, or the request's parts on every free lane, or publish
    /// the request filled.
    ///
    /// # Safety
    /// Owner core.
    #[cfg(not(feature = "kernel"))]
    pub(crate) unsafe fn serve(&self, _model: &super::Model<'_>) {}
    /// Count the reads that landed since the last pass: a PLE row or the
    /// probe (the only read of its kind in flight, one raw row buffer), or
    /// a part of the Expert request being served.
    ///
    /// # Safety
    /// Owner core; `reader` is the one weight reader this Filler posts to.
    #[cfg(any(feature = "kernel", test))]
    unsafe fn land(
        &self,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
    ) -> Result<()> {
        use super::ple;
        let fills = &self.fills;
        while let Some(tag) = reader.landed()? {
            match tag {
                tag if tag & 0xff == TAG_PLE => {
                    let lane = (tag >> 8) as usize;
                    let at = self
                        .ple_pending
                        .get(lane)
                        .and_then(|pending| pending.take())
                        .ok_or(Error::State)? as usize;
                    let out = core::slice::from_raw_parts_mut(
                        self.ple_out.get().add(at * ple::HEAD_DIM),
                        ple::HEAD_DIM,
                    );
                    ple::dequant(&(*self.ple_raw.get())[lane], out);
                    self.ple_cursor.set(self.ple_cursor.get() + 1);
                    if self
                        .ple_pending
                        .iter()
                        .all(|pending| pending.get().is_none())
                    {
                        self.inflight.set(0);
                    }
                }
                TAG_PROBE => {
                    self.inflight.set(0);
                    let out = &mut *self.probe_out.get();
                    ple::dequant(&(*self.ple_raw.get())[0], out);
                    let matches = out[..8] == ple::PROBE_HEAD[..]
                        && out[ple::HEAD_DIM - 8..] == ple::PROBE_TAIL[..];
                    fills
                        .probe
                        .store(if matches { 1 } else { 2 }, Ordering::Relaxed);
                    self.probe_pending.set(false);
                    super::runtime::note(
                        b"ROLE_GRAPH_PLE_PROBE row=",
                        &[
                            (b"", u64::from(ple::PROBE_ROW)),
                            (b" match=", u64::from(matches)),
                            (b" first_bits=", u64::from(out[0].to_bits())),
                            (b" last_bits=", u64::from(out[ple::HEAD_DIM - 1].to_bits())),
                        ],
                    );
                }
                _ => self.landed.set(self.landed.get() + 1),
            }
        }
        Ok(())
    }
    /// Issue PLE rows on every free lane of the original weight reader.
    /// Each tag retains its output index, so out-of-order disk completions
    /// decode into their own row. A destination is reused only after land().
    #[cfg(any(feature = "kernel", test))]
    unsafe fn serve_ple(
        &self,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
    ) -> Result<bool> {
        use super::ple;
        let table = self.ple_base.get();
        if self.probe_pending.get() {
            if self.inflight.get() == 0
                && reader.read(
                    FileRange {
                        offset: table + u64::from(ple::PROBE_ROW) * ple::ROW_BYTES,
                        bytes: ple::ROW_BYTES,
                    },
                    (*self.ple_raw.get())[0].as_mut_ptr(),
                    TAG_PROBE,
                )?
            {
                self.inflight.set(3);
            }
            return Ok(true);
        }
        while self.ple_next.get() < self.ple_count.get() && reader.free() {
            let Some(lane) = self.ple_pending.iter().position(|p| p.get().is_none()) else {
                break;
            };
            let at = self.ple_next.get();
            let selected = self.ple_selected.get();
            let rows = if selected.is_null() {
                (*self.ple_rows.get()).as_ptr()
            } else {
                selected
            };
            let row = rows.add(at as usize).read();
            if !reader.read(
                FileRange {
                    offset: table + u64::from(row) * ple::ROW_BYTES,
                    bytes: ple::ROW_BYTES,
                },
                (*self.ple_raw.get())[lane].as_mut_ptr(),
                TAG_PLE | ((lane as u32) << 8),
            )? {
                break;
            }
            self.ple_pending[lane].set(Some(at));
            self.ple_next.set(at + 1);
            self.inflight.set(1);
        }
        Ok(self.ple_cursor.get() < self.ple_count.get())
    }
    /// Make progress on the accepted input source without one full owner
    /// turn between each disk post and collection. A short service quantum
    /// bounds time borrowed from other Instances; it never completes a read.
    #[cfg(any(feature = "kernel", test))]
    unsafe fn pump_ple(
        &self,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
        mut clock: impl FnMut() -> u64,
    ) -> Result<bool> {
        const SERVICE_NS: u64 = 1_000_000;
        let start = clock();
        loop {
            self.land(reader)?;
            if !self.serve_ple(reader)? {
                return Ok(false);
            }
            if clock().saturating_sub(start) >= SERVICE_NS {
                return Ok(true);
            }
            core::hint::spin_loop();
        }
    }
    /// The Expert request's half of the owner's pass, the one path every
    /// missed blob is read by (the walk's step and a composed round's
    /// source Op both ask through `Fills::fill`). A new request takes its
    /// slots (`assign`, its evictions drawn from its own number); then every
    /// part of every blob that needs a read goes out on as many lanes as the
    /// reader has free, the request's blobs together, so a step's misses
    /// keep the reader's queue depth; once every part landed the request is
    /// published filled, in the order it named its blobs.
    ///
    /// # Safety
    /// Owner core; `reader` is the one weight reader, whose landed parts
    /// this pass counted first (`land`).
    #[cfg(any(feature = "kernel", test))]
    unsafe fn serve_request(
        &self,
        model: &super::Model<'_>,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
    ) -> Result<Served> {
        let fills = &self.fills;
        let mut served = Served::default();
        if self.serving.get() == 0 {
            let requested = fills.requested.load(Ordering::Acquire);
            if requested == fills.filled.load(Ordering::Relaxed) {
                return Ok(served);
            }
            self.serving.set(requested);
            self.cursor.set(0);
            self.landed.set(0);
            self.need_count.set(0);
            // A new request's evictions start somewhere else: a scan
            // larger than the tier must not lose every key it just
            // filled (see `victim`).
            self.tier.reshuffle(requested);
            let layer = fills.layer.load(Ordering::Relaxed);
            let count = fills.count.load(Ordering::Relaxed).min(MAX_MISSES as u32);
            let start = super::runtime::now_ns();
            let selection = self.tier.selection_cost();
            let evictions = self.tier.evictions();
            self.assign(layer, count)?;
            served.begun = Some(Begun {
                start,
                assign_ns: super::runtime::now_ns().saturating_sub(start),
                selection,
                evictions,
                replacing: self.tier.evictions() > evictions,
            });
        }
        // Every part of every needed blob, on as many lanes as are free.
        let layer = fills.layer.load(Ordering::Relaxed);
        let parts = self.need_count.get() * 3;
        while self.cursor.get() < parts && reader.free() {
            let cursor = self.cursor.get();
            let (i, part) = (cursor / 3, (cursor % 3) as usize);
            let k = (*self.need.get())[i as usize];
            let expert = fills.entries[k].load(Ordering::Relaxed);
            let slot = fills.slots[k].load(Ordering::Relaxed);
            let expert_parts = model
                .expert_parts(layer, expert)
                .map_err(|_| Error::Invalid)?;
            let p = expert_parts[part];
            let to = self
                .slot_address(slot)
                .ok_or(Error::Invalid)?
                .add(p.destination as usize);
            if !reader.read(
                modelos_core::image::FileRange {
                    offset: p.logical,
                    bytes: p.bytes,
                },
                to,
                TAG_PART,
            )? {
                break;
            }
            self.cursor.set(cursor + 1);
        }
        if self.landed.get() < parts {
            return Ok(served);
        }
        self.release(fills.count.load(Ordering::Relaxed), false);
        fence(Ordering::SeqCst);
        fills.filled.store(self.serving.get(), Ordering::Release);
        self.serving.set(0);
        served.published = true;
        Ok(served)
    }
    /// Progress the accepted Expert source through the original reader's
    /// posts and completions within one bounded owner service quantum.
    /// A yielded request retains every accepted writer and assignment.
    #[cfg(any(feature = "kernel", test))]
    unsafe fn pump_request(
        &self,
        model: &super::Model<'_>,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
        mut clock: impl FnMut() -> u64,
    ) -> Result<Served> {
        const SERVICE_NS: u64 = 1_000_000;
        let start = clock();
        let mut result = Served::default();
        loop {
            self.land(reader)?;
            let served = self.serve_request(model, reader)?;
            if served.begun.is_some() {
                result.begun = served.begun;
            }
            result.published = served.published;
            if result.published
                || self.serving.get() == 0
                || clock().saturating_sub(start) >= SERVICE_NS
            {
                return Ok(result);
            }
            core::hint::spin_loop();
        }
    }
    /// # Safety
    /// Owner core.
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn serve(&self, model: &super::Model<'_>) {
        let Some(reader) = (*self.reader.get()).as_mut() else {
            return;
        };
        if !self.ready() || self.fills.source.ple_staged() {
            return;
        }
        let fills = &self.fills;
        let service_start = round_clock();
        let result = (|| {
            // Every read that landed since the last pass.
            unsafe { self.land(&mut *reader) }?;
            if fills.failed.load(Ordering::Acquire) != 0 {
                return Ok(());
            }
            // The PLE rows first: layer 0's walk waits on them.
            if self.pump_ple(&mut *reader, round_clock)? {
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
            // The Expert request: its blobs together on every free lane.
            let (reads, disk) = (reader.reads(), reader.timing());
            let served = unsafe { self.pump_request(model, &mut *reader, round_clock) }?;
            if let Some(begun) = served.begun {
                let report = if begun.replacing {
                    !self.replacement_timing_reported.get()
                } else {
                    !self.timing_reported.get()
                };
                if report && self.need_count.get() != 0 {
                    self.timing.set(Some(FillTiming {
                        start: begun.start,
                        assign_ns: begun.assign_ns,
                        selection: begun.selection,
                        evictions: begun.evictions,
                        replacing: begun.replacing,
                        reads,
                        disk,
                        service_ns: 0,
                        owner_gap_ns: 0,
                        last_service_end: 0,
                        service_calls: 0,
                    }));
                }
            }
            if let Some(mut timing) = self.timing.get() {
                let service_end = round_clock();
                timing.service_ns = timing
                    .service_ns
                    .saturating_add(service_end.saturating_sub(service_start));
                if timing.last_service_end != 0 {
                    timing.owner_gap_ns = timing
                        .owner_gap_ns
                        .saturating_add(service_start.saturating_sub(timing.last_service_end));
                }
                timing.last_service_end = service_end;
                timing.service_calls = timing.service_calls.saturating_add(1);
                self.timing.set(Some(timing));
            }
            if !served.published {
                return Ok(());
            }
            let layer = fills.layer.load(Ordering::Relaxed);
            // Publish first. One cold fill and one actual replacement fill;
            // UART time is outside the measured interval and no disk lanes
            // are added or serialized for this observation.
            if let Some(before) = self.timing.take() {
                let elapsed = super::runtime::now_ns().saturating_sub(before.start);
                let selection = self.tier.selection_cost();
                let disk = reader.timing();
                if before.replacing {
                    self.replacement_timing_reported.set(true);
                } else {
                    self.timing_reported.set(true);
                }
                // Keep both records within the existing bounded log line;
                // the interval fields must not truncate disk/copy/byte receipts.
                super::runtime::note(
                    b"ROLE_GRAPH_FILL_SERVICE layer=",
                    &[
                        (b"", u64::from(layer)),
                        (b" replacing=", u64::from(before.replacing)),
                        (b" wall_ns=", elapsed),
                        (b" service_ns=", before.service_ns),
                        (b" owner_gap_ns=", before.owner_gap_ns),
                        (b" service_calls=", before.service_calls),
                    ],
                );
                super::runtime::note(
                    b"ROLE_GRAPH_FILL_TIMING layer=",
                    &[
                        (b"", u64::from(layer)),
                        (b" replacing=", u64::from(before.replacing)),
                        (
                            b" evictions=",
                            self.tier.evictions().saturating_sub(before.evictions),
                        ),
                        (b" blobs=", u64::from(self.need_count.get())),
                        (b" parts=", reader.reads().saturating_sub(before.reads)),
                        (b" wall_ns=", elapsed),
                        (b" assign_ns=", before.assign_ns),
                        (
                            b" victim_ns=",
                            selection.0.saturating_sub(before.selection.0),
                        ),
                        (
                            b" disk_busy_ns_sum=",
                            disk.busy_ns_sum.saturating_sub(before.disk.busy_ns_sum),
                        ),
                        (
                            b" copy_ns=",
                            disk.copy_ns.saturating_sub(before.disk.copy_ns),
                        ),
                        (b" bytes=", disk.bytes.saturating_sub(before.disk.bytes)),
                    ],
                );
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.timing.set(None);
            super::runtime::note(
                b"ROLE_GRAPH_SOURCE_ERROR code=",
                &[
                    (b"", error as u64),
                    (
                        b" requested=",
                        u64::from(fills.requested.load(Ordering::Acquire)),
                    ),
                    (b" layer=", u64::from(fills.layer.load(Ordering::Relaxed))),
                    (b" count=", u64::from(fills.count.load(Ordering::Relaxed))),
                    (b" slots=", u64::from(self.tier.slots())),
                    (b" need=", u64::from(self.need_count.get())),
                    (b" cursor=", u64::from(self.cursor.get())),
                    (b" reader_site=", u64::from(reader.site())),
                ],
            );
        }
        self.finish_source_pass(result, reader.busy());
    }
    /// Source failure is delivered by its original worker after all accepted
    /// writers drain; it is not a CPU-device transport failure.
    #[cfg(any(feature = "kernel", test))]
    fn finish_source_pass(&self, result: Result<()>, busy: bool) {
        let fills = &self.fills;
        if result.is_err() {
            fills.failed.store(1, Ordering::Release);
            fills.filled.store(fills.requested.load(Ordering::Acquire), Ordering::Release);
            fills.ple_ready.store(fills.ple_round.load(Ordering::Acquire), Ordering::Release);
        }
        if !busy {
            if fills.failed.load(Ordering::Acquire) != 0 && self.serving.get() != 0 {
                self.release(fills.count.load(Ordering::Relaxed), true);
                self.serving.set(0);
            }
            let round = fills.ple_round.load(Ordering::Acquire);
            if fills.ple_ready.load(Ordering::Acquire) == round {
                fills.ple_quiet.store(round, Ordering::Release);
            }
            fills.quiet.store(fills.filled.load(Ordering::Acquire), Ordering::Release);
        }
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
pub(crate) struct Scratch {
    /// The routed tokens' MoE inputs, gathered into consecutive rows.
    pub(super) input: [f32; MAX_ROWS * 4096],
    pub(super) activation: [u8; MAX_ROWS * 4096],
    pub(super) quantized: [u8; MAX_ROWS * 8192],
    pub(super) hidden: [f32; MAX_ROWS * 1024],
    pub(super) output: [f32; MAX_ROWS * 4096],
}

#[derive(Clone)]
pub(crate) struct Walk<'a> {
    join: Bank<'a>,
    ids: *const i32,
    residency: *const i32,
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
    flag_a: *const AtomicU32,
    flag_b: *const AtomicU32,
    x: *const f32,
    ymiss: *mut f32,
    top_k: u32,
    experts: u32,
    layers: u32,
    cap: u32,
    cache_base: u64,
    cache_offsets: *const u64,
    /// IDs at or beyond the actually loaded prefix are misses.
    cache_slots: u32,
    /// The hidden width (`x` and `ymiss` rows) and the Experts' inner width.
    width: usize,
    inner: usize,
    formats: [LayerFormat; 64],
    fills: *const Fills,
    /// The RAM tier, read for the blobs it already holds (`slot_of`).
    tier: *const modelos_core::memory::tier::RamTier,
    /// Bytes between the RAM tier's slots (`Fills::chunks`).
    stride: u64,
    scratch: *mut Scratch,
    /// Helpers that compute the CPU share beside this walk (0: it computes
    /// every missed Expert itself).
    helpers: u32,
    /// Whether the route tail skip may apply: some Expert is not in VRAM
    /// and fewer than 90% are (Strata's `STRATA_TAIL_SKIP_MAX_CACHED`
    /// line: with nearly every Expert cached the skip costs more draft
    /// acceptance than it saves).
    tail_eligible: bool,
    /// The PCIe share Strata ran at capture (`pcie_num`, x 256) and the
    /// plan's staging slots, which bound a layer's PCIe groups.
    pcie_num: u32,
    staging_cap: usize,
    /// Wall-clock start of the current GPU wait across AP turns.
    waiting_since: u64,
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
    if entries == 0 || entries * 4 > residency.bytes {
        return Err(Error::Invalid);
    }
    let table =
        super::runtime::host_view(model, mappings, residency.va, residency.bytes)?.cast::<i32>();
    for entry in 0..entries as usize {
        unsafe {
            if table.add(entry).read_volatile() >= filled as i32 {
                table.add(entry).write_volatile(-1);
            }
        }
    }
    Ok(())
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
        filled: u32,
        cache_offsets: &[u64],
        filler: &Filler,
        scratch: *mut Scratch,
        join: Bank<'a>,
    ) -> Result<Self> {
        if filled as usize > cache_offsets.len() {
            return Err(Error::Invalid);
        }
        let live = model.live();
        let roles = &live.roles;
        let plan = &live.plan;
        let residency = &live.residency;
        let cap = plan.cap;
        if cap == 0
            || cap as usize > MAX_MISSES
            || live.top_k == 0
            || cap / live.top_k > MAX_ROWS as u32
            || residency.experts == 0
            || residency.layers == 0
            || residency.layers > 64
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
            if filler.ready() && f.bytes > filler.tier.stride() {
                return Err(Error::Invalid);
            }
            formats[layer as usize] = LayerFormat {
                gate_up: f.gu_type,
                down: f.down_type,
                bytes: f.bytes,
            };
        }
        if width == 0
            || inner == 0
            || width > 4096
            || inner > 1024
            || roles.x.bytes < (MAX_ROWS * width * 4) as u64
            || roles.ymiss.bytes < u64::from(cap) * width as u64 * 4
        {
            return Err(Error::Invalid);
        }
        // No pool (no weight source disk was adopted): a miss is refused.

        // The residency table is a VRAM-tier bank: the walk reads its RAM
        // copy, whose misses `mark_misses` wrote before the activation
        // copied it up.
        let view = |va: u64, bytes: u64| super::runtime::host_view(model, mappings, va, bytes);
        let array = |i: usize| view(plan.arrays[i], plan.sizes[i]);
        let mut walk = Self {
            join,
            ids: view(roles.ids.va, u64::from(cap) * 4)?.cast(),
            residency: view(residency.va, residency.bytes)?.cast(),
            counts: array(0)?.cast(),
            start: array(1)?.cast(),
            dst: array(2)?.cast(),
            tok: array(3)?.cast(),
            ptr: array(4)?.cast(),
            ptr2: array(5)?.cast(),
            start2: array(6)?.cast(),
            dst2: array(7)?.cast(),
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
            cache_offsets: cache_offsets.as_ptr(),
            cache_slots: filled,
            width,
            inner,
            formats,
            fills: &filler.fills,
            tier: &filler.tier,
            stride: filler.tier.stride(),
            scratch,
            helpers: 0,
            tail_eligible: false,
            pcie_num: plan.pcie_num.min(256),
            staging_cap: plan.staging_cap as usize,
            waiting_since: 0,
        };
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
            .store(walk.pcie_num, Ordering::Relaxed);
        filler
            .fills
            .residency_at
            .store(walk.residency as u64, Ordering::Relaxed);
        filler.fills.geometry.store(
            u64::from(walk.layers) << 32 | u64::from(walk.experts),
            Ordering::Relaxed,
        );
        filler
            .fills
            .cache_filled
            .store(walk.cache_slots, Ordering::Relaxed);
        let total = u64::from(walk.layers) * u64::from(walk.experts);
        let resident = (0..total as usize)
            .filter(|&at| {
                let slot = unsafe { walk.residency.add(at).read_volatile() };
                slot >= 0 && (slot as u32) < walk.cache_slots
            })
            .count() as u64;
        walk.tail_eligible = resident < total && resident * 10 < total * 9;
        Ok(walk)
    }
    /// The GPU address of (`layer`, `expert`)'s blob where the pool holds it
    /// in a chunk the GPU maps and keeps it.
    ///
    /// Strata's share over PCIe and its adaptive fetch take only a blob its
    /// source pinned (`d.src->pinned(layer, e)`, `expert_source.cpp`): only a
    /// blob the tier keeps (`RamTier::kept`, the profile's ranked set) is
    /// read by the GPU in place. A slot the clock can hand to another key is
    /// the CPU's: its blob can be replaced by a later read while a GPU reader
    /// still names its address.
    fn pool_gpu(&self, layer: u32, expert: u32) -> Option<u64> {
        let fills = unsafe { &*self.fills };
        let slot = unsafe { (*self.tier).slot_of(layer, expert) }?;
        if !unsafe { (*self.tier).kept(slot) } {
            return None;
        }
        let base = fills
            .gpu_chunks
            .get(slot as usize / POOL_CHUNK)?
            .load(Ordering::Acquire);
        (base != 0).then(|| base + (slot as u64 % POOL_CHUNK as u64) * self.stride)
    }
    /// One PCIe group of the plan's second list: `expert`'s rows, its blob
    /// at `blob`, staged into `into` (0: the staging ring). Its rows are the
    /// GPU's, zeroed in `ymiss` as a hit's.
    fn pcie_group(
        &self,
        q: usize,
        entries: &mut usize,
        n: usize,
        expert: u32,
        blob: u64,
        into: u64,
    ) {
        unsafe {
            self.ptr2.add(q).write_volatile(blob);
            self.dst2.add(q).write_volatile(into);
            self.start2.add(q).write_volatile(*entries as i32);
            for i in 0..n {
                if self.ids.add(i).read_volatile() == expert as i32 {
                    self.dst.add(*entries).write_volatile(i as i32);
                    self.tok
                        .add(*entries)
                        .write_volatile((i / self.top_k as usize) as i32);
                    core::ptr::write_bytes(self.ymiss.add(i * self.width), 0, self.width);
                    *entries += 1;
                }
            }
        }
    }
    /// A helper's walk: the same views, its own scratch.
    pub(crate) fn helper(&self, scratch: *mut Scratch) -> Self {
        let mut walk = self.clone();
        walk.scratch = scratch;
        walk.helpers = 0;
        walk
    }
    /// How many helpers take the CPU share with this walk.
    pub(crate) fn set_helpers(&mut self, helpers: u32) {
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
        fills
            .board
            .store(generation << 32 | (count as u64) << 16, Ordering::Release);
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
            if fills
                .board
                .compare_exchange(cursor, cursor + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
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
    /// Ask the owner for the step's missed blobs and wait until they are in
    /// the pool, timed through the same begin/complete source protocol.
    fn fill(&mut self, step: u32, misses: &[u32]) -> Result<()> {
        let fills = unsafe { &*self.fills };
        self.mark(step, 3, misses.len());
        fills.fill(step, misses).map(|_| ())
    }

    /// Expert `expert` (pool slot `slot`) for every pair that routes to it,
    /// through the layer's CPU half (`cpu_layer::gathered`).
    #[cfg(all(feature = "kernel", target_os = "none"))]
    fn compute(
        &self,
        step: u32,
        slot: usize,
        expert: i32,
        tokens: usize,
        pairs: usize,
    ) -> Result<()> {
        use modelos_core::engine::cpu::Format;
        let f = self.formats[step as usize];
        let format = Format {
            input: self.width,
            hidden: self.inner,
            gate_up: f.gate_up,
            down: f.down,
        };
        let layout = format.layout()?;
        if layout.blob_bytes as u64 != f.bytes {
            return Err(Error::Invalid);
        }
        let blob = unsafe {
            let fills = &*self.fills;
            let chunk = fills
                .chunks
                .get(slot / POOL_CHUNK)
                .ok_or(Error::Invalid)?
                .load(Ordering::Acquire) as *const u8;
            if chunk.is_null() {
                return Err(Error::Invalid);
            }
            core::slice::from_raw_parts(
                chunk.add((slot % POOL_CHUNK) * self.stride as usize),
                layout.blob_bytes,
            )
        };
        let window = super::cpu_layer::Window {
            ids: self.ids,
            top_k: self.top_k as usize,
            pairs,
            tokens,
            width: self.width,
            x: self.x,
            ymiss: self.ymiss,
            slots: None,
        };
        unsafe { super::cpu_layer::gathered(format, blob, expert, &window, &mut *self.scratch) }
    }
    /// The production CPU kernels link into the kernel image only.
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    fn compute(
        &self,
        _step: u32,
        _slot: usize,
        _expert: i32,
        _tokens: usize,
        _pairs: usize,
    ) -> Result<()> {
        Err(Error::Engine)
    }
}

impl CpuKernels for Walk<'_> {
    /// A dispatch turn of the accepted source, arithmetic or round Op.
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
        if kernel == ASSIST {
            let fills = unsafe { &*self.fills };
            if fills.walked.load(Ordering::Acquire) >= (args & ((1 << 48) - 1))
                || fills.abort.load(Ordering::Acquire) != 0
            {
                return core::task::Poll::Ready(Ok(()));
            }
            self.take(fills.board.load(Ordering::Acquire) >> 32);
            return core::task::Poll::Pending;
        }
        let result = if kernel == VERDICT {
            super::runtime::FlashSlot::run_verdict(args, rows)
        } else if kernel == PROMPT_ROUTE {
            unsafe { super::runtime::Composition::run_prompt_route(args, rows) }
        } else if kernel == PROMPT_SOURCE {
            let fills = unsafe { &*self.fills };
            let core::task::Poll::Ready(result) = fills.source.run(fills, args) else {
                return core::task::Poll::Pending;
            };
            result
        } else if kernel == PROMPT_COMPUTE {
            let fills = unsafe { &*self.fills };
            let scratch = self.scratch;
            fills.run_share(args, |d, expert, blob| {
                compute::execute(d, expert, blob, scratch)
            })
        } else if kernel == ROUND {
            let core::task::Poll::Ready(result) = self.walk_round(args, rows) else {
                return core::task::Poll::Pending;
            };
            result
        } else {
            Err(Error::Invalid)
        };
        if let Err(e) = result {
            let fills = unsafe { &*self.fills };
            fills.abort.store(1, Ordering::Release);
            let at = fills.progress.load(Ordering::Relaxed);
            fills.refused.store(
                1 << 31 | (at & !0xff) | (e as u32 & 0xff),
                Ordering::Relaxed,
            );
        }
        core::task::Poll::Ready(result)
    }
}

impl Walk<'_> {
    /// Where the walk is: `step << 16 | phase << 8 | slot`.
    fn mark(&self, step: u32, phase: u32, slot: usize) {
        unsafe { &*self.fills }.progress.store(
            step << 16 | phase << 8 | (slot as u32 & 0xff),
            Ordering::Relaxed,
        );
    }
    /// Advance the same round ticket when its next routed layer is ready.
    /// Pending keeps the AP available to its other registered queues.
    fn walk_round(&mut self, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
        use core::task::Poll;
        let steps = (args & 0xffff) as u32;
        let round = args & !0xffff;
        let fills = unsafe { &*self.fills };
        let walked = fills.walked.load(Ordering::Acquire);
        let k = if walked & !0xffff == round {
            walked as u32 & 0xffff
        } else {
            0
        };
        if k >= steps {
            return Poll::Ready(Ok(()));
        }
        let now = super::runtime::now_ns();
        if self.waiting_since == 0 {
            self.waiting_since = now;
        }
        if unsafe { &*self.seq }.load(Ordering::Acquire) < k + 1 {
            return Poll::Pending;
        }
        let waited = now.saturating_sub(self.waiting_since);
        if k == 0 {
            fills.spent_gpu.store(0, Ordering::Relaxed);
            fills.spent_first.store(waited, Ordering::Relaxed);
        } else {
            fills.spent_gpu.fetch_add(waited, Ordering::Relaxed);
        }
        if let Err(error) = self.walk_step(round | u64::from(k), rows) {
            self.waiting_since = 0;
            return Poll::Ready(Err(error));
        }
        fills
            .walked
            .fetch_max(round | u64::from(k + 1), Ordering::Release);
        fence(Ordering::SeqCst);
        unsafe { &*self.flag }.store(k + 1, Ordering::Release);
        self.waiting_since = super::runtime::now_ns();
        if k + 1 == steps {
            self.waiting_since = 0;
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }
    fn walk_step(&mut self, args: u64, rows: Rows) -> Result<()> {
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
            && (0..tokens * self.width)
                .any(|i| !unsafe { self.x.add(i).read_volatile() }.is_finite())
        {
            fills.bad_x.store(step + 1, Ordering::Relaxed);
        }
        let id = |i: usize| unsafe { self.ids.add(i).read_volatile() };
        let fills = unsafe { &*self.fills };
        let tail = fills.round_tail.load(Ordering::Relaxed) as usize;
        let pcie = match fills.round_pcie.load(Ordering::Relaxed) {
            PCIE_IMAGE => self.pcie_num,
            num => num,
        };
        let mut resident = [false; MAX_MISSES];
        let mut probe = [false; MAX_MISSES];
        let mut keys = [0i32; MAX_MISSES];
        let mut count = 0;
        for expert in 0..self.experts as usize {
            let slot = unsafe { self.residency.add(step as usize * self.experts as usize + expert).read_volatile() };
            resident[expert] = slot >= 0 && (slot as u32) < self.cache_slots;
        }
        for i in 0..n {
            let expert = id(i);
            // These keys are the GPU route result, not an owner identity.
            if expert < 0 || expert as usize >= self.experts as usize {
                return Err(Error::Invalid);
            }
            if keys[..count].contains(&expert) {
                continue;
            }
            if !resident[expert as usize] && tail != 0 && self.tail_eligible
                && routes_only_at_tail(id, n, self.top_k as usize, expert, tail)
            {
                continue;
            }
            keys[count] = expert;
            count += 1;
            probe[expert as usize] = self.pool_gpu(step, expert as u32).is_some();
        }
        let mut priority = [0u32; MAX_MISSES];
        let mut priorities = 0;
        for pending in &fills.pending {
            let Some(swap) = Pending::unpack(pending.load(Ordering::Acquire)) else { continue };
            if swap.layer == step && !swap.landed
                && keys[..count].contains(&(swap.incoming as i32))
                && !(0..n).any(|i| id(i) == swap.outgoing as i32)
                && probe[swap.incoming as usize]
            {
                priority[priorities] = swap.incoming;
                priorities += 1;
            }
        }
        let policy = unsafe {
            self.join.route(step, &keys[..count],
                &resident[..self.experts as usize], &probe[..self.experts as usize],
                pcie, self.staging_cap.min(64), &priority[..priorities])
        }?;
        let mut misses = [0u32; MAX_MISSES];
        let (groups, mut entries, mut missed) = unsafe {
            join::resident_rows(
                policy,
                join::ResidentRows {
                    ids: core::slice::from_raw_parts(self.ids, n),
                    top_k: self.top_k,
                    width: self.width,
                    residency: core::slice::from_raw_parts(
                        self.residency.add(step as usize * self.experts as usize),
                        self.experts as usize,
                    ),
                    offsets: core::slice::from_raw_parts(
                        self.cache_offsets,
                        self.cache_slots as usize,
                    ),
                    cache_base: self.cache_base,
                    pointers: core::slice::from_raw_parts_mut(self.ptr, self.cap as usize),
                    starts: core::slice::from_raw_parts_mut(self.start, self.cap as usize + 1),
                    destinations: core::slice::from_raw_parts_mut(self.dst, self.cap as usize),
                    tokens: core::slice::from_raw_parts_mut(self.tok, self.cap as usize),
                    missing_output: core::slice::from_raw_parts_mut(self.ymiss, n * self.width),
                },
                &mut misses,
            )
        }?;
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
        if tail != 0 && self.tail_eligible && missed != 0 {
            let top_k = self.top_k as usize;
            let mut kept = 0usize;
            for k in 0..missed {
                let expert = misses[k] as i32;
                if routes_only_at_tail(id, n, top_k, expert, tail) {
                    for i in (0..n).filter(|&i| id(i) == expert) {
                        unsafe {
                            core::ptr::write_bytes(self.ymiss.add(i * self.width), 0, self.width)
                        };
                    }
                    fills.tail_skipped.fetch_add(1, Ordering::Relaxed);
                } else {
                    misses[kept] = misses[k];
                    kept += 1;
                }
            }
            missed = kept;
        }
        if step == 0 {
            fills.gpu_shared.store(0, Ordering::Relaxed);
        }
        // The share over PCIe (Strata's `expert_pool_dispatch_multi`): of the
        // layer's `missed` Experts, the last `(missed x pcie_num) >> 8` in
        // routing order whose blob the pool already holds in a chunk the GPU
        // maps, at most the plan's staging slots, run on the GPU as the
        // plan's second group list (`ptr2`, `start2`, `counts[2]`), each
        // `ptr2` its pool slot's GPU address, which the window reads after
        // `flagB` (`pcie_mode` 1 in place, 2 staged by its own copy kernel).
        // Strata takes only pinned blobs, so a miss that needs a read stays
        // the CPU's and nothing waits for the disk before the plan. The
        // misses are reordered with the PCIe share first: the step's one fill
        // request claims those slots before any read it makes picks a victim.
        // A slot is not reused before the next step's fill, which the GPU's
        // next doorbell precedes.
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
                    cache_base: self.cache_base,
                    cache_offsets: core::slice::from_raw_parts(
                        self.cache_offsets,
                        self.cache_slots as usize,
                    ),
                    routes: &|expert| {
                        (0..n).any(|i| self.ids.add(i).read_volatile() == expert as i32)
                    },
                },
                |expert| self.pool_gpu(step, expert),
                |q, expert, blob, into| {
                    self.pcie_group(q, &mut entries, n, expert, blob, into);
                    Ok(())
                },
            )
        }?;
        if fetches != 0 {
            fills
                .gpu_shared
                .fetch_add(fetches as u32, Ordering::Relaxed);
        }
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
        self.mark(step, 2, cpu);
        let planned = super::runtime::now_ns();
        fills
            .spent_plan
            .fetch_add(planned.saturating_sub(started), Ordering::Relaxed);
        if cpu + fetches != 0 {
            if fills.chunks[0].load(Ordering::Acquire) == 0 {
                return Err(Error::Engine);
            }
            // One request: the PCIe share's claims, then the CPU's reads.
            self.fill(step, &misses[..fetches + cpu])?;
            // The CPU's share is the request's tail: its entries and slots
            // move to the board's head, where `share` and `compute` read them.
            if fetches != 0 {
                for k in 0..cpu {
                    misses[k] = misses[fetches + k];
                    let expert = fills.entries[fetches + k].load(Ordering::Relaxed);
                    fills.entries[k].store(expert, Ordering::Relaxed);
                    let slot = fills.slots[fetches + k].load(Ordering::Acquire);
                    fills.slots[k].store(slot, Ordering::Release);
                }
            }
        }
        if cpu != 0 {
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
            let spent = super::runtime::now_ns().saturating_sub(filled);
            fills.spent_compute.fetch_add(spent, Ordering::Relaxed);
            fills.pool_ns.fetch_add(spent, Ordering::Relaxed);
            fills.pool_jobs.fetch_add(cpu as u64, Ordering::Relaxed);
            if fills.bad_y.load(Ordering::Relaxed) == 0
                && (0..n * self.width)
                    .any(|i| !unsafe { self.ymiss.add(i).read_volatile() }.is_finite())
            {
                fills.bad_y.store(step + 1, Ordering::Relaxed);
            }
        }
        // Layer 0's release lets layer 1 copy the `ple` port: its rows first.
        if step == 0 {
            self.mark(step, 6, 0);
            let fills = unsafe { &*self.fills };
            let want = fills.ple_round.load(Ordering::Acquire);
            while fills.ple_quiet.load(Ordering::Acquire) != want {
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

/// Whether every row routes `expert` at rank `tail` or lower: a rank is the
/// position in a row's `top_k` IDs, in the router's order (largest weight
/// first), as Strata ranks them (`i % k`).
fn routes_only_at_tail(
    ids: impl Fn(usize) -> i32,
    n: usize,
    top_k: usize,
    expert: i32,
    tail: usize,
) -> bool {
    (0..n)
        .filter(|&i| ids(i) == expert)
        .all(|i| i % top_k >= tail)
}

#[cfg(test)]
mod tail_tests {
    use super::routes_only_at_tail;

    #[test]
    fn an_expert_every_row_ranks_low_is_a_tail() {
        // Two rows of top-10: Expert 50 at rank 8 then rank 7.
        let ids = [
            1, 2, 3, 4, 5, 6, 7, 8, 50, 9, 11, 12, 13, 14, 15, 16, 17, 50, 18, 19,
        ];
        assert!(routes_only_at_tail(|i| ids[i], 20, 10, 50, 7));
        assert!(
            !routes_only_at_tail(|i| ids[i], 20, 10, 50, 8),
            "rank 7 is above rank 8's line"
        );
    }

    #[test]
    fn one_row_ranking_it_high_keeps_it() {
        let ids = [
            1, 2, 3, 4, 5, 6, 7, 8, 50, 9, 50, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        ];
        assert!(!routes_only_at_tail(|i| ids[i], 20, 10, 50, 7));
    }
}

/// The adaptive tier's swap table (`policy::SwapTable`): the placement
/// policy reads the residency table and the pool and writes `pending`; the
/// walk fetches a pending swap's Expert into its slot (`dst2`) and
/// `land_swaps` lands it.
impl modelos_core::engine::policy::SwapTable for Filler {
    fn geometry(&self) -> (u32, u32) {
        if self.fills.residency_at.load(Ordering::Relaxed) == 0 {
            return (0, 0);
        }
        let g = self.fills.geometry.load(Ordering::Relaxed);
        ((g >> 32) as u32, g as u32)
    }
    #[allow(clippy::mut_from_ref)]
    fn usage(&self) -> Option<&mut [f32]> {
        self.tier.usage()
    }
    fn resident(&self, layer: u32, expert: u32) -> bool {
        let filled = self.fills.cache_filled.load(Ordering::Relaxed);
        self.residency(layer, expert)
            .is_some_and(|slot| slot < filled)
    }
    fn at_hand(&self, layer: u32, expert: u32) -> bool {
        // A swap fetches from the pool in place, so only a kept blob, as the
        // walk's `pool_gpu`.
        self.tier.slot_of(layer, expert).is_some_and(|slot| {
            self.tier.kept(slot)
                && self
                    .fills
                    .gpu_chunks
                    .get(slot as usize / POOL_CHUNK)
                    .is_some_and(|c| c.load(Ordering::Acquire) != 0)
        })
    }
    fn entry(&self, i: usize) -> Option<(modelos_core::engine::policy::adapt::Swap, u32)> {
        let p = Pending::unpack(self.fills.pending.get(i)?.load(Ordering::Acquire))?;
        let swap = modelos_core::engine::policy::adapt::Swap {
            gain: 0.0,
            layer: p.layer,
            incoming: p.incoming,
            outgoing: p.outgoing,
        };
        Some((swap, self.fills.pending_round[i].load(Ordering::Relaxed)))
    }
    fn clear(&self, i: usize) {
        if let Some(entry) = self.fills.pending.get(i) {
            entry.store(0, Ordering::Release);
        }
    }
    fn write(&self, i: usize, swap: modelos_core::engine::policy::adapt::Swap, round: u32) -> bool {
        let (Some(entry), Some(slot)) = (
            self.fills.pending.get(i),
            self.residency(swap.layer, swap.outgoing),
        ) else {
            return false;
        };
        let p = Pending {
            layer: swap.layer,
            incoming: swap.incoming,
            outgoing: swap.outgoing,
            slot,
            landed: false,
        };
        self.fills.pending_round[i].store(round, Ordering::Relaxed);
        entry.store(p.pack(), Ordering::Release);
        true
    }
}

#[cfg(test)]
mod swap_tests {
    use super::*;

    // F2's counter and table, host-side: the probe marks a swap landed, and
    // the round that fetched it lands it into the residency table the walk
    // reads. `swapped` rising is what F2's GPU check reads.
    #[test]
    fn a_landed_swap_moves_the_expert_and_a_decode_round_counts_a_window() {
        let filler = Filler::new();
        let f = &filler.fills;
        let mut table = [7i32; 4];
        f.residency_at
            .store(table.as_mut_ptr() as u64, Ordering::Relaxed);
        f.geometry
            .store(u64::from(2u32) << 32 | u64::from(2u32), Ordering::Relaxed);
        let p = Pending {
            layer: 1,
            incoming: 1,
            outgoing: 0,
            slot: 3,
            landed: true,
        };
        f.pending[0].store(p.pack(), Ordering::Release);
        assert_eq!(filler.swapped(), 0);
        assert_eq!(filler.land_swaps(true), 1);
        // Layer-major: layer 1 starts at index 2 (2 Experts a layer).
        assert_eq!(table, [7, 7, -1, 3], "layer 1's Experts 0 and 1");
        assert_eq!(filler.land_swaps(true), 0, "a swap lands once");
        assert_eq!(filler.swapped(), 1);
        assert_eq!(filler.decode_windows(), 2, "both rounds were decode");
        // A swap whose blob no round fetched yet is left for the round that
        // does, and counts nothing.
        f.pending[0].store(Pending { landed: false, ..p }.pack(), Ordering::Release);
        assert_eq!(filler.land_swaps(true), 0);
        assert_eq!(filler.swapped(), 1);
        // A prompt round counts no window: the tier chooses between decode
        // windows only (Strata's `decode_windows`).
        assert_eq!(filler.land_swaps(false), 0);
        assert_eq!(filler.decode_windows(), 3);
    }
}
#[cfg(test)]
mod pending_tests {
    use super::Pending;

    #[test]
    fn a_pending_swap_packs_and_unpacks() {
        let p = Pending {
            layer: 47,
            incoming: 511,
            outgoing: 3,
            slot: 9_999,
            landed: false,
        };
        assert_eq!(Pending::unpack(p.pack()), Some(p));
        let landed = Pending { landed: true, ..p };
        assert_eq!(Pending::unpack(landed.pack()), Some(landed));
        assert_eq!(Pending::unpack(0), None);
    }
}

#[cfg(test)]
mod prompt_fill_tests {
    use super::*;
    #[test]
    fn source_channel_distinguishes_pending_stale_failed_and_empty_requests() {
        let filler = Filler::new();
        let f = &filler.fills;
        let ids = core::array::from_fn::<_, MAX_MISSES, _>(|i| i as u32);
        let first = f.begin(47, &ids).unwrap();
        assert_eq!(first.count, 512);
        assert_eq!(f.entries[511].load(Ordering::Relaxed), 511);
        assert_eq!(f.complete(first), Ok(false));
        assert_eq!(f.begin(47, &ids), Err(Error::State));
        filler.prompt.set(Some(first));
        assert_eq!(filler.prompt_ready(first), Ok(false));
        assert_eq!(unsafe { filler.end_prompt(first) }, Err(Error::State));
        // Emulate the existing disk reader's successful completion, not
        // any GPU/CPU computation or source payload.
        f.filled.store(first.generation, Ordering::Release);
        assert_eq!(filler.prompt_ready(first), Ok(true));
        unsafe { filler.end_prompt(first) }.unwrap();
        assert_eq!(filler.prompt_ready(first), Err(Error::State));
        let next = f.begin(47, &ids).unwrap();
        assert_ne!(first.generation, next.generation);
        assert_eq!(f.complete(first), Err(Error::State));
        f.failed.store(1, Ordering::Relaxed);
        f.filled.store(next.generation, Ordering::Release);
        filler.prompt.set(Some(next));
        assert_eq!(filler.prompt_ready(next), Err(Error::Engine));
        unsafe { filler.end_prompt(next) }.unwrap();
        assert_eq!(f.begin(47, &[]), Err(Error::Engine));
        // The owner clears failure only after the remaining disk lanes drain.
        f.failed.store(0, Ordering::Relaxed);
        let empty = f.begin(47, &[]).unwrap();
        assert_eq!(f.complete(empty), Ok(true));
        assert_eq!(f.failed.load(Ordering::Relaxed), 0);
        assert_eq!(f.begin(0, &[0; MAX_MISSES + 1]), Err(Error::Capacity));
        f.requested.store(u32::MAX, Ordering::Relaxed);
        f.filled.store(u32::MAX, Ordering::Relaxed);
        assert_eq!(f.begin(0, &[]).unwrap().generation, 1);
    }
}

#[cfg(test)]
mod test_sources;

#[cfg(all(test, not(feature = "kernel")))]
mod seed_tests;
