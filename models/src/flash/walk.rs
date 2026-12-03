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
//! the pool through the OS source owner, on every free lane of the
//! weight reader, and the walk waits for them before it computes.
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
    engine::CpuKernels,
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
/// Helper cores beside the walk's own: every other online AP, up to this.
pub(crate) const MAX_HELPERS: usize = 15;
/// What a weight read in flight is for, as its tag comes back from the reader.
const PLE_LANES: usize = modelos_core::disk::weights::LANES;
// One row plus a sector on either side, rounded to a sector boundary.
const PLE_STRIDE: usize = 1536;
const TAG_PLE: u32 = 1;
/// Distinct Experts a Flash prompt layer can miss. Window lists still
/// contain only their own routed pairs (`plan.cap`).
pub(crate) const MAX_MISSES: usize = modelos_core::model::experts::source::MAX_MISSES;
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
    /// The CPU share's board: the fence (bits 32 up), its entry count
    /// (bits 16 to 31) and the next entry to take (bits 0 to 15), the step,
    /// entries of that fence, how many are computed,
    /// and whether one failed. The walk sets it per step; it and its helpers
    /// take entries from it.
    board: AtomicU64,
    board_step: AtomicU32,
    board_done: AtomicU32,
    board_error: AtomicU32,
    /// The last step the walk ran, as `(round << 16) | (step + 1)`, and
    /// nonzero once a walk failed: the helpers' signals to stop.
    walked: AtomicU64,
    abort: AtomicU32,
    /// The owner's placement table and the Image's captured PCIe share.
    placement: Cell<modelos_core::engine::policy::abi::Placement>,
    pcie_image: AtomicU32,
    /// The CPU pool's wall time and the missed Experts it computed, since
    /// the Instance started (Strata's `ms_run` and `multi_misses`).
    pool_ns: AtomicU64,
    pool_jobs: AtomicU64,
    /// The adaptive tier (Strata's, `os/policy-default`): whether this round is
    /// a decode round (its routings count), the walk's residency table and
    /// cache geometry, the pending swaps and the round each was chosen in,
    /// and the decode windows so far.
    round_decode: AtomicU32,
    pub(crate) resident_view: Cell<Option<ResidentSources<'static>>>,
    pending: [AtomicU64; modelos_core::engine::policy::abi::SWAPS],
    pending_round: [AtomicU32; modelos_core::engine::policy::abi::SWAPS],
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
                board_done: AtomicU32::new(0),
                board_error: AtomicU32::new(0),
                walked: AtomicU64::new(0),
                abort: AtomicU32::new(0),
                placement: Cell::new(modelos_core::engine::policy::abi::Placement::NONE),
                pcie_image: AtomicU32::new(0),
                pool_ns: AtomicU64::new(0),
                pool_jobs: AtomicU64::new(0),
                round_decode: AtomicU32::new(0),
                resident_view: Cell::new(None),
                pending: [const { AtomicU64::new(0) }; modelos_core::engine::policy::abi::SWAPS],
                pending_round: [const { AtomicU32::new(0) };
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
    /// Keep the selected metadata and destination pinned through the Step's
    /// drainage, including failure and cancellation.
    unsafe fn start_ple(&self, rows: *const u32, count: usize, out: *mut f32) -> Result<()> {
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
    /// # Safety
    /// Serialized owner, after workers and accepted disk writes drained.
    pub(crate) unsafe fn release_reader(&self) -> Result<Option<WeightReader>> {
        if self.fills.source.busy() { return Err(Error::State); }
        MemoryRegion::retire_slot(&mut *self.ple_raw.get())?;
        self.fills.source.release_reader()
    }
    pub(crate) unsafe fn adopt(&self, model: &super::Model<'_>, reader: WeightReader,
        resident: &[u32], ram_keep: u16) -> core::result::Result<(), WeightReader> {
        let Ok(sizing) = model.pool_sizing() else { return Err(reader); };
        if let Ok(Some(ple)) = model.sources().find(&model.experts().ple_key()) {
            self.ple_base.set(ple.logical);
        }
        if self.ple_base.get() != 0 && (*self.ple_raw.get()).is_none() {
            let Ok(raw) = MemoryRegion::allocate(0, (PLE_LANES * PLE_STRIDE) as u64, 512) else { return Err(reader); };
            *self.ple_raw.get() = Some(raw);
        }
        self.fills.source.adopt(reader, sizing, ram_keep,
            |ranked| model.experts().profile_complement(resident, ranked).map(|n| n as usize))
    }
    /// Start reading a round's PLE rows into `out`. The round's walk (or
    /// prompt worker) waits for them at layer 0, before its release lets
    /// layer 1 read the `ple` port.
    /// # Safety
    /// Exclusive owner after prior readers drain. `out` holds rows.len() *
    /// HEAD_DIM floats. Keep rows and out pinned/exclusive until this same
    /// Step drains, including cancel/error. Retain this Filler too.
    pub unsafe fn start_prompt_inputs(
        &self,
        rows: &[u32],
        out: *mut f32,
    ) -> Result<()> {
        self.fills.source.start()?;
        self.start_ple(rows.as_ptr(), rows.len(), out)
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
    /// The selected Program's PCIe share, read without changing worker state.
    pub(crate) fn pcie_share(&self, alone: bool, pcie: bool) -> u32 {
        let table = self.fills.placement.get();
        if !pcie { return 0; }
        table.share().or_else(|| if alone { table.automatic() } else { None })
            .map_or_else(|| self.pcie_image(), u32::from).min(256)
    }
    /// Read the Instance's placement table: the RAM tier's eviction order
    /// and the `probe` Join's share over PCIe (the table's fixed one, and
    /// the placement policy's for one-Request windows). The GPU reads a blob in
    /// place at about 19 GB/s against the CPU workers' 53 (4 of 8 made the
    /// GPU window 110 to 123 ms a round, `graph-native-route-co19`; 1 of 8 a
    /// warm first token 2.32 s against 2.09, `co22`). The published policy
    /// now chooses the share from the measured link and CPU pool costs.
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
        for entry in f.pending.iter() {
            if let Some(p) = Pending::unpack(entry.load(Ordering::Acquire)).filter(|p| p.landed) {
                let replace = |expert, slot: i32| unsafe {
                    let previous = view.replace(p.layer, expert, slot);
                    let present = |slot: i32| view.filled(slot);
                    self.resident.set(self.resident.get() - u32::from(present(previous)) + u32::from(present(slot)));
                    modelos_core::engine::policy::abi::Join::set_fact(&mut *self.resident_sources.get(), p.layer, expert, present(slot));
                };
                replace(p.outgoing, -1);
                replace(p.incoming, p.slot as i32);
                entry.store(0, Ordering::Release);
                landed += 1;
            }
        }
        if decode {
            f.windows.fetch_add(1, Ordering::Relaxed);
        }
        landed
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
        let out = core::slice::from_raw_parts_mut(
            self.ple_out.get().add(at * ple::HEAD_DIM),
            ple::HEAD_DIM,
        );
        ple::dequant(core::slice::from_raw_parts(
            (*self.ple_raw.get()).as_ref().unwrap().pointer().add(lane * PLE_STRIDE + 512), ple::ROW_BYTES as usize), out);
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
        while self.ple_next.get() < self.ple_count.get() && reader.free() {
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
    /// The routed tokens' MoE inputs, gathered into consecutive rows.
    pub(super) input: [f32; MAX_ROWS * 4096],
    pub(super) activation: [u8; MAX_ROWS * 4096],
    pub(super) quantized: [u8; MAX_ROWS * 8192],
    pub(super) hidden: [f32; MAX_ROWS * 1024],
    pub(super) output: [f32; MAX_ROWS * 4096],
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
    flag_a: *const AtomicU32,
    flag_b: *const AtomicU32,
    x: *const f32,
    ymiss: *mut f32,
    top_k: u32,
    experts: u32,
    layers: u32,
    cap: u32,

    /// The hidden width (`x` and `ymiss` rows) and the Experts' inner width.
    width: usize,
    #[cfg(all(feature = "kernel", target_os = "none"))]
    formats: [Option<(modelos_core::engine::cpu::Format, modelos_core::engine::cpu::Layout)>; MAX_LAYERS],
    fills: *const Fills,
    /// The RAM tier, read for the blobs it already holds (`slot_of`).
    tier: *const modelos_core::memory::tier::RamTier,
    scratch: *mut Scratch,
    /// Helpers that compute the CPU share beside this walk (0: it computes
    /// every missed Expert itself).
    helpers: u32,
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
        #[cfg(all(feature = "kernel", target_os = "none"))]
        if !modelos_core::engine::cpu::available() { return Err(Error::Engine); }
        #[cfg(all(feature = "kernel", target_os = "none"))]
        let mut formats = [None; MAX_LAYERS];
        let (mut width, mut inner) = (0usize, 0usize);
        for layer in 0..residency.layers {
            let f = model.experts().format(layer).map_err(|_| Error::Invalid)?;
            (width, inner) = (f.n as usize, f.ff as usize);
            #[cfg(all(feature = "kernel", target_os = "none"))]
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
        let view = |va: u64, bytes: u64| super::runtime::host_view(model, mappings, va, bytes);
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

            width,
            #[cfg(all(feature = "kernel", target_os = "none"))]
            formats,
            fills: &filler.fills,
            tier: &filler.fills.source.tier,
            scratch,
            helpers: 0,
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
    fn pool_gpu(&self, layer: u32, expert: u32) -> Option<u64> {
        unsafe { &*self.tier }.kept_gpu(layer, expert).map(|gpu| gpu.0)
    }
    /// One PCIe group of the plan's second list: `expert`'s rows, its blob
    /// at `blob`, staged into `into` (0: the staging ring). Its rows are the
    /// GPU's, zeroed in `ymiss` as a hit's.
    fn pcie_group(
        &self,
        q: usize,
        entries: &mut usize,
        expert: u32,
        blob: u64,
        into: u64,
    ) {
        unsafe {
            self.ptr2.add(q).write_volatile(blob);
            self.dst2.add(q).write_volatile(into);
            self.start2.add(q).write_volatile(*entries as i32);
            for (token, i) in self.window().rows(expert as usize) {
                self.dst.add(*entries).write_volatile(i as i32);
                self.tok.add(*entries).write_volatile(token as i32);
                core::ptr::write_bytes(self.ymiss.add(i * self.width), 0, self.width);
                *entries += 1;
            }
        }
    }
    /// A helper's walk: the same views, its own scratch.
    pub(crate) fn helper(&self, scratch: *mut Scratch) -> Self {
        Self { scratch, helpers: 0, ..*self }
    }
    /// How many helpers take the CPU share with this walk.
    pub(crate) fn set_helpers(&mut self, helpers: u32) {
        self.helpers = helpers;
    }
    /// Put a step's missed Experts on the board, take entries with the
    /// helpers until none are left, and wait until every one is computed.
    fn share(&self, step: u32, count: usize) -> Result<()> {
        let fills = unsafe { &*self.fills };
        fills.board_step.store(step, Ordering::Relaxed);
        fills.board_done.store(0, Ordering::Relaxed);
        fills.board_error.store(0, Ordering::Relaxed);
        // The count is in the board word with the fence, so an entry is
        // taken only while its own fence is open. With the count in a
        // field of its own, a helper that found the last fence fully
        // taken could read this one's larger count before the fence
        // moved, take one past the old end, compute it over a mix of the two
        // steps and count it as done for this one: rows of `ymiss` changed
        // after they were written and the walk raised `flag` while a helper
        // was still writing (`late` 18 and 23 in graph-native-route-co11
        // and co12; picks differing at 1 to 3 of 256 positions a boot).
        let fence = (fills.board.load(Ordering::Relaxed) >> 32) + 1;
        fills
            .board
            .store(fence << 32 | (count as u64) << 16, Ordering::Release);
        self.take(fence);
        while fills.board_done.load(Ordering::Acquire) < count as u32 {
            core::hint::spin_loop();
        }
        if fills.board_error.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        Ok(())
    }
    /// Take and compute the board's entries of `fence` until none are
    /// left. An entry is taken by moving the board's cursor past it, so the
    /// step, rows and slots read before the move are that fence's.
    fn take(&self, fence: u64) {
        let fills = unsafe { &*self.fills };
        loop {
            let cursor = fills.board.load(Ordering::Acquire);
            if cursor >> 32 != fence {
                return;
            }
            let step = fills.board_step.load(Ordering::Relaxed);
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
            let expert = fills.source.entries[entry as usize].load(Ordering::Relaxed) as i32;
            let slot = fills.source.slots[entry as usize].load(Ordering::Relaxed) as usize;
            self.mark(step, 4, entry as usize);
            if self.compute(step, slot, expert, self.window()).is_err() {
                fills.board_error.store(1, Ordering::Release);
            }
            fills.board_done.fetch_add(1, Ordering::AcqRel);
        }
    }
    /// The captured walk asks for its missed blobs in one request, which
    /// the owner's pass reads on every free lane of the weight reader
    /// (`modelos_core::model::experts::source`), then waits until no read of it is left (a
    /// failed read can leave other lanes writing).
    pub(crate) fn fill(&mut self, step: u32, misses: &[u32]) -> Result<()> {
        let fills = unsafe { &*self.fills };
        self.mark(step, 3, misses.len());
        fills.source.begin(step, misses).and_then(|request| fills.source.wait_quiet(request))
    }

    /// Expert `expert` (pool slot `slot`) for every pair that routes to it,
    /// through the layer's CPU half (`cpu_layer::gathered`).
    #[cfg(all(feature = "kernel", target_os = "none"))]
    fn compute(&self, step: u32, slot: usize, expert: i32, rows: Share) -> Result<()> {
        let (format, layout) = self.formats[step as usize].unwrap();
        let blob = unsafe {
            let blob = (*self.tier)
                .slot_address(slot as u32)
                .ok_or(Error::Invalid)?;
            core::slice::from_raw_parts(blob, layout.blob_bytes)
        };
        unsafe { super::cpu_layer::gathered(
            format, layout, blob, rows.rows(expert as usize),
            rows.x, rows.ymiss, &mut *self.scratch,
        ) }
    }
    /// The production CPU kernels link into the kernel image only.
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    fn compute(&self, _step: u32, _slot: usize, _expert: i32, _rows: Share) -> Result<()> {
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
        let result = if kernel == PROMPT {
            let core::task::Poll::Ready(result) = self.prompt_round(args) else {
                return core::task::Poll::Pending;
            };
            result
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
            modelos_core::log::note(b"ROLE_FLASH_WALK_ERROR progress=", &[(b"", u64::from(at)), (b" code=", e as u64)]);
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
        match unsafe { &*self.fills }.poll_ple() {
            Poll::Ready(Ok(())) => {}
            other => return other,
        }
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
        if unsafe { &*self.seq }.load(Ordering::Acquire) < k + 1 {
            return Poll::Pending;
        }
        if let Err(error) = self.walk_step(round | u64::from(k), rows) {
            return Poll::Ready(Err(error));
        }
        fills
            .walked
            .fetch_max(round | u64::from(k + 1), Ordering::Release);
        fence(Ordering::SeqCst);
        unsafe { &*self.flag }.store(k + 1, Ordering::Release);
        if k + 1 == steps {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }
    /// A prompt chunk's worker (`PROMPT`): each layer once its doorbell
    /// (`seq`) reached it, then its `flag`, as `walk_round` steps a window.
    fn prompt_round(&mut self, args: u64) -> core::task::Poll<Result<()>> {
        use core::task::Poll;
        // Safety: the owner keeps the body in its charged scratch, unchanged
        // but for the worker's own cells, until this Op's completion drains.
        match unsafe { &*self.fills }.poll_ple() {
            Poll::Ready(Ok(())) => {}
            other => return other,
        }
        let body = unsafe { &*(args as *const super::runtime::PromptBody<'_>) };
        let (k, layers) = body.progress();
        if k >= layers {
            return Poll::Ready(Ok(()));
        }
        if unsafe { &*self.seq }.load(Ordering::Acquire) < k + 1 {
            return Poll::Pending;
        }
        self.mark(k, 1, 0);
        if let Err(error) = unsafe { body.step(self, k) } {
            return Poll::Ready(Err(error));
        }
        body.advance(k + 1);
        fence(Ordering::SeqCst);
        unsafe { &*self.flag }.store(k + 1, Ordering::Release);
        if k + 1 == layers {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }
    /// Raise a prompt layer's `flag_a`: its groups' run is recorded.
    pub(crate) fn prompt_groups_ready(&self, layer: u32) {
        fence(Ordering::SeqCst);
        unsafe { (*self.flag_a).store(layer + 1, Ordering::Release) };
    }
    /// How many of `experts`, in order, the pool can hold at once.
    pub(crate) fn claimable(&self, layer: u32, experts: &[u32]) -> Result<usize> {
        unsafe { (*self.tier).claimable_prefix(layer, experts) }
    }
    /// The GPU address of the k-th blob of the last request.
    pub(crate) fn filled_gpu(&self, layer: u32, k: usize) -> Result<u64> {
        let fills = unsafe { &*self.fills };
        let expert = fills.source.entries[k].load(Ordering::Relaxed);
        self.pool_gpu(layer, expert).ok_or(Error::State)
    }
    /// The k-th Expert of the last request for every prompt pair that
    /// routes to it.
    pub(crate) fn prompt_compute(&self, layer: u32, k: usize, rows: Share) -> Result<()> {
        let fills = unsafe { &*self.fills };
        let expert = fills.source.entries[k].load(Ordering::Relaxed);
        let slot = fills.source.slots[k].load(Ordering::Acquire) as usize;
        self.mark(layer, 4, k);
        self.compute(layer, slot, expert as i32, rows)
    }
    fn walk_step(&mut self, args: u64, rows: Rows) -> Result<()> {
        // `args` is `(round << 16) | step`.
        let step = (args & 0xffff) as u32;
        self.mark(step, 1, 0);
        let tokens = rows.count as usize;
        let n = rows.count.checked_mul(self.top_k).ok_or(Error::Capacity)?;
        if n > self.cap || tokens > MAX_ROWS {
            return Err(Error::Capacity);
        }
        let n = n as usize;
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
        drop(tables);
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
                } else {
                    misses[kept] = misses[k];
                    kept += 1;
                }
            }
            missed = kept;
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
                    resident: self.resident_view,
                    routes: &|expert| {
                        (0..n).any(|i| self.ids.add(i).read_volatile() == expert as i32)
                    },
                },
                |expert| self.pool_gpu(step, expert),
                |q, expert, blob, into| {
                    self.pcie_group(q, &mut entries, expert, blob, into);
                    Ok(())
                },
            )
        }?;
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
        if cpu + fetches != 0 {
            // One request: the PCIe share's claims, then the CPU's reads.
            self.fill(step, &misses[..fetches + cpu])?;
            // The CPU's share is the request's tail: its entries and slots
            // move to the board's head, where `share` and `compute` read them.
            if fetches != 0 {
                for k in 0..cpu {
                    misses[k] = misses[fetches + k];
                    let expert = fills.source.entries[fetches + k].load(Ordering::Relaxed);
                    fills.source.entries[k].store(expert, Ordering::Relaxed);
                    let slot = fills.source.slots[fetches + k].load(Ordering::Acquire);
                    fills.source.slots[k].store(slot, Ordering::Release);
                }
            }
        }
        if cpu != 0 {
            let filled = super::runtime::now_ns();
            if self.helpers > 0 && cpu > 1 {
                self.share(step, cpu)?;
            } else {
                for (k, &expert) in misses[..cpu].iter().enumerate() {
                    self.mark(step, 4, k);
                    let slot = fills.source.slots[k].load(Ordering::Acquire) as usize;
                    self.compute(step, slot, expert as i32, self.window())?;
                }
            }
            let spent = super::runtime::now_ns().saturating_sub(filled);
            fills.pool_ns.fetch_add(spent, Ordering::Relaxed);
            fills.pool_jobs.fetch_add(cpu as u64, Ordering::Relaxed);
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

impl Filler {
    /// Pending adaptive destinations in retained policy order, before a Step.
    pub(crate) fn join_priority(&self, out: &mut [modelos_core::engine::policy::abi::Swap]) -> usize {
        let mut count = 0;
        for entry in &self.fills.pending {
            if let Some(p) = Pending::unpack(entry.load(Ordering::Acquire)).filter(|p| !p.landed) {
                out[count] = modelos_core::engine::policy::abi::Swap {
                    layer: p.layer, incoming: p.incoming, outgoing: p.outgoing, gain: 0.0,
                };
                count += 1;
            }
        }
        count
    }
    pub(super) fn sources(&self) -> (&[u8; modelos_core::engine::policy::abi::JOIN_BITS], &[u8; modelos_core::engine::policy::abi::JOIN_BITS]) {
        (unsafe { &*self.resident_sources.get() }, self.fills.source.tier.sources())
    }
    pub(super) fn read_swaps(&self, out: &mut modelos_core::engine::policy::abi::Swaps) -> bool {
        let Some(view) = self.fills.resident_view.get() else { return false; };
        let (layers, experts) = view.geometry();
        out.layers = layers;
        out.experts = experts;
        let count = layers.min(64) as usize * experts.min(512) as usize;
        if let Some(usage) = self.fills.source.tier.usage() {
            let n = usage.len().min(count);
            out.usage[..n].copy_from_slice(&usage[..n]);
        }
        for (i, entry) in self.fills.pending.iter().enumerate() {
            match Pending::unpack(entry.load(Ordering::Acquire)) {
                Some(p) => {
                    out.entries[i] = modelos_core::engine::policy::abi::Swap {
                        gain: 0.0, layer: p.layer, incoming: p.incoming, outgoing: p.outgoing,
                    };
                    out.rounds[i] = self.fills.pending_round[i].load(Ordering::Relaxed);
                }
                None => {
                    out.entries[i] = modelos_core::engine::policy::abi::Swap::default();
                    out.rounds[i] = 0;
                }
            }
        }
        true
    }
    pub(super) fn write_swaps(&self, swaps: &modelos_core::engine::policy::abi::Swaps) {
        for (i, entry) in self.fills.pending.iter().enumerate() {
            let held = Pending::unpack(entry.load(Ordering::Acquire));
            if swaps.rounds[i] == 0 { entry.store(0, Ordering::Release); continue; }
            let next = swaps.entries[i];
            if next.gain == 0.0 && held.is_some_and(|p|
                (p.layer, p.incoming, p.outgoing) == (next.layer, next.incoming, next.outgoing)) {
                continue;
            }
            entry.store(0, Ordering::Release);
            let Some(slot) = self.fills.resident_view.get().and_then(|view| view.slot(next.layer, next.outgoing)) else { continue; };
            self.fills.pending_round[i].store(swaps.rounds[i], Ordering::Relaxed);
            entry.store(Pending {
                layer: next.layer, incoming: next.incoming, outgoing: next.outgoing, slot, landed: false,
            }.pack(), Ordering::Release);
        }
        if self.fills.resident_view.get().is_some_and(|view| view.geometry() == (swaps.layers, swaps.experts)) {
            if let Some(usage) = self.fills.source.tier.usage() {
                let n = usage.len().min(swaps.layers.min(64) as usize * swaps.experts.min(512) as usize);
                usage[..n].copy_from_slice(&swaps.usage[..n]);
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
