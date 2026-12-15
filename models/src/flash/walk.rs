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
/// layer's flags. `args` names the body; rows carries layer and token counts.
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
/// Amortize AP dispatch over at most 64 CPU rows, then service shared rings.
const MAX_BATCHES: usize = 8;
/// The most layers a walk plans.
pub(crate) const MAX_LAYERS: usize = 64;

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
    pub(super) placement: Cell<modelos_core::engine::policy::abi::Placement>,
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
    pub(super) windows: AtomicU32,
    /// The placement table's route tail skip rank (0: off) and this round's
    /// rank (the table's in a decode window of one Request, else 0).
    round_tail: AtomicU32,
    /// Where the walk is (`step << 16 | phase << 8 | slot`) on failure.
    pub(crate) progress: AtomicU32,
    /// The round's PLE rows: staged (`ple_round`) and fenced (`ple_quiet`).
    /// Layer 0's final release lets layer 1 read the completed `ple` port.
    ple_round: AtomicU32,
    ple_quiet: AtomicU32,
}

impl Fills {
    /// Publish one source batch and its helper board before waiting for COPY.
    /// The preceding batch's readers and source writers have drained.
    pub(crate) fn begin_dispatch(&self, step: u32, experts: &[u32], rows: Share) -> Result<(usize, u32, u64)> {
        // Close old claims before replacing the source entries or row view.
        let fence = (self.board.load(Ordering::Relaxed) >> 32) + 1;
        self.board.store(fence << 32 | u64::from(u32::MAX), Ordering::Release);
        let (n, request) = self.source.begin(step, experts)?;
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
    /// Claim a bounded burst of original eight-row batches per AP turn. Retain the
    /// source cursor across turns so a long Expert does not rescan pending keys.
    pub(crate) fn take(&self, fence: u64, from: usize, mut compute: impl FnMut(u32, usize, i32, Share, Rows) -> Result<()>) -> usize {
        use modelos_core::model::experts::source::READING;
        let cursor = self.board.load(Ordering::Acquire);
        if cursor >> 32 != fence || cursor as u32 >= self.board_jobs.load(Ordering::Relaxed) >> 1 { return from; }
        let entries = self.source.count.load(Ordering::Relaxed) as usize;
        let start = from.min(entries);
        let mask = if self.source.failed.load(Ordering::Acquire) == 0 { READING | 3 } else { READING };
        let mut batches = 0;
        // Resume the last source while it still has rows. Bound each burst
        // so other Instance rings and the cache/TLB rendezvous still run.
        for entry in (start..entries).chain(0..start) {
            loop {
                let value = self.source.ready[entry].load(Ordering::Acquire);
                if value & mask != 3 & mask { break; }
                let cursor = self.board.load(Ordering::Acquire);
                if cursor >> 32 != fence { return from; }
                if cursor as u32 >= self.board_jobs.load(Ordering::Relaxed) >> 1 { return from; }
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
                    if mask == READING || self.source.failed.load(Ordering::Acquire) != 0
                        || compute(step, slot, expert, rows, Rows { first, count }).is_err() {
                        self.board_jobs.fetch_or(1, Ordering::Release);
                    }
                }
                self.board_done.fetch_add(1, Ordering::AcqRel);
                batches += 1;
                if batches == MAX_BATCHES {
                    return if next & READING != 0 { entry + 1 } else { entry };
                }
                if next & READING != 0 { break; }
            }
        }
        from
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

pub struct Filler {
    pub(crate) fills: Fills,
    /// Current filled residency entries, maintained by the owner at slot writes.
    pub(crate) resident: Cell<u32>,
    resident_sources: UnsafeCell<[u8; modelos_core::engine::policy::abi::JOIN_BITS]>,
    /// The PLE table's logical offset on the weight source disk (0: none).
    ple_base: Cell<u64>,
    ple_dim: Cell<usize>,
    /// Borrowed sorted (row, output index) jobs; the Step retains their lifetime.
    ple_selected: Cell<&'static [[u32; 2]]>,
    /// Issued equal-row intervals, one per reader lane.
    ple_next: Cell<usize>,
    ple_pending: [Cell<Option<(usize, usize)>>; PLE_LANES],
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
                ple_round: AtomicU32::new(0),
                ple_quiet: AtomicU32::new(0),
            },
            resident: Cell::new(0),
            resident_sources: UnsafeCell::new([0; modelos_core::engine::policy::abi::JOIN_BITS]),
            ple_base: Cell::new(0),
            ple_dim: Cell::new(super::ple::HEAD_DIM),
            ple_selected: Cell::new(&[]),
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
        if let Some(ple) = model.sources().find(&model.experts().ple_key()) {
            self.ple_base.set(ple.logical);
            self.ple_dim.set(model.prompt().weights().ple().head_dim);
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
    /// Jobs are sorted by row, with distinct output indices within out.
    pub unsafe fn start_prompt_inputs(
        &self,
        rows: &[[u32; 2]],
        out: &mut [f32],
    ) -> Result<()> {
        self.fills.source.start()?;
        // The Step retains this sorted job list through all accepted reads.
        self.ple_selected.set(if self.ple_base.get() == 0 { &[] } else { core::mem::transmute(rows) });
        self.ple_out.set(out.as_mut_ptr());
        self.ple_next.set(0);
        let round = self
            .fills
            .ple_round
            .load(Ordering::Relaxed)
            .wrapping_add(1)
            .max(1);
        if self.ple_selected.get().is_empty() {
            self.fills.ple_quiet.store(round, Ordering::Release);
        }
        self.fills.ple_round.store(round, Ordering::Release);
        Ok(())
    }
    /// # Safety
    /// The Step drained. Rows whose reads are still in flight keep their
    /// destination; the caller retries once the reader is quiet.
    pub unsafe fn finish_prompt_inputs(&self) -> Result<()> {
        if self.fills.ple_quiet.load(Ordering::Acquire) != self.fills.ple_round.load(Ordering::Acquire)
            && self.fills.source.busy() {
            return Err(Error::State);
        }
        self.ple_selected.set(&[]);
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
    /// Decode one PLE completion from the shared OS reader.
    pub(crate) unsafe fn land_ple(&self, tag: u32) -> Result<()> {
        use super::ple;
        let lane = (tag >> 8) as usize;
        let (first, end) = self.ple_pending.get(lane).and_then(|pending| pending.take()).ok_or(Error::State)?;
        let jobs = &self.ple_selected.get()[first..end];
        let dim = self.ple_dim.get();
        let output = self.ple_out.get().add(jobs[0][1] as usize * dim);
        ple::dequant(
            (*self.ple_raw.get()).as_ref().unwrap().pointer().add(lane * PLE_STRIDE + 512),
            output,
            dim as i64,
        );
        for &[_, index] in &jobs[1..] {
            core::ptr::copy_nonoverlapping(output, self.ple_out.get().add(index as usize * dim), dim);
        }
        Ok(())
    }
    /// Issue PLE rows first on the original reader; only unsubmitted rows
    /// retain submission priority over Experts. Tags retain equal-row intervals
    /// until their out-of-order completions fill the original outputs.
    pub(crate) unsafe fn serve_ple(
        &self,
        reader: &mut impl modelos_core::memory::tier::resident::SlotReads,
    ) -> Result<bool> {
        use super::ple;
        let jobs = self.ple_selected.get();
        let row_bytes = ple::row_bytes(self.ple_dim.get());
        while self.ple_next.get() < jobs.len() {
            let Some(lane) = self.ple_pending.iter().position(|p| p.get().is_none()) else {
                break;
            };
            let at = self.ple_next.get();
            let row = jobs[at][0];
            let end = at + jobs[at..].iter().take_while(|job| job[0] == row).count();
            if !reader.read(
                FileRange {
                    offset: self.ple_base.get() + u64::from(row) * row_bytes,
                    bytes: row_bytes,
                },
                (*self.ple_raw.get()).as_ref().unwrap(), (lane * PLE_STRIDE + 512) as u64,
                TAG_PLE | ((lane as u32) << 8),
            )? {
                break;
            }
            self.ple_pending[lane].set(Some((at, end)));
            self.ple_next.set(end);
        }
        Ok(self.ple_next.get() < jobs.len())
    }
    /// Source failure is delivered by its original worker after all accepted
    /// writers drain; it is not a CPU-device transport failure.
    pub(crate) fn finish_ple_pass(&self, busy: bool) {
        let fills = &self.fills;
        if match fills.source.failed.load(Ordering::Acquire) {
            0 => self.ple_next.get() == self.ple_selected.get().len() && self.ple_pending.iter().all(|p| p.get().is_none()),
            _ => !busy,
        } {
            fills.ple_quiet.store(fills.ple_round.load(Ordering::Acquire), Ordering::Release);
        }
    }
}

/// The CPU kernels' per-token scratch for one Expert at a time. A Q2 down
/// projection quantizes its hidden row to 7,424 bytes (the production ABI's
/// `Q2_BYTES`; `graph-native-route-r34` refused layer 1 with 1 KiB a row), so
/// each quantized row has 8 KiB.
#[repr(C, align(64))]
pub(crate) struct Scratch {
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
    scratch: *mut Scratch,
    quantized: *mut u8,
    ready: &'a [AtomicU32],
    /// Whether the route tail skip may apply: some Expert is not in VRAM
    /// and fewer than 90% are (Strata's `STRATA_TAIL_SKIP_MAX_CACHED`
    /// line: with nearly every Expert cached the skip costs more draft
    /// acceptance than it saves).
    tail_eligible: bool,
    /// The plan's staging slots bound a layer's PCIe groups.
    staging_cap: usize,
    /// Source offset, batch size, request and uncounted CPU start across AP turns.
    pub(super) dispatch: Option<(usize, usize, u32, Option<u64>)>,
    cpu_count: usize,
    /// This AP's next source entry, retained across bounded arithmetic turns.
    source_cursor: usize,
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
        if cap as usize > MAX_MISSES || residency.layers > MAX_LAYERS as u32 {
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
                if layout.hidden_bytes > 8192 {
                    return Err(Error::Capacity);
                }
                formats[layer as usize] = Some((format, layout));
            }
        }
        if inner > 1024 {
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
            scratch,
            quantized: unsafe { composition.host_pointer(HostBuffer::Input)
                .add(composition.layout().capacity as usize * width * 4) },
            ready: unsafe { core::slice::from_raw_parts(composition.host_pointer(HostBuffer::Input)
                .add(composition.layout().host(HostBuffer::Input).bytes as usize - composition.layout().capacity as usize * 4).cast(),
                composition.layout().capacity as usize) },
            tail_eligible: false,
            staging_cap: plan.staging_cap as usize,
            dispatch: None,
            cpu_count: 0,
            source_cursor: 0,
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
    /// A helper's walk: the same views, its own scratch.
    pub(crate) fn helper(&self, scratch: *mut Scratch) -> Self {
        Self { scratch, ..*self }
    }
    /// Stream ordered sources through the existing RAM tier, landing CPU work in place.
    /// Pending returns false with the original keys and rows pinned across AP turns.
    /// Reuse slots only after both source writers and CPU readers drain.
    pub(crate) fn dispatch(&mut self, step: u32, experts: &[u32], rows: Share) -> Result<bool> {
        let fills = unsafe { &*self.fills };
        let source = &fills.source;
        let mut offset = self.dispatch.map_or(0, |batch| batch.0);
        if offset < experts.len() {
            let (first, n, request, started) = self.dispatch.map_or_else(||
                fills.begin_dispatch(step, &experts[offset..], rows)
                    .map(|(n, request, started)| (offset, n, request, Some(started))), Ok)?;
            self.dispatch = Some((first, n, request, started));
            fills.progress.store(step << 16 | 3 << 8 | n as u32 & 0xff, Ordering::Relaxed);
            self.take();
            if fills.board_done.load(Ordering::Acquire) < fills.board_jobs.load(Ordering::Acquire) >> 1 { return Ok(false); }
            if let Some(started) = started {
                fills.pool_ns.fetch_add(super::runtime::now_ns().saturating_sub(started), Ordering::Relaxed);
                fills.pool_jobs.fetch_add(experts[first..first + n].iter().filter(|&&e| unsafe { rows.counts.add(e as usize).read() } != 0).count() as u64, Ordering::Relaxed);
                self.dispatch = Some((first, n, request, None));
            }
            if source.quiet.load(Ordering::Acquire) != request { return Ok(false); }
            self.dispatch = None;
            if source.failed.load(Ordering::Acquire) != 0 || fills.board_jobs.load(Ordering::Acquire) & 1 != 0 {
                return Err(Error::Engine);
            }
            offset = first + n;
            if offset < experts.len() {
                let (n, request, started) = fills.begin_dispatch(step, &experts[offset..], rows)?;
                self.dispatch = Some((offset, n, request, Some(started)));
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Share ready CPU batches while source or COPY work is in flight.
    pub(crate) fn take(&mut self) {
        let fills = unsafe { &*self.fills };
        self.source_cursor = fills.take(fills.board.load(Ordering::Acquire) >> 32, self.source_cursor,
            |step, slot, expert, rows, batch| self.compute(step, slot, expert, rows, batch));
    }

    /// The preceding layer drained; helpers elect one input producer per row.
    pub(crate) fn open_inputs(&self, rows: u32) {
        for word in self.ready.iter().take(rows as usize) { word.store(0, Ordering::Relaxed); }
    }

    /// One original eight-row CPU batch of Expert `expert` (pool slot `slot`).
    /// The complete group's cardinality still selects the singleton kernel.
    #[cfg(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor"))]
    fn compute(&self, step: u32, slot: usize, expert: i32, rows: Share, batch: Rows) -> Result<()> {
        let (format, layout) = self.formats[step as usize].unwrap();
        let blob = unsafe {
            let blob = (*self.fills).source.tier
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
            modelos_core::engine::cpu::expert(format, layout, blob, rows.x, self.quantized, self.ready, rows.ymiss,
                &pairs[..batch.count as usize], rows.counts.add(expert as usize).read() == 1,
                &mut scratch.quantized, &mut scratch.hidden);
        };
        Ok(())
    }
    /// Host fixtures without the production math binding cannot compute Experts.
    #[cfg(not(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor")))]
    fn compute(&self, _step: u32, _slot: usize, _expert: i32, _rows: Share, _batch: Rows) -> Result<()> {
        Err(Error::Engine)
    }
    /// The window and helpers borrow the same charged grouping tables.
    pub(crate) fn window(&self) -> Share {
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
            self.take();
            return core::task::Poll::Pending;
        }
        let result = match kernel {
            PROMPT | ROUND => self.walk_round(kernel, args, rows),
            _ => core::task::Poll::Ready(Err(Error::Invalid)),
        };
        let core::task::Poll::Ready(result) = result else { return core::task::Poll::Pending; };
        if result.is_err() {
            let fills = unsafe { &*self.fills };
            fills.abort.store(1, Ordering::Release);
            // Close all layers for drainage; the failed result forbids publication.
            fence(Ordering::SeqCst);
            for flag in [self.flag_a, self.flag_b, self.flag] {
                unsafe { &*flag }.store(self.layers, Ordering::Release);
            }
        }
        core::task::Poll::Ready(result)
    }
    /// Advance the same round ticket when its next routed layer is ready.
    /// Pending keeps the AP available to its other registered queues.
    fn walk_round(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
        use core::task::Poll;
        // Safety: the owner retains the prompt body in charged scratch until
        // this Op drains; both kernels carry layer and token counts in rows.
        let body = (kernel == PROMPT).then(|| unsafe {
            &*(args as *const super::runtime::PromptBody<'_>)
        });
        // Pending source/CPU work and COPY drain before reporting source failure.
        let copying = self.dispatch.is_some() || body.is_some_and(|body| body.groups.get().is_some());
        let fills = unsafe { &*self.fills };
        if !copying {
            if let Poll::Ready(result) = fills.poll_ple() { result?; }
        }
        let round = body.map_or(args, |body| body.ticket.get().step);
        // Layer 0's independent Expert work overlaps the owner's PLE reads;
        // its final flag still gates layer 1's first consumption of those rows.
        let mut advanced = false;
        loop {
            let k = fills.walked.load(Ordering::Acquire);
            // A completed layer may still owe its PLE publication. Resume that
            // fence without repeating its grouping, COPY or CPU dispatch.
            if unsafe { &*self.flag }.load(Ordering::Acquire) < k {
                core::task::ready!(fills.poll_ple())?;
                fence(Ordering::SeqCst);
                unsafe { &*self.flag }.store(k, Ordering::Release);
            }
            if k >= rows.first {
                core::task::ready!(fills.poll_ple())?;
                fills.completed.store(round, Ordering::Release);
                return Poll::Ready(Ok(()));
            }
            if advanced { return Poll::Pending; }
            if unsafe { &*self.seq }.load(Ordering::Acquire) < k + 1 {
                return Poll::Pending;
            }
            fills.progress.store(k << 16 | 1 << 8, Ordering::Relaxed);
            if let Some(body) = body {
                if !unsafe { body.step(self, k, rows.count) }? { return Poll::Pending; }
            } else {
                if !self.walk_step(k, rows)? { return Poll::Pending; }
            }
            fills.walked.store(k + 1, Ordering::Release);
            advanced = true;
        }
    }

    fn walk_step(&mut self, step: u32, rows: Rows) -> Result<bool> {
        if self.dispatch.is_none() {
            let n = rows.count as usize * self.top_k as usize;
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
                        resident: self.resident_view, layer: step,
                        pointers: core::slice::from_raw_parts_mut(self.ptr, self.cap as usize),
                        starts: core::slice::from_raw_parts_mut(self.start, self.cap as usize + 1),
                        destinations: core::slice::from_raw_parts_mut(self.dst, self.cap as usize),
                        tokens: core::slice::from_raw_parts_mut(self.tok, self.cap as usize),
                    },
                    &mut tables, self.top_k,
                    &mut misses,
                )
            }?;
            let counts = &*tables.counts;
            // The adaptive tier's counts (Strata's `expert_pool_dispatch_multi`):
            // every routed (token, Expert) of a decode round adds one.
            if fills.round_decode.load(Ordering::Relaxed) != 0 {
                if let Some(usage) = unsafe { (*self.fills).source.tier.usage() } {
                    let row = step as usize * self.experts as usize;
                    for (usage, &count) in usage[row..].iter_mut().zip(counts) {
                        *usage += count as f32;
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
                    |expert| fills.source.tier.kept_gpu(step, expert).map(|gpu| gpu.0),
                    |q, expert, blob, into| {
                        self.ptr2.add(q).write_volatile(blob);
                        self.dst2.add(q).write_volatile(into);
                        self.start2.add(q).write_volatile(entries as i32);
                        for (token, i) in self.window().rows(expert as usize) {
                            self.dst.add(entries).write_volatile(i as i32);
                            self.tok.add(entries).write_volatile(token as i32);
                            entries += 1;
                        }
                        Ok(())
                    },
                )
            }?;
            let cpu = &misses[fetches..fetches + cpu];
            if !cpu.is_empty() { self.open_inputs(rows.count); }
            self.dispatch = (!cpu.is_empty()).then(|| fills.begin_dispatch(step, cpu, self.window()))
                .transpose()?.map(|(n, request, started)| (0, n, request, Some(started)));
            self.cpu_count = cpu.len();
            unsafe { core::ptr::copy_nonoverlapping(cpu.as_ptr(), self.composition.host_pointer(HostBuffer::Order).cast(), cpu.len()); }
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
        }
        let cpu = unsafe { core::slice::from_raw_parts(self.composition.host_pointer(HostBuffer::Order).cast(), self.cpu_count) };
        self.dispatch(step, cpu, self.window())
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
