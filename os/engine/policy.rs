// SPDX-License-Identifier: MIT
//! The two policy hooks every placement table carries: `route` and `batch`.
//!
//! `docs/design.md` lists them with the hooks that "run between Steps and
//! write tables the mechanisms read ... on no token path". `route` reads the
//! measured per-tier costs and names the tier a member should run on; `batch`
//! reads the request's own work estimate and names the rows and chunk a Step
//! takes. Neither reads placement history, so every placement strategy carries
//! the same pair.
//!
//! Both are pure: a table, the numbers the mechanism measured, and an answer.
//! That is why they are here rather than in the C policy object, and why the
//! C that held them was deleted (quote 268: the runtime core in Rust).
//!
//! The placement policy (`PlacementState`) is the `observe` hook's other
//! half: after every Step it reads what the model's mechanism counted and
//! writes the placement table and the adaptive tier's swap table. Strata's
//! two run-time placement rules run there: `PcieAuto` (`pcie`) and the
//! adaptive tier's choice (`adapt`). The draft policy (`draft`,
//! `draft_round`) is a third: after a Step it learns from the window that
//! ran and writes the next window's drafts into the model's draft table.

pub mod adapt;
pub mod admission;
pub mod batch;
pub mod budget;
pub mod draft;
pub mod kv;
pub mod loaded;
pub mod pcie;
pub mod schedule;
pub mod speculation;

/// The interface a run-time policy is built against and this build loads it
/// through (`loaded`): the tables, the hooks and the one entry.
pub use modelos_policy_abi as abi;

/// One tier's measured cost. `latency_ns` is indexed by
/// `mos_select_variant`, one slot per variant, so a reader never has to learn
/// a second order.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Costs {
    pub bytes: u64,
    pub latency_ns: [u64; 4],
    pub bytes_per_second: [u64; 4],
    pub variants: u32,
}

/// The request's own shape, as the mechanism knows it at the point it asks.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    pub request: u64,
    pub instance: u64,
    pub deadline: u64,
    pub work: u64,
}

/// `mos_select_variant`: WAIT is not a tier a member can be routed to.
pub const SELECT_GPU: usize = 1;
/// The CPU tier's slot, the other tier a member may be routed to.
pub const SELECT_CPU: usize = 3;
/// Returned when the caller's capacity is too small.
pub const CAPACITY: i32 = -28;

/// Choose the cheapest tier whose cost is MEASURED.
///
/// A zero latency is unknown, not free -- `placement.h` says the same of the
/// tier struct -- so an unmeasured tier is never chosen over a measured one.
/// A tie keeps the GPU, because the member is already there and a move costs
/// a copy. Returns 1 with the variant written, or 0 when nothing is measured,
/// in which case the mechanism keeps its own choice.
pub fn route_cheapest(costs: Option<&Costs>) -> Option<usize> {
    let costs = costs?;
    let mut best: Option<usize> = None;
    let mut best_ns = 0u64;
    for i in SELECT_GPU..=SELECT_CPU {
        let ns = costs.latency_ns[i];
        if ns == 0 {
            continue;
        }
        if best.is_none() || ns < best_ns {
            best = Some(i);
            best_ns = ns;
        }
    }
    best
}

/// The largest row count that fits BOTH the budget and the chunk capacity,
/// and never fewer than one row.
///
/// A Step that does not fit is split anyway and each split costs a fence, so
/// zero rows would be worse than one. `request.work` is what the Step costs,
/// so a Step whose work exceeds the budget takes the budget's worth and leaves
/// the rest to the next Step. A caller could not tell zero from "no plan", so
/// the answer is never zero.
pub fn batch_work(request: &Request, budget: u64, chunk_capacity: u64) -> (u32, u64) {
    let mut fit = budget;
    if chunk_capacity != 0 && fit > chunk_capacity {
        fit = chunk_capacity;
    }
    if fit == 0 {
        fit = 1;
    }
    if fit > request.work {
        fit = if request.work != 0 { request.work } else { fit };
    }
    if fit == 0 {
        fit = 1;
    }
    (fit as u32, fit)
}

/// What the queue holds, as `fill` sees it. A model's queue is the Requests
/// waiting for it and the rows they would take, which is the same pair the
/// admission rule reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Queue {
    /// Requests waiting, including those already admitted and running.
    pub waiting: u32,
    /// Rows the waiting Requests would take.
    pub rows: u64,
    /// The model's own row capacity for one Step.
    pub capacity: u64,
}

/// How much of the queue a Step should take: the number of Requests and the
/// rows they occupy.
///
/// `fill` is the fill level of the model's own Step, so it answers with the
/// largest number of Requests that still fit `capacity` rows. A queue with
/// less work than the capacity is taken whole; a queue with more leaves the
/// rest for the next Step. Capacity zero is treated as one row, because a Step
/// that takes nothing makes no progress.
pub fn fill(queue: &Queue) -> (u32, u64) {
    let capacity = if queue.capacity == 0 {
        1
    } else {
        queue.capacity
    };
    if queue.waiting == 0 || queue.rows == 0 {
        return (0, 0);
    }
    // Rows per Request, rounded up, so a partial row still costs a row.
    let per_request = (queue.rows + u64::from(queue.waiting) - 1) / u64::from(queue.waiting);
    let rows_that_fit = (capacity / per_request).max(1);
    let take = u64::from(queue.waiting).min(rows_that_fit);
    (take as u32, take * per_request)
}

/// What the mechanism measured since the last Step. `observe` writes these
/// into the table the other hooks read, so every policy sees the same numbers
/// rather than re-measuring.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Observation {
    /// Tokens the last Step produced.
    pub tokens: u32,
    /// Wall time the last Step took.
    pub elapsed_ns: u64,
    /// Time the device was busy inside it.
    pub busy_ns: u64,
}

impl Costs {
    /// Fold one Step's measurement into this tier's cost table. The latency is
    /// per token, because that is what `route` compares across tiers; busy time
    /// is what tells a policy apart from a tier that is merely slow to start.
    ///
    /// A Step that produced no token measured nothing about per-token latency,
    /// so it updates busy time only. That is the one case the old C got wrong
    /// by dividing by zero and storing the sentinel.
    pub fn observe(&mut self, seen: &Observation, slot: usize) {
        if slot >= self.latency_ns.len() {
            return;
        }
        if seen.busy_ns != 0 {
            self.bytes_per_second[slot] = self.bytes_per_second[slot].max(seen.busy_ns);
        }
        if seen.tokens == 0 {
            return;
        }
        let per_token = seen.elapsed_ns / u64::from(seen.tokens);
        // A zero is "unknown" to `route`, so a real measurement never stores
        // one: a Step faster than a nanosecond per token is stored as one.
        self.latency_ns[slot] = per_token.max(1);
    }
}

/// What `plan` decided for one Instance's next Steps: how many rows to take
/// and how many tokens each may produce before the Step fences.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub rows: u32,
    pub chunk: u64,
    /// Tokens the Step may produce; zero means the request's own remaining
    /// output, which is what an unconstrained Step does.
    pub tokens: u32,
}

/// Write the next Step's plan into `Plan`.
///
/// `plan` runs between Steps and reads only the queue and the budget, so it is
/// the composition of `fill` and `batch`: how much work there is, then how much
/// of it one Step should take. A Queue with nothing in it plans nothing.
pub fn plan(queue: &Queue, request: &Request, budget: u64, chunk_capacity: u64) -> Plan {
    let (waiting, rows) = fill(queue);
    if waiting == 0 {
        return Plan::default();
    }
    let mut sized = *request;
    if sized.work == 0 {
        sized.work = rows;
    }
    let (take, chunk) = batch_work(&sized, budget, chunk_capacity);
    Plan {
        rows: take.min(waiting),
        chunk,
        tokens: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn costs(latencies: [u64; 4]) -> Costs {
        Costs {
            bytes: 0,
            latency_ns: latencies,
            bytes_per_second: [0; 4],
            variants: 4,
        }
    }

    #[test]
    fn route_picks_the_cheapest_measured_tier() {
        // index: 0 WAIT, 1 GPU, 2 PCIE, 3 CPU
        assert_eq!(route_cheapest(Some(&costs([1, 900, 400, 300]))), Some(3));
        assert_eq!(route_cheapest(Some(&costs([1, 100, 400, 900]))), Some(1));
        assert_eq!(route_cheapest(Some(&costs([1, 900, 200, 900]))), Some(2));
    }

    #[test]
    fn a_zero_latency_is_unknown_not_free() {
        // Only the GPU is measured; an unmeasured tier must not win.
        assert_eq!(route_cheapest(Some(&costs([0, 800, 0, 0]))), Some(1));
        // The CPU is measured and cheaper.
        assert_eq!(route_cheapest(Some(&costs([0, 800, 0, 50]))), Some(3));
    }

    #[test]
    fn a_tie_keeps_the_gpu_because_a_move_costs_a_copy() {
        assert_eq!(route_cheapest(Some(&costs([0, 300, 0, 300]))), Some(1));
    }

    #[test]
    fn nothing_measured_leaves_the_mechanism_its_choice() {
        assert_eq!(route_cheapest(Some(&costs([0; 4]))), None);
        assert_eq!(route_cheapest(None), None);
    }

    #[test]
    fn wait_is_never_a_route_target() {
        // WAIT's slot is cheapest, and it is still not chosen.
        assert_eq!(route_cheapest(Some(&costs([1, 500, 0, 0]))), Some(1));
        assert_eq!(route_cheapest(Some(&costs([1, 0, 0, 0]))), None);
    }

    #[test]
    fn batch_takes_the_largest_fit_and_never_zero() {
        let request = Request {
            work: 100,
            ..Default::default()
        };
        // Chunk capacity binds.
        assert_eq!(batch_work(&request, 64, 16), (16, 16));
        // Budget binds.
        assert_eq!(batch_work(&request, 8, 64), (8, 8));
        // Budget 64 is below the request's 100, so the budget binds.
        assert_eq!(batch_work(&request, 64, 512), (64, 64));
        // With both Room above the request, the request itself binds.
        assert_eq!(batch_work(&request, 512, 512), (100, 100));
        // Zero budget still takes one row, not none.
        assert_eq!(batch_work(&request, 0, 0), (1, 1));
    }

    #[test]
    fn an_unmeasured_chunk_capacity_does_not_bind() {
        // chunk_capacity 0 means "no chunk limit", so the budget decides.
        let request = Request {
            work: 1000,
            ..Default::default()
        };
        assert_eq!(batch_work(&request, 32, 0), (32, 32));
    }
}
#[cfg(test)]
mod hook_tests {
    use super::*;

    fn queue(waiting: u32, rows: u64, capacity: u64) -> Queue {
        Queue {
            waiting,
            rows,
            capacity,
        }
    }

    fn costs(latencies: [u64; 4]) -> Costs {
        Costs {
            latency_ns: latencies,
            ..Costs::default()
        }
    }
    #[test]
    fn fill_takes_what_fits_and_leaves_the_rest() {
        // Four Requests wanting three rows each, room for six rows: two fit.
        assert_eq!(fill(&queue(4, 12, 6)), (2, 6));
        // Room for everything takes everything.
        assert_eq!(fill(&queue(2, 4, 16)), (2, 4));
        // An empty queue plans nothing rather than one row.
        assert_eq!(fill(&queue(0, 0, 16)), (0, 0));
    }

    #[test]
    fn fill_always_takes_at_least_one_request() {
        // Nine rows for one Request, capacity of eight: it must still go, or
        // the Step makes no progress.
        assert_eq!(fill(&queue(1, 9, 8)), (1, 9));
        // A capacity of zero is one row, not none.
        assert_eq!(fill(&queue(3, 3, 0)), (1, 1));
    }

    #[test]
    fn observe_stores_the_latency_route_compares() {
        let mut costs = Costs::default();
        costs.observe(
            &Observation {
                tokens: 4,
                elapsed_ns: 1000,
                busy_ns: 700,
            },
            SELECT_GPU,
        );
        assert_eq!(costs.latency_ns[SELECT_GPU], 250);
        assert_eq!(route_cheapest(Some(&costs)), Some(SELECT_GPU));
    }

    #[test]
    fn a_step_with_no_token_never_stores_a_zero_latency() {
        // Zero means "unknown" to `route`; a division by zero must not look
        // like an unmeasured tier, and must not be stored as free.
        let mut costs = Costs::default();
        costs.observe(
            &Observation {
                tokens: 0,
                elapsed_ns: 5000,
                busy_ns: 900,
            },
            SELECT_GPU,
        );
        assert_eq!(costs.latency_ns[SELECT_GPU], 0);
        assert_eq!(route_cheapest(Some(&costs)), None, "still unmeasured");
        assert_eq!(
            costs.bytes_per_second[SELECT_GPU], 900,
            "busy time was kept"
        );
    }

    #[test]
    fn a_measured_tier_is_never_free() {
        let mut costs = Costs::default();
        costs.observe(
            &Observation {
                tokens: 1000,
                elapsed_ns: 100,
                busy_ns: 0,
            },
            SELECT_CPU,
        );
        assert_eq!(costs.latency_ns[SELECT_CPU], 1, "sub-nanosecond is one");
    }

    #[test]
    fn an_out_of_range_slot_changes_nothing() {
        let mut costs = Costs::default();
        costs.observe(
            &Observation {
                tokens: 1,
                elapsed_ns: 10,
                busy_ns: 5,
            },
            9,
        );
        assert_eq!(costs.latency_ns, [0; 4]);
    }

    #[test]
    fn plan_composes_fill_and_batch() {
        let queue = queue(4, 8, 8);
        let request = Request {
            work: 8,
            ..Default::default()
        };
        // Four Requests want two rows each and all four fit, so `fill` offers
        // four; the budget then bounds the Step to two rows' worth of work.
        assert_eq!(fill(&queue), (4, 8));
        assert_eq!(
            plan(&queue, &request, 2, 512),
            Plan {
                rows: 2,
                chunk: 2,
                tokens: 0
            }
        );
        // Given the whole budget the Step still takes only what the queue has.
        let wide = plan(&queue, &request, 512, 512);
        assert_eq!(wide.chunk, 8);
        assert!(wide.rows <= 4, "never more Requests than are waiting");
    }

    #[test]
    fn a_long_lone_prompt_takes_the_prefill_when_the_table_allows_it() {
        let on = Placement {
            prefill: true,
            ..Placement::default()
        };
        assert_eq!(prompt_round(on, 8, 505, 1, 0, 158), PromptRound::Prefill);
        assert_eq!(
            prompt_round(Placement::default(), 8, 505, 1, 0, 158),
            PromptRound::Window
        );
    }

    #[test]
    fn a_short_shared_or_mixed_step_stays_on_the_window() {
        let on = Placement {
            prefill: true,
            ..Placement::default()
        };
        assert_eq!(
            prompt_round(on, 8, 505, 1, 0, 8),
            PromptRound::Window,
            "fits the window"
        );
        assert_eq!(
            prompt_round(on, 8, 505, 2, 0, 158),
            PromptRound::Window,
            "two prompts"
        );
        assert_eq!(
            prompt_round(on, 8, 505, 1, 1, 158),
            PromptRound::Window,
            "a decode row"
        );
        assert_eq!(
            prompt_round(on, 8, 0, 1, 0, 158),
            PromptRound::Window,
            "no prefill template"
        );
    }

    #[test]
    fn an_empty_queue_plans_nothing() {
        let plan = plan(&queue(0, 0, 8), &Request::default(), 512, 512);
        assert_eq!(plan, Plan::default());
    }
}

/// The placement table a policy writes between Steps and a model's
/// mechanism reads each round (design.md: "Policies produce tables ... the
/// mechanism only reads it"). `lru` orders the RAM tier's eviction by its
/// clock instead of the mechanism's random draw; `pcie_num` is the share of
/// a layer's missed Experts that go over PCIe, as Strata's `pcie_num` (the
/// share x 256), `None` for the Image's own captured value; the old
/// `pcie_share` named the `probe`
/// Join's share over PCIe, in eighths of a round's misses whose blob the GPU
/// maps (0 keeps every miss on the CPU workers); `prefill` lets the owner
/// run a Step's prompt rows as the model's prefill template instead of its
/// window (`prompt_round`); `tail_skip` is the route tail skip's rank
/// (Strata's `STRATA_ROUTE_TAIL_SKIP`, 7 by default on one CUDA GPU): in a
/// decode window of one Request, a missed Expert that every row routes at
/// that rank or lower is neither read nor computed (0 turns it off);
/// `pcie_auto` is the share the placement policy refined for one-Request
/// windows from the CPU pool's rate (Strata's `PcieAuto`, `PlacementState`),
/// `None` until it reads one; a fixed `pcie_num` holds over it.
/// `ram_keep` is how much of the RAM tier's pool the profile's ranked seed
/// may keep (`docs/algorithms.md` F3), in 256ths of the pool's usable slots
/// (`memory::tier::seed::budget`: 0 keeps nothing, 256 all but the Image's
/// miss set); a smaller share written later gives the surplus back to the
/// clock (`memory::tier::seed::return_surplus`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    pub lru: bool,
    pub pcie_num: Option<u16>,
    pub pcie_auto: Option<u16>,
    pub prefill: bool,
    pub tail_skip: u8,
    pub ram_keep: u16,
}

/// The keep share every policy writes (`Placement::ram_keep`): a quarter of
/// the RAM tier's pool, 64 of 256, for the profile's ranked seed (F3), and
/// three quarters for the clock. The clock is the only RAM cache of the
/// Experts the seed leaves unkept (Strata reads those through the OS page
/// cache; ModelOS has none), and a decode working set spans many rounds, so
/// the share is sized for that working set to stay in RAM. Measured on the
/// Part-12 scene flash-sharegpt-1client (0.6B and Flash, one slot):
///
/// - 256, all but one miss set (the rule before this share): 6,351 of 6,656
///   slots kept, decode misses cycling through the other 305 and read from
///   disk again each round (19 to 345 parts at about 2.6 ms each), about
///   430 ms a token (`bench-flash-sharegpt-1client-1795634078369469322`).
/// - 0, every slot on the clock, as on 11-22: 5,632 slots, 82% of the
///   pool's lookups after the first 20 rounds hit (88,373 against 19,239
///   blob reads), 49 ms a token (`...-1795323243055384228`). Since
///   `f4a907728` the GPU reads in place only a kept blob, so this share also
///   leaves the PCIe share of a layer's misses with no blob to take.
/// - 64: today's 6,656 slots keep the profile's hottest 1,664 and leave
///   4,992 on the clock, 16 times the 305 that cycled and 89% of the clock
///   that served 11-22's decode at 49 ms, with the hottest keys held apart
///   so they take none of it; the kept quarter is Strata's pinned set for
///   the GPU's in-place reads.
pub const RAM_KEEP: u16 = 64;

/// The round a Step's prompt rows run as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptRound {
    /// The model's window template, at its own rows.
    Window,
    /// The model's prefill template, one Request's rows at its height.
    Prefill,
}

/// Which round the owner runs a Step's prompt rows as, picked for each
/// Step (design.md: the owner picks window or prefill per Step at run
/// time; both paths stay): the prefill when the table allows it, the model
/// has one wider than its window, and the Step is one prompt Request alone
/// with more left than that window holds; the window otherwise. A prefill
/// runs one Request's own rows, so a Step with decode rows or several
/// prompts stays on the window.
pub fn prompt_round(
    table: Placement,
    window: u32,
    prefill: u32,
    prompts: u32,
    decodes: u32,
    left: u32,
) -> PromptRound {
    if table.prefill && prefill > window && prompts == 1 && decodes == 0 && left > window {
        PromptRound::Prefill
    } else {
        PromptRound::Window
    }
}

/// What a model's rounds hold, declared as data the `batch` hook plans each
/// Step from: `window` is the most rows one window round runs, `each` the
/// most of one Request's prompt rows in it, `prefill` the prefill
/// template's rows (0: none), and `slots` how many Requests a shared round
/// holds, a row each (0: none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub window: u32,
    pub each: u32,
    pub prefill: u32,
    pub slots: u32,
}
impl Shape {
    /// A model that declares no bound of its own.
    pub const OPEN: Self = Self {
        window: u32::MAX,
        each: u32::MAX,
        prefill: 0,
        slots: 0,
    };
}

/// The round the `batch` hook planned for a Step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepRound {
    /// One Request's rows in the model's window round.
    Window,
    /// One Request's rows in the model's prefill round.
    Prefill,
    /// Several live Requests in the model's shared round, a row each.
    Slots,
}

/// The `batch` hook's plan for a Step: its round, the rows that round holds,
/// and the most prompt rows one Request takes in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepPlan {
    pub round: StepRound,
    pub rows: u32,
    pub each: u32,
}

/// The `batch` hook (design.md: "`batch` returns a row and chunk plan"), from
/// the policy's table, the model's declared shape, the Requests live on the
/// Instance and the Step's work. Several live Requests share the model's
/// slot round, a row each, where it has one: its window round runs one
/// Request's state. Otherwise the prompt round the table allows
/// (`prompt_round`).
pub fn step_plan(
    table: Placement,
    shape: Shape,
    live: u32,
    prompts: u32,
    decodes: u32,
    left: u32,
) -> StepPlan {
    if live > 1 && shape.slots > 0 {
        return StepPlan {
            round: StepRound::Slots,
            rows: shape.slots,
            each: 1,
        };
    }
    match prompt_round(table, shape.window, shape.prefill, prompts, decodes, left) {
        PromptRound::Window => StepPlan {
            round: StepRound::Window,
            rows: shape.window,
            each: shape.each,
        },
        PromptRound::Prefill => StepPlan {
            round: StepRound::Prefill,
            rows: shape.prefill,
            each: shape.prefill,
        },
    }
}

/// What a model's placement mechanism counted since its Instance started,
/// read by the placement policy between Steps: one-Request windows and
/// decode windows, the CPU pool's wall time and the missed Experts it
/// computed (Strata's `ms_run` and `multi_misses`), an Expert blob's bytes,
/// and the Image's captured PCIe share (as `pcie_num`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub alone_windows: u64,
    pub decode_windows: u64,
    pub pool_ns: u64,
    pub pool_jobs: u64,
    pub blob_bytes: u64,
    pub pcie_image: u32,
}

/// The adaptive tier's swap table as a model's mechanism keeps it. The
/// placement policy reads residency and the pool and writes swaps into
/// free entries; the mechanism fetches a swap's incoming Expert into the
/// slot it takes and lands it after the round (design.md: "Policies
/// produce tables ... the mechanism only reads it").
pub trait SwapTable {
    /// Layers, and Experts a layer; no Experts while there is no table.
    fn geometry(&self) -> (u32, u32);
    /// The decayed routing counts, in (layer, Expert) order.
    #[allow(clippy::mut_from_ref)]
    fn usage(&self) -> Option<&mut [f32]>;
    /// Whether VRAM holds the Expert in a slot the cache filled.
    fn resident(&self, layer: u32, expert: u32) -> bool;
    /// Whether a missing Expert can come in now: the GPU maps its blob.
    fn at_hand(&self, layer: u32, expert: u32) -> bool;
    /// Entry `i`'s swap and the policy round that wrote it; `None` if free.
    fn entry(&self, i: usize) -> Option<(adapt::Swap, u32)>;
    /// Free entry `i`.
    fn clear(&self, i: usize);
    /// Write `swap` into free entry `i` for round `round`; false when its
    /// outgoing Expert holds no slot.
    fn write(&self, i: usize, swap: adapt::Swap, round: u32) -> bool;
}

/// The placement policy between Steps: the table it wrote and what it keeps
/// to write the next (design.md: hooks "run between Steps and write tables
/// the mechanisms read; they run on no token path"). Strata's `PcieAuto`
/// refines the one-Request PCIe share from the CPU pool's rate
/// (`docs/algorithms.md` F4), and every `adapt::EVERY` decode windows the
/// adaptive tier writes its swaps (F2).
#[derive(Clone, Copy, Debug, Default)]
pub struct PlacementState {
    table: Placement,
    pcie: pcie::PcieAuto,
    pcie_started: bool,
    alone: u64,
    decode: u64,
}

impl PlacementState {
    /// Start from the Instance's policy's table, with nothing counted.
    pub fn new(table: Placement) -> Self {
        Self {
            table,
            ..Self::default()
        }
    }
    /// The table the mechanism reads now.
    pub fn table(&self) -> Placement {
        self.table
    }
    /// Take a table a run-time policy wrote (`loaded::Policy::place`): the
    /// mechanism reads it from the next Step on. The counters this state
    /// keeps stay as they were, so `PcieAuto`'s own rounds continue from
    /// where they were rather than restarting.
    pub fn set_table(&mut self, table: Placement) {
        self.table = table;
    }
    /// After a Step fenced: what the mechanism counted, the link's measured
    /// rate (bytes a second, 0 while unmeasured) and its swap table. Returns
    /// the table when it changed, for the Instance to give the mechanism.
    pub fn observe(
        &mut self,
        seen: Counters,
        link: u64,
        swaps: Option<&dyn SwapTable>,
    ) -> Option<Placement> {
        let before = self.table;
        // Strata's `PcieAuto`, unless the table fixes the share: it starts
        // at a one-Request window once the link is measured and reads every
        // window after.
        if self.table.pcie_num.is_none() {
            for _ in self.alone..seen.alone_windows {
                if !self.pcie_started {
                    if link == 0 || seen.blob_bytes == 0 {
                        break;
                    }
                    self.pcie.start(
                        link as f64 / 1e9,
                        seen.blob_bytes as f64,
                        seen.pool_ns,
                        seen.pool_jobs,
                    );
                    self.pcie_started = true;
                } else {
                    let current = self.table.pcie_auto.map_or(seen.pcie_image, u32::from);
                    if let Some(share) =
                        self.pcie
                            .window(seen.pool_ns, seen.pool_jobs, pcie::twentieths(current))
                    {
                        self.table.pcie_auto = Some(pcie::pcie_num(share) as u16);
                    }
                }
            }
        }
        self.alone = seen.alone_windows;
        if let Some(swaps) = swaps {
            let every = u64::from(adapt::EVERY);
            for window in self.decode..seen.decode_windows {
                if (window + 1) % every == 0 {
                    adapt_round(swaps, ((window + 1) / every) as u32);
                }
            }
        }
        self.decode = seen.decode_windows;
        (self.table != before).then_some(self.table)
    }
}

/// One round of the adaptive tier: an entry waiting eight rounds is
/// dropped, a pending swap's Experts are left alone, the best swaps fill
/// the free entries (`adapt::choose`), then every count decays.
fn adapt_round(t: &dyn SwapTable, round: u32) {
    let (layers, experts) = t.geometry();
    if experts == 0 || experts as usize > adapt::MAX_EXPERTS {
        return;
    }
    let Some(usage) = t.usage() else {
        return;
    };
    // Keys a pending swap holds: its incoming and outgoing Experts.
    let key =
        |layer: u32, expert: u32| (layer as usize % 64) * adapt::MAX_EXPERTS + expert as usize;
    let mut busy = [0u64; 64 * adapt::MAX_EXPERTS / 64];
    let mut free = 0usize;
    for i in 0..adapt::SWAPS {
        match t.entry(i) {
            Some((_, chosen)) if round.saturating_sub(chosen) >= 8 => {
                t.clear(i);
                free += 1;
            }
            Some((swap, _)) => {
                for e in [swap.incoming, swap.outgoing] {
                    let k = key(swap.layer, e);
                    busy[k / 64] |= 1 << (k % 64);
                }
            }
            None => free += 1,
        }
    }
    let held = |layer: u32, expert: u32| {
        let k = key(layer, expert);
        busy[k / 64] & (1 << (k % 64)) != 0
    };
    let mut out = [adapt::Swap::default(); adapt::SWAPS];
    let chosen = adapt::choose(
        usage,
        layers,
        experts,
        |l, e| !held(l, e) && t.resident(l, e),
        |l, e| !held(l, e) && t.at_hand(l, e),
        &mut out[..free.min(adapt::SWAPS)],
    );
    let mut next = 0usize;
    for swap in &out[..chosen] {
        while next < adapt::SWAPS && t.entry(next).is_some() {
            next += 1;
        }
        if next == adapt::SWAPS || !t.write(next, *swap, round) {
            break;
        }
    }
    adapt::decay(usage);
}

/// The per-key split the composed prompt's planner publishes for one layer
/// (`JoinWriter`'s adapter): which routed Experts run on the CPU, as
/// `join::Target` values, and the strategy that dispatch follows.
///
/// The destinations are the ones `models/src/flash/runtime/prompt.rs`'s
/// `cpu_assignment` chose, kept exactly: a resident Expert stays `Resident`;
/// the misses keep the order their keys first routed them in; the last
/// `misses * pcie_num / 256` of that order may go to the GPU when the probe
/// source is warm, up to `room` of them; every other miss is `Cpu`. The
/// mechanism is the same mixed one, which is `join::Strategy::Probe`.
///
/// `keys` are the layer's routed Expert ids (repeats allowed and ignored
/// after the first), `resident`/`probe` are the policy's own per-key facts
/// (`join::Eligibility`: in VRAM, and a warm RAM-tier copy with a retained
/// GPU alias), `pcie_num` is the placement table's captured share (0 to 256;
/// 256 keeps every miss's chance at the GPU), `room` bounds how many misses
/// may actually take it, and `out` is one destination per Expert, which is
/// the split table's own length.
pub fn join_split(
    keys: &[i32],
    resident: &[bool],
    probe: &[bool],
    pcie_num: u32,
    room: usize,
    out: &mut [u32],
) -> crate::Result<crate::model::join::Strategy> {
    let entries = out.len();
    if entries > adapt::MAX_EXPERTS
        || pcie_num > 256
        || resident.len() < entries
        || probe.len() < entries
    {
        return Err(crate::Error::Invalid);
    }
    // First occurrence orders the misses; duplicates keep the first one's
    // place and never count twice.
    let mut seen = [false; adapt::MAX_EXPERTS];
    let mut misses = [0u32; adapt::MAX_EXPERTS];
    let mut count = 0usize;
    out.fill(crate::model::join::Target::Resident as u32);
    for &key in keys {
        let expert = usize::try_from(key).map_err(|_| crate::Error::Invalid)?;
        if expert >= entries {
            return Err(crate::Error::Invalid);
        }
        if seen[expert] {
            continue;
        }
        seen[expert] = true;
        if !resident[expert] {
            misses[count] = expert as u32;
            count += 1;
            out[expert] = crate::model::join::Target::Cpu as u32;
        }
    }
    // The table's share of the misses, in the order they first routed, is
    // the set a warm probe source may take; `room` caps how many do.
    let share = count * pcie_num as usize >> 8;
    let mut chosen = 0usize;
    for &expert in &misses[count - share..count] {
        if chosen == room {
            break;
        }
        if probe[expert as usize] {
            out[expert as usize] = crate::model::join::Target::Probe as u32;
            chosen += 1;
        }
    }
    Ok(crate::model::join::Strategy::Probe)
}

/// What one decode window of a lone Request did, for the draft policy: its
/// drafts were the lookup's or the MTP's, its rows (one and its drafts), the
/// drafts accepted, the lookup's match length, and the round's time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftOutcome {
    pub lookup: bool,
    pub rows: usize,
    pub accepted: usize,
    pub matched: usize,
    pub ms: f64,
}

/// A model's draft table (design part 7): after a Step the draft policy
/// reads what the last one-Request window did and what the next one feeds,
/// and writes the next window's drafts, which the model's next round reads.
pub trait DraftTable {
    /// The last one-Request decode window's outcome, once.
    fn take_outcome(&mut self) -> Option<DraftOutcome>;
    /// The next one-Request decode window: the Request's history through the
    /// token it feeds, the MTP's drafts for it (empty: none), and the most
    /// drafts it carries.
    fn next_window(&self) -> Option<(&[u32], &[u32], usize)>;
    /// The next window carries these lookup drafts, of this match length.
    fn set_lookup(&mut self, tokens: &[u32], matched: usize);
}

/// The draft policy between Steps (Strata's `DraftPolicy` and
/// `SuffixDrafter`, `docs/algorithms.md` F6): it learns from the last
/// window, then proposes the next window's lookup from the Request's
/// history; where the MTP's own first guess agrees (or the window has no
/// MTP drafts) and the lookup is expected to give more tokens a millisecond,
/// it writes the lookup's drafts.
pub fn draft_round(policy: &mut draft::DraftPolicy, table: &mut dyn DraftTable) {
    if let Some(o) = table.take_outcome() {
        policy.observe(o.lookup, o.rows, o.accepted, o.matched, o.ms);
    }
    let mut proposal = [0u32; draft::MAX_T];
    let Some((history, mtp, widest)) = table.next_window() else {
        return;
    };
    let (k, matched) = draft::propose(history, widest.min(draft::MAX_T - 1), &mut proposal);
    if k == 0 || mtp.first().is_some_and(|&first| first != proposal[0]) {
        return;
    }
    let pick = policy.choose(1 + mtp.len(), k, matched);
    if pick.lookup {
        table.set_lookup(&proposal[..pick.t - 1], matched);
    }
}

#[cfg(test)]
mod join_tests {
    extern crate std;
    use super::*;
    use crate::model::join::{Strategy, Target};

    /// The same keys, facts and share the prompt planner is handed.
    fn split(
        keys: &[i32],
        resident: &[bool],
        probe: &[bool],
        pcie: u32,
        room: usize,
    ) -> (Strategy, std::vec::Vec<u32>) {
        let mut out = std::vec![0u32; resident.len()];
        let strategy = join_split(keys, resident, probe, pcie, room, &mut out).unwrap();
        (strategy, out)
    }

    #[test]
    fn a_resident_expert_stays_resident_and_a_miss_goes_to_the_cpu() {
        let resident = [true, false, true, false];
        let (strategy, out) = split(&[0, 1, 2, 3], &resident, &[false; 4], 0, 0);
        assert_eq!(strategy, Strategy::Probe, "the mechanism is the mixed one");
        assert_eq!(out[0], Target::Resident as u32);
        assert_eq!(out[1], Target::Cpu as u32);
        assert_eq!(out[2], Target::Resident as u32);
        assert_eq!(out[3], Target::Cpu as u32);
    }

    #[test]
    fn the_lantern_share_takes_the_last_misses_and_only_a_warm_one() {
        // Four misses, share 256 (all four), but only the third and fourth
        // are warm: the share is walked in first-routed order, so the first
        // warm miss takes the one place `room` allows.
        let resident = [false; 4];
        let probe = [false, false, true, true];
        let (_, out) = split(&[0, 1, 2, 3], &resident, &probe, 256, 1);
        assert_eq!(out[2], Target::Probe as u32, "the first warm miss");
        assert_eq!(out[3], Target::Cpu as u32, "room is one");
        // Share 64 is a quarter of four misses: the last one, expert 3.
        let (_, out) = split(&[0, 1, 2, 3], &resident, &probe, 64, 4);
        assert_eq!(out[3], Target::Probe as u32);
        assert_eq!(out[2], Target::Cpu as u32, "outside the share");
        // The share is over the misses only: a resident Expert never takes a
        // place in it, and a share of 0 leaves every miss on the CPU.
        let resident = [true, false, false, false];
        let (_, out) = split(&[0, 1, 2, 3], &resident, &probe, 0, 4);
        assert_eq!(out, std::vec![0, 2, 2, 2]);
    }

    #[test]
    fn the_first_route_of_a_key_orders_its_miss_and_a_repeat_does_not() {
        let resident = [true, true, false];
        // Keys 0, 1 are residents; 2 repeats. Its one miss is the one entry
        // the share can take, however often it is named.
        let (_, out) = split(&[2, 0, 2, 1, 2], &resident, &[false, false, true], 256, 1);
        assert_eq!(out[2], Target::Probe as u32);
        // A second miss after the first keeps the later place, so with room
        // for one the later one is not taken.
        let resident = [false, false];
        let (_, out) = split(&[1, 0], &resident, &[true, true], 256, 1);
        assert_eq!(out[0], Target::Cpu as u32, "the last-routed miss");
        assert_eq!(out[1], Target::Probe as u32);
    }

    #[test]
    fn a_key_outside_the_table_and_a_share_above_256_are_refused() {
        let mut out = [0u32; 2];
        assert_eq!(
            join_split(&[2], &[false; 2], &[false; 2], 0, 0, &mut out).err(),
            Some(crate::Error::Invalid)
        );
        assert_eq!(
            join_split(&[-1], &[false; 2], &[false; 2], 0, 0, &mut out).err(),
            Some(crate::Error::Invalid)
        );
        assert_eq!(
            join_split(&[0], &[false; 2], &[false; 2], 257, 0, &mut out).err(),
            Some(crate::Error::Invalid)
        );
        // Facts shorter than the table cannot answer for its last key.
        assert_eq!(
            join_split(&[1], &[false; 1], &[false; 2], 0, 0, &mut out).err(),
            Some(crate::Error::Invalid)
        );
    }
}

#[cfg(test)]
mod placement_tests {
    use super::*;
    use core::cell::{RefCell, UnsafeCell};

    /// One layer of four Experts, 0 and 1 resident, every blob at hand.
    struct Table {
        usage: UnsafeCell<[f32; 4]>,
        entries: RefCell<[Option<(adapt::Swap, u32)>; adapt::SWAPS]>,
    }
    impl SwapTable for Table {
        fn geometry(&self) -> (u32, u32) {
            (1, 4)
        }
        #[allow(clippy::mut_from_ref)]
        fn usage(&self) -> Option<&mut [f32]> {
            Some(unsafe { &mut *self.usage.get() })
        }
        fn resident(&self, _layer: u32, expert: u32) -> bool {
            expert < 2
        }
        fn at_hand(&self, _layer: u32, _expert: u32) -> bool {
            true
        }
        fn entry(&self, i: usize) -> Option<(adapt::Swap, u32)> {
            self.entries.borrow()[i]
        }
        fn clear(&self, i: usize) {
            self.entries.borrow_mut()[i] = None;
        }
        fn write(&self, i: usize, swap: adapt::Swap, round: u32) -> bool {
            self.entries.borrow_mut()[i] = Some((swap, round));
            true
        }
    }

    /// A lone Request whose text repeats, with or without MTP drafts.
    struct Drafts {
        history: [u32; 15],
        mtp: [u32; 1],
        with_mtp: bool,
        outcome: Option<DraftOutcome>,
        written: Option<(u32, usize, usize)>,
    }
    impl DraftTable for Drafts {
        fn take_outcome(&mut self) -> Option<DraftOutcome> {
            self.outcome.take()
        }
        fn next_window(&self) -> Option<(&[u32], &[u32], usize)> {
            let mtp: &[u32] = if self.with_mtp { &self.mtp } else { &[] };
            Some((&self.history[..], mtp, 7))
        }
        fn set_lookup(&mut self, tokens: &[u32], matched: usize) {
            self.written = Some((tokens[0], tokens.len(), matched));
        }
    }

    #[test]
    fn the_draft_policy_learns_and_writes_the_next_windows_lookup() {
        let mut t = Drafts {
            history: [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3],
            mtp: [4],
            with_mtp: true,
            outcome: Some(DraftOutcome {
                lookup: true,
                rows: 3,
                accepted: 2,
                matched: 8,
                ms: 0.0,
            }),
            written: None,
        };
        let mut policy = draft::DraftPolicy::new(draft::MAX_T);
        let before = policy.lookup_rate(8);
        draft_round(&mut policy, &mut t);
        assert!(
            policy.lookup_rate(8) > before,
            "an accepted lookup raises its bucket's rate"
        );
        let (first, _, matched) = t.written.expect("the repeat's continuation is drafted");
        assert_eq!(first, 4, "what followed the earlier 1, 2, 3");
        assert!(matched >= 3);
        // The MTP's first guess disagrees: no lookup is written.
        t.mtp = [9];
        t.written = None;
        draft_round(&mut policy, &mut t);
        assert_eq!(t.written, None);
        // A window with no MTP drafts needs no agreement.
        t.with_mtp = false;
        draft_round(&mut policy, &mut t);
        assert!(t.written.is_some());
    }

    #[test]
    fn the_batch_hook_plans_each_steps_round_from_the_shape() {
        let shape = Shape {
            window: 8,
            each: 8,
            prefill: 512,
            slots: 4,
        };
        let on = Placement {
            prefill: true,
            ..Placement::default()
        };
        let plan = |round, rows, each| StepPlan { round, rows, each };
        assert_eq!(
            step_plan(on, shape, 2, 1, 1, 158),
            plan(StepRound::Slots, 4, 1)
        );
        assert_eq!(
            step_plan(on, shape, 1, 1, 0, 158),
            plan(StepRound::Prefill, 512, 512)
        );
        assert_eq!(
            step_plan(on, shape, 1, 1, 0, 8),
            plan(StepRound::Window, 8, 8)
        );
        assert_eq!(
            step_plan(Placement::default(), shape, 1, 1, 0, 158),
            plan(StepRound::Window, 8, 8),
            "the table keeps the prefill round off"
        );
        assert_eq!(
            step_plan(on, Shape::OPEN, 3, 2, 0, 100).round,
            StepRound::Window,
            "a model with no shared round"
        );
    }

    #[test]
    fn pcie_auto_refines_the_one_request_share_and_a_fixed_share_holds() {
        // Strata's measured case (`pcie.rs`): a 13 GB/s link, 1.5 MB blobs,
        // 35 us a missed Expert, 0.55 refined to 0.15 after 48 windows.
        let run = |table: Placement| {
            let mut state = PlacementState::new(table);
            let mut seen = Counters {
                alone_windows: 1,
                blob_bytes: 1_500_000,
                pcie_image: pcie::pcie_num(11),
                ..Counters::default()
            };
            assert_eq!(
                state.observe(seen, 13_000_000_000, None),
                None,
                "the first window starts it"
            );
            let mut changed = None;
            for _ in 0..48 {
                seen.alone_windows += 1;
                seen.pool_ns += 35_000 * 10;
                seen.pool_jobs += 10;
                changed = state.observe(seen, 13_000_000_000, None).or(changed);
            }
            changed
        };
        assert_eq!(
            run(Placement::default()).and_then(|t| t.pcie_auto),
            Some(pcie::pcie_num(3) as u16)
        );
        let fixed = Placement {
            pcie_num: Some(0),
            ..Placement::default()
        };
        assert_eq!(run(fixed), None, "a share the table fixes is never refined");
    }

    #[test]
    fn the_adaptive_tier_writes_its_swaps_every_four_decode_windows() {
        let t = Table {
            usage: UnsafeCell::new([3.0, 0.5, 5.0, 1.0]),
            entries: RefCell::new([None; adapt::SWAPS]),
        };
        let mut state = PlacementState::new(Placement::default());
        let mut seen = Counters::default();
        for _ in 0..3 {
            seen.decode_windows += 1;
            state.observe(seen, 0, Some(&t));
        }
        assert_eq!(t.entry(0), None, "no round before the fourth window");
        seen.decode_windows += 1;
        state.observe(seen, 0, Some(&t));
        let (swap, round) = t.entry(0).expect("Expert 2 takes Expert 1's slot");
        assert_eq!(
            (swap.layer, swap.incoming, swap.outgoing, round),
            (0, 2, 1, 1)
        );
        assert!(
            (unsafe { (*t.usage.get())[2] } - 3.5).abs() < 1e-6,
            "the counts decay"
        );
        // Never landed: eight rounds later the entry is dropped, and the
        // decayed counts choose nothing new.
        seen.decode_windows += 32;
        state.observe(seen, 0, Some(&t));
        assert_eq!(t.entry(0), None);
    }
}
