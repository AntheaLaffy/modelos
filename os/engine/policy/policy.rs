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

/// The cheapest variant with a measured latency, if one has one.
pub fn route_cheapest_of(costs: &Costs) -> Option<i32> {
    route_cheapest(Some(costs)).map(|variant| variant as i32)
}

/// The rows and their byte length when `request` is batched into `budget`
/// with `chunk_capacity` to grow the chunk to.
pub fn batch_work_of(request: &Request, budget: u64, chunk_capacity: u64) -> (u32, u64) {
    batch_work(request, budget, chunk_capacity)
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
    let capacity = if queue.capacity == 0 { 1 } else { queue.capacity };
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

/// The Requests and rows a queue holds.
pub fn fill_of(queue: &Queue) -> (u32, u64) {
    fill(queue)
}

/// Record one observation of `slot` in `costs`.
pub fn observe_into(costs: &mut Costs, seen: &Observation, slot: u32) {
    costs.observe(seen, slot as usize);
}

/// The plan for this queue and request at `budget`, with `chunk_capacity` to
/// grow the chunk to.
pub fn plan_of(queue: &Queue, request: &Request, budget: u64, chunk_capacity: u64) -> Plan {
    plan(queue, request, budget, chunk_capacity)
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
        Queue { waiting, rows, capacity }
    }

    fn costs(latencies: [u64; 4]) -> Costs {
        Costs { latency_ns: latencies, ..Costs::default() }
    }
    #[test]
    fn each_policy_hook_answers_the_function_it_names() {
        // The five hooks are the policy's public surface; each must return
        // what the function under it returns, since that function is the one
        // the owner and the tests reason about.
        let held = queue(3, 6, 8);
        assert_eq!(fill_of(&held), fill(&held));
        let request = Request { work: 2, ..Request::default() };
        assert_eq!(batch_work_of(&request, 8, 8), batch_work(&request, 8, 8));
        assert_eq!(
            plan_of(&held, &request, 8, 8),
            plan(&held, &request, 8, 8)
        );
        let mut table = costs([5, 4, 0, 0]);
        let seen = Observation { elapsed_ns: 40, busy_ns: 0, tokens: 4 };
        observe_into(&mut table, &seen, 0);
        assert_eq!(table.latency_ns[0], 10, "40 ns over 4 tokens");
        assert_eq!(route_cheapest_of(&costs([5, 4, 0, 0])), Some(1));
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
        costs.observe(&Observation { tokens: 4, elapsed_ns: 1000, busy_ns: 700 }, SELECT_GPU);
        assert_eq!(costs.latency_ns[SELECT_GPU], 250);
        assert_eq!(route_cheapest(Some(&costs)), Some(SELECT_GPU));
    }

    #[test]
    fn a_step_with_no_token_never_stores_a_zero_latency() {
        // Zero means "unknown" to `route`; a division by zero must not look
        // like an unmeasured tier, and must not be stored as free.
        let mut costs = Costs::default();
        costs.observe(&Observation { tokens: 0, elapsed_ns: 5000, busy_ns: 900 }, SELECT_GPU);
        assert_eq!(costs.latency_ns[SELECT_GPU], 0);
        assert_eq!(route_cheapest(Some(&costs)), None, "still unmeasured");
        assert_eq!(costs.bytes_per_second[SELECT_GPU], 900, "busy time was kept");
    }

    #[test]
    fn a_measured_tier_is_never_free() {
        let mut costs = Costs::default();
        costs.observe(&Observation { tokens: 1000, elapsed_ns: 100, busy_ns: 0 }, SELECT_CPU);
        assert_eq!(costs.latency_ns[SELECT_CPU], 1, "sub-nanosecond is one");
    }

    #[test]
    fn an_out_of_range_slot_changes_nothing() {
        let mut costs = Costs::default();
        costs.observe(&Observation { tokens: 1, elapsed_ns: 10, busy_ns: 5 }, 9);
        assert_eq!(costs.latency_ns, [0; 4]);
    }

    #[test]
    fn plan_composes_fill_and_batch() {
        let queue = queue(4, 8, 8);
        let request = Request { work: 8, ..Default::default() };
        // Four Requests want two rows each and all four fit, so `fill` offers
        // four; the budget then bounds the Step to two rows' worth of work.
        assert_eq!(fill(&queue), (4, 8));
        assert_eq!(plan(&queue, &request, 2, 512), Plan { rows: 2, chunk: 2, tokens: 0 });
        // Given the whole budget the Step still takes only what the queue has.
        let wide = plan(&queue, &request, 512, 512);
        assert_eq!(wide.chunk, 8);
        assert!(wide.rows <= 4, "never more Requests than are waiting");
    }

    #[test]
    fn an_empty_queue_plans_nothing() {
        let plan = plan(&queue(0, 0, 8), &Request::default(), 512, 512);
        assert_eq!(plan, Plan::default());
    }


}
