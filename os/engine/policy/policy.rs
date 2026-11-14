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

use core::ffi::c_void;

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

/// Returned for a null or inconsistent argument, matching the C contract.
pub const INVALID: i32 = -22;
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

/// # Safety
/// `costs` and `variant` must be null or valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn mos_policy_route_cheapest(
    _state: *mut c_void,
    costs: *const Costs,
    variant: *mut i32,
) -> i32 {
    if costs.is_null() || variant.is_null() {
        return INVALID;
    }
    match route_cheapest(Some(unsafe { &*costs })) {
        Some(v) => {
            unsafe { variant.write(v as i32) };
            1
        }
        None => 0,
    }
}

/// # Safety
/// `request`, `rows` and `chunk` must be null or valid for the call.
#[no_mangle]
pub unsafe extern "C" fn mos_policy_batch_work(
    _state: *mut c_void,
    request: *const Request,
    budget: u64,
    rows: *mut u32,
    chunk_capacity: u64,
    chunk: *mut u64,
) -> i32 {
    if request.is_null() || rows.is_null() || chunk.is_null() {
        return INVALID;
    }
    let (count, size) = batch_work(unsafe { &*request }, budget, chunk_capacity);
    unsafe {
        rows.write(count);
        chunk.write(size);
    }
    1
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