// SPDX-License-Identifier: MIT
//! SLO-aware admission across models (docs/osdi/experiments.md RQ1), the
//! table the owner's admission (`server::stage::admit_ready`) reads each
//! pass. Requests for several models compete for the GPU and the one VRAM
//! budget. The table orders every pending request across Instances by its
//! deadline (`X-Deadline-Ms`) and, for a request whose Instance is parked,
//! decides from that Instance's measured wake (`Instance::observe_wake`)
//! whether to wake it now, to defer the wake behind requests due earlier,
//! or to report it late. It drops and refuses nothing: every request is
//! still served, and the table only orders them.

/// One complete request body waiting for admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pending {
    /// The caller's name for it (the connection slot). Ties go by it.
    pub key: usize,
    /// The Instance it is routed to.
    pub instance: u64,
    /// Its deadline on the owner clock (`X-Deadline-Ms`); None without one.
    pub deadline: Option<u64>,
    /// Its Instance is parked: a wake comes before its admission.
    pub parked: bool,
    /// That Instance's last measured wake, prepare through ready
    /// (`policy::budget::Measured::wake_ns`). 0 until it has woken once,
    /// which counts as no wake time, so its first wake measures it.
    pub wake_ns: u64,
}

/// What the owner does with one request this pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Its Instance is resident: admit it, in table order.
    Admit,
    /// Wake its parked Instance now.
    Wake,
    /// Keep its Instance parked this pass: a request ahead of it in the
    /// table that can still meet its deadline is yet to be served by this
    /// pass (a resident one, or another model's wake). It wakes on a later
    /// pass, once none is.
    Defer,
}

/// One row of the table: a request and the owner's decision for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub pending: Pending,
    pub decision: Decision,
    /// Its deadline can no longer be met: it has passed for a resident
    /// request, or the measured wake ends after it for a parked one. A late
    /// request is still served, after every request that can meet its own.
    pub late: bool,
}

impl Row {
    /// A row the table has not decided yet.
    pub const fn new(pending: Pending) -> Self {
        Self {
            pending,
            decision: Decision::Admit,
            late: false,
        }
    }
}

/// The wake a request waits for before its admission: its Instance's
/// measured wake when parked, none when resident.
fn wake(p: &Pending) -> u64 {
    if p.parked {
        p.wake_ns
    } else {
        0
    }
}

/// The latest moment the request's service can start and still meet its
/// deadline: the deadline, less the measured wake when its Instance is
/// parked. None without a deadline.
pub fn start_by(p: &Pending) -> Option<u64> {
    p.deadline.map(|deadline| deadline.saturating_sub(wake(p)))
}

/// Whether the request's deadline can no longer be met at `now`: a wake
/// started now (none for a resident request) ends after it.
pub fn late(now: u64, p: &Pending) -> bool {
    p.deadline
        .is_some_and(|deadline| now.saturating_add(wake(p)) > deadline)
}

/// Fill the table at `now`: order `rows` and decide each one.
///
/// The order: requests that can still meet their deadline, by `start_by`
/// (a parked model's request ranks by when its wake must start, so its wake
/// time counts); then late ones, by deadline; then requests without a
/// deadline. Ties go by key. This assigns the inter-Instance positions and
/// wake decisions. Within those positions, each Instance tries its own
/// earliest deadline first, including one already missed: a newly arriving
/// on-time request must not keep taking a freed slot from an older waiter.
///
/// A resident model's request is admitted. A parked model's request wakes
/// its Instance now unless a request ahead of it that can still meet its
/// deadline is yet to be served by this pass: a resident one, or another
/// model's wake. Then it defers. An on-time parked request has ahead of it
/// only requests due no later than its own `start_by`, so deferring behind
/// them leaves its wake time to start; a late one and one without a
/// deadline wait behind every on-time one. Rows of one Instance take the
/// decision of its first row, since one wake serves them all.
pub fn table(now: u64, rows: &mut [Row]) {
    for row in rows.iter_mut() {
        row.late = late(now, &row.pending);
    }
    rows.sort_unstable_by_key(|row| {
        let p = &row.pending;
        match (p.deadline, row.late) {
            (Some(_), false) => (0u8, start_by(p).unwrap_or(0), p.key),
            (Some(deadline), true) => (1, deadline, p.key),
            (None, _) => (2, 0, p.key),
        }
    });
    // Whether an on-time request ahead is yet to be served by this pass.
    let mut ahead = false;
    for at in 0..rows.len() {
        let p = rows[at].pending;
        let decision = if !p.parked {
            Decision::Admit
        } else if let Some(first) = rows[..at]
            .iter()
            .find(|row| row.pending.parked && row.pending.instance == p.instance)
        {
            first.decision
        } else if ahead {
            Decision::Defer
        } else {
            Decision::Wake
        };
        rows[at].decision = decision;
        ahead |= p.deadline.is_some() && !rows[at].late && decision != Decision::Defer;
    }
    order_within_instances(rows);
}
/// Preserve every Instance's positions in the cross-model order, and each
/// row's already-decided wake/late observation; reorder only its own attempts.
fn order_within_instances(rows: &mut [Row]) {
    for at in 0..rows.len() {
        let instance = rows[at].pending.instance;
        let oldest = (at..rows.len())
            .filter(|&i| rows[i].pending.instance == instance)
            .min_by_key(|&i| {
                let p = &rows[i].pending;
                (p.deadline.is_none(), p.deadline.unwrap_or(0), p.key)
            })
            .unwrap();
        rows.swap(at, oldest);
    }
}

#[cfg(test)]
mod tests {
    use super::Decision::{Admit, Defer, Wake};
    use super::*;
    fn row(key: usize, instance: u64, deadline: Option<u64>, parked: bool, wake_ns: u64) -> Row {
        Row::new(Pending {
            key,
            instance,
            deadline,
            parked,
            wake_ns,
        })
    }
    fn decided<const N: usize>(now: u64, mut rows: [Row; N]) -> [(usize, Decision, bool); N] {
        table(now, &mut rows);
        rows.map(|row| (row.pending.key, row.decision, row.late))
    }
    #[test]
    fn two_models_are_admitted_by_deadline_across_instances() {
        let rows = [
            row(0, 1, Some(900), false, 0),
            row(1, 2, Some(300), false, 0),
            row(2, 1, Some(600), false, 0),
        ];
        // Earliest deadline first, whichever model and slot it came in on.
        assert_eq!(
            decided(100, rows),
            [(1, Admit, false), (2, Admit, false), (0, Admit, false)]
        );
        // Model 1 keeps its cross-model positions, but its older missed
        // deadline takes its own first slot before its newer on-time one.
        assert_eq!(
            decided(700, rows),
            [(2, Admit, true), (1, Admit, true), (0, Admit, false)]
        );
    }
    #[test]
    fn a_parked_model_wakes_when_its_measured_wake_meets_the_deadline() {
        // At 1000: model 1's wake of 500 ends at 1500, before its deadline
        // 2000; model 2's wake of 500 ends after its deadline 1200.
        let meets = row(0, 1, Some(2_000), true, 500);
        let misses = row(1, 2, Some(1_200), true, 500);
        assert!(!late(1_000, &meets.pending) && late(1_000, &misses.pending));
        assert_eq!(start_by(&meets.pending), Some(1_500));
        // The one that can meet it wakes; the late one defers behind it.
        assert_eq!(
            decided(1_000, [misses, meets]),
            [(0, Wake, false), (1, Defer, true)]
        );
        // Once no on-time wake is ahead, the late one wakes: still served.
        assert_eq!(decided(1_000, [misses]), [(1, Wake, true)]);
        // Unmeasured, model 2's wake counts as none: its deadline 1200 is
        // before model 1's latest wake start 1500, so it goes first.
        let unmeasured = row(1, 2, Some(1_200), true, 0);
        assert_eq!(
            decided(1_000, [meets, unmeasured]),
            [(1, Wake, false), (0, Defer, false)]
        );
    }
    #[test]
    fn a_wake_defers_behind_resident_requests_due_before_it_must_start() {
        // Model 1 is parked, deadline 2000, wake 500: it must start by 1500.
        let parked = row(0, 1, Some(2_000), true, 500);
        // A resident request due at 1300 goes first and the wake waits.
        let earlier = row(1, 2, Some(1_300), false, 0);
        assert_eq!(
            decided(1_000, [parked, earlier]),
            [(1, Admit, false), (0, Defer, false)]
        );
        // Due at 1800, before the parked deadline but after its latest wake
        // start: the wake goes first.
        let later = row(2, 2, Some(1_800), false, 0);
        assert_eq!(
            decided(1_000, [later, parked]),
            [(0, Wake, false), (2, Admit, false)]
        );
        // Admitted on this pass, the earlier one no longer holds the wake.
        assert_eq!(decided(1_000, [parked]), [(0, Wake, false)]);
        // Nor does it once its own deadline has passed unserved.
        assert_eq!(
            decided(1_400, [parked, earlier]),
            [(0, Wake, false), (1, Admit, true)]
        );
    }
    #[test]
    fn requests_without_a_deadline_go_last() {
        let resident = row(0, 1, None, false, 0);
        let due = row(1, 2, Some(500), false, 0);
        let parked = row(2, 3, None, true, 50);
        let overdue = row(3, 4, Some(50), false, 0);
        assert_eq!(
            decided(100, [resident, due, parked, overdue]),
            [
                (1, Admit, false),
                (3, Admit, true),
                (0, Admit, false),
                (2, Defer, false)
            ]
        );
        // With nothing on time ahead of it, the parked one wakes, last.
        assert_eq!(
            decided(100, [parked, resident, overdue]),
            [(3, Admit, true), (0, Admit, false), (2, Wake, false)]
        );
    }
    #[test]
    fn rows_of_one_parked_instance_share_its_wake() {
        // Model 1's second request ranks behind a resident one, but the
        // wake its first request starts serves both.
        let first = row(0, 1, Some(1_000), true, 100);
        let resident = row(1, 2, Some(950), false, 0);
        let second = row(2, 1, Some(2_000), true, 100);
        assert_eq!(
            decided(0, [second, resident, first]),
            [(0, Wake, false), (1, Admit, false), (2, Wake, false)]
        );
    }
    #[test]
    fn an_older_missed_deadline_gets_the_next_real_request_slot_before_a_new_arrival() {
        use crate::server::{admit::admit, body::Request};
        let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 4);
        let prompt = [1u32];
        let mut id = 1;
        while instance.available_admissions() > 1 {
            let request = [Request {
                id,
                tokens: 1,
                budget: 1,
                prompt: &prompt,
            }];
            let mut handles = [crate::Handle {
                slot: 0,
                generation: 0,
            }];
            assert_eq!(
                admit(&mut instance, 1, 0, None, &request, &mut handles)
                    .unwrap()
                    .0,
                1
            );
            id += 1;
        }
        assert_eq!(instance.available_admissions(), 1);
        let mut pending = [
            row(10, 1, Some(10), false, 0),
            row(20, 1, Some(1000), false, 0),
        ];
        table(100, &mut pending);
        let mut accepted = alloc::vec::Vec::new();
        for row in pending {
            let request = [Request {
                id: row.pending.key as u32,
                tokens: 1,
                budget: 1,
                prompt: &prompt,
            }];
            let mut handles = [crate::Handle {
                slot: 0,
                generation: 0,
            }];
            let (count, refused) = admit(
                &mut instance,
                2,
                100,
                row.pending.deadline,
                &request,
                &mut handles,
            )
            .unwrap();
            if count == 1 {
                accepted.push(row.pending.key);
            } else {
                assert_eq!(refused, Some((0, crate::Error::Capacity)));
            }
        }
        assert_eq!(accepted, alloc::vec![10]);
        assert_eq!(instance.available_admissions(), 0);
        assert_eq!(instance.state(), crate::InstanceState::Ready);
    }
    #[test]
    fn local_deadline_order_keeps_cross_model_positions_and_original_wake_decisions() {
        let mut pending = [
            row(0, 1, Some(10), true, 50),
            row(1, 1, Some(500), true, 50),
            row(2, 2, Some(200), false, 0),
            row(3, 3, None, true, 50),
        ];
        table(100, &mut pending);
        // Global order before local repair is [2,1,0,3]. Model 1's earlier
        // deadline takes its own first position; the on-time model 2 stays
        // first, and both model-1 rows keep their common Defer decision.
        assert_eq!(
            pending.map(|r| (r.pending.key, r.decision, r.late)),
            [
                (2, Admit, false),
                (0, Defer, true),
                (1, Defer, false),
                (3, Defer, false)
            ]
        );
    }
}
