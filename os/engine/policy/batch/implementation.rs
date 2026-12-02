// SPDX-License-Identifier: MIT
//! Serving batch planning from ready requests to committed Step inputs.

use super::super::StepRound;
use crate::{Error, Handle, Result, Work};
use crate::engine::objects::{Phase, Policy, StepBudget};
use alloc::vec::Vec;

/// Stable identity of one admitted Request in the planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct RequestKey {
    pub session: u64,
    pub request: u32,
    pub handle: Handle,
}

/// Owner-ready candidates and useful progress for the current turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ReadyRequest {
    pub key: RequestKey,
    /// Useful progress of the exact next action whose pass costs are listed.
    pub ready_tokens: u32,
    /// Policy cap on extra verification rows; zero keeps only target progress.
    pub proposals: u32,
}

/// Exact cost of one ready action in one model pass.
///
/// C8 supplies these values from the selected shape. C4 never infers model
/// geometry from a useful-token count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PassDemand {
    pub request: RequestKey,
    pub pass: u16,
    pub target_rows: u32,
    pub target_query_work: u64,
}

/// One bound Instance's ready Requests and exact per-pass costs.
#[derive(Clone, Copy, Debug)]
pub struct ReadySnapshot<'a> {
    pub ready_requests: &'a [ReadyRequest],
    /// Costs grouped in Request order. Repeating the first pass starts another
    /// complete action: mandatory progress first, then policy preferences.
    pub pass_demands: &'a [PassDemand],
}

/// One pass's independent physical limits.
///
/// Useful token progress is intentionally not stored here: physical rows and
/// attention query work are different capacities, particularly for prompt
/// waves and speculative verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PassLimit {
    pub pass: u16,
    pub physical_rows: u32,
    pub query_work: u64,
    pub per_request_rows: u32,
}

/// The independent limits handed to one planner turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBudget<'a> {
    /// Existing model round whose exact pass costs C8 supplied.
    pub round: StepRound,
    /// Logical progress the turn may make.
    pub useful_tokens: u64,
    /// Per-pass kernel/table limits. These do not add into useful tokens.
    pub passes: &'a [PassLimit],
    /// The model's existing shared-round capacity.
    pub batch_slots: u32,
}



/// Owner policy inputs for the same turn as the physical pass budget.
#[derive(Clone, Copy)]
pub struct RowPolicy {
    pub cursor: usize,
    pub slots: usize,
    pub policy: Policy,
    pub last_phase: Option<Phase>,
    pub mixed: bool,
    pub max_batch: usize,
    pub budget: StepBudget,
}

/// One selected Request in a batch intent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PlanEntry {
    pub request: RequestKey,
    pub useful_tokens: u32,
}

/// An immutable view of a planner result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchIntent<'a> {
    pub round: StepRound,
    pub entries: &'a [PlanEntry],
    pub(crate) passes: &'a [PassDemand],
}

impl BatchIntent<'_> {
    /// Freeze selected original Requests and their logical progress together.
    /// The owner calls this before acceptance; their posted Work rows then
    /// take useful_tokens while the Request keeps its original prompt count.
    pub(crate) fn select(&self, work: &mut [Work], ready: &mut [ReadyRequest]) -> usize {
        let mut selected = 0;
        let mut entries = self.entries.iter().peekable();
        for at in 0..work.len() {
            if let Some(entry) = entries.next_if(|entry| entry.request == ready[at].key) {
                work[selected] = work[at];
                ready[selected] = ReadyRequest { ready_tokens: entry.useful_tokens, ..ready[at] };
                selected += 1;
            }
        }
        selected
    }

    /// Exact physical target rows already charged for this selected input.
    /// C8 consumes the frozen allocation instead of replanning after selection.
    pub fn target_rows(&self, handle: Handle, request: u32) -> Result<u32> {
        self.pass_rows(handle, request, 0).ok_or(Error::Invalid)
    }

    /// Physical rows of the exact selected pass; absent passes do not execute.
    pub fn pass_rows(&self, handle: Handle, request: u32, pass: u16) -> Option<u32> {
        self.passes.iter().find(|p| p.pass == pass && p.request.handle == handle
            && p.request.request == request).map(|p| p.target_rows)
    }

}

/// Reusable storage for batch intents.
///
/// Capacity is allocated once when the Instance planner is made. Each plan
/// overwrites that allocation, so planning a Step does not grow another arena.
pub struct Planner {
    entries: Vec<PlanEntry>,
    passes: Vec<PassDemand>,
    remaining: Vec<PassLimit>,
    entry_limit: usize,
    pass_limit: usize,
    turn: StepRound,
    decode_prefix: usize,
    row_limits: [usize; 3],
}

impl Planner {
    pub fn new(entry_limit: usize, pass_limit: usize) -> Result<Self> {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(entry_limit)
            .map_err(|_| Error::Capacity)?;
        let mut passes = Vec::new();
        passes
            .try_reserve_exact(pass_limit)
            .map_err(|_| Error::Capacity)?;
        let mut remaining = Vec::new();
        remaining
            .try_reserve_exact(pass_limit)
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            entries,
            passes,
            remaining,
            entry_limit,
            pass_limit,
            turn: StepRound::Slots,
            decode_prefix: 0,
            row_limits: [usize::MAX; 3],
        })
    }

    pub(crate) fn capacity(&self) -> (usize, usize) {
        (self.entry_limit, self.pass_limit)
    }

    /// Order slot-ordered candidates for C8 facts, without truncating a batch.
    /// Phase fairness chooses the anchor; native causal rows keep decode first.
    pub(crate) fn order(
        &mut self, work: &mut [Work], ready: &mut [ReadyRequest], policy: RowPolicy,
        info: impl Fn(Handle) -> (Work, u64),
    ) -> Option<(Phase, usize, usize)> {
        // Reuse the intent arena for candidate progress until pass facts arrive.
        self.entries.clear();
        for r in ready.iter() {
            let (w, _) = info(r.key.handle);
            let useful_tokens = if w.position < w.count {
                r.ready_tokens.min(policy.budget.prefill_tokens)
            } else { r.ready_tokens };
            if useful_tokens != 0 {
                self.entries.push(PlanEntry { request: r.key, useful_tokens });
            }
        }
        let phase = |w: Work| if w.position < w.count { Phase::Prefill } else { Phase::Decode };
        let rank = |h: Handle| (h.slot as usize + policy.slots - policy.cursor) % policy.slots;
        let first = self.entries.iter().min_by_key(|e| {
            let (w, deadline) = info(e.request.handle);
            let p = phase(w);
            let priority = if policy.mixed { p != Phase::Prefill }
                else { policy.max_batch > 1 && policy.last_phase == Some(p) };
            let deadline = if policy.policy == Policy::Deadline && !(policy.mixed && p == Phase::Prefill) {
                deadline
            } else { 0 };
            (priority, deadline, rank(w.handle))
        })?.request.handle;
        let phase = phase(info(first).0);
        let mixing = policy.mixed && phase == Phase::Prefill;
        let start = self.entries.partition_point(|e| e.request.handle.slot < first.slot);
        let rotated = self.entries[start..].iter().chain(self.entries[..start].iter());
        let mut count = 0;
        self.decode_prefix = 0;
        for class in 0..if mixing { 2 } else { 1 } {
            for e in rotated.clone() {
                let (w, _) = info(e.request.handle);
                let decode = w.position >= w.count;
                if if mixing { decode == (class == 0) } else { decode == (phase == Phase::Decode) } {
                    work[count] = w;
                    ready[count] = ReadyRequest { key: e.request, ready_tokens: e.useful_tokens, proposals: 0 };
                    self.decode_prefix += usize::from(decode);
                    count += 1;
                }
            }
        }
        self.row_limits = [policy.budget.decode_batch.min(if mixing {
            policy.max_batch.saturating_sub(1)
        } else { policy.max_batch }), policy.budget.prefill_batch, policy.max_batch];
        Some((phase, count, first.slot as usize))
    }

    /// The owner borrows this allocation after `plan_next` succeeds.
    pub(crate) fn intent(&self) -> BatchIntent<'_> {
        BatchIntent {
            round: self.turn,
            entries: &self.entries,
            passes: &self.passes,
        }
    }

    /// Select exact ready actions under independent useful-token and per-pass
    /// limits. The snapshot order is the owner's SLO order. No model geometry
    /// is inferred here and no execution or state owner is advanced.
    pub fn plan_next<'a>(
        &'a mut self,
        ready: &ReadySnapshot<'_>,
        budget: TokenBudget<'_>,
    ) -> Result<BatchIntent<'a>> {
        self.turn = budget.round;
        self.entries.clear();
        self.passes.clear();
        self.remaining.clear();
        self.remaining.extend_from_slice(budget.passes);
        if budget.useful_tokens == 0 {
            return Ok(self.intent());
        }
        let entry_cap = match budget.round {
            StepRound::Slots => usize::try_from(budget.batch_slots).map_err(|_| Error::Capacity)?,
            StepRound::Window | StepRound::Prefill => 1,
        }
        .min(self.entry_limit).min(self.row_limits[2]);
        let (mut useful_left, mut pass_count) = (budget.useful_tokens, 0);
        // Admit mandatory progress before spending spare capacity on proposals.
        // Write final actions once in Request order, after mandatory capacity is charged.
        for proposals in [false, true] {
            let mut pending = ready.pass_demands;
            let mut selected = 0;
            let mut classes = [0; 2];
            for (index, request) in ready.ready_requests.iter().enumerate() {
                let count = pending.iter().take_while(|d| d.request == request.key).count();
                let (demands, rest) = pending.split_at(count);
                pending = rest;
                let class = usize::from(index >= self.decode_prefix);
                let useful = u64::from(request.ready_tokens);
                let mut actions = demands.chunk_by(|_, next| next.pass != demands[0].pass);
                let base = actions.next().unwrap_or(&[]);
                let old = if proposals {
                    if self.entries.get(selected).is_none_or(|e| e.request != request.key) { continue; }
                    base
                } else {
                    if self.entries.len() == entry_cap { break; }
                    if useful == 0 || useful > useful_left
                        || classes[class] == self.row_limits[class] { continue; }
                    &[][..]
                };
                let fits = |action: &&[PassDemand]| !action.is_empty() && action.iter().all(|demand| {
                    self.remaining.iter().find(|limit| limit.pass == demand.pass).is_some_and(|limit| {
                        let prior = old.iter().find(|d| d.pass == demand.pass)
                            .copied().unwrap_or_default();
                        demand.target_rows != 0 && demand.target_rows <= limit.per_request_rows
                            && demand.target_rows <= limit.physical_rows + prior.target_rows
                            && demand.target_query_work <= limit.query_work + prior.target_query_work
                    })
                });
                let chosen = if proposals {
                    actions.filter(|action| action[0].target_rows.saturating_sub(base[0].target_rows)
                        <= request.proposals).find(fits).unwrap_or(base)
                } else if fits(&base) { base } else { continue };
                if !proposals {
                    self.entries.push(PlanEntry { request: request.key, useful_tokens: request.ready_tokens });
                    useful_left -= useful;
                    classes[class] += 1;
                }
                pass_count = pass_count - old.len() + chosen.len();
                if pass_count > self.pass_limit { return Err(Error::Capacity); }
                if proposals { self.passes.extend_from_slice(chosen); }
                selected += 1;
                if core::ptr::eq(old, chosen) { continue; }
                for limit in &mut self.remaining {
                    let cost = |action: &[PassDemand]| action.iter().find(|d| d.pass == limit.pass)
                        .copied().unwrap_or_default();
                    let (prior, next) = (cost(old), cost(chosen));
                    limit.physical_rows = limit.physical_rows + prior.target_rows - next.target_rows;
                    limit.query_work = limit.query_work + prior.target_query_work - next.target_query_work;
                }
            }
        }
        Ok(self.intent())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_candidates_reach_pass_planning_before_batch_limits() {
        let mut ready = [next_request(0), next_request(1), next_request(2)];
        ready[0].ready_tokens = 5;
        let mut work = ready.map(|r| Work {
            handle: r.key.handle, request: r.key.request, position: 0, count: 5, token: 7,
        });
        let mut planner = Planner::new(3, 3).unwrap();
        let order = RowPolicy {
            cursor: 0, slots: 3, policy: Policy::Deadline, last_phase: None, mixed: false,
            max_batch: 2, budget: StepBudget { prefill_tokens: 5, prefill_batch: 2, decode_batch: 2 },
        };
        let candidates = work;
        let info = |h: Handle| (candidates[h.slot as usize], u64::from(h.slot));
        assert_eq!(planner.order(&mut work, &mut ready, order, info), Some((Phase::Prefill, 3, 0)));
        let demands = ready.map(|r| PassDemand {
            request: r.key, pass: 0, target_rows: r.ready_tokens, target_query_work: u64::from(r.ready_tokens),
        });
        let limits = [PassLimit { pass: 0, physical_rows: 2, query_work: 2, per_request_rows: 5 }];
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands },
            TokenBudget { round: StepRound::Slots, useful_tokens: 2, passes: &limits, batch_slots: 3 }).unwrap();
        assert_eq!(intent.select(&mut work, &mut ready), 2);
        assert_eq!(work.map(|w| w.handle.slot)[..2], [1, 2]);
    }

    #[test]
    fn one_plan_keeps_phase_fairness_and_the_native_decode_prefix() {
        let mut ready = core::array::from_fn::<_, 5, _>(|i| next_request(i as u32));
        ready[1].ready_tokens = 9;
        ready[3].ready_tokens = 9;
        let mut work = ready.map(|r| Work {
            handle: r.key.handle, request: r.key.request, position: if r.key.handle.slot % 2 == 0 { 9 } else { 0 }, count: 9, token: 7,
        });
        let mut planner = Planner::new(5, 5).unwrap();
        let candidates = work;
        let info = |h: Handle| (candidates[h.slot as usize], 10 - u64::from(h.slot));
        let order = RowPolicy {
            cursor: 2, slots: 5, policy: Policy::Deadline, last_phase: Some(Phase::Decode), mixed: true,
            max_batch: 3, budget: StepBudget { prefill_tokens: 2, prefill_batch: 1, decode_batch: 3 },
        };
        assert_eq!(planner.order(&mut work, &mut ready, order, info), Some((Phase::Prefill, 5, 3)));
        assert_eq!(work.map(|w| w.handle.slot), [4, 0, 2, 3, 1]);
        assert_eq!(ready.map(|r| r.ready_tokens), [1, 1, 1, 2, 2]);
        let demands = ready.map(|r| PassDemand {
            request: r.key, pass: 0, target_rows: r.ready_tokens, target_query_work: 0,
        });
        let limits = [PassLimit { pass: 0, physical_rows: 4, query_work: 0, per_request_rows: 2 }];
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands },
            TokenBudget { round: StepRound::Slots, useful_tokens: 4, passes: &limits, batch_slots: 5 }).unwrap();
        assert_eq!(intent.select(&mut work, &mut ready), 3);
        assert_eq!(work.map(|w| w.handle.slot)[..3], [4, 0, 3]);
        assert_eq!(planner.order(&mut work[..3], &mut ready[..3], RowPolicy { mixed: false, ..order }, info),
            Some((Phase::Prefill, 1, 3)));
        assert_eq!(planner.order(&mut work[..1], &mut ready[..1], RowPolicy {
            budget: StepBudget { prefill_tokens: 0, ..order.budget }, ..order
        }, info), None);
    }

    #[test]
    fn planner_storage_is_reused_and_intent_borrows_selected_allocations() {
        let mut planner = Planner::new(2, 3).unwrap();
        let entry_storage = planner.entries.as_ptr();
        let pass_storage = planner.passes.as_ptr();
        let requests = [(0, 2), (1, 7)].map(|(slot, useful)| ReadyRequest {
            ready_tokens: useful,
            ..next_request(slot)
        });
        let demands = [(0, 2, 3), (1, 9, 11)].map(|(i, rows, query)| PassDemand {
            request: requests[i].key,
            pass: 2,
            target_rows: rows,
            target_query_work: query,
        });
        let ready = ReadySnapshot {
            ready_requests: &requests,
            pass_demands: &demands,
        };
        let limits = [PassLimit {
            pass: 2,
            physical_rows: 32,
            query_work: 64,
            per_request_rows: 16,
        }];
        let budget = TokenBudget {
            round: StepRound::Slots,
            useful_tokens: 9,
            passes: &limits,
            batch_slots: 2,
        };
        let intent = planner.plan_next(&ready, budget).unwrap();
        assert_eq!(intent.round, StepRound::Slots);
        assert_eq!(intent.entries.len(), 2);
        assert_eq!(intent.passes.len(), 2);
        assert_eq!(
            (
                intent.entries[0].useful_tokens,
                intent.entries[1].useful_tokens
            ),
            (2, 7)
        );
        assert_eq!(
            (intent.passes[0].target_rows, intent.passes[1].target_rows),
            (2, 9)
        );

        assert_eq!(intent.entries.as_ptr(), entry_storage);
        assert_eq!(intent.passes.as_ptr(), pass_storage);
        assert_eq!(intent.passes[0].pass, 2);

        let empty = planner
            .plan_next(
                &ready,
                TokenBudget {
                    round: StepRound::Window,
                    useful_tokens: 0,
                    ..budget
                },
            )
            .unwrap();
        assert!(empty.entries.is_empty());
        assert!(empty.passes.is_empty());
        assert_eq!(planner.entries.as_ptr(), entry_storage, "entry arena");
        assert_eq!(planner.passes.as_ptr(), pass_storage, "pass arena");
        let mut narrow = Planner::new(2, 1).unwrap();
        let narrow_storage = narrow.passes.as_ptr();
        assert_eq!(
            narrow.plan_next(&ready, budget).err(),
            Some(Error::Capacity)
        );
        assert_eq!(narrow.passes.as_ptr(), narrow_storage);
        assert!(narrow.passes.is_empty(), "failed mandatory admission publishes no partial passes");
        let empty = narrow.plan_next(&ready, TokenBudget { useful_tokens: 0, ..budget }).unwrap();
        assert!(empty.entries.is_empty());
        assert!(empty.passes.is_empty());
        assert_eq!(empty.passes.as_ptr(), narrow_storage);
    }

    fn next_request(slot: u32) -> ReadyRequest {
        ReadyRequest {
            key: RequestKey {
                session: 1,
                request: slot + 10,
                handle: Handle { slot },
            },
            ready_tokens: 1,
            proposals: 2,
            ..ReadyRequest::default()
        }
    }


    #[test]
    fn every_pass_must_fit_before_a_request_is_selected() {
        let requests = [next_request(0), next_request(1)];
        let mut demands = [
            PassDemand {
                request: requests[0].key,
                pass: 1,
                target_rows: 1,
                ..PassDemand::default()
            },
            PassDemand {
                request: requests[0].key,
                pass: 2,
                target_rows: 1,
                ..PassDemand::default()
            },
            PassDemand {
                request: requests[1].key,
                pass: 1,
                target_rows: 1,
                ..PassDemand::default()
            },
            PassDemand {
                request: requests[1].key,
                pass: 2,
                target_rows: 1,
                ..PassDemand::default()
            },
        ];
        let ready = ReadySnapshot {
            ready_requests: &requests,
            pass_demands: &demands,
        };
        let limits = [
            PassLimit {
                pass: 1,
                physical_rows: 2,
                query_work: 0,
                per_request_rows: 1,
            },
            PassLimit {
                pass: 2,
                physical_rows: 1,
                query_work: 0,
                per_request_rows: 1,
            },
        ];
        let mut planner = Planner::new(2, 4).unwrap();
        let intent = planner
            .plan_next(
                &ready,
                TokenBudget {
                    round: StepRound::Slots,
                    useful_tokens: 2,
                    passes: &limits,
                    batch_slots: 2,
                },
            )
            .unwrap();
        assert_eq!(intent.entries.len(), 1);
        assert_eq!(intent.passes.len(), 2);
        assert_eq!(intent.entries[0].request, requests[0].key);
        demands[0].target_rows = 2;
        let intent = planner.plan_next(
            &ReadySnapshot { ready_requests: &requests, pass_demands: &demands },
            TokenBudget { round: StepRound::Slots, useful_tokens: 2, passes: &limits, batch_slots: 2 },
        ).unwrap();
        let mut work = requests.map(|r| Work {
            handle: r.key.handle,
            request: r.key.request, position: 0, count: 64, token: 7,
        });
        let mut selected = requests;
        assert_eq!(intent.select(&mut work, &mut selected), 1);
        assert_eq!(work[0].handle.slot, requests[1].key.handle.slot);
        assert_eq!(work[0].count, 64);
        assert_eq!(selected[0].ready_tokens, intent.entries[0].useful_tokens);

    }

    #[test]
    fn proposal_preferences_use_spare_pass_capacity_after_all_mandatory_rows() {
        // Each preference is a complete target/prime/second action, with the
        // exact query work for that window. Requests 1 and 2 have no advice.
        let requests = [next_request(0), next_request(1), next_request(2)];
        let action = |request: usize, rows: u32| [
            PassDemand { request: requests[request].key, pass: 0, target_rows: rows,
                target_query_work: u64::from(rows * (10 + rows)) },
            PassDemand { request: requests[request].key, pass: 1, target_rows: rows,
                target_query_work: u64::from(rows * (10 + rows)) },
            PassDemand { request: requests[request].key, pass: 2, target_rows: 1,
                target_query_work: u64::from(11 + rows) },
        ];
        let demands: Vec<_> = [(0, 1), (0, 3), (0, 2), (1, 1), (2, 1)].into_iter()
            .flat_map(|(request, rows)| action(request, rows)).collect();
        let snapshot = ReadySnapshot { ready_requests: &requests, pass_demands: &demands };
        let mut planner = Planner::new(3, 9).unwrap();
        let storage = (planner.entries.as_ptr(), planner.passes.as_ptr());
        for (rows, query, prime_rows, per_request, expected) in [
            (3, 100, 20, 3, 1), // every Request retains its target row
            (4, 100, 20, 3, 2), // a partial proposal fits
            (5, 100, 20, 3, 3), // the preferred full window fits
            (5, 46, 20, 3, 2),  // independent query-work ceiling
            (5, 100, 4, 3, 2),  // independent prime-pass ceiling
            (5, 100, 20, 1, 1), // per-Request cap disables proposals
        ] {
            let limits = [
                PassLimit { pass: 0, physical_rows: rows, query_work: query, per_request_rows: per_request },
                PassLimit { pass: 1, physical_rows: prime_rows, query_work: 100, per_request_rows: 3 },
                PassLimit { pass: 2, physical_rows: 3, query_work: 100, per_request_rows: 1 },
            ];
            let intent = planner.plan_next(&snapshot, TokenBudget {
                round: StepRound::Slots, useful_tokens: 3, passes: &limits, batch_slots: 3,
            }).unwrap();
            assert_eq!(intent.entries.len(), 3);
            assert_eq!(intent.passes.len(), 9);
            assert_eq!(intent.target_rows(requests[0].key.handle, requests[0].key.request), Ok(expected));
            for request in &requests[1..] {
                assert_eq!(intent.target_rows(request.key.handle, request.key.request), Ok(1));
            }
            assert!(intent.entries.iter().all(|entry| entry.useful_tokens == 1));
            assert_eq!(storage, (planner.entries.as_ptr(), planner.passes.as_ptr()));
        }
    }

    #[test]
    fn request_policy_caps_preserve_targets_and_charge_proposals_once() {
        let mut requests = [next_request(0), next_request(1), next_request(2)];
        let demands: Vec<_> = requests.iter().flat_map(|r| [1, 3, 2].map(|rows| PassDemand {
            request: r.key, pass: 0, target_rows: rows, target_query_work: u64::from(rows),
        })).collect();
        let limits = [PassLimit { pass: 0, physical_rows: 9, query_work: 9, per_request_rows: 3 }];
        let mut planner = Planner::new(3, 3).unwrap();
        for caps in [[0, 1, 2], [2, 0, 1], [0, 0, 0]] {
            for (request, cap) in requests.iter_mut().zip(caps) { request.proposals = cap; }
            let intent = planner.plan_next(&ReadySnapshot { ready_requests: &requests, pass_demands: &demands },
                TokenBudget { round: StepRound::Slots, useful_tokens: 3, passes: &limits, batch_slots: 3 }).unwrap();
            assert_eq!(intent.entries.len(), 3);
            for (request, cap) in requests.iter().zip(caps) {
                assert_eq!(intent.target_rows(request.key.handle, request.key.request), Ok(1 + cap));
            }
            assert_eq!(intent.entries.iter().map(|r| r.useful_tokens).sum::<u32>(), 3);
        }
    }

    #[test]
    fn proposals_with_different_pass_counts_keep_request_order_and_storage() {
        let requests = [next_request(0), next_request(1), next_request(2)];
        let mut demands = Vec::new();
        for (index, request) in requests.iter().enumerate() {
            for proposal in [false, true] {
                let count = if (index == 1) != proposal { 3 } else { 2 };
                for pass in 0..count {
                    demands.push(PassDemand {
                        request: request.key, pass,
                        target_rows: if proposal { 2 } else { 1 },
                        target_query_work: if proposal { 20 } else { 10 },
                    });
                }
            }
        }
        let limits = [0, 1, 2].map(|pass| PassLimit {
            pass, physical_rows: 6, query_work: 60, per_request_rows: 2,
        });
        let budget = TokenBudget {
            round: StepRound::Slots, useful_tokens: 3, passes: &limits, batch_slots: 3,
        };
        let snapshot = ReadySnapshot { ready_requests: &requests, pass_demands: &demands };
        let mut planner = Planner::new(3, 8).unwrap();
        let storage = planner.passes.as_ptr();
        for _ in 0..2 {
            let intent = planner.plan_next(&snapshot, budget).unwrap();
            assert_eq!(intent.entries.iter().map(|entry| entry.request).collect::<Vec<_>>(),
                requests.map(|request| request.key));
            assert_eq!(intent.passes.iter().map(|d| (d.request, d.pass, d.target_rows)).collect::<Vec<_>>(),
                [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
                    .map(|(request, pass)| (requests[request].key, pass, 2)));
            assert_eq!(intent.passes.as_ptr(), storage);
            assert_eq!(planner.remaining.iter().map(|limit| (limit.physical_rows, limit.query_work))
                .collect::<Vec<_>>(), [(0, 0), (0, 0), (2, 20)]);
        }
        let mut narrow = Planner::new(3, 7).unwrap();
        let storage = narrow.passes.as_ptr();
        assert_eq!(narrow.plan_next(&snapshot, budget).err(), Some(Error::Capacity));
        assert_eq!(narrow.passes.as_ptr(), storage);
        assert!(narrow.plan_next(&snapshot, TokenBudget { useful_tokens: 0, ..budget }).unwrap()
            .passes.is_empty());
    }

    #[test]
    fn proposal_replacements_preserve_later_targets_and_return_removed_pass_budgets() {
        let mut requests = [next_request(0), next_request(1), next_request(2), next_request(3)];
        requests[0].ready_tokens = 0;
        let demands: Vec<_> = [(0, 1, 1), (1, 2, 1), (1, 3, 2), (2, 3, 1),
            (2, 1, 2), (3, 2, 1), (3, 3, 2)].into_iter().flat_map(|(request, count, rows)| {
            let key = requests[request].key;
            (0..count).map(move |pass| PassDemand {
                request: key, pass, target_rows: rows, target_query_work: u64::from(rows * 10),
            })
        }).collect();
        let limits = [6, 5, 4].map(|rows| PassLimit {
            physical_rows: rows, query_work: u64::from(rows * 10), per_request_rows: 2,
            ..PassLimit::default()
        });
        let limits = core::array::from_fn::<_, 3, _>(|pass| PassLimit { pass: pass as u16, ..limits[pass] });
        let budget = TokenBudget { round: StepRound::Slots, useful_tokens: 3, passes: &limits, batch_slots: 4 };
        let mut planner = Planner::new(4, 8).unwrap();
        let storage = (planner.entries.as_ptr(), planner.passes.as_ptr(), planner.remaining.as_ptr());
        for cap in [2, 0, 2] {
            requests[1].proposals = cap;
            let snapshot = ReadySnapshot { ready_requests: &requests, pass_demands: &demands };
            let intent = planner.plan_next(&snapshot, budget).unwrap();
            assert_eq!(intent.entries.iter().map(|e| e.request).collect::<Vec<_>>(),
                requests[1..].iter().map(|r| r.key).collect::<Vec<_>>());
            let first = if cap == 0 { (2, 1) } else { (3, 2) };
            let expected: Vec<_> = [first, (1, 2), (3, 2)].into_iter().enumerate()
                .flat_map(|(request, (count, rows))| (0..count).map(move |pass| (request + 1, pass, rows))).collect();
            assert_eq!(intent.passes.iter().map(|d| (d.request.handle.slot as usize, d.pass, d.target_rows))
                .collect::<Vec<_>>(), expected);
            let left = if cap == 0 { [1, 2, 2] } else { [0, 1, 0] };
            assert_eq!(planner.remaining.iter().map(|l| (l.physical_rows, l.query_work)).collect::<Vec<_>>(),
                left.map(|rows| (rows, u64::from(rows * 10))));
            assert_eq!(storage, (planner.entries.as_ptr(), planner.passes.as_ptr(), planner.remaining.as_ptr()));
        }
        let snapshot = ReadySnapshot { ready_requests: &requests, pass_demands: &demands };
        assert_eq!(Planner::new(4, 7).unwrap().plan_next(&snapshot, budget).err(), Some(Error::Capacity));
    }

    #[test]
    fn skipped_requests_do_not_spend_pass_budgets_and_the_next_turn_reuses_storage() {
        let requests: Vec<_> = [0, 9, 1, 1, 1, 1, 2, 1, 1].into_iter().enumerate().map(|(slot, useful)| {
            ReadyRequest { ready_tokens: useful, ..next_request(slot as u32) }
        }).collect();
        let demands: Vec<_> = [
            (0, 0, 1, 0), (1, 0, 1, 0),
            // Request 2 has no demands; request 3 cannot fit its second pass.
            (3, 0, 2, 0), (3, 1, 3, 0),
            (4, 0, 2, u64::MAX - 1), (4, 1, 1, 0),
            (5, 0, 1, 2), (6, 0, 1, 1),
            (7, 0, 0, 0), (8, 99, 1, 0),
        ].map(|(request, pass, rows, query)| PassDemand {
            request: requests[request].key, pass,
            target_rows: rows, target_query_work: query,
        }).into_iter().collect();
        let limits = [
            PassLimit { pass: 0, physical_rows: 3, query_work: u64::MAX, per_request_rows: 2 },
            PassLimit { pass: 1, physical_rows: 2, query_work: 0, per_request_rows: 2 },
        ];
        let budget = TokenBudget {
            round: StepRound::Slots, useful_tokens: 4, passes: &limits, batch_slots: 9,
        };
        let snapshot = ReadySnapshot { ready_requests: &requests, pass_demands: &demands };
        let mut planner = Planner::new(9, 18).unwrap();
        let storage = (planner.entries.as_ptr(), planner.passes.as_ptr(), planner.remaining.as_ptr());
        for _ in 0..2 {
            let intent = planner.plan_next(&snapshot, budget).unwrap();
            assert_eq!(intent.entries.iter().map(|e| e.request).collect::<Vec<_>>(),
                [requests[4].key, requests[6].key]);
            assert_eq!(intent.target_rows(requests[4].key.handle, requests[4].key.request), Ok(2));
            assert_eq!(intent.target_rows(requests[6].key.handle, requests[6].key.request), Ok(1));
            let mut work: Vec<_> = requests.iter().map(|r| Work {
                handle: r.key.handle, request: r.key.request, position: 0, count: 64, token: 7,
            }).collect();
            let mut selected = requests.clone();
            assert_eq!(intent.select(&mut work, &mut selected), 2);
            assert_eq!([work[0].handle, work[1].handle],
                [requests[4].key.handle, requests[6].key.handle]);
            assert_eq!([selected[0].ready_tokens, selected[1].ready_tokens], [1, 2]);
            assert_eq!([work[0].count, work[1].count], [64, 64]);
            assert_eq!(planner.remaining[0].physical_rows, 0);
            assert_eq!(planner.remaining[0].query_work, 0);
            assert_eq!(planner.remaining[1].physical_rows, 1);
            assert_eq!(storage,
                (planner.entries.as_ptr(), planner.passes.as_ptr(), planner.remaining.as_ptr()));
        }
        assert_eq!(limits[0].physical_rows, 3, "the model facts remain unchanged");
        assert_eq!(limits[0].query_work, u64::MAX);
    }

}
