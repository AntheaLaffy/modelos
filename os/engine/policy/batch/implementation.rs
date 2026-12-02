// SPDX-License-Identifier: MIT
//! Serving batch planning from ready requests to committed Step inputs.

use super::super::StepRound;
use crate::{Error, Handle, Result, Work};
use alloc::vec::Vec;

/// Stable identity of one admitted Request in the planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct RequestKey {
    pub session: u64,
    pub request: u32,
    pub handle: Handle,
}

/// Owner-selected Requests and useful progress for the current turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ReadyRequest {
    pub key: RequestKey,
    /// Useful progress of the exact next action whose pass costs are listed.
    pub ready_tokens: u32,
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
    /// Costs grouped in ready_requests order, one demand per Request and pass.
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
    pub(crate) round: StepRound,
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
        self.passes
            .iter()
            .find(|p| {
                p.pass == 0 && p.request.handle == handle && p.request.request == request
            })
            .map(|p| p.target_rows)
            .ok_or(Error::Invalid)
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
    turn: Option<StepRound>,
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
            turn: None,
        })
    }

    pub(crate) fn capacity(&self) -> (usize, usize) {
        (self.entry_limit, self.pass_limit)
    }

    pub(crate) fn intent(&self) -> Result<BatchIntent<'_>> {
        let round = self.turn.ok_or(Error::State)?;
        Ok(BatchIntent {
            round,
            entries: &self.entries,
            passes: &self.passes,
        })
    }

    /// Select exact ready actions under independent useful-token and per-pass
    /// limits. The snapshot order is the owner's SLO order. No model geometry
    /// is inferred here and no execution or state owner is advanced.
    pub fn plan_next<'a>(
        &'a mut self,
        ready: &ReadySnapshot<'_>,
        budget: TokenBudget<'_>,
    ) -> Result<BatchIntent<'a>> {
        self.turn = None;
        self.entries.clear();
        self.passes.clear();
        self.remaining.clear();
        self.remaining.extend_from_slice(budget.passes);
        if budget.useful_tokens == 0 {
            self.turn = Some(budget.round);
            return self.intent();
        }
        let entry_cap = match budget.round {
            StepRound::Slots => usize::try_from(budget.batch_slots).map_err(|_| Error::Capacity)?,
            StepRound::Window | StepRound::Prefill => 1,
        }
        .min(self.entry_limit);
        let mut useful_left = budget.useful_tokens;
        let mut pending = ready.pass_demands;
        for request in ready.ready_requests {
            if self.entries.len() == entry_cap {
                break;
            }
            let count = pending.iter()
                .take_while(|demand| demand.request == request.key).count();
            let (demands, rest) = pending.split_at(count);
            pending = rest;
            let useful = u64::from(request.ready_tokens);
            if useful == 0 || useful > useful_left {
                continue;
            }
            if demands.is_empty() || !demands.iter().all(|demand| {
                self.remaining.iter().find(|limit| limit.pass == demand.pass).is_some_and(|limit| {
                    demand.target_rows != 0
                        && demand.target_rows <= limit.per_request_rows
                        && demand.target_rows <= limit.physical_rows
                        && demand.target_query_work <= limit.query_work
                })
            }) {
                continue;
            }
            self.entries.push(PlanEntry {
                request: request.key,
                useful_tokens: request.ready_tokens,
            });
            for demand in demands {
                if self.passes.len() == self.pass_limit {
                    return Err(Error::Capacity);
                }
                self.passes.push(*demand);
                let limit = self.remaining.iter_mut()
                    .find(|limit| limit.pass == demand.pass).unwrap();
                limit.physical_rows -= demand.target_rows;
                limit.query_work -= demand.target_query_work;
            }
            useful_left -= useful;
        }
        // Only completed allocations become the borrowed owner plan.
        self.turn = Some(budget.round);
        self.intent()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(narrow.passes.len(), 1);
        assert_eq!(narrow.intent(), Err(Error::State));
    }

    fn next_request(slot: u32) -> ReadyRequest {
        ReadyRequest {
            key: RequestKey {
                session: 1,
                request: slot + 10,
                handle: Handle { slot },
            },
            ready_tokens: 1,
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
