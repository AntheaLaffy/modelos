// SPDX-License-Identifier: MIT
//! Value boundary for the serving batch planner.
//!
//! R0 keeps both existing policy decisions intact: admission is still
//! `policy::plan`, while a physical Step is still `policy::step_plan`.  The
//! wrappers here name which decision a caller asks for, so later planners do
//! not confuse an output-token allowance with a device-row shape.

use super::{Placement, Plan, Queue, Request, Shape, StepPlan, StepRound};
use crate::{Error, Result};
use alloc::vec::Vec;

/// Stable identity of one admitted Request in the planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct RequestKey {
    pub session: u64,
    pub request: u32,
    pub slot: u32,
    pub generation: u32,
}

/// Generations whose facts one plan was derived from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PlannerEpoch {
    pub instance: u64,
    pub instance_generation: u64,
    pub activation_generation: u64,
    pub policy_epoch: u64,
}

/// The kind of useful work one ready Request carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ReadyPhase {
    #[default]
    Prefill,
    Decode,
}

/// Planner-visible Request facts. Every position and Version is committed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ReadyRequest {
    pub key: RequestKey,
    pub phase: ReadyPhase,
    pub position: u32,
    pub known_inputs: u32,
    pub remaining_prompt: u32,
    pub remaining_output: u32,
    pub first_deadline: u64,
    pub token_interval: u64,
    pub committed_version: u64,
}

/// One outstanding Step. `S` is the execution component's binding-slot type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InFlightFact<S> {
    pub step: u64,
    pub slot: S,
    pub instance_generation: u64,
    pub writer_version: u64,
}

/// One Instance's immutable planner input for an owner pass.
///
/// `A` is C7's `ReadyFacts`; `S` is C3's `BindingSlot`. Keeping both values
/// generic lets their owners define their proof without a second copy here.
#[derive(Clone, Copy, Debug)]
pub struct ReadySnapshot<'a, A, S> {
    pub admission: &'a A,
    pub epoch: PlannerEpoch,
    pub ready_requests: &'a [ReadyRequest],
    pub in_flight: &'a [InFlightFact<S>],
}

impl<A, S> ReadySnapshot<'_, A, S> {
    /// Whether a later seal still observes the generations this snapshot did.
    pub fn is_current(&self, current: PlannerEpoch) -> bool {
        self.epoch == current
    }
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
    pub proposal_rows: u32,
}

/// The independent limits handed to one planner turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBudget<'a> {
    /// Logical progress the turn may make.
    pub useful_tokens: u64,
    /// Per-pass kernel/table limits. These do not add into useful tokens.
    pub passes: &'a [PassLimit],
    /// The model's existing prompt-wave bound.
    pub prefill_quantum: u32,
    /// The model's existing shared-round capacity.
    pub batch_slots: u32,
}

/// Measurements used by the speculative adviser. Zero is unknown, not free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SpecCosts {
    pub target_ns_per_row: u64,
    pub draft_ns_per_row: u64,
    pub verify_ns_per_query: u64,
    pub accept_rate_ppm: u32,
}

/// One selected Request in a batch intent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PlanEntry {
    pub request: RequestKey,
    pub useful_tokens: u32,
    pub physical_rows: u32,
    pub query_work: u64,
    pub proposals: u8,
}

/// An immutable view of a planner result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchIntent<'a> {
    pub epoch: PlannerEpoch,
    pub round: StepRound,
    pub entries: &'a [PlanEntry],
    pub useful_tokens: u64,
    pub physical_rows: u64,
    pub query_work: u64,
    pub proposals: u64,
}

/// Reusable storage for batch intents.
///
/// Capacity is allocated once when the Instance planner is made. `begin` and
/// `push` only overwrite that allocation, so planning a Step does not grow a
/// second batch arena.
pub struct Planner {
    entries: Vec<PlanEntry>,
    limit: usize,
    epoch: Option<PlannerEpoch>,
    round: Option<StepRound>,
}

impl Planner {
    pub fn new(limit: usize) -> Result<Self> {
        if limit == 0 {
            return Err(Error::Invalid);
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(limit)
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            entries,
            limit,
            epoch: None,
            round: None,
        })
    }

    pub fn capacity(&self) -> usize {
        self.limit
    }

    pub fn begin(&mut self, epoch: PlannerEpoch, round: StepRound) {
        self.entries.clear();
        self.epoch = Some(epoch);
        self.round = Some(round);
    }

    pub fn push(&mut self, entry: PlanEntry) -> Result<()> {
        if self.epoch.is_none() || self.round.is_none() {
            return Err(Error::State);
        }
        if self
            .entries
            .iter()
            .any(|held| held.request == entry.request)
        {
            return Err(Error::Invalid);
        }
        if self.entries.len() == self.limit {
            return Err(Error::Capacity);
        }
        self.entries.push(entry);
        Ok(())
    }

    pub fn intent(&self) -> Result<BatchIntent<'_>> {
        let epoch = self.epoch.ok_or(Error::State)?;
        let round = self.round.ok_or(Error::State)?;
        let useful_tokens = checked_sum(&self.entries, |entry| u64::from(entry.useful_tokens))?;
        let physical_rows = checked_sum(&self.entries, |entry| u64::from(entry.physical_rows))?;
        let query_work = checked_sum(&self.entries, |entry| entry.query_work)?;
        let proposals = checked_sum(&self.entries, |entry| u64::from(entry.proposals))?;
        Ok(BatchIntent {
            epoch,
            round,
            entries: &self.entries,
            useful_tokens,
            physical_rows,
            query_work,
            proposals,
        })
    }
}

fn checked_sum(entries: &[PlanEntry], value: impl Fn(&PlanEntry) -> u64) -> Result<u64> {
    entries
        .iter()
        .try_fold(0u64, |sum, entry| sum.checked_add(value(entry)))
        .ok_or(Error::Capacity)
}

/// The old Step planner's answer together with the exact facts it read.
///
/// It does not claim request identity, resource admission, committed state or
/// a prepared binding. Those values become available only at the later
/// prepare/seal boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegacyStepIntent {
    pub plan: StepPlan,
    pub live: u32,
    pub prompts: u32,
    pub decodes: u32,
    pub left: u32,
}

/// Compatibility entry for the old admission planner.
///
/// Loaded-policy precedence remains at `Instance::plan`; this is the
/// compiled-in fallback it already calls.
pub fn legacy_admission(
    queue: &Queue,
    request: &Request,
    budget: u64,
    chunk_capacity: u64,
) -> Plan {
    super::plan(queue, request, budget, chunk_capacity)
}

/// Compatibility entry for the old physical Step planner.
pub fn legacy_step(
    table: Placement,
    shape: Shape,
    live: u32,
    prompts: u32,
    decodes: u32,
    left: u32,
) -> LegacyStepIntent {
    LegacyStepIntent {
        plan: super::step_plan(table, shape, live, prompts, decodes, left),
        live,
        prompts,
        decodes,
        left,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_admission_is_the_existing_plan_field_for_field() {
        let queues = [
            Queue::default(),
            Queue {
                waiting: 4,
                rows: 12,
                capacity: 6,
            },
            Queue {
                waiting: 9,
                rows: 99,
                capacity: 0,
            },
        ];
        let requests = [
            Request::default(),
            Request {
                request: 7,
                instance: 3,
                deadline: 11,
                work: 0,
            },
            Request {
                request: 8,
                instance: 3,
                deadline: 12,
                work: 32,
            },
        ];
        for queue in queues {
            for request in requests {
                for (budget, chunk) in [(0, 0), (8, 64), (64, 8)] {
                    assert_eq!(
                        legacy_admission(&queue, &request, budget, chunk),
                        super::super::plan(&queue, &request, budget, chunk)
                    );
                }
            }
        }
    }

    #[test]
    fn legacy_step_is_the_existing_round_plan_field_for_field() {
        let shape = Shape {
            window: 8,
            each: 8,
            prefill: 512,
            slots: 16,
        };
        let enabled = Placement {
            prefill: true,
            ..Placement::default()
        };
        for (table, live, prompts, decodes, left) in [
            (enabled, 1, 1, 0, 2048),
            (enabled, 16, 0, 16, 0),
            (enabled, 2, 1, 1, 128),
            (Placement::default(), 1, 1, 0, 2048),
        ] {
            let intent = legacy_step(table, shape, live, prompts, decodes, left);
            assert_eq!(
                intent.plan,
                super::super::step_plan(table, shape, live, prompts, decodes, left)
            );
            assert_eq!(
                (intent.live, intent.prompts, intent.decodes, intent.left),
                (live, prompts, decodes, left)
            );
        }
    }

    #[test]
    fn logical_progress_rows_and_query_work_remain_separate_values() {
        let passes = [PassLimit {
            pass: 2,
            physical_rows: 16,
            query_work: 256,
            per_request_rows: 1,
            proposal_rows: 0,
        }];
        let budget = TokenBudget {
            useful_tokens: 8192,
            passes: &passes,
            prefill_quantum: 2048,
            batch_slots: 16,
        };
        assert_eq!(budget.useful_tokens, 8192);
        assert_eq!(budget.prefill_quantum, 2048);
        assert_eq!(budget.passes[0].physical_rows, 16);
        assert_eq!(budget.passes[0].query_work, 256);
    }

    #[test]
    fn a_snapshot_borrows_the_other_components_facts_without_copying_them() {
        #[derive(Debug, PartialEq, Eq)]
        struct Admission(u64);
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Slot(u8);
        let admission = Admission(9);
        let epoch = PlannerEpoch {
            instance: 3,
            instance_generation: 4,
            activation_generation: 5,
            policy_epoch: 6,
        };
        let requests = [ReadyRequest {
            key: RequestKey {
                session: 10,
                request: 11,
                slot: 1,
                generation: 2,
            },
            phase: ReadyPhase::Decode,
            committed_version: 12,
            ..ReadyRequest::default()
        }];
        let flights = [InFlightFact {
            step: 13,
            slot: Slot(1),
            instance_generation: 4,
            writer_version: 12,
        }];
        let snapshot = ReadySnapshot {
            admission: &admission,
            epoch,
            ready_requests: &requests,
            in_flight: &flights,
        };
        assert!(snapshot.is_current(epoch));
        assert_eq!(snapshot.admission, &Admission(9));
        assert_eq!(snapshot.ready_requests[0].key, requests[0].key);
        assert_eq!(snapshot.in_flight[0].slot, Slot(1));
        assert!(!snapshot.is_current(PlannerEpoch {
            policy_epoch: 7,
            ..epoch
        }));
    }

    #[test]
    fn planner_storage_is_reused_and_intent_totals_are_derived_from_entries() {
        let epoch = PlannerEpoch {
            instance: 7,
            instance_generation: 2,
            activation_generation: 3,
            policy_epoch: 4,
        };
        let mut planner = Planner::new(2).unwrap();
        let storage = planner.entries.as_ptr();
        planner.begin(epoch, StepRound::Slots);
        planner
            .push(PlanEntry {
                request: RequestKey {
                    session: 1,
                    request: 10,
                    slot: 0,
                    generation: 1,
                },
                useful_tokens: 2,
                physical_rows: 3,
                query_work: 5,
                proposals: 1,
            })
            .unwrap();
        planner
            .push(PlanEntry {
                request: RequestKey {
                    session: 1,
                    request: 11,
                    slot: 1,
                    generation: 1,
                },
                useful_tokens: 7,
                physical_rows: 11,
                query_work: 13,
                proposals: 2,
            })
            .unwrap();
        let intent = planner.intent().unwrap();
        assert_eq!(intent.epoch, epoch);
        assert_eq!(intent.round, StepRound::Slots);
        assert_eq!(intent.entries.len(), 2);
        assert_eq!(intent.useful_tokens, 9);
        assert_eq!(intent.physical_rows, 14);
        assert_eq!(intent.query_work, 18);
        assert_eq!(intent.proposals, 3);

        planner.begin(epoch, StepRound::Window);
        assert_eq!(planner.entries.as_ptr(), storage, "begin reuses the arena");
        assert!(planner.intent().unwrap().entries.is_empty());
    }

    #[test]
    fn planner_refuses_an_unbegun_duplicate_or_over_capacity_intent() {
        let mut planner = Planner::new(1).unwrap();
        let entry = PlanEntry {
            request: RequestKey {
                session: 1,
                request: 2,
                slot: 3,
                generation: 4,
            },
            ..PlanEntry::default()
        };
        assert_eq!(planner.push(entry), Err(Error::State));
        planner.begin(PlannerEpoch::default(), StepRound::Window);
        planner.push(entry).unwrap();
        assert_eq!(planner.push(entry), Err(Error::Invalid));
        assert_eq!(
            planner.push(PlanEntry {
                request: RequestKey {
                    request: 9,
                    ..entry.request
                },
                ..entry
            }),
            Err(Error::Capacity)
        );
        assert_eq!(Planner::new(0).err(), Some(Error::Invalid));
    }
}
