// SPDX-License-Identifier: MIT
//! Value boundary for the serving batch planner.
//!
//! R0 keeps both existing policy decisions intact: admission is still
//! `policy::plan`, while a physical Step is still `policy::step_plan`.  The
//! wrappers here name which decision a caller asks for, so later planners do
//! not confuse an output-token allowance with a device-row shape.

use super::{Placement, Plan, Queue, Request, Shape, StepPlan};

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
}
