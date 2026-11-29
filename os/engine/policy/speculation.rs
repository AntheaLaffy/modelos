// SPDX-License-Identifier: MIT
//! Load-sensitive speculative advice for the unified batch planner.
//!
//! This module does not post model work. It divides capacity left after target
//! rows only when measured draft plus verify work is cheaper than expected
//! target work. A target-only round therefore remains valid when measurements
//! are unknown, advice is disabled or no verifier row remains.

use super::batch::SpecCosts;

/// Capacity available to speculative rows in one physical pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SpecCapacity {
    pub max_per_request: u8,
    pub physical_rows: u32,
    pub query_work: u64,
}

/// Target load already charged to the pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Load {
    pub requests: u32,
    pub physical_rows: u32,
    pub query_work: u64,
    pub query_per_proposal: u64,
    pub costs: SpecCosts,
    pub enabled: bool,
}

/// Advice for one Request. The batch planner remains the final authority.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ProposalAdvice {
    pub proposals: u8,
}

/// Divide spare physical rows and query work across Requests.
///
/// Unknown or unprofitable measured cost and unknown query cost
/// (`query_per_proposal == 0`) produce no advice. The caller still runs its
/// already-charged target rows.
pub fn speculate(cap: SpecCapacity, load: Load, out: &mut [ProposalAdvice]) {
    out.fill(ProposalAdvice::default());
    if !load.enabled
        || load.requests == 0
        || cap.max_per_request == 0
        || load.query_per_proposal == 0
        || !load.costs.profitable()
    {
        return;
    }
    let requests = usize::try_from(load.requests)
        .unwrap_or(usize::MAX)
        .min(out.len());
    if requests == 0 {
        return;
    }
    let row_room = cap.physical_rows.saturating_sub(load.physical_rows) as u64;
    let query_room = cap.query_work.saturating_sub(load.query_work) / load.query_per_proposal;
    let request_room = (requests as u64).saturating_mul(u64::from(cap.max_per_request));
    let mut left = row_room.min(query_room).min(request_room);
    for proposal in 0..cap.max_per_request {
        for advice in &mut out[..requests] {
            if left == 0 {
                return;
            }
            advice.proposals = proposal + 1;
            left -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profitable() -> SpecCosts {
        SpecCosts {
            target_ns_per_row: 100,
            draft_ns_per_row: 10,
            verify_ns_per_query: 10,
            accept_rate_ppm: 1_000_000,
        }
    }

    #[test]
    fn sixteen_target_rows_leave_no_spare_verifier_row() {
        let mut advice = [ProposalAdvice::default(); 16];
        speculate(
            SpecCapacity {
                max_per_request: 2,
                physical_rows: 16,
                query_work: 256,
            },
            Load {
                requests: 16,
                physical_rows: 16,
                query_work: 16,
                query_per_proposal: 1,
                costs: profitable(),
                enabled: true,
            },
            &mut advice,
        );
        assert!(advice.iter().all(|advice| advice.proposals == 0));
    }

    #[test]
    fn spare_rows_are_distributed_evenly_and_bounded_per_request() {
        let mut advice = [ProposalAdvice::default(); 3];
        speculate(
            SpecCapacity {
                max_per_request: 2,
                physical_rows: 9,
                query_work: 100,
            },
            Load {
                requests: 3,
                physical_rows: 3,
                query_work: 10,
                query_per_proposal: 2,
                costs: profitable(),
                enabled: true,
            },
            &mut advice,
        );
        assert_eq!(advice, [ProposalAdvice { proposals: 2 }; 3]);
    }

    #[test]
    fn disabled_or_unknown_advice_never_consumes_target_capacity() {
        for load in [
            Load {
                requests: 2,
                physical_rows: 2,
                query_work: 2,
                query_per_proposal: 1,
                costs: profitable(),
                enabled: false,
            },
            Load {
                requests: 2,
                physical_rows: 2,
                query_work: 2,
                query_per_proposal: 0,
                costs: profitable(),
                enabled: true,
            },
        ] {
            let mut advice = [ProposalAdvice { proposals: 7 }; 2];
            speculate(
                SpecCapacity {
                    max_per_request: 2,
                    physical_rows: 8,
                    query_work: 32,
                },
                load,
                &mut advice,
            );
            assert_eq!(advice, [ProposalAdvice::default(); 2]);
        }
    }

    #[test]
    fn query_work_can_bound_advice_before_row_capacity() {
        let mut advice = [ProposalAdvice::default(); 3];
        speculate(
            SpecCapacity {
                max_per_request: 3,
                physical_rows: 12,
                query_work: 17,
            },
            Load {
                requests: 3,
                physical_rows: 3,
                query_work: 8,
                query_per_proposal: 3,
                costs: profitable(),
                enabled: true,
            },
            &mut advice,
        );
        assert_eq!(advice, [ProposalAdvice { proposals: 1 }; 3]);
    }

    #[test]
    fn unknown_or_unprofitable_measurements_keep_the_target_only() {
        for costs in [
            SpecCosts::default(),
            SpecCosts {
                target_ns_per_row: 100,
                draft_ns_per_row: 70,
                verify_ns_per_query: 40,
                accept_rate_ppm: 1_000_000,
            },
            SpecCosts {
                target_ns_per_row: 100,
                draft_ns_per_row: 10,
                verify_ns_per_query: 10,
                accept_rate_ppm: 1_000_001,
            },
        ] {
            let mut advice = [ProposalAdvice { proposals: 7 }; 2];
            speculate(
                SpecCapacity {
                    max_per_request: 2,
                    physical_rows: 8,
                    query_work: 32,
                },
                Load {
                    requests: 2,
                    physical_rows: 2,
                    query_work: 2,
                    query_per_proposal: 1,
                    costs,
                    enabled: true,
                },
                &mut advice,
            );
            assert_eq!(advice, [ProposalAdvice::default(); 2]);
        }
    }
}
