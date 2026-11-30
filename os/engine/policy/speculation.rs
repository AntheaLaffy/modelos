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
pub(crate) struct SpecCapacity {
    pub physical_rows: u32,
    pub query_work: u64,
}

/// Target load already charged to the pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct Load {
    pub physical_rows: u32,
    pub query_work: u64,
    pub costs: SpecCosts,
    pub enabled: bool,
}

/// Exact cost and per-Request bound for one more proposal in this pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct ProposalDemand {
    pub relevant: bool,
    pub maximum: u8,
    pub physical_rows: u32,
    pub query_work: u64,
}

/// Advice for one Request. The batch planner remains the final authority.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct ProposalAdvice {
    pub proposals: u8,
}

/// Divide spare physical rows and query work across Requests.
///
/// Unknown or unprofitable measured cost produces no advice. The caller still
/// runs its already-charged target rows. Every proposal is charged with the
/// exact per-Request row and query demand supplied by the selected shape.
pub(crate) fn speculate(
    cap: SpecCapacity,
    load: Load,
    demands: &[ProposalDemand],
    out: &mut [ProposalAdvice],
) {
    out.fill(ProposalAdvice::default());
    if !load.enabled
        || !load.costs.profitable()
        || demands.len() != out.len()
        || load.physical_rows > cap.physical_rows
        || load.query_work > cap.query_work
    {
        return;
    }

    let mut rows = load.physical_rows;
    let mut query = load.query_work;
    let maximum = demands
        .iter()
        .map(|demand| demand.maximum)
        .max()
        .unwrap_or(0);
    for proposal in 0..maximum {
        let mut advanced = false;
        for (demand, advice) in demands.iter().zip(out.iter_mut()) {
            if !demand.relevant
                || proposal >= demand.maximum
                || (demand.physical_rows == 0 && demand.query_work == 0)
            {
                continue;
            }
            let Some(next_rows) = rows.checked_add(demand.physical_rows) else {
                continue;
            };
            let Some(next_query) = query.checked_add(demand.query_work) else {
                continue;
            };
            if next_rows > cap.physical_rows || next_query > cap.query_work {
                continue;
            }
            rows = next_rows;
            query = next_query;
            advice.proposals = proposal + 1;
            advanced = true;
        }
        if !advanced {
            return;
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
        let demands = [ProposalDemand {
            relevant: true,
            maximum: 2,
            physical_rows: 1,
            query_work: 1,
        }; 16];
        speculate(
            SpecCapacity {
                physical_rows: 16,
                query_work: 256,
            },
            Load {
                physical_rows: 16,
                query_work: 16,
                costs: profitable(),
                enabled: true,
            },
            &demands,
            &mut advice,
        );
        assert!(advice.iter().all(|advice| advice.proposals == 0));
    }

    #[test]
    fn spare_rows_are_distributed_evenly_and_bounded_per_request() {
        let mut advice = [ProposalAdvice::default(); 3];
        let demands = [ProposalDemand {
            relevant: true,
            maximum: 2,
            physical_rows: 1,
            query_work: 2,
        }; 3];
        speculate(
            SpecCapacity {
                physical_rows: 9,
                query_work: 100,
            },
            Load {
                physical_rows: 3,
                query_work: 10,
                costs: profitable(),
                enabled: true,
            },
            &demands,
            &mut advice,
        );
        assert_eq!(advice, [ProposalAdvice { proposals: 2 }; 3]);
    }

    #[test]
    fn disabled_or_empty_advice_never_consumes_target_capacity() {
        for (load, demand) in [
            (
                Load {
                    physical_rows: 2,
                    query_work: 2,
                    costs: profitable(),
                    enabled: false,
                },
                ProposalDemand {
                    relevant: true,
                    maximum: 2,
                    physical_rows: 1,
                    query_work: 0,
                },
            ),
            (
                Load {
                    physical_rows: 2,
                    query_work: 2,
                    costs: profitable(),
                    enabled: true,
                },
                ProposalDemand::default(),
            ),
        ] {
            let mut advice = [ProposalAdvice { proposals: 7 }; 2];
            let demands = [demand; 2];
            speculate(
                SpecCapacity {
                    physical_rows: 8,
                    query_work: 32,
                },
                load,
                &demands,
                &mut advice,
            );
            assert_eq!(advice, [ProposalAdvice::default(); 2]);
        }
    }

    #[test]
    fn query_work_can_bound_advice_before_row_capacity() {
        let mut advice = [ProposalAdvice::default(); 3];
        let demands = [ProposalDemand {
            relevant: true,
            maximum: 3,
            physical_rows: 1,
            query_work: 3,
        }; 3];
        speculate(
            SpecCapacity {
                physical_rows: 12,
                query_work: 17,
            },
            Load {
                physical_rows: 3,
                query_work: 8,
                costs: profitable(),
                enabled: true,
            },
            &demands,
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
            let demands = [ProposalDemand {
                relevant: true,
                maximum: 2,
                physical_rows: 1,
                query_work: 1,
            }; 2];
            speculate(
                SpecCapacity {
                    physical_rows: 8,
                    query_work: 32,
                },
                Load {
                    physical_rows: 2,
                    query_work: 2,
                    costs,
                    enabled: true,
                },
                &demands,
                &mut advice,
            );
            assert_eq!(advice, [ProposalAdvice::default(); 2]);
        }
    }
}
