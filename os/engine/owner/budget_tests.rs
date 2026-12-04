// SPDX-License-Identifier: MIT
//! C4 alone allocates the rows shared by one native Step.
use crate::engine::policy::{batch::*, StepRound};
use crate::Handle;
extern crate std;
use std::vec::Vec;

fn plan(tokens: &[u32], rows: u32) -> Vec<u32> {
    let ready: Vec<_> = tokens.iter().enumerate().map(|(slot, &ready_tokens)| ReadyRequest {
        work: crate::Work { handle: Handle { slot: slot as u32 }, ..Default::default() },
        ready_tokens, proposals: 0, ..Default::default() }).collect();
    let demands: Vec<_> = ready.iter().map(|request| PassDemand {
        request: request.work.handle, pass: 0, target_rows: request.ready_tokens,
        target_query_work: u64::from(request.ready_tokens),
    }).collect();
    let limits = [PassLimit { pass: 0, physical_rows: rows,
        query_work: u64::from(rows), per_request_rows: rows }];
    let mut planner = Planner::new(ready.len(), ready.len()).unwrap();
    planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands },
        TokenBudget { round: StepRound::Slots, useful_tokens: u64::from(rows),
            passes: &limits, batch_slots: ready.len() as u32 }).unwrap()
        .entries.iter().map(|entry| entry.useful_tokens).collect()
}

#[test]
fn prompts_share_the_images_total_rows_without_a_preliminary_division() {
    assert_eq!(plan(&[100, 28, 1], 128), [100, 28]);
    assert_eq!(plan(&[32, 32, 32, 32, 32], 128), [32; 4]);
}
#[test]
fn decode_rows_and_prompt_rows_share_one_pass_budget() {
    assert_eq!(plan(&[1, 1, 126, 1], 128), [1, 1, 126]);
    assert_eq!(plan(&[1, 1, 127, 8], 128), [1, 1, 8]);
}
#[test]
fn a_zero_budget_or_an_oversized_action_admits_no_rows() {
    assert!(plan(&[1], 0).is_empty());
    assert!(plan(&[129], 128).is_empty());
}
#[test]
fn the_granted_rows_never_exceed_the_request() {
    assert_eq!(plan(&[32], 128), [32]);
}
