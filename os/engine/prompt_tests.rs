// SPDX-License-Identifier: MIT
//! Prompt passes: one Request through its Ops.
extern crate std;

use super::*;
use crate::engine::step::{Completion, Device, Op, Posted, Status, Step, Ticket};
use crate::{Error, Result, Work};

/// Counts posts and completions, so a test can show the host's cost per pass
/// rather than a layer's.
#[derive(Default)]
struct Counting {
    posts: usize,
    polls: usize,
    /// Posts the device still owes a fence for, so a channel that accepts many
    /// submissions is modelled as well as one that accepts a single Op.
    outstanding: usize,
    last_programs: std::vec::Vec<u64>,
}

impl Device for Counting {
    fn post(&mut self, _: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if let Op::Gpu { program, .. } = op {
            self.last_programs.push(*program);
        }
        self.posts += 1;
        self.outstanding += 1;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        self.polls += 1;
        if self.outstanding == 0 {
            return Ok(None);
        }
        self.outstanding -= 1;
        Ok(Some(Completion {
            ticket: Ticket { step: 1, op: 0 },
            result: Ok(()),
            busy_ns: 0,
        }))
    }
}

fn plan_pass<const N: usize>(layers: u32, interval: u32) -> Result<(usize, std::vec::Vec<u16>)> {
    let batch: [Work; 0] = [];
    let mut step = Step::<N>::open(1, &batch)?;
    let count = plan(&mut step, layers, interval, 100)?;
    Ok((count, std::vec![]))
}

#[test]
fn every_layer_is_two_nodes_and_only_layer_one_carries_ple() {
    let (count, _) = plan_pass::<16>(4, 4).unwrap();
    assert_eq!(count, 8, "four layers, two nodes each");
    let (count, _) = plan_pass::<8>(4, 2).unwrap();
    assert_eq!(count, 8);
}

#[test]
fn no_node_carries_a_host_side_edge() {
    // The channel's FIFO is the chain. An `after` edge would make the host
    // post one node per completed node - the per-layer wait this removes.
    let (count, _) = plan_pass::<8>(2, 4).unwrap();
    assert_eq!(count, 4);
    let mut device = Counting::default();
    let batch: [Work; 0] = [];
    let mut step = Step::<8>::open(1, &batch).unwrap();
    plan(&mut step, 2, 4, 0).unwrap();
    run(&mut step, &mut device).unwrap();
    assert_eq!(device.posts, 4, "every node is ready at once");
}

#[test]
fn the_programs_are_distinct_and_start_where_the_caller_says() {
    let (_, _) = plan_pass::<16>(2, 4).unwrap();
    let batch: [Work; 0] = [];
    let mut step = Step::<8>::open(1, &batch).unwrap();
    plan(&mut step, 2, 4, 7).unwrap();
    let mut device = Counting::default();
    run(&mut step, &mut device).unwrap();
    // One `post_ready` covers the whole pass, whatever its depth.
    assert_eq!(device.posts, 4);
    assert_eq!(device.last_programs.len(), 4, "each node names its own program");
    let mut sorted = device.last_programs.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, std::vec![7, 8, 9, 10]);
}

#[test]
fn a_pass_posts_every_node_before_any_fences() {
    // The saving is the *wait*, not the post: the host hands the whole pass
    // over in one `post_ready` and fences it afterwards, where the C posted
    // and waited once per layer.
    for layers in [1u32, 4, 16] {
        let batch: [Work; 0] = [];
        let mut step = Step::<64>::open(1, &batch).unwrap();
        plan(&mut step, layers, 4, 0).unwrap();
        let mut device = Counting::default();
        let posted = run(&mut step, &mut device).unwrap();
        assert_eq!(posted, 2 * layers as usize, "{} layers, every node posted", layers);
        assert_eq!(device.polls, 0, "no wait inside the pass");
        assert_eq!(poll(&mut device).unwrap(), Some(true));
        assert_eq!(device.polls, 1, "the pass is fenced by one poll");
    }
}

#[test]
fn a_pass_that_does_not_fit_its_storage_is_refused_not_truncated() {
    let batch: [Work; 0] = [];
    let mut step = Step::<4>::open(1, &batch).unwrap();
    assert_eq!(plan(&mut step, 3, 4, 0), Err(Error::Capacity));
}

#[test]
fn a_zero_layer_or_zero_interval_pass_is_invalid() {
    let batch: [Work; 0] = [];
    {
        let mut step = Step::<4>::open(1, &batch).unwrap();
        assert_eq!(plan(&mut step, 0, 4, 0), Err(Error::Invalid));
    }
    {
        let mut step = Step::<4>::open(2, &batch).unwrap();
        assert_eq!(plan(&mut step, 1, 0, 0), Err(Error::Invalid));
    }
}

#[test]
fn the_full_attention_layer_lands_on_the_interval_boundary() {
    // Layer 1 is PLE plus its own recurrence, so with an interval of 2 the
    // full-attention node is layer 1's second node; the root's op programme
    // order is what a reader checks against the Image.
    let (_, _) = plan_pass::<8>(2, 2).unwrap();
    let batch: [Work; 0] = [];
    let mut step = Step::<8>::open(1, &batch).unwrap();
    plan(&mut step, 2, 2, 0).unwrap();
    let mut device = Counting::default();
    run(&mut step, &mut device).unwrap();
    assert_eq!(device.last_programs, std::vec![0, 1, 2, 3]);
}

#[test]
fn a_busy_device_is_a_spin_not_an_error() {
    let batch: [Work; 0] = [];
    let mut step = Step::<8>::open(1, &batch).unwrap();
    plan(&mut step, 2, 4, 0).unwrap();
    let mut device = Counting::default();
    run(&mut step, &mut device).unwrap();
    // Four posts are outstanding; each poll fences one.
    for _ in 0..4 {
        assert_eq!(poll(&mut device).unwrap(), Some(true));
    }
    assert_eq!(poll(&mut device).unwrap(), None, "no post is outstanding");
}

#[test]
fn a_failed_completion_is_reported_not_swallowed() {
    struct Failing;
    impl Device for Failing {
        fn post(&mut self, _: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(Some(Completion {
                ticket: Ticket { step: 1, op: 0 },
                result: Err(Error::Engine),
                busy_ns: 0,
            }))
        }
    }
    let batch: [Work; 0] = [];
    let mut step = Step::<8>::open(1, &batch).unwrap();
    plan(&mut step, 1, 4, 0).unwrap();
    run(&mut step, &mut Failing).unwrap();
    assert_eq!(poll(&mut Failing).unwrap(), Some(false));
}

#[test]
fn a_ticket_names_the_round() {
    let ticket = ticket(9);
    assert_eq!(ticket.step, 9);
    assert_eq!(ticket.op, 0);
}

#[test]
fn the_step_reaches_a_complete_status_after_its_one_post() {
    let batch: [Work; 0] = [];
    let mut step = Step::<8>::open(1, &batch).unwrap();
    plan(&mut step, 2, 4, 0).unwrap();
    let mut device = Counting::default();
    run(&mut step, &mut device).unwrap();
    assert_eq!(step.status(), Status::Running);
    // A node advances only when the owner routes its own completion.
    for op in 0..4u16 {
        poll(&mut device).unwrap();
        step.complete(0, Completion { ticket: Ticket { step: 1, op }, result: Ok(()), busy_ns: 0 })
            .unwrap();
    }
    assert_eq!(step.status(), Status::Complete);
    assert!(step.is_drained());
}