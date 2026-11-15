// SPDX-License-Identifier: MIT
extern crate std;

use super::*;
use std::vec::Vec;

#[derive(Default)]
struct Parts {
    order: Vec<&'static str>,
    polled: usize,
    drained: usize,
    received: usize,
    posted: usize,
    accepted: usize,
    admitted: usize,
    flushed: usize,
    fail_at: Option<&'static str>,
}

impl Parts {
    fn stage(&mut self, name: &'static str) -> crate::Result<()> {
        self.order.push(name);
        if self.fail_at == Some(name) {
            return Err(crate::Error::Engine);
        }
        Ok(())
    }
}

impl CycleParts for Parts {
    fn poll_steps(&mut self, _: u64) -> crate::Result<usize> {
        self.stage("poll")?;
        Ok(self.polled)
    }
    fn poll_text(&mut self, _: u64) -> bool {
        self.order.push("text");
        false
    }
    fn poll_control(&mut self, _: u64) {
        self.order.push("control");
    }
    fn net_poll(&mut self, _: u64) -> crate::Result<usize> {
        self.stage("network")?;
        Ok(self.received)
    }
    fn accept(&mut self, budget: usize, _: u64) -> crate::Result<usize> {
        self.stage("accept")?;
        let taken = self.accepted.min(budget);
        self.accepted -= taken;
        Ok(taken)
    }
    fn receive(&mut self, _: u64) -> usize {
        self.order.push("receive");
        0
    }
    fn admit(&mut self, _: u64) -> crate::Result<usize> {
        self.stage("admit")?;
        Ok(self.admitted)
    }
    fn post_steps(&mut self, _: u64) -> crate::Result<usize> {
        self.stage("post")?;
        Ok(self.posted)
    }
    fn drain(&mut self, _: u64) -> crate::Result<usize> {
        self.stage("drain")?;
        Ok(self.drained)
    }
    fn flush(&mut self, _: u64) -> crate::Result<()> {
        self.stage("flush")?;
        self.flushed += 1;
        Ok(())
    }
}

#[test]
fn the_cycle_runs_the_stages_in_the_order_the_device_needs() {
    let mut parts = Parts::default();
    cycle(&mut parts, 0).unwrap();
    assert_eq!(
        parts.order,
        [
            "poll", "text", "control", "network", "accept", "receive", "admit", "post", "drain"
        ],
        "poll first so a fence frees the channel this cycle posts to"
    );
}

#[test]
fn a_quiet_cycle_does_not_flush() {
    let mut parts = Parts::default();
    let done = cycle(&mut parts, 0).unwrap();
    assert!(!done.flushable());
    assert_eq!(parts.flushed, 0);
    assert!(!done.active(), "nothing happened");
}

#[test]
fn a_cycle_that_wrote_flushes() {
    let mut parts = Parts::default();
    parts.drained = 3;
    let done = cycle(&mut parts, 0).unwrap();
    assert_eq!(parts.flushed, 1);
    assert!(done.wrote);
    assert!(done.active());
}

#[test]
fn a_cycle_that_received_flushes_even_with_nothing_to_send() {
    let mut parts = Parts::default();
    parts.received = 1;
    cycle(&mut parts, 0).unwrap();
    assert_eq!(parts.flushed, 1, "the reply may be due on the next cycle");
}

#[test]
fn acceptance_is_bounded_per_cycle() {
    let mut parts = Parts::default();
    parts.accepted = 10;
    let done = cycle(&mut parts, 0).unwrap();
    assert_eq!(done.received, ACCEPT_BUDGET, "a connect storm cannot starve Steps");
    assert_eq!(parts.accepted, 10 - ACCEPT_BUDGET);
}

#[test]
fn a_failed_poll_stops_the_cycle_before_anything_posts() {
    let mut parts = Parts::default();
    parts.fail_at = Some("poll");
    assert_eq!(cycle(&mut parts, 0), Err(crate::Error::Engine));
    assert_eq!(parts.order, ["poll"], "nothing posted over a failed Step");
    assert_eq!(parts.flushed, 0);
}

#[test]
fn a_failed_post_stops_the_cycle_before_draining() {
    let mut parts = Parts::default();
    parts.fail_at = Some("post");
    assert_eq!(cycle(&mut parts, 0), Err(crate::Error::Engine));
    assert!(!parts.order.contains(&"drain"));
    assert_eq!(parts.flushed, 0);
}

#[test]
fn every_stage_name_matches_the_one_the_c_loop_profiled() {
    for stage in Stage::ALL {
        assert!(!stage.name().is_empty());
    }
    assert_eq!(Stage::StepPoll.name(), "core_poll");
    assert_eq!(Stage::StepPost.name(), "core_post");
    assert_eq!(Stage::Network.name(), "net_poll");
}