// SPDX-License-Identifier: MIT
// The one owner loop: what one pass does, over real Instances on the host model.

extern crate std;

use super::*;
use crate::engine::objects::tests::{instance, TestInstance};
use crate::engine::objects::Admission;
use crate::gpu::runlist::Runlists;
use std::collections::BTreeMap;

/// An Instance holding one admitted Request that wants `output` tokens.
fn serving(output: u32) -> TestInstance {
    let mut serving = instance(crate::Policy::Deadline, 1);
    serving
        .admit(
            Admission {
                session: 1,
                sharing_scope: 1,
                request: 1,
                output,
                first_deadline: 10,
                token_interval: 5,
            },
            &[3, 4],
        )
        .unwrap();
    serving
}

fn lookup<'a>(all: &'a mut BTreeMap<u64, TestInstance>, id: u64) -> Option<&'a mut Instance<'static>> {
    all.get_mut(&id).map(|held| &mut **held)
}

fn candidate(id: u64, channel: i32, in_flight: u32) -> Candidate {
    Candidate {
        id,
        state: 1,
        channel,
        in_flight,
    }
}

#[test]
fn the_first_ready_instance_posts_without_a_preexisting_step() {
    let mut held = BTreeMap::from([(7, serving(2))]);
    let mut candidates = [candidate(7, 0, 0)];
    let mut events = [None; EVENTS];
    let mut posted = [0; MAX_INSTANCES];
    let first = pass(
        &mut candidates,
        &mut held,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted,
        &mut 0,
        100,
    )
    .unwrap();
    assert_eq!((first.posted, first.polled, first.events), (1, 0, 0));
    assert!(held[&7].step_in_flight());
    assert_eq!(candidates[0].in_flight, 1);
    assert_eq!(posted[0], 100);
    let second = pass(
        &mut candidates,
        &mut held,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted,
        &mut 0,
        130,
    )
    .unwrap();
    assert_eq!((second.polled, second.events), (1, 1));
    assert!(events[0].is_some());
}

#[test]
fn a_later_post_error_preserves_only_this_pass_s_fenced_events() {
    let mut first = serving(2);
    assert_eq!(first.submit_step(), Ok(true));
    first.knobs.fail_prepare.set(Some(Error::Engine));
    let mut held = BTreeMap::from([(1, first)]);
    let mut candidates = [candidate(1, 0, 1)];
    let mut events = [None; EVENTS];
    let result = pass(
        &mut candidates,
        &mut held,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        1,
    );
    assert_eq!(result.err(), Some(Error::Quarantined));
    // The fenced event was published and acknowledged before the post failed.
    assert_eq!(events[0].unwrap().sequence, 1);
    assert!(!held[&1].step_in_flight());
    // The failure reset the Instance. A fresh invocation cannot redrain that
    // previous publication: all it can publish is the cancellation.
    pass(
        &mut candidates,
        &mut held,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        2,
    )
    .unwrap();
    assert!(events.iter().flatten().all(|event| event.cancelled));
}
