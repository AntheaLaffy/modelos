// SPDX-License-Identifier: MIT
// The one owner loop: what one pass does, over real Instances on the host model.

extern crate std;

use super::*;
use crate::engine::objects::tests::{finish_park, instance, served, wake, TestInstance};
use crate::engine::objects::{Admission, InstanceState};
use crate::gpu::runlist::Runlists;
use std::collections::BTreeMap;
use crate::Error;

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
        |all, _, id| lookup(all, id),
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
        |all, _, id| lookup(all, id),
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
fn a_parked_instance_posts_nothing_and_its_wake_posts_its_first_request() {
    let mut parked = served();
    parked.park_idle().unwrap();
    finish_park(&mut parked);
    assert_eq!(parked.state(), InstanceState::Retained);
    let mut held = BTreeMap::from([(1, parked), (2, serving(2))]);
    let mut candidates = [candidate(1, 0, 0), candidate(2, 1, 0)];
    candidates[0].state = InstanceState::Retained as u8;
    let mut events = [None; EVENTS];
    let mut posted = [0; MAX_INSTANCES];
    let mut cursor = 0;
    let first = pass(
        &mut candidates,
        &mut held,
        |all, _, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted,
        &mut cursor,
        100,
    )
    .unwrap();
    // Only the Ready Instance posts; the parked one holds no Step and does
    // not stand in the other's way.
    assert_eq!(first.posted, 1);
    assert!(held[&2].step_in_flight() && !held[&1].step_in_flight());
    assert_eq!(held[&1].state(), InstanceState::Retained);
    // The wake gives the parked Instance a model again; its first request
    // posts on the next pass beside the other's fence.
    wake(held.get_mut(&1).unwrap());
    held.get_mut(&1)
        .unwrap()
        .admit(
            Admission {
                session: 1,
                sharing_scope: 1,
                request: 5,
                output: 2,
                first_deadline: 10,
                token_interval: 5,
            },
            &[3, 4],
        )
        .unwrap();
    candidates[0].state = InstanceState::Ready as u8;
    let second = pass(
        &mut candidates,
        &mut held,
        |all, _, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted,
        &mut cursor,
        130,
    )
    .unwrap();
    assert_eq!(second.events, 1);
    assert!(held[&1].step_in_flight());
    assert_eq!(candidates[0].in_flight, 1);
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
        |all, _, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        1,
    );
    assert_eq!(result.err(), Some(Error::Engine));
    // The fenced event was published and acknowledged before the post failed.
    assert_eq!(events[0].unwrap().sequence, 1);
    assert!(!held[&1].step_in_flight());
    // The failure reset the Instance. A fresh invocation cannot redrain that
    // previous publication: all it can publish is the cancellation.
    pass(
        &mut candidates,
        &mut held,
        |all, _, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        2,
    )
    .unwrap();
    assert!(events.iter().flatten().all(|event| event.cancelled));
}
