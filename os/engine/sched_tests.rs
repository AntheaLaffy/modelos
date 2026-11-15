// SPDX-License-Identifier: MIT
//! Scheduling: admission and batch choice.
extern crate std;

use super::*;

fn waiting(instance: u64, arrival: u64) -> Connection {
    let mut connection = Connection::EMPTY;
    connection.used = true;
    connection.phase = Phase::Adopt;
    connection.instance = instance;
    connection.arrival = arrival;
    connection
}

#[test]
fn a_freed_slot_goes_to_the_longest_wait_not_the_lowest_connection() {
    // Connection 0 arrived last, so it is the *shortest* wait. If the owner
    // walked the array it would serve 0; it must serve 2.
    let mut connections = [
        waiting(1, 300),
        waiting(1, 100),
        waiting(1, 200),
    ];
    assert_eq!(next_adopter(&connections, 1, Some(1)), Some(1));
    connections[1].held = 1;
    assert_eq!(next_adopter(&connections, 1, Some(1)), Some(2));
    connections[2].held = 1;
    assert_eq!(next_adopter(&connections, 1, Some(1)), Some(0));
    connections[0].held = 1;
    assert_eq!(next_adopter(&connections, 1, Some(1)), None);
}

#[test]
fn a_waiter_that_does_not_fit_holds_its_models_younger_waiters_only() {
    // The oldest waiter of model 1 does not fit this pass. Its younger
    // waiters are held, so the entry cannot go to a shorter wait; model 2's
    // waiters are untouched.
    let mut connections = [
        waiting(1, 100),
        waiting(1, 200),
        waiting(2, 150),
    ];
    hold_behind(&mut connections, 7, 1, None, 100);
    assert_eq!(connections[0].held, 0, "the waiter that did not fit stays ready");
    assert_eq!(connections[1].held, 7, "a younger waiter of the same model is held");
    assert_eq!(connections[2].held, 0, "another model's waiter is free");
    assert_eq!(next_adopter(&connections, 7, Some(1)), Some(0));
    assert_eq!(next_adopter(&connections, 7, Some(2)), Some(2));
}

#[test]
fn an_older_waiter_is_not_held_by_a_younger_one() {
    // Only waiters arriving after the one that did not fit are held.
    let mut connections = [waiting(1, 50), waiting(1, 100)];
    hold_behind(&mut connections, 3, 1, None, 100);
    assert_eq!(connections[0].held, 0);
    assert_eq!(connections[1].held, 0);
}

#[test]
fn a_model_filter_keeps_other_models_out_of_its_pass() {
    let connections = [waiting(1, 10), waiting(2, 20)];
    assert_eq!(next_adopter(&connections, 1, Some(2)), Some(1));
    assert_eq!(next_adopter(&connections, 1, Some(1)), Some(0));
    assert_eq!(next_adopter(&connections, 1, Some(3)), None);
}

#[test]
fn adoption_skips_connections_that_are_not_waiting() {
    let mut streaming = waiting(1, 1);
    streaming.phase = Phase::Stream;
    let mut lost = waiting(1, 2);
    lost.phase = Phase::Lost;
    let mut idle = waiting(1, 3);
    idle.used = false;
    let connections = [streaming, lost, idle, waiting(1, 4)];
    assert_eq!(next_adopter(&connections, 1, Some(1)), Some(3));
}

#[test]
fn an_absent_slot_is_backpressure_not_a_refusal() {
    assert!(can_admit(2, 1));
    assert!(!can_admit(2, 2));
    assert!(!can_admit(0, 0), "a full Model admits nothing");
}

#[test]
fn connections_follow_the_image_batch_and_keep_a_floor() {
    // One batch runs while one waits, plus the control port.
    assert_eq!(connections_for(16), 33);
    assert_eq!(connections_for(2), MIN_CONNECTIONS);
    assert_eq!(connections_for(0), MIN_CONNECTIONS);
}

#[test]
fn a_served_connection_keeps_its_session_and_deadline_on_restart() {
    let mut connection = Connection::EMPTY;
    connection.used = true;
    connection.served = true;
    connection.session = 9;
    connection.deadline = 42;
    connection.arrival = 5;
    connection.have = 17;
    connection.phase = Phase::Response;
    connection.instance = 3;
    connection.restart();
    assert_eq!(connection.session, 9);
    assert_eq!(connection.deadline, 42);
    assert_eq!(connection.arrival, 5);
    assert!(connection.served, "a keep-alive connection stays served");
    assert!(connection.used);
    assert_eq!(connection.have, 0, "the next request starts at its first byte");
    assert_eq!(connection.phase, Phase::Head);
    assert_eq!(connection.instance, 0, "the route is re-read, not carried over");
}

#[test]
fn events_are_ordered_by_request_then_sequence() {
    let event = |request: u32, sequence: u32, terminal: bool| Event {
        handle: Handle { slot: 0, generation: 0 },
        request,
        session: 1,
        token: request,
        sequence,
        terminal,
        cancelled: false,
    };
    let mut events = [
        event(2, 0, false),
        event(1, 1, false),
        event(1, 0, false),
    ];
    order(&mut events);
    assert_eq!(
        events.map(|event| (event.request, event.sequence)),
        [(1, 0), (1, 1), (2, 0)]
    );
}

#[test]
fn a_request_owes_one_frame_per_token_and_one_terminal() {
    assert_eq!(frames(0), 1);
    assert_eq!(frames(128), 129);
    assert_eq!(frames(u32::MAX), u32::MAX);
}
#[test]
fn an_admission_is_sized_by_the_policy_not_a_constant() {
    use crate::engine::policy::{Queue, Request};
    let queue = Queue { waiting: 1, rows: 4, capacity: 8 };
    // The request's own work is four, so the plan gives four even though the
    // budget allows sixteen: the policy narrowed it.
    let small = Request { request: 1, instance: 1, deadline: 0, work: 4 };
    assert_eq!(admitted_output(&queue, &small, 16), 4);
    // Work larger than the budget: the budget is the bound.
    let large = Request { request: 1, instance: 1, deadline: 0, work: 4096 };
    assert_eq!(admitted_output(&queue, &large, 16), 16);
    assert_eq!(admitted_output(&queue, &large, 2), 2);
    // A queue with nothing in it plans nothing, so the request's own budget
    // stands rather than an admission of zero tokens.
    assert_eq!(admitted_output(&Queue::default(), &large, 9), 9);
}
