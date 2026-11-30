// SPDX-License-Identifier: MIT
//! The stage's own state: the connection table, admission order, and the
//! frame arithmetic a Request owes.
//!
//! They test the server's half of one pass; the engine's half is tested in
//! `engine/owner_loop_tests.rs`.

extern crate std;

use super::*;
use crate::engine::{EngineEvent as Event, Handle};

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
    let mut connections = [waiting(1, 300), waiting(1, 100), waiting(1, 200)];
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
    let mut connections = [waiting(1, 100), waiting(1, 200), waiting(2, 150)];
    hold_behind(&mut connections, 7, 1, None, 100);
    assert_eq!(
        connections[0].held, 0,
        "the waiter that did not fit stays ready"
    );
    assert_eq!(
        connections[1].held, 7,
        "a younger waiter of the same model is held"
    );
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
fn a_deferred_syn_grows_the_table_to_admit_the_burst() {
    // The table an Image's batch sizes is 33; an open-loop trace offers
    // hundreds of arrivals in the same second. Each deferred SYN is one
    // arrival the client had to retransmit, so the table grows past them.
    assert_eq!(
        Capacity::grown_for(33, 0),
        None,
        "nothing deferred, nothing to grow"
    );
    assert_eq!(Capacity::grown_for(33, 1), Some(64));
    assert_eq!(Capacity::grown_for(33, 200), Some(256));
    assert_eq!(Capacity::grown_for(256, 200), Some(512));
    assert_eq!(
        Capacity::grown_for(MAX_CONNECTIONS, 1),
        None,
        "a table at the ceiling admits what it can and defers the rest"
    );
    assert_eq!(
        Capacity::grown_for(MAX_CONNECTIONS - 1, 64),
        Some(MAX_CONNECTIONS)
    );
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
    assert_eq!(
        connection.have, 0,
        "the next request starts at its first byte"
    );
    assert_eq!(connection.phase, Phase::Head);
    assert_eq!(
        connection.instance, 0,
        "the route is re-read, not carried over"
    );
}

#[test]
fn a_request_owes_one_frame_per_token_and_one_terminal() {
    assert_eq!(frames(0), 1);
    assert_eq!(frames(128), 129);
    assert_eq!(frames(u32::MAX), u32::MAX);
}

#[test]
fn image_capacity_growth_keeps_partial_inputs_sessions_and_pending_releases() {
    let mut live = Live::new();
    live.connections[3] = waiting(17, 123);
    live.connections[3].session = 55;
    live.connections[3].have = 7;
    live.connections[3].phase = Phase::Body;
    live.input[3] = b"partial".to_vec();
    let event = Event {
        handle: Handle {
            slot: 1,
            generation: 9,
        },
        request: 7,
        session: 55,
        token: 17,
        sequence: 2,
        terminal: true,
        cancelled: false,
    };
    live.connections[3].live = 1;
    live.connections[3].ended = 1;
    live.connections[3].terminal_rows[0] = Some(event);
    live.engine.events[2] = Some(event);
    let required = Capacity::from_images([(128, 128), (16, 16)]).unwrap();
    assert_eq!(
        required,
        Capacity {
            connections: 289,
            events: 144
        }
    );
    assert_eq!(
        live.grow(
            required,
            |slots| {
                assert_eq!(slots, 289);
                Err(crate::Error::Capacity)
            },
            |_| panic!("decoder refusal must preserve network state")
        ),
        Err(crate::Error::Capacity)
    );
    assert_eq!(
        live.grow(
            required,
            |slots| {
                assert_eq!(slots, 289);
                Ok(())
            },
            |slots| {
                assert_eq!(slots, 289);
                Err(crate::Error::Capacity)
            }
        ),
        Err(crate::Error::Capacity)
    );
    assert_eq!(live.connections.len(), MIN_CONNECTIONS);
    assert_eq!(live.unsent.len(), MIN_CONNECTIONS);
    assert_eq!(live.engine.events.len(), 32);
    assert_eq!(&live.input[3][..], b"partial");
    let mut decoder_slots = MIN_CONNECTIONS;
    assert_eq!(
        live.grow(
            required,
            |slots| {
                decoder_slots = slots;
                Ok(())
            },
            |slots| {
                assert_eq!(slots, 289);
                Ok(())
            }
        ),
        Ok(true)
    );
    assert_eq!(decoder_slots, live.connections.len());
    assert_eq!(live.connections.len(), 289);
    assert_eq!(live.unsent.len(), 289, "one unsent buffer per connection");
    assert_eq!(live.engine.events.len(), 144);
    assert_eq!(live.connections[3].session, 55);
    assert_eq!(live.connections[3].have, 7);
    assert_eq!(live.connections[3].terminal_rows[0].unwrap().handle, event.handle);
    assert_eq!(live.engine.events[2].unwrap().token, 17);
    assert_eq!(&live.input[3][..], b"partial");
    assert_eq!(live.input.len(), 289);
    assert!(live
        .input
        .iter()
        .enumerate()
        .all(|(i, bytes)| i == 3 || bytes.capacity() == 0));
    assert_eq!(
        live.grow(
            Capacity::from_images([]).unwrap(),
            |_| panic!("must not shrink decoder state"),
            |_| panic!("must not shrink TCP state")
        ),
        Ok(false)
    );
}

#[test]
fn pending_state_demand_counts_each_retained_wire_once_and_excludes_active_requests() {
    let mut c = [Connection::EMPTY; 4];
    for slot in &mut c {
        slot.used = true;
        slot.phase = Phase::Adopt;
        slot.instance = 7;
        slot.state_tokens = 256;
    }
    c[1].phase = Phase::Stream;
    c[1].live = 1;
    c[2].instance = 9;
    c[3].used = false;
    assert_eq!(pending_state_tokens(&c, 7), 256);
    assert_eq!(pending_state_tokens(&c, 7), 256);
    assert_eq!(pending_state_tokens(&c, 9), 256);
    assert_eq!(pending_state_tokens(&c, 0), 0);
    c[0].phase = Phase::Response;
    assert_eq!(pending_state_tokens(&c, 7), 0);
}

#[test]
fn growing_1089_connections_allocates_no_input_payload() {
    let mut live = Live::new();
    assert!(live.input.iter().all(|bytes| bytes.capacity() == 0));
    assert_eq!(
        live.grow(
            Capacity {
                connections: 1089,
                events: 544
            },
            |_| Ok(()),
            |_| Ok(())
        ),
        Ok(true)
    );
    assert_eq!(live.connections.len(), 1089);
    assert_eq!(live.input.len(), 1089);
    assert!(live
        .input
        .iter()
        .all(|bytes| bytes.len() == 0 && bytes.capacity() == 0));
}

#[test]
fn completed_and_closed_inputs_return_their_allocation() {
    let mut connections = [Connection::EMPTY; 3];
    connections[0].used = true;
    connections[0].have = 7;
    connections[0].phase = Phase::Adopt;
    connections[1].used = true;
    let mut input = vec![b"partial".to_vec(); 3];
    release_inputs(&connections, &mut input);
    assert_eq!(input[0], b"partial");
    assert_eq!(input[1].capacity(), 0);
    assert_eq!(input[2].capacity(), 0);
    connections[0].restart();
    release_inputs(&connections, &mut input);
    assert_eq!(input[0].capacity(), 0);
}
