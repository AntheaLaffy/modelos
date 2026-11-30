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
fn image_capacity_growth_keeps_partial_inputs_sessions_and_pending_releases() {
    let mut live = Live::new();
    live.connections[3] = waiting(17, 123);
    live.connections[3].session = 55;
    live.connections[3].have = 7;
    live.connections[3].phase = Phase::Body;
    live.connections[3].input = b"partial".to_vec();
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
    assert_eq!(live.engine.events.len(), 32);
    assert_eq!(&live.connections[3].input[..], b"partial");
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
    assert_eq!(live.engine.events.len(), 144);
    assert_eq!(live.connections[3].session, 55);
    assert_eq!(live.connections[3].have, 7);
    assert_eq!(live.connections[3].terminal_rows[0].unwrap().handle, event.handle);
    assert_eq!(live.engine.events[2].unwrap().token, 17);
    assert_eq!(&live.connections[3].input[..], b"partial");
    assert!(live
        .connections
        .iter()
        .enumerate()
        .all(|(i, c)| i == 3 || c.input.capacity() == 0));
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
    let mut c = [const { Connection::EMPTY }; 4];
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
