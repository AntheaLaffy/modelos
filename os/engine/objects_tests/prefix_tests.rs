//! The prefix cache under the Instance: a computed prefix leaving its Step,
//! and a saved one entering a Request. The production Gpu and its Store run
//! over the host model (`host_tests.rs`); the copy fence the Image owner's own
//! poll would deliver is `Store::settle_pending`.
extern crate std;
use super::*;
use crate::memory::{tier::Store, ObjectId};

fn identity() -> Identity {
    Identity {
        weights: [1; 32],
        code: [2; 32],
        layout: 9,
        platform: 1,
        adapter: 3,
    }
}

/// An Instance of `bounds` whose Store holds `store` and has the RAM its
/// frames charge.
fn cached(bounds: Envelope, store: Store) -> TestInstance {
    let mut c = load_instance(image(bounds), host::gpu(false, None), Policy::Deadline).unwrap();
    c.engine.prefix = store;
    c.set_prefix_ram(64 << 20).unwrap();
    c
}

/// An Instance whose model has a state codec, publishing the three tokens it
/// has consumed of a four-token prompt.
fn publishing() -> TestInstance {
    let mut store = Store::new();
    store
        .enable(
            ObjectId {
                namespace: 0,
                slot: 1,
            },
            9,
            identity(),
        )
        .unwrap();
    let c = cached(envelope(2), store);
    c.knobs.plain.set(true);
    c.knobs.consumed.set(3);
    c
}

fn settle(c: &mut TestInstance, published: bool) {
    unsafe { c.engine.prefix.settle_pending(published) }.unwrap();
}

#[test]
fn a_step_answers_at_its_compute_fence_and_its_flight_waits_for_the_save() {
    let mut c = publishing();
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    assert!(c.submit_step(0).unwrap());
    let mut events = [None; TEST_ROWS];
    // The answer goes out at the compute fence; the save is still copying.
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert_eq!(events[0].unwrap().handle, h);
    assert!(!events[0].unwrap().terminal);
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 4);
    c.acknowledge(1, h, 0).unwrap();
    let steps = c.knobs.steps.borrow().len();
    let previous = events[0].unwrap();
    for _ in 0..3 {
        assert_eq!(c.poll_step(&mut events), Ok(None));
        assert_eq!(events[0].unwrap().handle, previous.handle);
        assert_eq!(events[0].unwrap().sequence, previous.sequence);
        // The next Step waits for the copy, which reads this Step's state.
        assert!(c.step_in_flight());
        assert_eq!(c.submit_step(0), Err(Error::State));
        assert_eq!(c.knobs.steps.borrow().len(), steps);
        // The frame the save reserved is charged to the Instance meanwhile.
        assert!(c.engine.prefix.bytes() > 0);
        assert!(!c.engine.prefix.is_idle());
    }
    settle(&mut c, true);
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert!(!c.step_in_flight());
    assert!(c.engine.prefix.is_idle());
    assert_eq!(c.knobs.steps.borrow().len(), steps);
}

#[test]
fn cancellation_drains_the_save_before_the_terminal_event_and_the_release() {
    let mut c = publishing();
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    c.submit_step(0).unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(!events[0].unwrap().cancelled);
    c.cancel(1, h).unwrap();
    c.quiesce().unwrap();
    assert_eq!(c.park(), Err(Error::State));
    assert_eq!(c.retire(), Err(Error::State));
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.accounting().live, 1);
    // The copy fences skipped: only now does the cancellation answer.
    settle(&mut c, false);
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().cancelled);
    assert_eq!(c.accounting().live, 1);
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.accounting().live, 0);
    assert_eq!(c.state(), InstanceState::Drained);
}

#[test]
fn dynamic_shared_prompts_expose_current_state_before_the_last_input() {
    let bounds = Envelope {
        max_prompt: 256,
        max_sequence: 272,
        prefill_quantum: 128,
        ..envelope(2)
    };
    let mut store = Store::new();
    store
        .enable(
            ObjectId {
                namespace: 0,
                slot: 1,
            },
            9,
            identity(),
        )
        .unwrap();
    let mut c = cached(bounds, store);
    c.budget.prefill_tokens = 128;
    let mut a = admission(1, 1);
    a.output = 1;
    let h = c.admit(a, &[17; 128]).unwrap();
    c.submit_step(0).unwrap();
    // The first Step stops one input short, so a later hit can run it.
    assert_eq!(c.engine.posted_rows()[0].count, 127);
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert!(events.iter().all(Option::is_none));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 127);
    c.submit_step(0).unwrap();
    assert_eq!(c.engine.posted_rows()[0].count, 1);
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert_eq!(events[0].unwrap().handle, h);
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 128);
}

/// An Instance whose Store holds a saved prefix, key `[9, 10]` in scope 7.
fn restoring() -> TestInstance {
    let (store, memory) = Store::saved_prefix();
    core::mem::forget(memory);
    cached(envelope(2), store)
}

fn shared(request: u32) -> Admission {
    Admission {
        sharing_scope: 7,
        ..admission(request, 1)
    }
}

#[test]
fn a_pending_restore_holds_its_request_and_its_steps_until_the_copy_fences() {
    let mut c = restoring();
    let h = c.admit(shared(1), &[9, 10, 11]).unwrap();
    assert_eq!(c.request(1, h).map(|r| r.state), Ok(RequestState::Restoring));
    assert_eq!(c.request_counts(), (0, 1));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    assert!(!c.request_ready(c.requests[h.slot as usize].as_ref().unwrap()));
    // The restore writes the model's state: no Step posts beside it.
    assert!(!c.submit_step(0).unwrap());
    assert!(!c.engine.prefix.is_idle());
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    settle(&mut c, false);
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    // The two saved tokens are the Request's now; it computes the last input.
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 2);
    assert_eq!(c.request(1, h).map(|r| r.state), Ok(RequestState::Prefill));
    assert_eq!(c.request_counts(), (1, 0));
    assert!(c.engine.prefix.is_idle());
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(c.knobs.steps.borrow()[0].1, self::std::vec![(1, 2)]);
}

#[test]
fn a_miss_costs_nothing_and_a_foreign_scope_never_sees_the_prefix() {
    let mut c = restoring();
    // Another scope, and a prompt the saved key is no prefix of.
    let a = c.admit(admission(1, 1), &[9, 10, 11]).unwrap();
    let mut diverging = shared(2);
    diverging.first_deadline = 2;
    let b = c.admit(diverging, &[9, 12, 11]).unwrap();
    for h in [a, b] {
        assert_eq!(c.request(1, h).map(|r| r.state), Ok(RequestState::Admitted));
        assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    }
    assert!(c.engine.prefix.is_idle());
    assert!(c.submit_step(0).unwrap());
}

#[test]
fn cancellation_retains_the_restore_until_its_terminal_poll_and_then_the_ack() {
    let mut c = restoring();
    let h = c.admit(shared(1), &[9, 10, 11]).unwrap();
    c.cancel(1, h).unwrap();
    c.cancel(1, h).unwrap();
    c.quiesce().unwrap();
    assert_eq!(c.park(), Err(Error::State));
    assert_eq!(c.retire(), Err(Error::State));
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
    assert_eq!(c.accounting().live, 1);
    assert!(!c.engine.prefix.is_idle());
    // The copy fences; the hit is never served to a cancelled Request.
    settle(&mut c, false);
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().cancelled);
    assert_eq!(c.accounting().live, 1);
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.accounting().live, 0);
    assert_eq!(c.state(), InstanceState::Drained);
    assert!(c.engine.prefix.is_idle());
}


#[test]
fn session_cancellation_keeps_the_existing_restore_ticket_until_its_fence() {
    let mut c = restoring();
    let h = c.admit(shared(1), &[9, 10, 11]).unwrap();
    let ticket = c.requests[h.slot as usize].unwrap().restoring;
    assert!(ticket.is_some());
    assert_eq!(c.cancel_session(2), Ok(0));
    assert_eq!(c.cancel_session(1), Ok(1));
    assert_eq!(c.cancel_session(1), Ok(0));
    assert_eq!(c.requests[h.slot as usize].unwrap().restoring, ticket);
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
    settle(&mut c, false);
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().cancelled);
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.accounting().live, 0);
}


#[test]
fn ready_activity_is_recorded_while_a_restore_prevents_posting() {
    let mut c = restoring();
    c.admit(shared(1), &[9, 10, 11]).unwrap();
    c.admit(Admission { sharing_scope: 8, ..shared(2) }, &[1]).unwrap();
    assert_eq!(c.request_counts(), (1, 1));
    c.knobs.committed_reads.set(0);
    assert_eq!(crate::engine::owner_loop::post(&mut c, 100), Ok(0));
    assert_eq!(c.last_active_ns(), 100);
    assert_eq!(c.knobs.committed_reads.get(), 1);
    assert!(c.knobs.steps.borrow().is_empty());
    assert!(!c.step_in_flight());
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    settle(&mut c, true);
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(crate::engine::owner_loop::post(&mut c, 130), Ok(1));
    assert_eq!(crate::engine::owner_loop::poll(&mut c, &mut events, 140), Ok(2));
}
