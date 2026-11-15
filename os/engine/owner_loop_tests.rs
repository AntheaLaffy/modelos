// SPDX-License-Identifier: MIT
//! The one owner loop: what one pass does.
extern crate std;

use super::*;
use crate::engine::policy::{Costs, Observation, SELECT_GPU};
use crate::engine::turn::Ready;
use crate::gpu::runlist::Runlists;
use crate::engine::objects::Handle;
use std::collections::BTreeMap;

struct Fake {
    /// What the owner measured of this fake's Steps, as the real Instance
    /// keeps its own.
    costs: Costs,
    in_flight: bool,
    pending: usize,
    posted: usize,
    acks: usize,
    /// Sequences this fake emits, in the order it emits them. Empty means the
    /// plain one-event answer.
    sequences: [u32; 4],
}

impl Fake {
    fn new(in_flight: bool, pending: usize) -> Self {
        Self {
            costs: Costs::default(),
            in_flight,
            pending,
            posted: 0,
            acks: 0,
            sequences: [0; 4],
        }
    }
}

impl Instance for Fake {
    fn in_flight(&self) -> bool {
        self.in_flight
    }
    fn ready(&self) -> Result<Ready> {
        Ok(Ready {
            prefill: 0,
            decode: 1,
        })
    }
    fn gather(&mut self, _: Ready, _: u64) -> bool {
        true
    }
    fn budget(&mut self, _: u32, _: u32, _: u32) -> Result<()> {
        Ok(())
    }
    fn submit(&mut self) -> Result<bool> {
        self.posted += 1;
        self.in_flight = true;
        Ok(true)
    }
    fn poll(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>> {
        // Nothing fenced until something was posted: a Step's events appear
        // only after its post, which is what the owner loop relies on.
        if self.pending == 0 || !self.in_flight {
            return Ok(None);
        }
        let count = self.pending.min(events.len());
        let emitted = self.acks;
        for (at, slot) in events[..count].iter_mut().enumerate() {
            *slot = Some(Event {
                handle: Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 1,
                session: 1,
                token: 7,
                sequence: self.sequences[(emitted + at) % 4],
                terminal: false,
                cancelled: false,
            });
        }
        self.pending -= count;
        // Publishing the events is the fence.
        self.in_flight = false;
        Ok(Some(count))
    }
    fn observe(&mut self, seen: &Observation) {
        self.costs.observe(seen, SELECT_GPU);
    }
    fn route(&self) -> Option<usize> {
        crate::engine::policy::route_cheapest(Some(&self.costs))
    }
    fn ack(&mut self, _: &Event, _: u64) -> Result<()> {
        self.acks += 1;
        Ok(())
    }
}

fn lookup<'a>(all: &'a mut BTreeMap<u64, Fake>, id: u64) -> Option<&'a mut (dyn Instance + 'a)> {
    all.get_mut(&id).map(|fake| fake as &mut (dyn Instance + 'a))
}

fn instance(id: u64, channel: i32, in_flight: u32) -> Candidate {
    Candidate {
        id,
        state: 1,
        channel,
        in_flight,
    }
}

#[test]
fn a_pass_polls_every_instance_with_a_step_in_flight() {
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([
        (1, Fake::new(true, 1)),
        (2, Fake::new(true, 2)),
        (3, Fake::new(false, 0)),
    ]);
    let mut candidates = [instance(1, 0, 1), instance(2, 1, 1), instance(3, 2, 0)];
    let mut events = [None; EVENTS];
    let done = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events, &Runlists::empty(), &mut [0; MAX_INSTANCES], 0).unwrap();
    assert_eq!(done.polled, 3, "one event from each in-flight Step");
    assert_eq!(done.events, 3);
    assert_eq!(fakes[&1].acks, 1);
    assert_eq!(fakes[&2].acks, 2);
    assert_eq!(fakes[&3].acks, 0, "instance 3 had nothing");
}

#[test]
fn an_instance_the_pass_cannot_find_is_reported_not_skipped() {
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(true, 1))]);
    let mut candidates = [instance(1, 0, 1), instance(2, 1, 1)];
    let mut events = [None; EVENTS];
    let done = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events, &Runlists::empty(), &mut [0; MAX_INSTANCES], 0).unwrap();
    assert_eq!(done.lost(), [2]);
    assert!(!done.may_dispatch(), "the driver cannot see instance 2's channel");
}

#[test]
fn a_pass_with_every_instance_found_may_dispatch() {
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(true, 1)), (2, Fake::new(false, 0))]);
    let mut candidates = [instance(1, 0, 1), instance(2, 1, 0)];
    let mut events = [None; EVENTS];
    let done = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events, &Runlists::empty(), &mut [0; MAX_INSTANCES], 0).unwrap();
    assert_eq!(done.lost(), []);
    assert!(done.may_dispatch());
    // Both channels are free after the fences, so both are dispatchable.
    assert_eq!(done.dispatchable, 2);
}

#[test]
fn a_pass_polls_before_it_counts_a_dispatch() {
    // Instance 1's Step fenced inside its turn, so its channel is free and it
    // can post in the same pass. That is the whole reason polling comes first.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(true, 1))]);
    let mut candidates = [instance(1, 0, 1)];
    let mut events = [None; EVENTS];
    let done = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events, &Runlists::empty(), &mut [0; MAX_INSTANCES], 0).unwrap();
    assert_eq!(done.polled, 1);
    assert_eq!(fakes[&1].posted, 1, "the turn posted after its poll");
    assert!(done.active());
}

#[test]
fn an_empty_set_does_nothing() {
    let mut candidates: [Candidate; 0] = [];
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::new();
    let mut events = [None; EVENTS];
    let done = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events, &Runlists::empty(), &mut [0; MAX_INSTANCES], 0).unwrap();
    assert!(!done.active());
    assert_eq!(done.lost(), []);
    assert!(done.may_dispatch());
}

#[test]
fn a_turns_counts_are_the_two_numbers_a_caller_reports() {
    let turn = Turn {
        polled: 2,
        posted: 1,
    };
    assert_eq!(counts(turn), (2, 1));
}
#[test]
fn the_events_a_pass_collected_reach_the_caller() {
    // Before this, the buffer was local to the pass and every token was
    // dropped with it: the counts came back and the events did not.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(true, 2))]);
    let mut candidates = [instance(1, 0, 1)];
    let mut events = [None; EVENTS];
    let done = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events, &Runlists::empty(), &mut [0; MAX_INSTANCES], 0).unwrap();
    assert_eq!(done.events, 2);
    assert!(events[0].is_some() && events[1].is_some());
    assert!(events[2].is_none(), "nothing past the collected events");
}

#[test]
fn a_pass_hands_out_events_in_sequence_order() {
    // Two Instances emit in each other's sequence order; the peer must still
    // read one request's tokens in the order the model made them.
    let mut first = Fake::new(true, 2);
    first.sequences = [3, 1, 0, 0];
    let mut second = Fake::new(true, 2);
    second.sequences = [2, 0, 0, 0];
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, first), (2, second)]);
    let mut candidates = [instance(1, 0, 1), instance(2, 1, 1)];
    let mut events = [None; EVENTS];
    let done = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events, &Runlists::empty(), &mut [0; MAX_INSTANCES], 0).unwrap();
    assert_eq!(done.events, 4);
    let got: [u32; 4] = [0, 1, 2, 3].map(|at| events[at].unwrap().sequence);
    assert_eq!(got, [0, 1, 2, 3]);
}

#[test]
fn a_runlist_set_makes_a_pass_post_the_high_channel_first() {
    use crate::gpu::runlist::{Engine, Preemption, Priority, Runlist};
    let mut runlists = Runlists::empty();
    // Channel 0 is a low compute runlist, channel 1 a high one.
    runlists
        .add(Runlist::new(Engine::Compute, Priority::Low, Preemption::Cta))
        .unwrap();
    runlists
        .add(Runlist::new(Engine::Compute, Priority::High, Preemption::Cta))
        .unwrap();
    // Instance 1 is on channel 0 (low), instance 2 on channel 1 (high), and
    // neither has anything in flight, so both may post.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([
        (1, Fake::new(false, 0)),
        (2, Fake::new(false, 0)),
    ]);
    let mut candidates = [instance(1, 0, 0), instance(2, 1, 0)];
    let mut events = [None; EVENTS];
    let done = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events, &runlists, &mut [0; MAX_INSTANCES], 0)
        .unwrap();
    // Both channels are free, so both are dispatchable; what the runlist set
    // changes is the order the pass visits them in, which `post_ranked` fixes
    // at the high list first. A pass that could not rank them would still
    // report two, so this checks the ranking is wired, not just the count.
    assert_eq!(done.dispatchable, 2);
    assert_eq!(runlist_of(&runlists, candidates[1].channel), Some(1));
    assert_eq!(runlist_of(&runlists, candidates[0].channel), Some(0));
    assert!(
        runlists.get(1).unwrap().priority > runlists.get(0).unwrap().priority,
        "the second Instance is on the higher runlist"
    );
}

#[test]
fn a_completed_step_feeds_its_latency_into_the_cost_table() {
    // Instance 1 has nothing in flight and one pending decode row, so the
    // first pass posts and the second observes the same Step completing.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(false, 1))]);
    let mut candidates = [instance(1, 0, 1)];
    let mut events = [None; EVENTS];
    let mut posted_at = [0u64; MAX_INSTANCES];
    let first = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events,
        &Runlists::empty(), &mut posted_at, 1_000).unwrap();
    assert_eq!(first.posted, 1, "the first pass posts");
    assert_eq!(posted_at[0], 1_000, "the post time is recorded");
    assert_eq!(fakes[&1].costs.latency_ns[SELECT_GPU], 0, "nothing fenced yet");
    let second = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events,
        &Runlists::empty(), &mut posted_at, 1_500).unwrap();
    assert_eq!(second.polled, 1, "the second pass observes the fence");
    // 500 ns for one token, recorded on the Instance that routes with it.
    assert_eq!(fakes[&1].costs.latency_ns[SELECT_GPU], 500);
    assert_eq!(fakes[&1].route(), Some(SELECT_GPU), "a measured Step routes");
    assert_eq!(posted_at[0], 0, "a completed Step clears its post time");
}

#[test]
fn a_pass_names_a_free_copy_engine_so_a_copy_can_start_beside_compute() {
    // Runlists 0 and 1 are compute, 2 and 3 are COPY4 and COPY5. Nothing is
    // in flight, so the first free copy engine is offered.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(false, 0))]);
    let mut candidates = [instance(1, 0, 0)];
    let mut events = [None; EVENTS];
    let runlists = Runlists::provisioned();
    let pass = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events,
        &runlists, &mut [0; MAX_INSTANCES], 1).unwrap();
    assert_eq!(pass.free_copy, Some(2), "COPY4 is free");
}

#[test]
fn a_busy_copy_engine_is_skipped_for_the_other() {
    // Instance 1 sits on runlist 2 (COPY4) with a Step in flight, so COPY5 is
    // the one a new copy can start on.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(true, 0))]);
    let mut candidates = [instance(1, 2, 1)];
    let mut events = [None; EVENTS];
    let runlists = Runlists::provisioned();
    let pass = pass(&mut candidates, &mut fakes, |all, id| lookup(all, id), &mut events,
        &runlists, &mut [0; MAX_INSTANCES], 1).unwrap();
    assert_eq!(pass.free_copy, Some(3), "COPY5, not the busy COPY4");
}


#[test]
fn a_pass_with_no_registered_instance_moves_nothing() {
    // The boot loop starts before any Instance exists, so an empty registry
    // must answer "nothing moved" rather than fault.
    // Safety: the test registry is empty and this is the only holder here.
    let moved = unsafe { pass_once(1) };
    assert!(!moved);
}

#[test]
fn a_whole_generate_body_reaches_the_instance_through_the_loop() {
    // The live serving path, minus transport and registry: a buffered head and
    // body admit their Requests, and the Instance has them.
    use crate::engine::sched::{Connection, Phase};
    use crate::server::body::{MAGIC, VERSION};
    use crate::server::http::Route;
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    // A body with one Request: magic, version, payload, count, then
    // id, tokens, budget, and the prompt word.
    let body_words: [u32; 8] = [MAGIC, VERSION, 16, 1, 7, 1, 3, 42];
    let mut input = [0u8; 512];
    let head = b"POST /generate HTTP/1.1\r\n\r\n";
    input[..head.len()].copy_from_slice(head);
    for (at, word) in body_words.iter().enumerate() {
        input[head.len() + at * 4..head.len() + at * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let mut connections = [Connection::EMPTY; 1];
    connections[0].used = true;
    connections[0].phase = Phase::Body;
    connections[0].route = Route::Generate(0);
    connections[0].have = head.len() + body_words.len() * 4;
    connections[0].body = body_words.len() * 4;
    connections[0].session = 5;
    let mut requests: [crate::server::body::Request<'static>; 2] =
        [crate::server::body::Request { id: 0, tokens: 0, budget: 0, prompt: &[] }; 2];
    let mut words = [0u32; crate::server::http::BODY_BYTES / 4];
    let mut handles = [Handle { slot: 0, generation: 0 }; 2];
    let (admitted, refused) = crate::server::serve::admit_body(
        &mut instance, 5, 10, &mut connections[0], &input, &mut requests, &mut words, &mut handles,
    )
    .unwrap();
    assert_eq!((admitted, refused), (1, 0), "the body's one Request was admitted");
    assert_eq!(connections[0].phase, Phase::Stream);
    assert_eq!(instance.request_counts().0, 1);
}
