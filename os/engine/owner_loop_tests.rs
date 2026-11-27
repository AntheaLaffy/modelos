// SPDX-License-Identifier: MIT
//! The one owner loop: what one pass does.

extern crate std;

use super::*;
use crate::engine::objects::Handle;
use crate::engine::owner_loop::Ready;
use crate::engine::policy::{Costs, Observation, SELECT_GPU};
use crate::gpu::runlist::Runlists;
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
    trace: Option<(u64, std::rc::Rc<std::cell::RefCell<std::vec::Vec<u64>>>)>,
    submit_error: Option<Error>,
    /// What the device reported for the Step that just fenced, as a real
    /// Instance's `Gpu` holds it.
    device_busy_ns: u64,
    /// What it reports to the Step pacing: its Step time, earliest deadline
    /// and earliest deadline still ahead (`paced_out`).
    pace: (u64, Option<u64>, Option<u64>),
    /// The busy time the owner last observed, so a test can read what the
    /// loop handed the policy rather than guessing it.
    observed_busy_ns: u64,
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
            trace: None,
            submit_error: None,
            device_busy_ns: 0,
            observed_busy_ns: 0,
            pace: (0, None, None),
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
        if let Some(error) = self.submit_error {
            return Err(error);
        }
        if let Some((id, trace)) = &self.trace {
            trace.borrow_mut().push(*id);
        }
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
        self.observed_busy_ns = seen.busy_ns;
        self.costs.observe(seen, SELECT_GPU);
    }
    fn device_busy_ns(&self) -> u64 {
        self.device_busy_ns
    }
    fn route(&self) -> Option<usize> {
        crate::engine::policy::route_cheapest(Some(&self.costs))
    }
    fn ack(&mut self, _: &Event, _: u64) -> Result<()> {
        self.acks += 1;
        Ok(())
    }
    fn step_ns(&self) -> u64 {
        self.pace.0
    }
    fn earliest_deadline(&self) -> Option<u64> {
        self.pace.1
    }
    fn earliest_on_time(&self, _now: u64) -> Option<u64> {
        self.pace.2
    }
}

fn lookup<'a>(all: &'a mut BTreeMap<u64, Fake>, id: u64) -> Option<&'a mut (dyn Instance + 'a)> {
    all.get_mut(&id)
        .map(|fake| fake as &mut (dyn Instance + 'a))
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
    let done = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        0,
    )
    .unwrap();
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
    let done = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        0,
    )
    .unwrap();
    assert_eq!(done.lost(), [2]);
    assert!(
        !done.may_dispatch(),
        "the driver cannot see instance 2's channel"
    );
    assert_eq!(
        fakes[&1].posted, 0,
        "unknown owner prevents actual dispatch"
    );
}

#[test]
fn a_pass_with_every_instance_found_may_dispatch() {
    let mut fakes: BTreeMap<u64, Fake> =
        BTreeMap::from([(1, Fake::new(true, 1)), (2, Fake::new(false, 0))]);
    let mut candidates = [instance(1, 0, 1), instance(2, 1, 0)];
    let mut events = [None; EVENTS];
    let done = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        0,
    )
    .unwrap();
    assert_eq!(done.lost(), []);
    assert!(done.may_dispatch());
    // Both channels are free after the fences, so both are dispatchable.
    assert_eq!(done.posted, 2);
}

#[test]
fn a_pass_polls_before_it_counts_a_dispatch() {
    // Instance 1's Step fenced inside its turn, so its channel is free and it
    // can post in the same pass. That is the whole reason polling comes first.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(true, 1))]);
    let mut candidates = [instance(1, 0, 1)];
    let mut events = [None; EVENTS];
    let done = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        0,
    )
    .unwrap();
    assert_eq!(done.polled, 1);
    assert_eq!(fakes[&1].posted, 1, "the turn posted after its poll");
    assert!(done.active());
}

#[test]
fn an_empty_set_does_nothing() {
    let mut candidates: [Candidate; 0] = [];
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::new();
    let mut events = [None; EVENTS];
    let done = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        0,
    )
    .unwrap();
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
    let done = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        0,
    )
    .unwrap();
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
    let done = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        0,
    )
    .unwrap();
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
        .add(Runlist::new(
            Engine::Compute,
            Priority::Low,
            Preemption::Cta,
        ))
        .unwrap();
    runlists
        .add(Runlist::new(
            Engine::Compute,
            Priority::High,
            Preemption::Cta,
        ))
        .unwrap();
    // Instance 1 is on channel 0 (low), instance 2 on channel 1 (high), and
    // neither has anything in flight, so both may post.
    let mut fakes: BTreeMap<u64, Fake> =
        BTreeMap::from([(1, Fake::new(false, 0)), (2, Fake::new(false, 0))]);
    let trace = std::rc::Rc::new(std::cell::RefCell::new(std::vec::Vec::new()));
    for (&id, fake) in &mut fakes {
        fake.trace = Some((id, trace.clone()));
    }
    let mut candidates = [instance(1, 0, 0), instance(2, 1, 0)];
    let mut events = [None; EVENTS];
    let done = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &runlists,
        &mut [0; MAX_INSTANCES],
        &mut 0,
        0,
    )
    .unwrap();
    // Both channels are free, so both are dispatchable; what the runlist set
    // changes is the order the pass visits them in, which `post_ranked` fixes
    // at the high list first. A pass that could not rank them would still
    // report two, so this checks the ranking is wired, not just the count.
    assert_eq!(done.posted, 2);
    assert_eq!(
        *trace.borrow(),
        [2, 1],
        "actual high-priority submit precedes low"
    );
    assert_eq!((fakes[&1].posted, fakes[&2].posted), (1, 1));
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
    let first = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted_at,
        &mut 0,
        1_000,
    )
    .unwrap();
    assert_eq!(first.posted, 1, "the first pass posts");
    assert_eq!(posted_at[0], 1_000, "the post time is recorded");
    assert_eq!(
        fakes[&1].costs.latency_ns[SELECT_GPU], 0,
        "nothing fenced yet"
    );
    let second = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted_at,
        &mut 0,
        1_500,
    )
    .unwrap();
    assert_eq!(second.polled, 1, "the second pass observes the fence");
    // 500 ns for one token, recorded on the Instance that routes with it.
    assert_eq!(fakes[&1].costs.latency_ns[SELECT_GPU], 500);
    assert_eq!(
        fakes[&1].route(),
        Some(SELECT_GPU),
        "a measured Step routes"
    );
    assert_eq!(second.posted, 1, "this fake still has a ready next Step");
    assert_eq!(posted_at[0], 1_500, "a next Step records its own post time");
}

#[test]
fn the_device_busy_time_the_step_reported_reaches_the_policy() {
    // The owner times post-to-fence as `elapsed_ns`; `busy_ns` is what the
    // device itself reported. A device that reports nothing must hand the
    // policy 0 - "unknown" - and never its own elapsed time in that field.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, {
        let mut fake = Fake::new(false, 1);
        fake.device_busy_ns = 300;
        fake
    })]);
    let mut candidates = [instance(1, 0, 1)];
    let mut events = [None; EVENTS];
    let mut posted_at = [0u64; MAX_INSTANCES];
    pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted_at,
        &mut 0,
        1_000,
    )
    .unwrap();
    pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted_at,
        &mut 0,
        1_500,
    )
    .unwrap();
    assert_eq!(fakes[&1].observed_busy_ns, 300, "the device's own figure");
    assert_eq!(
        fakes[&1].costs.latency_ns[SELECT_GPU], 500,
        "elapsed stays the owner's separate measurement"
    );
}

#[test]
fn a_device_that_reports_no_clock_leaves_busy_time_unknown() {
    // Zero means "the device reported none", not "the device was idle": the
    // policy must not read the owner's elapsed time into it.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(false, 1))]);
    let mut candidates = [instance(1, 0, 1)];
    let mut events = [None; EVENTS];
    let mut posted_at = [0u64; MAX_INSTANCES];
    pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted_at,
        &mut 0,
        1_000,
    )
    .unwrap();
    pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted_at,
        &mut 0,
        1_500,
    )
    .unwrap();
    assert_eq!(fakes[&1].observed_busy_ns, 0);
}

#[test]
fn a_pass_names_a_free_copy_engine_so_a_copy_can_start_beside_compute() {
    // Runlists 0 and 1 are compute, 2 and 3 are COPY4 and COPY5. Nothing is
    // in flight, so the first free copy engine is offered.
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, Fake::new(false, 0))]);
    let mut candidates = [instance(1, 0, 0)];
    let mut events = [None; EVENTS];
    let runlists = Runlists::provisioned();
    let pass = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &runlists,
        &mut [0; MAX_INSTANCES],
        &mut 0,
        1,
    )
    .unwrap();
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
    let pass = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &runlists,
        &mut [0; MAX_INSTANCES],
        &mut 0,
        1,
    )
    .unwrap();
    assert_eq!(pass.free_copy, Some(3), "COPY5, not the busy COPY4");
}

#[test]
fn a_pass_with_no_registered_instance_moves_nothing() {
    // The boot loop starts before any Instance exists, so an empty registry
    // must answer "nothing moved" rather than fault.
    // Safety: the test registry is empty and this is the only holder here.
    // The serving stage is the one driver over the registry, so it is the one
    // that answers with nothing to do. Tests that register Instances, on a
    // host pool of their own, hold the one lock while they do.
    let _serial = crate::platform::objects::SERIAL
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut live = crate::server::stage::Live::new();
    let moved = unsafe { crate::server::stage::pass_once(&mut live, 1) };
    assert!(!moved);
}

#[test]
fn a_whole_generate_body_reaches_the_instance_through_the_loop() {
    // The live serving path, minus transport and registry: a buffered head and
    // body admit their Requests, and the Instance has them.
    use crate::server::body::{MAGIC, VERSION};
    use crate::server::http::Route;
    use crate::server::stage::{Connection, Phase};
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    // A body with one Request: magic, version, payload, count, then
    // id, tokens, budget, and the prompt word.
    let body_words: [u32; 8] = [MAGIC, VERSION, 16, 1, 7, 1, 3, 42];
    let mut input = std::vec![0u8; 512];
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
    connections[0].length = head.len();
    connections[0].body = body_words.len() * 4;
    connections[0].session = 5;
    let mut requests: [crate::server::body::Request<'static>; 2] = [crate::server::body::Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    }; 2];
    let mut words = std::vec![0u32; crate::server::http::BODY_BYTES / 4];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 2];
    let (admitted, refused) = crate::server::serve::admit_body(
        (19, &mut instance),
        5,
        10,
        &mut connections[0],
        &mut input,
        &mut requests,
        &mut words,
        &mut handles,
    )
    .unwrap();
    assert_eq!(
        (admitted, refused),
        (1, 0),
        "the body's one Request was admitted"
    );
    assert_eq!(connections[0].phase, Phase::Stream);
    assert_eq!(instance.request_counts().0, 1);
}

// ---- turn ----
mod turn {
    extern crate std;
    use super::*;

    use crate::engine::objects::Handle;

    /// A plain Instance: records what the loop asked for and answers yes or no,
    /// so a test can state a rule without a device.
    struct Fake {
        in_flight: bool,
        ready: Ready,
        window_open: bool,
        budget: std::vec::Vec<(u32, u32, u32)>,
        submitted: std::vec::Vec<bool>,
        /// The result each `submit` returns, consumed in order.
        submissions: std::vec::Vec<Result<bool>>,
        pending_events: usize,
        acks: usize,
        /// Whether a failed submit leaves the Instance in flight.
        fail_in_flight: bool,
    }

    impl Fake {
        fn new(ready: Ready) -> Self {
            Self {
                in_flight: false,
                ready,
                window_open: true,
                budget: std::vec::Vec::new(),
                submitted: std::vec::Vec::new(),
                submissions: std::vec::Vec::new(),
                pending_events: 0,
                acks: 0,
                fail_in_flight: false,
            }
        }
        fn answering(mut self, results: std::vec::Vec<Result<bool>>) -> Self {
            self.submissions = results;
            self
        }
    }

    impl Instance for Fake {
        fn in_flight(&self) -> bool {
            self.in_flight
        }
        fn ready(&self) -> Result<Ready> {
            Ok(self.ready)
        }
        fn gather(&mut self, _: Ready, _: u64) -> bool {
            self.window_open
        }
        fn budget(&mut self, tokens: u32, prefill: u32, decode: u32) -> Result<()> {
            self.budget.push((tokens, prefill, decode));
            Ok(())
        }
        fn submit(&mut self) -> Result<bool> {
            let next = if self.submissions.is_empty() {
                Ok(true)
            } else {
                self.submissions.remove(0)
            };
            self.submitted.push(next.is_ok());
            match next {
                Ok(accepted) => {
                    self.in_flight = accepted;
                    Ok(accepted)
                }
                Err(error) => {
                    self.in_flight = self.fail_in_flight;
                    Err(error)
                }
            }
        }
        fn poll(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>> {
            if self.pending_events == 0 {
                return Ok(None);
            }
            let count = self.pending_events.min(events.len());
            for (index, slot) in events[..count].iter_mut().enumerate() {
                *slot = Some(Event {
                    handle: Handle {
                        slot: index as u32,
                        generation: 1,
                    },
                    request: 1,
                    session: 1,
                    token: 7,
                    sequence: index as u32,
                    terminal: false,
                    cancelled: false,
                });
            }
            self.pending_events -= count;
            // Publishing events is the fence: the Step has ended, so the
            // Instance's channel is free for the next post.
            self.in_flight = false;
            Ok(Some(count))
        }
        fn ack(&mut self, _: &Event, _: u64) -> Result<()> {
            self.acks += 1;
            Ok(())
        }
    }

    #[test]
    fn a_step_in_flight_blocks_the_next_post() {
        let mut fake = Fake::new(Ready {
            prefill: 0,
            decode: 1,
        });
        fake.in_flight = true;
        assert_eq!(post(&mut fake, 0), Ok(0));
        assert!(fake.submitted.is_empty(), "nothing posted over a live Step");
        assert!(fake.budget.is_empty());
    }

    #[test]
    fn an_idle_instance_posts_nothing() {
        let mut fake = Fake::new(Ready::default());
        assert_eq!(post(&mut fake, 0), Ok(0));
        assert!(fake.submitted.is_empty());
    }

    #[test]
    fn a_prompt_inside_its_window_waits() {
        let mut fake = Fake::new(Ready {
            prefill: 3,
            decode: 0,
        });
        fake.window_open = false;
        assert_eq!(post(&mut fake, 10), Ok(0));
        assert!(fake.submitted.is_empty(), "the window has not passed");
    }

    #[test]
    fn ready_counts_above_sixteen_reach_the_instance_budget() {
        let mut fake = Fake::new(Ready {
            prefill: 128,
            decode: 79,
        });
        assert_eq!(post(&mut fake, 0), Ok(1));
        assert_eq!(fake.budget, [(u32::MAX, 128, 79)]);
    }

    #[test]
    fn a_ready_step_is_bounded_then_submitted() {
        let mut fake = Fake::new(Ready {
            prefill: 1,
            decode: 2,
        });
        assert_eq!(post(&mut fake, 0), Ok(1));
        assert_eq!(fake.budget, [(u32::MAX, 1, 2)]);
        assert_eq!(fake.submitted.len(), 1);
    }

    #[test]
    fn a_refused_frame_returns_its_error_without_a_guessed_shape_retry() {
        let mut fake = Fake::new(Ready {
            prefill: 0,
            decode: 2,
        })
        .answering(std::vec![Err(Error::Invalid), Ok(true)]);
        assert_eq!(post(&mut fake, 0), Err(Error::Invalid));
        assert_eq!(fake.submitted.len(), 1);
        assert_eq!(fake.budget, [(u32::MAX, 1, 2)]);
        assert_eq!(
            fake.submissions,
            [Ok(true)],
            "the second result was never requested"
        );
    }

    #[test]
    fn a_refused_frame_with_no_decode_work_is_not_retried() {
        let mut fake = Fake::new(Ready {
            prefill: 2,
            decode: 0,
        })
        .answering(std::vec![Err(Error::Invalid)]);
        assert_eq!(post(&mut fake, 0), Err(Error::Invalid));
        assert_eq!(fake.submitted.len(), 1, "one attempt, not two");
    }

    #[test]
    fn an_uncertain_submission_is_never_retried() {
        // The retry needs proof that no Op was accepted; a live Step is that
        // proof's absence, so the failure is reported instead.
        let mut fake = Fake::new(Ready {
            prefill: 0,
            decode: 1,
        })
        .answering(std::vec![Err(Error::Invalid)]);
        fake.fail_in_flight = true;
        assert_eq!(post(&mut fake, 0), Err(Error::Invalid));
        assert_eq!(fake.submitted.len(), 1);
    }

    #[test]
    fn a_poll_with_no_events_accounts_nothing() {
        let mut fake = Fake::new(Ready::default());
        let mut events = [None, None];
        assert_eq!(poll(&mut fake, &mut events, 0), Ok(0));
        assert_eq!(fake.acks, 0);
    }

    #[test]
    fn every_polled_event_is_acknowledged_in_order() {
        let mut fake = Fake::new(Ready::default());
        fake.pending_events = 2;
        let mut events = [None, None];
        assert_eq!(poll(&mut fake, &mut events, 0), Ok(2));
        assert_eq!(fake.acks, 2, "each event is acknowledged after its token");
    }

    #[test]
    fn a_turn_polls_before_it_posts() {
        // The fence that says a Step finished is what frees the channel its next
        // Step needs. Posting first would cost every Instance a turn per token.
        let mut fake = Fake::new(Ready {
            prefill: 0,
            decode: 1,
        });
        fake.in_flight = true;
        fake.pending_events = 1;
        let mut events = [None];
        let turn = turn(&mut fake, &mut events, 0).unwrap();
        assert_eq!(turn.polled, 1);
        assert_eq!(turn.posted, 1, "the polled Step freed the channel");
        assert_eq!(
            turn,
            Turn {
                polled: 1,
                posted: 1
            }
        );
    }
}
// ---- drive ----
mod drive {
    extern crate std;
    use super::*;

    fn instance(id: u64, channel: i32, in_flight: u32) -> Candidate {
        Candidate {
            id,
            state: 1,
            channel,
            in_flight,
        }
    }

    #[test]
    fn two_instances_on_separate_channels_post_independently() {
        let mut all = [instance(1, 0, 0), instance(2, 1, 0)];
        let mut cursor = 0;
        let mut posted = std::vec::Vec::new();
        let count = post_rotating(&mut all, &mut cursor, |id| {
            posted.push(id);
            Ok(1)
        })
        .unwrap();
        assert_eq!(count, 2, "both Steps start; the device time-slices them");
        assert_eq!(posted, [1, 2]);
        assert_eq!(cursor, 2, "the next pass starts after the last to post");
    }

    #[test]
    fn a_step_whose_channel_another_instance_holds_waits() {
        // Instance 2's Step occupies channel 0, which is also instance 1's channel.
        let all = [instance(1, 0, 0), instance(2, 0, 2)];
        assert!(!all[0].channel_free(&all), "channel 0 is taken");
        assert!(
            all[1].channel_free(&all),
            "an Instance's own Step does not block it"
        );
    }

    #[test]
    fn the_captured_path_channel_collides_with_every_channel() {
        // Instance 2 already runs a Step on channel 0. Instance 1's Step may take
        // the captured path, which every path reaches, so it must wait.
        let all = [instance(1, -1, 0), instance(2, 0, 1)];
        assert!(!all[0].channel_free(&all), "-1 reaches every path");
        // And with the captured-path Step in flight, a channel-0 Step waits too.
        let mut busy = all;
        busy[0].in_flight = 1;
        busy[1].in_flight = 0;
        assert!(
            !busy[1].channel_free(&busy),
            "channel 0 reaches the captured path"
        );
    }

    #[test]
    fn a_captured_path_step_posts_alone() {
        let all = [instance(1, -1, 0), instance(2, 0, 0)];
        assert!(all[0].channel_free(&all));
        assert!(all[1].channel_free(&all));
        // Once either is in flight, the other waits.
        let mut busy = all;
        busy[0].in_flight = 1;
        assert!(!busy[1].channel_free(&busy));
    }

    #[test]
    fn only_postable_states_may_start_a_step() {
        for state in 0..5u8 {
            let all = [instance(1, 0, 0)];
            let mut candidate = all[0];
            candidate.state = state;
            assert_eq!(
                candidate.may_post(&all),
                state == 1 || state == 2,
                "state {state}"
            );
        }
    }

    #[test]
    fn the_rotation_starts_after_the_last_instance_that_posted() {
        let mut all = [instance(1, 0, 0), instance(2, 1, 0), instance(3, 2, 0)];
        let mut cursor = 1;
        let mut posted = std::vec::Vec::new();
        post_rotating(&mut all, &mut cursor, |id| {
            posted.push(id);
            Ok(1)
        })
        .unwrap();
        // Cursor 1 means start at 2, then wrap to 1.
        assert_eq!(posted, [2, 3, 1]);
    }

    #[test]
    fn a_step_that_posts_nothing_does_not_move_the_cursor() {
        let mut all = [instance(1, 0, 1)];
        let mut cursor = 1;
        post_rotating(&mut all, &mut cursor, |_| Ok(1)).unwrap();
        assert_eq!(cursor, 1, "nothing posted, nothing to rotate past");
    }

    #[test]
    fn a_set_that_all_collides_posts_once_and_stops() {
        // Three Instances, one channel, none in flight: the first takes it, the
        // other two see it taken and stop. The pass must not spin.
        let mut all = [instance(1, 0, 0), instance(2, 0, 0), instance(3, 0, 0)];
        let mut cursor = 0;
        let mut posted = std::vec::Vec::new();
        let count = post_rotating(&mut all, &mut cursor, |id| {
            posted.push(id);
            Ok(1)
        })
        .unwrap();
        assert_eq!(count, 1);
        assert_eq!(posted, [1]);
        assert_eq!(all[0].in_flight, 1);
    }

    #[test]
    fn a_failed_post_ends_the_pass() {
        let mut all = [instance(1, 0, 0), instance(2, 1, 0)];
        let mut cursor = 0;
        let result = post_rotating(&mut all, &mut cursor, |_| Err(crate::Error::Invalid));
        assert_eq!(result, Err(crate::Error::Invalid));
    }

    #[test]
    fn every_live_instance_and_every_one_with_a_step_in_flight_is_polled() {
        let all = [instance(1, 0, 2), instance(2, 1, 0), instance(3, 2, 0)];
        let polled: std::vec::Vec<u64> = poll_set(&all, &[2]).collect();
        assert_eq!(polled, [1, 2], "1 is in flight, 2 is live, 3 is idle");
    }
    #[test]
    fn a_ranked_post_takes_the_high_priority_channel_first() {
        // Two Instances on separate channels, both free. The rotation would visit
        // whichever comes first in the array; the ranking must visit the one on
        // the high runlist first instead.
        let mut all = [instance(1, 0, 0), instance(2, 1, 0)];
        let mut order: std::vec::Vec<u64> = std::vec::Vec::new();
        let mut cursor = 0;
        // Channel 0 is runlist 0 (low), channel 1 is runlist 1 (high).
        let rank = |c: &Candidate| Some(c.channel as usize);
        let priority = |list: usize| if list == 1 { 0u8 } else { 1 };
        let posted = post_ranked(
            &mut all,
            &mut cursor,
            rank,
            priority,
            |_, _| false,
            |id| {
                order.push(id);
                Ok(1)
            },
        )
        .unwrap();
        assert_eq!(posted, 2);
        assert_eq!(order, [2, 1], "the high runlist asked first");
    }

    #[test]
    fn a_ranked_post_keeps_the_rotation_within_one_priority() {
        // Both Instances are on the same runlist, so the order must be the
        // rotation's, not the array's: a fixed order would starve the second.
        let mut all = [instance(1, 0, 0), instance(2, 1, 0)];
        let rank = |_: &Candidate| Some(0usize);
        let priority = |_: usize| 0u8;
        let mut order: std::vec::Vec<u64> = std::vec::Vec::new();
        let mut cursor = 1;
        post_ranked(
            &mut all,
            &mut cursor,
            rank,
            priority,
            |_, _| false,
            |id| {
                order.push(id);
                Ok(1)
            },
        )
        .unwrap();
        // The rotation starts after the Instance that posted last, so id 2 comes
        // first and id 1 second; the point is that both posted in one pass, which
        // a fixed order would not do.
        assert_eq!(order, [2, 1], "starts after the Instance that posted last");
    }

    #[test]
    fn a_higher_runlist_posts_into_a_channel_a_lower_one_holds() {
        // Instance 1 holds channel 0 with a Step in flight; instance 2 wants the
        // same channel and is on a runlist that preempts it. Without preemption
        // the channel rule would keep 2 waiting for the whole Step.
        let mut all = [instance(1, 0, 1), instance(2, 0, 0)];
        let rank = |c: &Candidate| Some(usize::from(c.id == 2));
        let priority = |list: usize| if list == 1 { 0u8 } else { 1 };
        let mut order: std::vec::Vec<u64> = std::vec::Vec::new();
        let mut cursor = 1;
        let posted = post_ranked(
            &mut all,
            &mut cursor,
            rank,
            priority,
            // Runlist 1 preempts runlist 0; nothing preempts runlist 1.
            |mine, theirs| mine == 1 && theirs == 0,
            |id| {
                order.push(id);
                Ok(1)
            },
        )
        .unwrap();
        assert_eq!(posted, 1, "only the preempting Step posts");
        assert_eq!(
            order,
            [2],
            "the preempting Instance posted into the held channel"
        );
    }

    #[test]
    fn without_preemption_a_held_channel_keeps_the_second_step_waiting() {
        let mut all = [instance(1, 0, 1), instance(2, 0, 0)];
        let rank = |c: &Candidate| Some(usize::from(c.id == 2));
        let priority = |list: usize| if list == 1 { 0u8 } else { 1 };
        let mut order: std::vec::Vec<u64> = std::vec::Vec::new();
        let mut cursor = 1;
        let posted = post_ranked(
            &mut all,
            &mut cursor,
            rank,
            priority,
            |_, _| false,
            |id| {
                order.push(id);
                Ok(1)
            },
        )
        .unwrap();
        assert_eq!(
            posted, 1,
            "the holder posts again; its own engine refuses or not"
        );
        assert_eq!(order, [1], "the second Step waited for the held channel");
    }
}

#[test]
fn events_are_ordered_by_request_then_sequence() {
    let event = |request: u32, sequence: u32, terminal: bool| Event {
        handle: Handle {
            slot: 0,
            generation: 0,
        },
        request,
        session: 1,
        token: request,
        sequence,
        terminal,
        cancelled: false,
    };
    let mut events = [event(2, 0, false), event(1, 1, false), event(1, 0, false)];
    order(&mut events);
    assert_eq!(
        events.map(|event| (event.request, event.sequence)),
        [(1, 0), (1, 1), (2, 0)]
    );
}

#[test]
fn an_admission_is_sized_by_the_policy_not_a_constant() {
    use crate::engine::policy::{Queue, Request};
    let queue = Queue {
        waiting: 1,
        rows: 4,
        capacity: 8,
    };
    // The request's own work is four, so the plan gives four even though the
    // budget allows sixteen: the policy narrowed it.
    let small = Request {
        request: 1,
        instance: 1,
        deadline: 0,
        work: 4,
    };
    let plan = crate::engine::policy::plan(&queue, &small, 16, 16);
    assert_eq!(admitted_output(&plan, 16), 4);
    // Work larger than the budget: the budget is the bound.
    let large = Request {
        request: 1,
        instance: 1,
        deadline: 0,
        work: 4096,
    };
    let plan = crate::engine::policy::plan(&queue, &large, 16, 16);
    assert_eq!(admitted_output(&plan, 16), 16);
    let plan = crate::engine::policy::plan(&queue, &large, 2, 2);
    assert_eq!(admitted_output(&plan, 2), 2);
    // A queue with nothing in it plans nothing, so the request's own budget
    // stands rather than an admission of zero tokens.
    let plan = crate::engine::policy::plan(&Queue::default(), &large, 9, 9);
    assert_eq!(admitted_output(&plan, 9), 9);
}

#[test]
fn the_first_ready_instance_posts_without_a_preexisting_step() {
    let mut fakes = BTreeMap::from([(7, Fake::new(false, 1))]);
    let mut candidates = [instance(7, 0, 0)];
    let mut events = [None; EVENTS];
    let mut posted = [0; MAX_INSTANCES];
    let first = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut posted,
        &mut 0,
        100,
    )
    .unwrap();
    assert_eq!((first.posted, first.polled, first.events), (1, 0, 0));
    assert_eq!(fakes[&7].posted, 1);
    assert!(fakes[&7].in_flight);
    assert_eq!(candidates[0].in_flight, 1);
    assert_eq!(posted[0], 100);
    let second = pass(
        &mut candidates,
        &mut fakes,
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
    let mut fake = Fake::new(true, 1);
    fake.submit_error = Some(Error::Engine);
    let mut fakes = BTreeMap::from([(1, fake)]);
    let mut candidates = [instance(1, 0, 1)];
    let mut events = [None; EVENTS];
    let first = pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        1,
    );
    assert_eq!(first.err(), Some(Error::Engine));
    assert_eq!(events[0].unwrap().token, 7);
    assert_eq!(fakes[&1].acks, 1);
    assert_eq!(fakes[&1].posted, 0);
    // A fresh invocation cannot redrain that previous publication.
    assert!(pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        2
    )
    .is_err());
    assert!(events.iter().all(Option::is_none));
}

#[test]
fn event_ordering_preserves_every_publication_above_thirty_two() {
    let mut slots = std::vec![None;260];
    for i in 0..129 {
        slots[i * 2] = Some(Event {
            handle: Handle {
                slot: i as u32,
                generation: 1,
            },
            request: 129 - i as u32,
            session: 1,
            token: i as u32,
            sequence: 1,
            terminal: true,
            cancelled: false,
        });
    }
    assert_eq!(order_events(&mut slots), 129);
    for (i, event) in slots[..129].iter().enumerate() {
        assert_eq!(event.unwrap().request, i as u32 + 1);
    }
    assert!(slots[129..].iter().all(Option::is_none));
}

#[test]
fn repeated_passes_rotate_the_same_compute_channel_after_each_fence() {
    let trace = std::rc::Rc::new(std::cell::RefCell::new(std::vec::Vec::new()));
    let mut fakes = BTreeMap::from([(6, Fake::new(false, 1)), (1, Fake::new(false, 1))]);
    for (&id, fake) in &mut fakes {
        fake.trace = Some((id, trace.clone()));
    }
    let mut candidates = [instance(6, 0, 0), instance(1, 0, 0)];
    let mut events = [None; EVENTS];
    let mut posted = [0; MAX_INSTANCES];
    let mut cursor = 0;
    for now in 1..=4 {
        for fake in fakes.values_mut() {
            fake.pending = 1;
        }
        pass(
            &mut candidates,
            &mut fakes,
            |all, id| lookup(all, id),
            &mut events,
            &Runlists::empty(),
            &mut posted,
            &mut cursor,
            now,
        )
        .unwrap();
        if now == 2 {
            candidates.swap(0, 1);
        }
    }
    assert_eq!(*trace.borrow(), [6, 1, 6, 1]);
}

#[test]
fn preemption_keeps_existing_state_and_every_conflicting_holder_rules() {
    use crate::gpu::runlist::{Engine, Preemption, Priority, Runlist};
    let incoming = Runlist::new(Engine::Compute, Priority::High, Preemption::Fence);
    let low = Runlist::new(Engine::Compute, Priority::Low, Preemption::Cta);
    for (state, unknown_holder) in [(0, false), (1, true), (1, false)] {
        let mut candidates = [
            Candidate {
                id: 1,
                state: 0,
                channel: 0,
                in_flight: 1,
            },
            Candidate {
                id: 2,
                state,
                channel: 0,
                in_flight: 0,
            },
            Candidate {
                id: 3,
                state: 0,
                channel: -1,
                in_flight: u32::from(unknown_holder),
            },
        ];
        let mut calls = std::vec::Vec::new();
        let posted = post_ranked(
            &mut candidates,
            &mut 0,
            |c| match c.id {
                1 => Some(0),
                2 => Some(1),
                _ => None,
            },
            |list| if list == 1 { 0 } else { 1 },
            |mine, theirs| mine == 1 && theirs == 0 && incoming.preempts(&low),
            |id| {
                calls.push(id);
                Ok(1)
            },
        )
        .unwrap();
        if state == 1 && !unknown_holder {
            assert_eq!(posted, 1);
            assert_eq!(calls, [2]);
        } else {
            assert_eq!(posted, 0);
            assert!(calls.is_empty());
        }
    }
}

#[test]
fn a_long_step_waits_while_a_shorter_instance_has_a_token_due_before_it_would_end() {
    use crate::engine::owner_loop::paced_out;
    const MS: u64 = 1_000_000;
    let now = 1_000 * MS;
    // Two 0.6B Images with 5 ms Steps and one 8B with 30 ms Steps.
    let mut pace = [
        (5 * MS, Some(now + 40 * MS), Some(now + 40 * MS)),
        (5 * MS, Some(now + 45 * MS), Some(now + 45 * MS)),
        (30 * MS, Some(now + 10 * MS), Some(now + 10 * MS)),
    ];
    assert!(
        !paced_out(2, &pace, now),
        "both small tokens are due after the 8B's Step would end"
    );
    pace[1] = (5 * MS, Some(now + 20 * MS), Some(now + 20 * MS));
    assert!(
        paced_out(2, &pace, now),
        "a small token is due within the 8B's Step"
    );
    assert!(
        !paced_out(0, &pace, now),
        "a short Step is never held for a longer one"
    );
    pace[1] = (5 * MS, None, None);
    assert!(
        !paced_out(2, &pace, now),
        "an Instance with no Request producing holds nobody"
    );
    pace[1] = (30 * MS, Some(now), Some(now));
    pace[0] = (5 * MS, None, None);
    assert!(
        !paced_out(2, &pace, now),
        "Instances of equal Steps never hold each other"
    );
    pace[2].0 = 0;
    assert!(
        !paced_out(2, &pace, now),
        "an unmeasured Step is never held"
    );
    assert!(
        !paced_out(9, &pace, now),
        "an index past the set holds nothing"
    );
}

#[test]
fn late_work_on_a_long_step_yields_to_on_time_work_on_a_shorter_one() {
    use crate::engine::owner_loop::paced_out;
    const MS: u64 = 1_000_000;
    let now = 100_000 * MS;
    // RQ1 count-6 on 4476efb6e: the 8B's requests were past their
    // first-token deadlines while the 0.6B's next tokens were on time.
    let mut pace = [
        (5 * MS, Some(now + 90 * MS), Some(now + 90 * MS)),
        (30 * MS, Some(now - 70_000 * MS), None),
    ];
    assert!(
        paced_out(1, &pace, now),
        "all of the 8B's work is late and the 0.6B's next token is on time"
    );
    pace[1].2 = Some(now + 95 * MS);
    assert!(
        !paced_out(1, &pace, now),
        "an on-time request of its own lets the 8B post"
    );
    pace = [(5 * MS, None, None), (30 * MS, Some(now - MS), None)];
    assert!(
        !paced_out(1, &pace, now),
        "with nothing else producing, late work runs"
    );
    let short_late = [
        (5 * MS, Some(now - MS), None),
        (30 * MS, Some(now + 90 * MS), Some(now + 90 * MS)),
    ];
    assert!(
        !paced_out(0, &short_late, now),
        "late work on a short Step is never held for a long one"
    );
}

#[test]
fn an_instance_that_cannot_post_holds_no_longer_step_back() {
    const MS: u64 = 1_000_000;
    let now = 1_000 * MS;
    // RQ1 count-12 on 1353e8918 completed 267 of 3600: parked and draining
    // Instances still held every longer Step back by their deadlines.
    let mut short = Fake::new(false, 0);
    short.pace = (5 * MS, Some(now), Some(now));
    let mut long = Fake::new(false, 0);
    long.pace = (30 * MS, Some(now + 90 * MS), Some(now + 90 * MS));
    let mut fakes: BTreeMap<u64, Fake> = BTreeMap::from([(1, short), (2, long)]);
    let parked = Candidate {
        id: 1,
        state: 3,
        channel: 0,
        in_flight: 0,
    };
    let mut candidates = [parked, instance(2, 1, 0)];
    let mut events = [None; EVENTS];
    pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        now,
    )
    .unwrap();
    assert_eq!(fakes[&1].posted, 0, "a parked Instance posts nothing");
    assert_eq!(
        fakes[&2].posted, 1,
        "and holds the long Step back from no one"
    );
    fakes.get_mut(&2).unwrap().in_flight = false;
    let mut candidates = [instance(1, 0, 0), instance(2, 1, 0)];
    pass(
        &mut candidates,
        &mut fakes,
        |all, id| lookup(all, id),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        now,
    )
    .unwrap();
    assert_eq!(fakes[&1].posted, 1, "the short Instance, ready, posts");
    assert_eq!(
        fakes[&2].posted, 1,
        "and its token due now holds the long Step"
    );
}
