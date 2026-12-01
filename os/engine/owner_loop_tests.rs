/// Host-only observations supplied by the owner-pass simulator.
pub trait OwnerFixture {
    fn step_in_flight(&self) -> bool;
    /// Pending admission/restore/cancellation receipts also need service
    /// before a compute Step exists. They grant no compute-channel occupancy.
    fn needs_poll(&self) -> bool {
        self.step_in_flight()
    }
    fn ready_work(&self) -> Ready;
    /// Whether the Instance's gather window has passed for this `ready` set.
    fn gather_ready(&mut self, ready: Ready, window: u64, now: u64) -> bool;
    /// Set the Step's row bounds. `Err` means the Image cannot serve them.
    fn configure_step_budget(&mut self, budget: crate::engine::objects::StepBudget) -> Result<()>;
    fn submit_step(&mut self) -> Result<bool>;
    /// Observe once; events appear only after the fence.
    fn poll_step(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>>;
    fn acknowledge(&mut self, session: u64, handle: Handle, now: u64) -> Result<()>;
    /// Record what the owner measured of this Instance's last Step, so its own
    /// cost table can route with it.
    ///
    /// Default: nothing, for an Instance that does not route by cost.
    fn observe(&mut self, _seen: &crate::engine::policy::Observation) {}
    /// The tier this Instance would route to, if it routes by measured cost.
    fn route(&self) -> Option<usize> {
        None
    }
    /// The owner-measured post-to-fence time of this Instance's last Step
    /// that emitted tokens; 0 until one has (`paced_out`).
    fn step_ns(&self) -> u64 {
        0
    }
    /// The earliest next-token deadline among this Instance's Requests that
    /// still produce, on the owner clock; None without one (`paced_out`).
    fn earliest_deadline(&self) -> Option<u64> {
        None
    }
    /// The earliest of those deadlines still ahead of `now`; None when all
    /// of its producing Requests are late (`paced_out`).
    fn earliest_on_time(&self, _now: u64) -> Option<u64> {
        None
    }
    /// Nanoseconds the device reported it was busy with the Step that just
    /// fenced, or 0 when it reports none.
    ///
    /// Default: 0, for an Instance whose device has no clock. The owner reads
    /// this at the fence, into `Observation::busy_ns`; a policy must read 0 as
    /// "unknown", never as "the device was idle".
    fn device_busy_ns(&self) -> u64 {
        0
    }
}


// SPDX-License-Identifier: MIT
// The one owner loop: what one pass does.

extern crate std;

use super::*;
use crate::engine::objects::Handle;
use crate::engine::objects::ReadyWork as Ready;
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
        }
    }
}

impl OwnerFixture for Fake {
    fn step_in_flight(&self) -> bool {
        self.in_flight
    }
    fn ready_work(&self) -> Ready {
        Ready {
            prefill: 0,
            decode: 1,
        }
    }
    fn gather_ready(&mut self, _: Ready, _: u64, _: u64) -> bool {
        true
    }
    fn configure_step_budget(&mut self, _: crate::engine::objects::StepBudget) -> Result<()> {
        Ok(())
    }
    fn submit_step(&mut self) -> Result<bool> {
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
    fn poll_step(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>> {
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
    fn acknowledge(&mut self, _: u64, _: Handle, _: u64) -> Result<()> {
        self.acks += 1;
        Ok(())
    }
}

fn lookup<'a>(all: &'a mut BTreeMap<u64, Fake>, id: u64) -> Option<&'a mut (dyn OwnerFixture + 'a)> {
    all.get_mut(&id)
        .map(|fake| fake as &mut (dyn OwnerFixture + 'a))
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
fn the_first_ready_instance_posts_without_a_preexisting_step() {
    let mut fakes = BTreeMap::from([(7, Fake::new(false, 1))]);
    let mut candidates = [instance(7, 0, 0)];
    let mut events = [None; EVENTS];
    let mut posted = [0; MAX_INSTANCES];
    let first = pass_fixture(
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
    let second = pass_fixture(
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
    let first = pass_fixture(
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
    assert!(pass_fixture(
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
