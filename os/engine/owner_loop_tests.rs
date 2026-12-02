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

/// The Instances in candidate order (ids ascending), as `pass` takes them.
fn refs(all: &mut BTreeMap<u64, TestInstance>) -> std::vec::Vec<Option<&mut Instance<'static>>> {
    all.values_mut().map(|held| Some(&mut **held)).collect()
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
        &mut refs(&mut held),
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
        &mut refs(&mut held),
        &mut events,
        &Runlists::empty(),
        &mut posted,
        &mut 0,
        130,
    )
    .unwrap();
    assert_eq!((second.polled, second.events), (1, 1));
    assert!(events[0].is_some());
    let third = pass(
        &mut candidates,
        &mut refs(&mut held),
        &mut events,
        &Runlists::empty(),
        &mut posted,
        &mut 0,
        160,
    ).unwrap();
    assert_eq!(third.events, 1);
    assert!(events[0].unwrap().terminal);
    let fourth = pass(
        &mut candidates,
        &mut refs(&mut held),
        &mut events,
        &Runlists::empty(),
        &mut posted,
        &mut 0,
        190,
    ).unwrap();
    assert_eq!(fourth.events, 0);
    assert!(events.iter().all(Option::is_none));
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
        &mut refs(&mut held),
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
        &mut refs(&mut held),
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
    assert_eq!(first.submit_step(0), Ok(true));
    first.knobs.fail_prepare.set(Some(Error::Engine));
    let mut held = BTreeMap::from([(1, first)]);
    let mut candidates = [candidate(1, 0, 1)];
    let mut events = [None; EVENTS];
    let result = pass(
        &mut candidates,
        &mut refs(&mut held),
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
        &mut refs(&mut held),
        &mut events,
        &Runlists::empty(),
        &mut [0; MAX_INSTANCES],
        &mut 0,
        2,
    )
    .unwrap();
    assert!(events.iter().flatten().all(|event| event.cancelled));
}

#[test]
fn an_instance_is_blocked_only_by_another_in_flight_step_on_its_channel() {
    let mine = candidate(1, 0, 1);
    // Its own in-flight Step does not block it.
    assert!(mine.blockers(&[mine]).next().is_none());
    // Another Instance's in-flight Step on the same channel does.
    assert!(mine.blockers(&[mine, candidate(2, 0, 1)]).next().is_some());
    // Another channel, or nothing in flight, does not.
    assert!(mine.blockers(&[mine, candidate(2, 1, 1)]).next().is_none());
    assert!(mine.blockers(&[mine, candidate(2, 0, 0)]).next().is_none());
    // The captured path (-1) reaches every channel, from either side.
    assert!(mine.blockers(&[mine, candidate(2, -1, 1)]).next().is_some());
    let captured = candidate(3, -1, 0);
    assert!(captured.blockers(&[captured, candidate(2, 5, 1)]).next().is_some());
}

#[test]
fn a_longer_step_yields_to_a_shorter_one_whose_token_is_due_first() {
    let now = 1_000;
    // Instance 1 runs 500 ns Steps; instance 0 has a token due in 100 ns.
    let pace = [(100, Some(now + 100), Some(now + 100)), (500, None, Some(1))];
    assert!(paced_out(1, &pace, now));
    // The short Step is never held for the long one.
    assert!(!paced_out(0, &pace, now));
    // A token due after the long Step would end does not hold it.
    let late = [(100, Some(now + 600), Some(now + 600)), (500, None, Some(1))];
    assert!(!paced_out(1, &late, now));
    // An unmeasured Step (0) neither holds nor is held.
    let unmeasured = [(0, Some(now), Some(now)), (500, None, Some(1))];
    assert!(!paced_out(1, &unmeasured, now));
    assert!(!paced_out(0, &unmeasured, now));
    // Equal Steps never hold each other.
    let equal = [(500, Some(now), Some(now)), (500, None, Some(1))];
    assert!(!paced_out(1, &equal, now));
    // An index outside the table holds nothing.
    assert!(!paced_out(9, &pace, now));
}

#[test]
fn late_work_yields_to_a_shorter_step_that_has_on_time_work() {
    let now = 1_000;
    // Both Instances' due times are far off; the long one has no on-time work.
    let pace = [(100, None, Some(now + 9_999)), (500, None, None)];
    assert!(paced_out(1, &pace, now));
    // If it has on-time work itself, it is not held.
    let on_time = [(100, None, Some(now + 9_999)), (500, None, Some(now + 9_999))];
    assert!(!paced_out(1, &on_time, now));
    // If the shorter Instance has none either, nobody yields.
    let both_late = [(100, None, None), (500, None, None)];
    assert!(!paced_out(1, &both_late, now));
}

fn event(request: u32, sequence: u32) -> Option<Event> {
    Some(Event {
        handle: Handle { slot: 0 },
        request,
        session: 1,
        token: 0,
        sequence,
        terminal: false,
        cancelled: false,
    })
}

#[test]
fn collected_events_are_stably_ordered_by_request_then_sequence() {
    let mut earlier = event(1, 4).unwrap();
    earlier.token = 7;
    let mut later = earlier;
    later.token = 8;
    let mut slots = [event(2, 1), event(1, 5), Some(earlier), event(2, 0), Some(later), event(9, 9)];
    order_events(&mut slots[..5]);
    let order: std::vec::Vec<_> = slots[..5]
        .iter()
        .map(|slot| {
            let slot = slot.unwrap();
            (slot.request, slot.sequence)
        })
        .collect();
    assert_eq!(order, [(1, 4), (1, 4), (1, 5), (2, 0), (2, 1)]);
    assert_eq!((slots[0].unwrap().token, slots[1].unwrap().token), (7, 8));
    assert_eq!(slots[5].unwrap().request, 9);
    // Nothing collected is nothing written.
    order_events(&mut slots[..0]);
    assert_eq!(slots[0].unwrap().token, 7);
}

#[test]
fn a_plan_can_only_lower_the_output_budget_and_never_to_zero() {
    use crate::engine::policy::Plan;
    let plan = |rows, chunk| Plan { rows, chunk, tokens: 0 };
    // No rows planned: the request's own budget stands.
    assert_eq!(admitted_output(&plan(0, 3), 40), 40);
    // A chunk below the budget lowers it; above it, the budget caps it.
    assert_eq!(admitted_output(&plan(1, 8), 40), 8);
    assert_eq!(admitted_output(&plan(1, 400), 40), 40);
    // A zero chunk still produces one token.
    assert_eq!(admitted_output(&plan(1, 0), 40), 1);
}

#[test]
fn admit_takes_a_request_through_the_plan_and_rejects_what_the_instance_would() {
    let mut idle = instance(crate::Policy::Deadline, 1);
    let queue = idle.queue();
    let first = admit(&mut idle, 1, 1, &[3, 4], 2, &queue, 100, None, None);
    assert!(first.is_ok());
    assert_eq!(idle.request_counts().0, 1);
    // The same (session, request) again is the Instance's own refusal.
    let again = admit(&mut idle, 1, 1, &[3, 4], 2, &queue, 100, Some(500), None);
    assert_eq!(again.unwrap_err(), Error::Invalid);
    // A second request id and a paced one both go in; an empty prompt and a
    // zero budget are refused without leaving a request behind.
    assert!(admit(&mut idle, 1, 2, &[3], 2, &queue, 100, Some(500), Some(7)).is_ok());
    assert_eq!(
        admit(&mut idle, 1, 3, &[], 2, &queue, 100, None, None).unwrap_err(),
        Error::Invalid
    );
    assert_eq!(
        admit(&mut idle, 1, 4, &[3], 0, &queue, 100, None, None).unwrap_err(),
        Error::Invalid
    );
    assert_eq!(idle.request_counts().0, 2);
}

/// Run `post_ranked` over `all` with channel-as-runlist ranks (channel -1 has
/// none), a priority equal to the rank, and no preemption; every post counts
/// one Step. Returns the posting order and the posted total.
fn ranked_order(all: &mut [Candidate], cursor: &mut u64) -> (std::vec::Vec<u64>, usize) {
    let mut order = std::vec::Vec::new();
    let posted = post_ranked(
        all,
        cursor,
        |candidate| usize::try_from(candidate.channel).ok(),
        |rank| rank as u8,
        |_, _| false,
        |_, candidate| {
            order.push(candidate.id);
            candidate.in_flight += 1;
            Ok(1)
        },
    )
    .unwrap();
    (order, posted)
}

#[test]
fn ranked_posting_rotates_from_the_last_poster_and_puts_the_higher_priority_first() {
    // Distinct channels never block each other, so every ready one posts.
    // Rank 0 beats rank 2 regardless of rotation.
    let mut all = [candidate(1, 2, 0), candidate(2, 0, 0), candidate(3, 1, 0)];
    let mut cursor = 0;
    let (order, posted) = ranked_order(&mut all, &mut cursor);
    assert_eq!((order, posted), (std::vec![2, 3, 1], 3));
    assert_eq!(cursor, 1);

    // Equal ranks keep the rotation: the cursor is 2, so 3 is offered first.
    let mut all = [candidate(1, 0, 0), candidate(2, 0, 0), candidate(3, 0, 0)];
    let mut cursor = 2;
    let (order, _) = ranked_order(&mut all, &mut cursor);
    // The first post takes the channel; the others are blocked by it.
    assert_eq!(order, std::vec![3]);
    assert_eq!(cursor, 3);
}

#[test]
fn ranked_posting_reads_each_priority_once_and_rotates_ties_after_priority_changes() {
    use core::cell::Cell;
    let reads = Cell::new(0usize);
    let mut all: [Candidate; MAX_INSTANCES] =
        core::array::from_fn(|i| candidate(i as u64 + 1, i as i32, 0));
    let mut cursor = MAX_INSTANCES as u64 - 2;
    for high in [0, 1] {
        let start = cursor as usize % MAX_INSTANCES;
        reads.set(0);
        let mut seen = std::vec::Vec::new();
        let posted = post_ranked(
            &mut all,
            &mut cursor,
            |candidate| Some(candidate.channel as usize),
            |rank| {
                reads.set(reads.get() + 1);
                u8::from(rank % 2 != high)
            },
            |_, _| false,
            |index, _| { seen.push(index); Ok(1) },
        ).unwrap();
        assert_eq!((posted, reads.get()), (MAX_INSTANCES, MAX_INSTANCES));
        let rotated: std::vec::Vec<_> = (0..MAX_INSTANCES)
            .map(|i| (start + i) % MAX_INSTANCES).collect();
        let expected: std::vec::Vec<_> = rotated.iter().copied()
            .filter(|i| i % 2 == high)
            .chain(rotated.iter().copied().filter(|i| i % 2 != high)).collect();
        assert_eq!(seen, expected);
        assert_eq!(cursor, *seen.last().unwrap() as u64 + 1);
    }
}

#[test]
fn ranked_posting_skips_unpostable_states_and_blocked_channels() {
    let mut all = [candidate(1, 0, 1), candidate(2, 0, 0), candidate(3, 1, 0)];
    all[2].state = 3;
    let mut cursor = 0;
    let (order, posted) = ranked_order(&mut all, &mut cursor);
    // 1 has a Step in flight on channel 0 and blocks 2; 3 is not postable.
    // 1 itself is not blocked by its own Step, so it is offered a post.
    assert_eq!((order, posted), (std::vec![1], 1));
    assert!(ranked_order(&mut [], &mut 0) == (std::vec::Vec::new(), 0));
}

#[test]
fn a_higher_runlist_posts_into_a_channel_it_preempts_and_errors_propagate() {
    let mut all = [candidate(1, 0, 1), candidate(2, 1, 0)];
    let mut cursor = 0;
    let mut order = std::vec::Vec::new();
    // Channel -1 reaches everything, so 2 on channel -1 is blocked by 1's
    // in-flight Step unless its runlist preempts the holder's.
    all[1].channel = -1;
    let preempting = post_ranked(
        &mut all,
        &mut cursor,
        |candidate| Some(candidate.id as usize),
        |rank| rank as u8,
        |mine, theirs| mine > theirs,
        |index, candidate| {
            order.push((index, candidate.id));
            Ok(1)
        },
    )
    .unwrap();
    // Candidate 1 posts (own Step does not block it); 2 preempts 1's list.
    assert_eq!(preempting, 2);
    assert_eq!(order, std::vec![(0, 1), (1, 2)]);

    let refused = post_ranked(
        &mut all,
        &mut cursor,
        |candidate| Some(candidate.id as usize),
        |rank| rank as u8,
        |_, _| false,
        |index, _| if index == 0 { Err(Error::Invalid) } else { Ok(1) },
    );
    assert!(refused.is_err());
}

#[test]
fn post_and_poll_move_one_instance_a_step_at_a_time() {
    let mut idle = served();
    assert_eq!(post(&mut idle, 100).unwrap(), 0);
    assert!(!idle.step_in_flight());
    let mut events = [event(99, 9); EVENTS];
    assert_eq!(poll(&mut idle, &mut events, 100).unwrap(), 0);
    assert!(events.iter().all(|e| e.unwrap().request == 99));

    let mut busy = serving(2);
    assert_eq!(post(&mut busy, 100).unwrap(), 1);
    assert!(busy.step_in_flight());
    // A Step in flight blocks the next post.
    assert_eq!(post(&mut busy, 110).unwrap(), 0);
    let count = poll(&mut busy, &mut events, 130).unwrap();
    assert_eq!(count, 1);
    assert_eq!(events[0].unwrap().request, 1);
    assert!(events[count..].iter().all(|e| e.unwrap().request == 99));
    assert!(!busy.step_in_flight());
}

#[test]
fn a_pass_reports_activity() {
    let quiet = Pass::default();
    assert!(!quiet.active());
    for moved in [
        Pass { activation: true, ..Pass::default() },
        Pass { polled: 1, ..Pass::default() },
        Pass { posted: 1, ..Pass::default() },
    ] {
        assert!(moved.active());
    }
    // Events alone are not movement: they come from a poll that counted.
    assert!(!Pass { events: 1, ..Pass::default() }.active());
}

#[test]
fn live_takes_one_activation_turn_and_publishes_only_this_pass_s_events() {
    let mut live = Live::new();
    assert_eq!(live.events.len(), EVENTS);
    assert!(live.published(&Pass::default()).is_empty());
    live.events[0] = event(1, 0);
    live.events[1] = event(1, 1);
    let two = Pass { events: 2, ..Pass::default() };
    assert_eq!(live.published(&two).len(), 2);
    assert!(live.published(&two)[1].is_some());

    assert!(live.install_activation_with_scheduling(std::boxed::Box::new(|_, _, _, _| true)).is_ok());
    // The one activation owner stays; a second turn is handed back.
    assert!(live.install_activation_with_scheduling(std::boxed::Box::new(|_, _, _, _| false)).is_err());
}

#[test]
fn posting_reads_each_requests_committed_output_once_and_preserves_idle_activity() {
    let mut busy = instance(crate::Policy::Deadline, 2);
    for request in 1..=2 {
        busy.admit(Admission {
            session: 1, sharing_scope: 1, request, output: 1,
            first_deadline: 10, token_interval: 5,
        }, &[3, 4]).unwrap();
    }
    busy.knobs.committed_reads.set(0);
    assert_eq!(post(&mut busy, 100), Ok(1));
    assert_eq!(busy.knobs.committed_reads.get(), 2);
    assert_eq!(busy.last_active_ns(), 100);
    assert_eq!(post(&mut busy, 110), Ok(0));
    assert_eq!(busy.knobs.committed_reads.get(), 2);
    assert_eq!(busy.last_active_ns(), 100);
    let mut events = [None; EVENTS];
    assert_eq!(poll(&mut busy, &mut events, 130), Ok(2));
    for event in events.iter().flatten() {
        busy.acknowledge(event.session, event.handle, 140).unwrap();
    }
    busy.knobs.committed_reads.set(0);
    assert_eq!(post(&mut busy, 150), Ok(0));
    assert_eq!(busy.knobs.committed_reads.get(), 0);
    assert_eq!(busy.last_active_ns(), 100);
}
