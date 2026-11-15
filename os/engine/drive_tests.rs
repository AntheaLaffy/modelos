// SPDX-License-Identifier: MIT
//! Drive: connection slots and the ready set.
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
    let count = post(&mut all, &mut cursor, |id| {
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
    assert!(all[1].channel_free(&all), "an Instance's own Step does not block it");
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
    assert!(!busy[1].channel_free(&busy), "channel 0 reaches the captured path");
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
    post(&mut all, &mut cursor, |id| {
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
    post(&mut all, &mut cursor, |_| Ok(1)).unwrap();
    assert_eq!(cursor, 1, "nothing posted, nothing to rotate past");
}

#[test]
fn a_set_that_all_collides_posts_once_and_stops() {
    // Three Instances, one channel, none in flight: the first takes it, the
    // other two see it taken and stop. The pass must not spin.
    let mut all = [instance(1, 0, 0), instance(2, 0, 0), instance(3, 0, 0)];
    let mut cursor = 0;
    let mut posted = std::vec::Vec::new();
    let count = post(&mut all, &mut cursor, |id| {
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
    let result = post(&mut all, &mut cursor, |_| Err(crate::Error::Invalid));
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
    let posted = post_ranked(&mut all, &mut cursor, rank, priority, |_, _| false, |id| {
        order.push(id);
        Ok(1)
    })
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
    post_ranked(&mut all, &mut cursor, rank, priority, |_, _| false, |id| {
        order.push(id);
        Ok(1)
    })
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
    assert_eq!(order, [2], "the preempting Instance posted into the held channel");
}

#[test]
fn without_preemption_a_held_channel_keeps_the_second_step_waiting() {
    let mut all = [instance(1, 0, 1), instance(2, 0, 0)];
    let rank = |c: &Candidate| Some(usize::from(c.id == 2));
    let priority = |list: usize| if list == 1 { 0u8 } else { 1 };
    let mut order: std::vec::Vec<u64> = std::vec::Vec::new();
    let mut cursor = 1;
    let posted = post_ranked(&mut all, &mut cursor, rank, priority, |_, _| false, |id| {
        order.push(id);
        Ok(1)
    })
    .unwrap();
    assert_eq!(posted, 1, "the holder posts again; its own engine refuses or not");
    assert_eq!(order, [1], "the second Step waited for the held channel");
}
