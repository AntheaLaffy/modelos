// SPDX-License-Identifier: MIT
//! Which Instance the owner posts next, and why.
//!
//! The owner serves every Instance from one loop. Two rules decide a Step's
//! turn, and both come from the device rather than from fairness:
//!
//! - **One Step per channel.** Flash and a native Instance on the producer's
//!   two idle channels post independently, so the device time-slices one's
//!   Step while the other's waits on its per-layer flag. Two Steps on one
//!   channel would interleave their Ops in one FIFO and overwrite each
//!   other's device state.
//! - **A captured-path Step takes the shared channel.** A Step that may use
//!   the captured path has channel -1, which every path reaches, so it waits
//!   for all other Steps in flight and they wait for it.
//!
//! Instances rotate from the last one that posted, so one Instance's steady
//! stream of Steps does not starve another's.

use crate::Result;

/// What the driver needs to know about one Instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub id: u64,
    /// The Instance's state code; 1 (ready) and 2 (running) may post.
    pub state: u8,
    /// The device channel this Instance's Step runs on; -1 when its Step may
    /// take the captured path.
    pub channel: i32,
    /// Steps this Instance has posted that have not yet fenced.
    pub in_flight: u32,
}

/// The state codes that may post a Step.
pub const POSTABLE: [u8; 2] = [1, 2];

impl Candidate {
    /// Whether a Step of this Instance may be posted now, given every other
    /// Instance in the set.
    pub fn may_post(&self, all: &[Self]) -> bool {
        if !POSTABLE.contains(&self.state) {
            return false;
        }
        self.channel_free(all)
    }
    /// Whether this Instance's channel is clear of every *other* Step in
    /// flight. This Instance's own in-flight Step does not block it; its
    /// engine refuses the post, because one Step per Step is its rule.
    pub fn channel_free(&self, all: &[Self]) -> bool {
        !all.iter().any(|other| {
            other.id != self.id
                && other.in_flight > 0
                // Either side on -1 reaches every path, so they collide.
                && (self.channel < 0 || other.channel < 0 || self.channel == other.channel)
        })
    }
}

/// Rotate from `cursor` and post every Instance whose Step may start, telling
/// `post_one` to post it. Returns how many Steps were posted, and moves
/// `cursor` to the last Instance that posted so the next call starts after it.
///
/// One pass only: the rotation stops when it comes back to the Instance it
/// started at, so a set that all collides on one channel cannot spin.
pub fn post(
    all: &mut [Candidate],
    cursor: &mut u64,
    mut post_one: impl FnMut(u64) -> Result<u64>,
) -> Result<usize> {
    if all.is_empty() {
        return Ok(0);
    }
    let start = all
        .iter()
        .position(|candidate| candidate.id == *cursor)
        .map(|index| (index + 1) % all.len())
        .unwrap_or(0);
    let mut posted = 0;
    for step in 0..all.len() {
        let index = (start + step) % all.len();
        // Both are re-read every turn: an earlier post may have taken the
        // channel this Instance needs, or changed its own state.
        if !all[index].may_post(all) {
            continue;
        }
        let id = all[index].id;
        let count = post_one(id)?;
        if count > 0 {
            let in_flight = all[index].in_flight.saturating_add(count.min(u32::MAX as u64) as u32);
            all[index].in_flight = in_flight;
            *cursor = id;
            posted += count as usize;
        }
    }
    Ok(posted)
}

/// Post in priority order: every Instance whose channel is on a higher
/// runlist goes before one on a lower list, and within a runlist the rotation
/// still applies.
///
/// This is the owner's half of item 11. The device side - a runlist that
/// actually preempts a running Step - is `os/dev/gpu/runlist.rs`; here the
/// owner only decides who asks first, which is all a stepped, single-threaded
/// owner can do about priority. `rank` answers the runlist index of a
/// candidate's channel, or `None` when it has no runlist (the captured path,
/// which reaches every channel and so waits for all of them).
///
/// A stable order is what makes this worth doing: an unstably sorted set would
/// starve a low list whenever a high one is ready, and a fixed rotation within
/// the list is what keeps one Instance of that list from taking every Step.
pub fn post_ranked(
    all: &mut [Candidate],
    cursor: &mut u64,
    rank: impl Fn(&Candidate) -> Option<usize>,
    rank_priority: impl Fn(usize) -> u8,
    preempts: impl Fn(usize, usize) -> bool,
    mut post_one: impl FnMut(u64) -> Result<u64>,
) -> Result<usize> {
    if all.is_empty() {
        return Ok(0);
    }
    let start = all
        .iter()
        .position(|candidate| candidate.id == *cursor)
        .map(|index| (index + 1) % all.len())
        .unwrap_or(0);
    // Highest priority first, the rotation order within one priority. A
    // candidate with no rank sorts last: it needs every channel clear.
    let mut order: [usize; MAX_CANDIDATES] = [0; MAX_CANDIDATES];
    let count = all.len().min(MAX_CANDIDATES);
    for at in 0..count {
        order[at] = (start + at) % all.len();
    }
    let priority = |index: usize| -> u8 {
        rank(&all[index]).map(&rank_priority).unwrap_or(u8::MAX)
    };
    // Insertion sort over at most `MAX_CANDIDATES`: no allocation, stable, and
    // the rotation order inside one priority is preserved.
    for at in 1..count {
        let held = order[at];
        let mut cursor_at = at;
        while cursor_at > 0 && priority(order[cursor_at - 1]) > priority(held) {
            order[cursor_at] = order[cursor_at - 1];
            cursor_at -= 1;
        }
        order[cursor_at] = held;
    }
    let mut posted = 0;
    for step in 0..count {
        let index = order[step];
        // A Step may post into a channel another Step holds only when its
        // runlist preempts the holder's, which is the one way compute work
        // interrupts compute work.
        let postable = all[index].may_post(all) || {
            rank(&all[index])
                .map(|mine| {
                    all.iter().any(|other| {
                        other.id != all[index].id
                            && other.in_flight > 0
                            && (all[index].channel < 0
                                || other.channel < 0
                                || all[index].channel == other.channel)
                            && rank(other)
                                .map(|theirs| preempts(mine, theirs))
                                .unwrap_or(false)
                    })
                })
                .unwrap_or(false)
        };
        if !postable {
            continue;
        }
        let id = all[index].id;
        let count = post_one(id)?;
        if count > 0 {
            let in_flight = all[index].in_flight.saturating_add(count.min(u32::MAX as u64) as u32);
            all[index].in_flight = in_flight;
            *cursor = id;
            posted += count as usize;
        }
    }
    Ok(posted)
}

/// The most Instances one ranked post visits.
pub const MAX_CANDIDATES: usize = 64;

/// The Instances whose Steps must be polled: every live one, and any with a
/// Step still in flight even if it has gone quiet.
pub fn poll_set<'a>(all: &'a [Candidate], live: &'a [u64]) -> impl Iterator<Item = u64> + 'a {
    all.iter()
        .filter(move |candidate| candidate.in_flight > 0 || live.contains(&candidate.id))
        .map(|candidate| candidate.id)
}

#[cfg(test)]
#[path = "drive_tests.rs"]
mod tests;