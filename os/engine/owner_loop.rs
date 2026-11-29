// SPDX-License-Identifier: MIT
//! One engine pass over the original Instances. The server owns transport
//! and calls this between admission and output drainage.
//!
//! Poll all existing Steps before any post; canonical publications are
//! acknowledged once and retained in the caller's event buffer. Refresh
//! channel occupancy from the same Instances, then invoke real submissions
//! in runlist priority order, including an idle Instance's first Step.
//! Missing/overflowed owners forbid dispatch. Data and output budgets still
//! come from each Image/Request; a refused submit is never retried with a
//! guessed shape. This module contains no transport, allocator or device loop.

/// The event a pass publishes; public because the serving stage frames it.
pub use crate::engine::objects::Event;
use crate::engine::objects::{Admission, Handle};
use crate::engine::policy::Observation;
use crate::{Error, Result};
use alloc::{vec, vec::Vec};

/// The most Instances one pass visits. The registry's own limit is smaller;
/// a pass that meets more reports the rest as overflow rather than truncating
/// silently.
pub const MAX_INSTANCES: usize = 64;

/// Observations only: one aggregate per second for owner passes that took
/// at least a millisecond. Neither the reporting clock nor these counters
/// participates in admission, scheduling, or completion.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
pub(crate) fn note_owner_timing(serving: bool, end: u64, parts: [u64; 4]) {
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static TOTALS: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];
    if parts.iter().copied().fold(0u64, u64::saturating_add) < 1_000_000 {
        return;
    }
    let kind = usize::from(serving);
    CALLS[kind].fetch_add(1, Relaxed);
    for (sum, value) in TOTALS[kind].iter().zip(parts) {
        sum.fetch_add(value, Relaxed);
    }
    let last = LAST[kind].load(Relaxed);
    if last != 0 && end.saturating_sub(last) < 1_000_000_000 {
        return;
    }
    LAST[kind].store(end, Relaxed);
    let labels: [&[u8]; 4] = if serving {
        [
            b" capacity_ns=",
            b" network_ns=",
            b" engine_ns=",
            b" drain_ns=",
        ]
    } else {
        [
            b" activation_ns=",
            b" registry_ns=",
            b" instances_ns=",
            b" finish_ns=",
        ]
    };
    let mut line = [0u8; 320];
    let mut at = crate::log::put(
        &mut line,
        0,
        if serving {
            b"ROLE_SERVE_OWNER_TIMING calls="
        } else {
            b"ROLE_ENGINE_OWNER_TIMING calls="
        },
    );
    at = crate::log::put_hex(&mut line, at, CALLS[kind].swap(0, Relaxed));
    for (sum, label) in TOTALS[kind].iter().zip(labels) {
        at = crate::log::put(&mut line, at, label);
        at = crate::log::put_hex(&mut line, at, sum.swap(0, Relaxed));
    }
    at = crate::log::put(
        &mut line, at, b"
",
    );
    unsafe { crate::log::write_bytes(&line[..at]) };
}

/// The boot driver's initial publication storage. `pass` accepts caller-sized
/// slices; this initial profile is not an Image's dispatch capacity.
pub const EVENTS: usize = 32;

/// One pass failure that repeats pass after pass: its first line prints,
/// then one each time its count reaches a power of two, with that count.
/// The serial line is the owner core's own: rq1-count-2-modelos on
/// 4b8f96e26 printed 514,832 ROLE_ENGINE_PASS_POLL lines for one Instance
/// that failed every pass, and every other Instance waited behind them.
#[cfg(any(test, all(feature = "kernel", target_os = "none")))]
struct Repeats {
    last: core::sync::atomic::AtomicU64,
    count: core::sync::atomic::AtomicU64,
}
#[cfg(any(test, all(feature = "kernel", target_os = "none")))]
impl Repeats {
    const fn new() -> Self {
        Self {
            last: core::sync::atomic::AtomicU64::new(u64::MAX),
            count: core::sync::atomic::AtomicU64::new(0),
        }
    }
    /// The count to print beside this failure, or `None` to keep it quiet.
    fn note(&self, key: u64) -> Option<u64> {
        use core::sync::atomic::Ordering::Relaxed;
        let n = if self.last.swap(key, Relaxed) == key {
            self.count.fetch_add(1, Relaxed) + 1
        } else {
            self.count.store(1, Relaxed);
            1
        };
        n.is_power_of_two().then_some(n)
    }
    /// A pass that succeeded: the next failure prints at once.
    fn clear(&self) {
        self.last
            .store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    }
}
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
static POLL_REPEATS: Repeats = Repeats::new();
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
static SITE_REPEATS: Repeats = Repeats::new();

/// The runlist a device channel belongs to, if the owner gave it one. A
/// channel outside the set is unranked.
fn runlist_of(runlists: &crate::gpu::runlist::Runlists, channel: i32) -> Option<usize> {
    if channel < 0 {
        return None;
    }
    let channel = channel as usize;
    runlists.get(channel).map(|_| channel)
}

/// ModelOS's own runlist schedule (experiments.md RQ3): the priority table
/// (`policy::schedule::Table::choose`) picks, among the Instances bound to a
/// compute channel, the one whose runlist is High, and `policy::schedule::plan`
/// raises the list that holds its channel. None while `held`, the schedule
/// the device acknowledged, already is that plan, or the table chooses none.
///
/// # Safety
/// Serialized registry owner, as for `pass_once`.
pub unsafe fn schedule_plan(
    table: &crate::engine::policy::schedule::Table,
    held: &crate::gpu::runlist::Runlists,
) -> Option<crate::gpu::runlist::Runlists> {
    use crate::engine::policy::schedule::{Class, Contender};
    let mut contenders = [Contender {
        id: 0,
        class: Class::Latency,
        deadline: None,
    }; MAX_INSTANCES];
    let mut lists = [0usize; MAX_INSTANCES];
    let mut count = 0;
    let mut after = 0;
    while let Ok(Some(info)) = crate::engine::owner::registry::next(after) {
        after = info.id;
        if count == MAX_INSTANCES {
            break;
        }
        let Ok(instance) = crate::engine::owner::registry::get(info.id) else {
            continue;
        };
        let channel =
            <crate::step::Gpu as crate::engine::objects::Engine>::channel(&instance.engine);
        let class = crate::engine::owner::registry::workload_class(info.id);
        let (Some(at), Ok(class)) = (runlist_of(held, channel), class) else {
            continue;
        };
        contenders[count] = Contender {
            id: info.id,
            class,
            deadline: instance.waiting_deadline(),
        };
        lists[count] = at;
        count += 1;
    }
    let choice = table.choose(&contenders[..count])?;
    let index = contenders[..count]
        .iter()
        .position(|c| c.id == choice.high)?;
    let plan = crate::engine::policy::schedule::plan(choice, lists[index], held)?;
    if plan == *held {
        return None;
    }
    // One line each time the High holder changes: which Image's Steps
    // preempt the others' at a CTA boundary is otherwise not in the log (RQ1
    // count-6 on 9608e0368: 0.6B TPOT medians 107-128 ms beside two 8B
    // Images, 15.7 ms in the fixed twin).
    crate::log::note(
        b"ROLE_SCHEDULE high instance=",
        &[
            (b"", choice.high),
            (b" deadline=", contenders[index].deadline.unwrap_or(0)),
            (b" contenders=", count as u64),
            (b" now=", crate::platform::envelope::role_now_ns()),
        ],
    );
    Some(plan)
}

/// One pass over every Instance: poll each, then post where a channel is free.
///
/// Polling comes first for both reasons: a fence publishes tokens *and* frees
/// the channel the post needs, so an Instance whose Step fenced this pass can
/// post in it rather than waiting a turn.
///
/// `lookup` finds the Instance a candidate names, in `storage` - the set the
/// caller keeps its Instances in, which is what makes the returned borrow
/// outlive the closure. An Instance with a Step
/// in flight that `lookup` cannot find is reported in `lost`, because the
/// driver cannot see its channel and must not post another Step alongside it.
pub fn pass<S>(
    candidates: &mut [Candidate],
    storage: &mut S,
    mut lookup: impl for<'b> FnMut(&'b mut S, u64) -> Option<&'b mut (dyn Instance + 'b)>,
    events: &mut [Option<Event>],
    runlists: &crate::gpu::runlist::Runlists,
    posted_at: &mut [u64; MAX_INSTANCES],
    cursor: &mut u64,
    now: u64,
) -> Result<Pass> {
    let mut pass = Pass::default();
    events.fill(None);
    let count = candidates.len().min(MAX_INSTANCES);
    pass.overflow = candidates.len() > MAX_INSTANCES;
    let ids =
        core::array::from_fn::<_, MAX_INSTANCES, _>(|i| candidates.get(i).map_or(0, |c| c.id));
    // Service compute and admission/restore receipts before choosing the
    // next post. Compute-channel occupancy remains a separate observation.
    for index in 0..count {
        let candidate = &mut candidates[index];
        let Some(instance) = lookup(storage, candidate.id) else {
            pass.lost_ids[pass.lost] = candidate.id;
            pass.lost += 1;
            continue;
        };
        let was_in_flight = instance.in_flight();
        if instance.needs_poll() {
            let emitted = match poll(instance, &mut events[pass.events..], now) {
                Ok(emitted) => emitted,
                Err(error) => {
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    {
                        if let Some(n) = POLL_REPEATS.note(candidate.id << 8 | error as u64) {
                            use crate::log::{put, put_hex};
                            let mut line = [0u8; 112];
                            let mut at = put(&mut line, 0, b"ROLE_ENGINE_PASS_POLL id=");
                            at = put_hex(&mut line, at, candidate.id);
                            at = put(&mut line, at, b" code=");
                            at = put_hex(&mut line, at, error as u64);
                            at = put(&mut line, at, b" repeats=");
                            at = put_hex(&mut line, at, n);
                            at = put(&mut line, at, b"\n");
                            unsafe { crate::log::write_bytes(&line[..at]) };
                        }
                    }
                    return Err(error);
                }
            };
            pass.polled += emitted;
            pass.events += emitted;
            // A Step is observed on the poll that answers it, which is its
            // compute fence: one that answers before its prompt checkpoints
            // land keeps its flight for them, and its later poll answers
            // nothing (`Instance::poll_step`).
            if was_in_flight && (emitted != 0 || !instance.in_flight()) {
                let since = posted_at[index];
                if since != 0 && emitted != 0 {
                    // `elapsed_ns` is post-to-fence, which the owner times.
                    // `busy_ns` is what the device itself reported for the
                    // Op that fenced: a GPU publishes it in a timestamp
                    // release, and a device with no clock reports 0. Zero
                    // says "unknown", not "idle" - a policy must not read it
                    // as an idle device and route away on it.
                    let busy_ns = instance.device_busy_ns();
                    instance.observe(&Observation {
                        tokens: emitted as u32,
                        elapsed_ns: now.saturating_sub(since),
                        busy_ns,
                    });
                }
                posted_at[index] = 0;
            }
        }
        candidate.in_flight = u32::from(instance.in_flight());
    }
    order_events(&mut events[..pass.events]);
    // Each Instance's measured Step time and earliest next-token deadline,
    // which the pacing rule reads (`paced_out`).
    let mut pace = [(0u64, None::<u64>, None::<u64>); MAX_INSTANCES];
    for index in 0..count {
        if let Some(instance) = lookup(storage, candidates[index].id) {
            pace[index] = (
                instance.step_ns(),
                instance.earliest_deadline(),
                instance.earliest_on_time(now),
            );
        }
    }
    if pass.may_dispatch() {
        pass.posted = post_ranked(
            &mut candidates[..count],
            cursor,
            |candidate| runlist_of(runlists, candidate.channel),
            |list| {
                runlists
                    .get(list)
                    .map(|held| match held.priority {
                        crate::gpu::runlist::Priority::High => 0,
                        crate::gpu::runlist::Priority::Low => 1,
                    })
                    .unwrap_or(u8::MAX)
            },
            |mine, theirs| match (runlists.get(mine), runlists.get(theirs)) {
                (Some(mine), Some(theirs)) => mine.preempts(&theirs),
                _ => false,
            },
            |id| {
                if ids[..count]
                    .iter()
                    .position(|other| *other == id)
                    .is_some_and(|at| paced_out(at, &pace[..count], now))
                {
                    return Ok(0);
                }
                let instance = match lookup(storage, id) {
                    Some(instance) => instance,
                    None => {
                        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                        {
                            use crate::log::{put, put_hex};
                            let mut line = [0u8; 96];
                            let mut at = put(&mut line, 0, b"ROLE_ENGINE_PASS_LOOKUP id=");
                            at = put_hex(&mut line, at, id);
                            at = put(&mut line, at, b"\n");
                            unsafe { crate::log::write_bytes(&line[..at]) };
                        }
                        return Err(Error::State);
                    }
                };
                let posted = match post(instance, now) {
                    Ok(posted) => posted,
                    Err(error) => {
                        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                        {
                            use crate::log::{put, put_hex};
                            let mut line = [0u8; 96];
                            let mut at = put(&mut line, 0, b"ROLE_ENGINE_PASS_POST id=");
                            at = put_hex(&mut line, at, id);
                            at = put(&mut line, at, b" code=");
                            at = put_hex(&mut line, at, error as u64);
                            at = put(&mut line, at, b"\n");
                            unsafe { crate::log::write_bytes(&line[..at]) };
                        }
                        return Err(error);
                    }
                };
                if posted != 0 {
                    let index = ids[..count]
                        .iter()
                        .position(|known| *known == id)
                        .ok_or(Error::State)?;
                    posted_at[index] = now;
                }
                Ok(posted as u64)
            },
        )?;
        // A synchronous submit may already have retired its Step; a post
        // counter is not authoritative channel ownership.
        for candidate in &mut candidates[..count] {
            candidate.in_flight = u32::from(
                lookup(storage, candidate.id)
                    .ok_or(Error::State)?
                    .in_flight(),
            );
        }
    }
    // A copy engine that is free can take a copy now. A runlist the owner
    // has in flight is busy; one it has never given a Step is free.
    pass.free_copy = runlists.free_copy(|list| {
        let at = (0..crate::gpu::runlist::Runlists::MAX).find(|at| {
            runlists
                .get(*at)
                .map(|held| held.engine == list.engine && held.priority == list.priority)
                .unwrap_or(false)
        });
        at.map(|at| {
            candidates
                .iter()
                .any(|c| c.in_flight > 0 && c.channel == at as i32)
        })
        .unwrap_or(false)
    });
    Ok(pass)
}

/// What one pass did.
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    /// Activation advanced independently of model output publications.
    pub activation: bool,
    pub polled: usize,
    pub posted: usize,
    pub events: usize,
    pub lost: usize,
    pub lost_ids: [u64; MAX_INSTANCES],
    /// More Instances than one pass visits.
    pub overflow: bool,
    /// A copy runlist with no Step in flight, so a copy can start beside the
    /// compute Steps instead of behind them. `None` when both copy engines
    /// are busy, or the Image provisioned none.
    pub free_copy: Option<usize>,
}

impl Default for Pass {
    fn default() -> Self {
        Self {
            activation: false,
            polled: 0,
            posted: 0,
            events: 0,
            lost: 0,
            lost_ids: [0; MAX_INSTANCES],
            overflow: false,
            free_copy: None,
        }
    }
}

impl Pass {
    /// Whether anything moved.
    pub fn active(&self) -> bool {
        self.activation || self.polled > 0 || self.posted > 0
    }
    /// The Instances the caller could not find, in visit order.
    pub fn lost(&self) -> &[u64] {
        &self.lost_ids[..self.lost]
    }
    /// Whether the driver may post at all. An Instance in flight whose
    /// channel is unknown could hold the one a post wants, so a pass with a
    /// lost Instance does not post past it.
    pub fn may_dispatch(&self) -> bool {
        self.lost == 0 && !self.overflow
    }
}

/// A turn's counts, for a caller that drives one Instance directly.
pub const fn counts(turn: Turn) -> (usize, usize) {
    (turn.polled, turn.posted)
}

// ---- One Instance's turn -------------------------------------------------

// SPDX-License-Identifier: MIT
// One turn of the owner: gather a Step's work, bound it, submit it, poll it.
//
// This is the per-Instance body of the C owner's loop, without the loop's
// walking or its timers. `Candidate` above decides *which* Instance may post;
// this decides what one Instance's post and poll actually do.
//
// A prompt waits its original gather window, an in-flight Step retains its
// channel, and a refused submission is returned without a shape retry.

/// What one Instance reports about its ready work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ready {
    pub prefill: u32,
    pub decode: u32,
}

impl Ready {
    /// No prompt or decode work is ready.
    pub fn idle(&self) -> bool {
        self.prefill == 0 && self.decode == 0
    }
}

/// The Instance operations the loop drives, named as the runtime's own.
/// `os/engine/registry` supplies the real one; a test supplies a plain one.
pub trait Instance {
    fn in_flight(&self) -> bool;
    /// Pending admission/restore/cancellation receipts also need service
    /// before a compute Step exists. They grant no compute-channel occupancy.
    fn needs_poll(&self) -> bool {
        self.in_flight()
    }
    fn ready(&self) -> Result<Ready>;
    /// Whether the Instance's gather window has passed for this `ready` set.
    fn gather(&mut self, ready: Ready, now: u64) -> bool;
    /// Set the Step's row bounds. `Err` means the Image cannot serve them.
    fn budget(&mut self, tokens: u32, prefill: u32, decode: u32) -> Result<()>;
    fn submit(&mut self) -> Result<bool>;
    /// Observe once; events appear only after the fence.
    fn poll(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>>;
    fn ack(&mut self, event: &Event, now: u64) -> Result<()>;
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

/// Post one Step for this Instance, if it has work and none is in flight.
///
/// Returns how many Steps were posted, which is 0 or 1: an Instance has at
/// most one Step posted at a time, and a Step with a fence outstanding blocks
/// the next.
pub fn post<I: Instance + ?Sized>(instance: &mut I, now: u64) -> Result<usize> {
    if instance.in_flight() {
        return Ok(0);
    }
    let ready = instance.ready()?;
    if !instance.gather(ready, now) || ready.idle() {
        return Ok(0);
    }
    // Ready Requests set demand; the Instance clamps it to its Image envelope.
    instance.budget(u32::MAX, ready.prefill.max(1), ready.decode.max(1))?;
    instance.submit().map(usize::from)
}

/// Observe one Instance's Step and account every event it published.
///
/// `ack` runs for each event after its token is recorded, because the next
/// Step may not become eligible before this one is acknowledged. It returns
/// how many events were seen.
pub fn poll<I: Instance + ?Sized>(
    instance: &mut I,
    events: &mut [Option<Event>],
    now: u64,
) -> Result<usize> {
    let Some(count) = instance.poll(events)? else {
        return Ok(0);
    };
    for event in events[..count].iter().flatten() {
        instance.ack(event, now)?;
    }
    Ok(count)
}

/// One Instance's whole turn: poll what fenced, then post what may start.
///
/// In this order, because a Step that fenced frees the channel its next Step
/// needs; posting first would make every Instance wait one turn per token.
pub fn turn<I: Instance + ?Sized>(
    instance: &mut I,
    events: &mut [Option<Event>],
    now: u64,
) -> Result<Turn> {
    let polled = poll(instance, events, now)?;
    let posted = post(instance, now)?;
    Ok(Turn { polled, posted })
}

/// One turn's counts: events observed and Steps posted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    pub polled: usize,
    pub posted: usize,
}

// ---- Which Instance posts next --------------------------------------------

// SPDX-License-Identifier: MIT
// Which Instance the owner posts next, and why.
//
// The owner serves every Instance from one loop. Two rules decide a Step's
// turn, and both come from the device rather than from fairness:
//
// - **One Step per channel.** Flash and a native Instance on the producer's
//   two idle channels post independently, so the device time-slices one's
//   Step while the other's waits on its per-layer flag. Two Steps on one
//   channel would interleave their Ops in one FIFO and overwrite each
//   other's device state.
// - **A captured-path Step takes the shared channel.** A Step that may use
//   the captured path has channel -1, which every path reaches, so it waits
//   for all other Steps in flight and they wait for it.
//
// Instances rotate from the last one that posted, so one Instance's steady
// stream of Steps does not starve another's.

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
pub fn post_rotating(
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
            let in_flight = all[index]
                .in_flight
                .saturating_add(count.min(u32::MAX as u64) as u32);
            all[index].in_flight = in_flight;
            *cursor = id;
            posted += count as usize;
        }
    }
    Ok(posted)
}

/// Whether Instance `at` holds its next Step back this pass: another Instance
/// whose Steps are shorter has a token due before a Step of `at` would end
/// (`pace` holds each Instance's measured Step time and earliest next-token
/// deadline), so posting it now would take the GPU that token needs. RQ1
/// count-6 on 9608e0368 met 249 SLOs against 1042 for its fixed twin: the
/// 0.6B TPOT medians were 107-128 ms with both 8B Images' Steps beside
/// theirs, 15.7 ms in the fixed twin, where no 8B ran. A Step not yet
/// measured (0) is never held and holds nobody; Instances of equal Steps
/// never hold each other, and a short Step is never held for a long one.
///
/// Late work yields too: an Instance whose producing Requests are all past
/// their deadlines (the third `pace` entry, the earliest deadline still
/// ahead, is None) holds back while a shorter-Step Instance has on-time work.
/// RQ1 count-6 on 4476efb6e met 460 SLOs (fixed twin 1042): the 8B Images,
/// their first tokens at medians of 81-86 s, completed 194 and 138 requests
/// and met 7 SLOs, while the 0.6B TPOT medians rose to 88-91 ms beside them.
pub fn paced_out(at: usize, pace: &[(u64, Option<u64>, Option<u64>)], now: u64) -> bool {
    let Some(&(mine, _, on_time)) = pace.get(at) else {
        return false;
    };
    mine != 0
        && pace
            .iter()
            .enumerate()
            .any(|(other, &(step, due, theirs))| {
                other != at
                    && step != 0
                    && step < mine
                    && (due.is_some_and(|due| due < now.saturating_add(mine))
                        || (on_time.is_none() && theirs.is_some()))
            })
}

/// Post in priority order: every Instance whose channel is on a higher
/// runlist goes before one on a lower list, and within a runlist the rotation
/// still applies.
///
/// This is the owner's half of item 11. The device side - a runlist that
/// actually preempts a running Step - is `os/gpu/runlist.rs`; here the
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
    let priority =
        |index: usize| -> u8 { rank(&all[index]).map(&rank_priority).unwrap_or(u8::MAX) };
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
        if !POSTABLE.contains(&all[index].state) {
            continue;
        }
        let postable = all[index].channel_free(all) || {
            rank(&all[index])
                .map(|mine| {
                    all.iter()
                        .filter(|other| {
                            other.id != all[index].id
                                && other.in_flight > 0
                                && (all[index].channel < 0
                                    || other.channel < 0
                                    || all[index].channel == other.channel)
                        })
                        .all(|other| {
                            rank(other)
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
            let in_flight = all[index]
                .in_flight
                .saturating_add(count.min(u32::MAX as u64) as u32);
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
#[path = "owner_loop_tests.rs"]
mod tests;
/// A Step's events in the order the peer must read them: every event of one
/// request before the next request's, and a terminal event last.
/// Insertion order: a Step's batch is bounded by the Image's capacity, and
/// this allocates nothing. Events of one request stay together and in
/// sequence, so a peer reads a request's tokens in the order the model made
/// them and sees its terminal event last.
pub fn order(events: &mut [Event]) -> usize {
    order_by(events, |e| (e.request, e.sequence));
    events.len()
}
fn order_by<T>(events: &mut [T], key: impl Fn(&T) -> (u32, u32)) {
    for at in 1..events.len() {
        let mut cursor = at;
        while cursor > 0 && key(&events[cursor - 1]) > key(&events[cursor]) {
            events.swap(cursor - 1, cursor);
            cursor -= 1;
        }
    }
}

/// Order the events a pass collected and pack them to the front, so a caller
/// writes them in the order the model made them. `slots` is the pass's own
/// storage; anything past the last event is set back to `None`.
pub fn order_events(slots: &mut [Option<Event>]) -> usize {
    let mut written = 0usize;
    for at in 0..slots.len() {
        if let Some(event) = slots[at] {
            slots[written] = Some(event);
            if written != at {
                slots[at] = None;
            }
            written += 1;
        }
    }
    slots[written..].fill(None);
    order_by(&mut slots[..written], |e| {
        let e = e.as_ref().expect("packed above");
        (e.request, e.sequence)
    });
    written
}

/// Admit one decoded request body. Returns the handle the Step reports events
/// for. A body is `id, count, budget, prompt...` per request, repeated.
/// Admit one decoded request, sizing it through the policy hooks.
///
/// The three figures the C admission used as constants - the output budget,
/// the first deadline and the token interval - are a policy's table, so they
/// come from `policy::plan` and the Instance's own envelope rather than from
/// numbers written here. `plan` reads the queue and the request's own shape;
/// the mechanism (this function) only supplies them. A request that carries
/// its own deadline (`deadline`, from `X-Deadline-Ms`) starts with it as its
/// first deadline; one without starts with the engine's default.
pub fn admit<E: crate::Engine>(
    instance: &mut crate::engine::objects::Instance<E>,
    session: u64,
    request: u32,
    prompt: &[u32],
    budget: u32,
    queue: &crate::engine::policy::Queue,
    now: u64,
    deadline: Option<u64>,
) -> crate::Result<Handle> {
    admit_paced(
        instance, session, request, prompt, budget, queue, now, deadline, None,
    )
}

/// `admit` with the request's token interval (`X-Token-Interval-Ms`, in ns),
/// the time each output token after the first is due after the one before
/// (its TPOT target); None keeps the engine's 50 ms default. The Requests'
/// deadlines order the `deadline` policy's batches and the owner's Step
/// pacing (`paced_out`).
#[allow(clippy::too_many_arguments)]
pub fn admit_paced<E: crate::Engine>(
    instance: &mut crate::engine::objects::Instance<E>,
    session: u64,
    request: u32,
    prompt: &[u32],
    budget: u32,
    queue: &crate::engine::policy::Queue,
    now: u64,
    deadline: Option<u64>,
    interval: Option<u64>,
) -> crate::Result<Handle> {
    let shaped = crate::engine::policy::Request {
        request: u64::from(request),
        instance: session,
        deadline: now,
        work: budget as u64,
    };
    let plan = instance.plan(queue, &shaped, u64::from(budget));
    let output = admitted_output(&plan, budget);
    instance.admit(
        Admission {
            session,
            sharing_scope: 1,
            request,
            output,
            first_deadline: deadline.unwrap_or(now.saturating_add(1_000_000_000)),
            token_interval: interval.unwrap_or(50_000_000),
        },
        prompt,
    )
}

/// The output budget an admission gets, from the policy's plan.
///
/// `plan.chunk` is the Step's row work, which is not a token count; the
/// request's own `budget` is what bounds its output, so the plan can only
/// lower it. A plan of zero would admit a request that never produces a
/// token, so the request's own budget stands in - the mechanism decides, not
/// the table.
pub fn admitted_output(plan: &crate::engine::policy::Plan, budget: u32) -> u32 {
    if plan.rows == 0 {
        return budget;
    }
    // A plan takes at most the rows the request asked for, so a plan is a
    // lower bound on how much of the budget one Step spends.
    let spent = plan.chunk.min(u64::from(budget));
    let spent = u32::try_from(spent).unwrap_or(budget);
    spent.max(1)
}

/// The engine's share of one running loop's state, kept between passes.
///
/// Serving keeps its own buffers; these are the pass's. The events are
/// drained every pass; a pass that leaves them behind would hand the next
/// Step an old slot.
pub struct Live {
    pub events: Vec<Option<Event>>,
    pub posted_at: [u64; MAX_INSTANCES],
    pub runlists: crate::gpu::runlist::Runlists,
    /// RQ3's independent-copy switch and the preceding pass's availability
    /// hint. Queue ownership remains in the boot owner's retained copy pool.
    pub copy_table: crate::gpu::copy::Table,
    /// Class binding and initial hardware-preemption policy, separate from live runlist facts.
    pub schedule_table: crate::engine::policy::schedule::Table,
    post_cursor: u64,
    activation: Option<
        alloc::boxed::Box<
            dyn FnMut(
                u64,
                &mut crate::gpu::runlist::Runlists,
                &crate::gpu::copy::Table,
                &crate::engine::policy::schedule::Table,
            ) -> bool,
        >,
    >,
    /// The training Job this pass drives beside the registry's serving
    /// Instances (`engine::training::Training`), under the id `TRAINING`.
    training: Option<alloc::boxed::Box<dyn Instance>>,
}

/// The id the owner's pass gives its training Job: above every registry
/// id, so it never names a serving Instance.
pub const TRAINING: u64 = u64::MAX;

impl Live {
    /// Bootstrap storage; the serving owner grows it from Image demand.
    pub fn new() -> Self {
        Self {
            events: vec![None; EVENTS],
            posted_at: [0; MAX_INSTANCES],
            runlists: crate::gpu::runlist::Runlists::provisioned(),
            copy_table: crate::gpu::copy::Table::configured(),
            schedule_table: crate::engine::policy::schedule::Table::configured(),
            activation: None,
            post_cursor: 0,
            training: None,
        }
    }
    /// Admit a training Job into the same pass as serving: its Rounds
    /// post, fence and acknowledge like any Instance's Steps (training.rs:
    /// "Kernel Ops use the same Step/Device interface as serving"). One
    /// at a time; a second is handed back.
    pub fn install_training(
        &mut self,
        job: alloc::boxed::Box<dyn Instance>,
    ) -> core::result::Result<(), alloc::boxed::Box<dyn Instance>> {
        if self.training.is_some() {
            return Err(job);
        }
        self.training = Some(job);
        Ok(())
    }
    /// Hand the training Job back once it has no Step in flight.
    pub fn take_training(&mut self) -> Option<alloc::boxed::Box<dyn Instance>> {
        if self.training.as_ref().is_some_and(|job| job.in_flight()) {
            return None;
        }
        self.training.take()
    }
    /// Transfer the startup/runtime owner's bounded turn into this same pass.
    /// The callback retains its owners and runs only under `pass_once`'s
    /// single-core serialization. Its bool reports progress, never a fenced
    /// ActivationStep receipt. A second installation returns its owner intact.
    pub fn install_activation(
        &mut self,
        turn: alloc::boxed::Box<dyn FnMut(u64) -> bool>,
    ) -> core::result::Result<(), alloc::boxed::Box<dyn FnMut(u64) -> bool>> {
        if self.activation.is_some() {
            return Err(turn);
        }
        let mut turn = turn;
        self.activation = Some(alloc::boxed::Box::new(move |now, _, _, _| turn(now)));
        Ok(())
    }
    /// The boot owner supplies the same acknowledged channel schedule to this
    /// pass before it dispatches any Instance. No second device loop or grant.
    pub fn install_activation_with_runlists(
        &mut self,
        turn: alloc::boxed::Box<dyn FnMut(u64, &mut crate::gpu::runlist::Runlists) -> bool>,
    ) -> core::result::Result<
        (),
        alloc::boxed::Box<dyn FnMut(u64, &mut crate::gpu::runlist::Runlists) -> bool>,
    > {
        if self.activation.is_some() {
            return Err(turn);
        }
        let mut turn = turn;
        self.activation = Some(alloc::boxed::Box::new(move |now, runlists, _, _| {
            turn(now, runlists)
        }));
        Ok(())
    }
    /// The same boot owner also consumes the copy table before dispatch. The
    /// table can disable new data-copy loans without revoking accepted work.
    pub fn install_activation_with_copy(
        &mut self,
        turn: alloc::boxed::Box<
            dyn FnMut(u64, &mut crate::gpu::runlist::Runlists, &crate::gpu::copy::Table) -> bool,
        >,
    ) -> core::result::Result<
        (),
        alloc::boxed::Box<
            dyn FnMut(u64, &mut crate::gpu::runlist::Runlists, &crate::gpu::copy::Table) -> bool,
        >,
    > {
        if self.activation.is_some() {
            return Err(turn);
        }
        let mut turn = turn;
        self.activation = Some(alloc::boxed::Box::new(move |now, runlists, copy, _| {
            turn(now, runlists, copy)
        }));
        Ok(())
    }
    /// The same activation owner consumes class/preemption policy before any binding.
    pub fn install_activation_with_scheduling(
        &mut self,
        turn: alloc::boxed::Box<
            dyn FnMut(
                u64,
                &mut crate::gpu::runlist::Runlists,
                &crate::gpu::copy::Table,
                &crate::engine::policy::schedule::Table,
            ) -> bool,
        >,
    ) -> core::result::Result<
        (),
        alloc::boxed::Box<
            dyn FnMut(
                u64,
                &mut crate::gpu::runlist::Runlists,
                &crate::gpu::copy::Table,
                &crate::engine::policy::schedule::Table,
            ) -> bool,
        >,
    > {
        if self.activation.is_some() {
            return Err(turn);
        }
        self.activation = Some(turn);
        Ok(())
    }
    /// The events this pass published, in the order it published them.
    pub fn published(&self, pass: &Pass) -> &[Option<Event>] {
        &self.events[..pass.events]
    }
}

/// One pass over every registered Instance: post what can be posted, poll
/// what is in flight, and publish the events it advanced.
///
/// The server calls this between its own accept and its own drain; the engine
/// neither knows nor asks what drives it. Returns how much the pass advanced,
/// or the error that stopped it.
///
/// # Safety
/// Called from the booting core only, after the registry is populated. Every
/// Instance it visits is the same `'static` registry entry the C entry points
/// hand out, so no borrow outlives the pass.
pub unsafe fn pass_once(live: &mut Live, now: u64) -> Result<Pass> {
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_start = crate::platform::envelope::role_now_ns();
    // Startup and later Image activation share this turn with every Ready
    // Instance. Never interpret activation progress as a model event.
    let activation = match live.activation.as_mut() {
        Some(turn) => turn(
            now,
            &mut live.runlists,
            &live.copy_table,
            &live.schedule_table,
        ),
        None => false,
    };
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_activated = crate::platform::envelope::role_now_ns();
    let mut candidates = [Candidate {
        id: 0,
        state: 0,
        channel: -1,
        in_flight: 0,
    }; MAX_INSTANCES];
    let mut count = 0;
    let mut after = 0;
    while let Ok(Some(info)) = crate::engine::owner::registry::next(after) {
        if count == MAX_INSTANCES {
            break;
        }
        let Ok(instance) = crate::engine::owner::registry::get(info.id) else {
            break;
        };
        candidates[count] = Candidate {
            id: info.id,
            state: info.state as u8,
            channel: <crate::step::Gpu as crate::engine::objects::Engine>::channel(
                &instance.engine,
            ),
            in_flight: u32::from(instance.step_in_flight()),
        };
        count += 1;
        after = info.id;
    }
    if let Some(job) = live.training.as_ref() {
        if count < MAX_INSTANCES {
            candidates[count] = Candidate {
                id: TRAINING,
                state: 1,
                channel: -1,
                in_flight: u32::from(job.in_flight()),
            };
            count += 1;
        }
    }
    if count == 0 {
        live.events.fill(None);
        live.copy_table.preferred = None;
        return Ok(Pass {
            activation,
            ..Pass::default()
        });
    }
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_registered = crate::platform::envelope::role_now_ns();
    let result = pass(
        &mut candidates[..count],
        &mut live.training,
        |training, id| {
            // What the Instance's own work allocates is its own (the ledger).
            crate::platform::objects::act_for(if id == TRAINING { 0 } else { id });
            if id == TRAINING {
                return training
                    .as_deref_mut()
                    .map(|job| job as &mut (dyn Instance + '_));
            }
            crate::engine::owner::registry::get(id)
                .ok()
                .map(|instance| instance as &mut dyn Instance)
        },
        &mut live.events,
        &live.runlists,
        &mut live.posted_at,
        &mut live.post_cursor,
        now,
    );
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_instances = crate::platform::envelope::role_now_ns();
    crate::platform::objects::act_for(0);
    if let Err(_error) = result.as_ref() {
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        {
            if let Some(n) = SITE_REPEATS.note(*_error as u64) {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 192];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_PASS_SITE code=");
                at = put_hex(&mut line, at, *_error as u64);
                at = put(&mut line, at, b" count=");
                at = put_hex(&mut line, at, count as u64);
                at = put(&mut line, at, b" act=");
                at = put_hex(&mut line, at, u64::from(activation));
                at = put(&mut line, at, b" repeats=");
                at = put_hex(&mut line, at, n);
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
        }
    }
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    {
        if result.is_ok() {
            POLL_REPEATS.clear();
            SITE_REPEATS.clear();
        }
    }
    let mut result = result?;
    result.activation = activation;
    live.copy_table.preferred = result.free_copy;
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    {
        let end = crate::platform::envelope::role_now_ns();
        note_owner_timing(
            false,
            end,
            [
                timing_activated.saturating_sub(timing_start),
                timing_registered.saturating_sub(timing_activated),
                timing_instances.saturating_sub(timing_registered),
                end.saturating_sub(timing_instances),
            ],
        );
    }
    Ok(result)
}

#[cfg(test)]
mod repeats_tests {
    #[test]
    fn a_repeated_pass_failure_prints_at_powers_of_two_and_a_new_one_at_once() {
        let r = super::Repeats::new();
        let printed: alloc::vec::Vec<u64> = (0..20).filter_map(|_| r.note(7)).collect();
        assert_eq!(printed, [1, 2, 4, 8, 16]);
        assert_eq!(r.note(9), Some(1), "another failure prints at once");
        assert_eq!(r.note(9), Some(2));
        r.clear();
        assert_eq!(
            r.note(9),
            Some(1),
            "after a good pass the same one does too"
        );
    }
}
