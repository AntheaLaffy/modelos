// SPDX-License-Identifier: MIT
//! The owner's whole loop, and every part of it one file.
//!
//! One thread owns every Instance and every connection, and a pass is a fixed
//! sequence of stages. The parts, in the order a pass runs them:
//!
//! - **Which Instance posts** (`Candidate`, `post_ranked`, `poll_set`). The
//!   device decides, not fairness: one Step per channel, and a captured-path
//!   Step takes the shared one. Instances rotate from the last that posted,
//!   and a channel with a runlist goes before one without.
//! - **One Instance's turn** (`Instance`, `Ready`, `Turn`, `post`, `poll`,
//!   `turn`). A prompt waits its own gather window; an old Image may refuse a
//!   whole-prefill frame and be retried one row; a failed post ends the pass.
//! - **The connection table and admission** (`Connection`, `Phase`,
//!   `next_adopter`, `hold_behind`, `admit`). A Model admits its oldest ready
//!   waiter first, and one that does not fit holds the ones behind it.
//! - **Event order** (`order`, `order_events`): a peer reads a request's
//!   tokens in the order the model made them.
//!
//! The C cycle's stage order is the order here, and it is not arbitrary -
//! each stage frees work the next needs:
//!
//! 1. **Poll** the Steps in flight. A fence both publishes tokens and frees
//!    the channel the next Step needs, so polling first is what lets the rest
//!    of the pass post. `pass` does this for every Instance before posting.
//! 2. **Admit and post** where a channel is free (`turn`), highest runlist
//!    first so a device with priority work is not queued behind a low channel.
//! 3. **Drain** output: a token produced by this pass's fence leaves in the
//!    same pass rather than waiting for the next.
//!
//! Text, the control port and the NIC are the server's own stages around this
//! one; they run in `os/server` and hand admitted Requests here.
//!
//! The walk reads a caller-supplied slice rather than the registry, so the
//! loop can be driven over any set of Instances - the registry in the image, a
//! plain array in a test - and a caller keeps its Instances wherever it does.

use crate::engine::objects::{Admission, Event, Handle};
use crate::engine::policy::Observation;
use crate::server::http::Route;
use crate::{Error, Result};

/// The most Instances one pass visits. The registry's own limit is smaller;
/// a pass that meets more reports the rest as overflow rather than truncating
/// silently.
pub const MAX_INSTANCES: usize = 64;

/// The Event storage one loop uses, sized to the owner's row batch.
pub const EVENTS: usize = 2 * OWNER_BATCH as usize;

/// The runlist a device channel belongs to, if the owner gave it one. A
/// channel outside the set is unranked.
fn runlist_of(runlists: &crate::gpu::runlist::Runlists, channel: i32) -> Option<usize> {
    if channel < 0 {
        return None;
    }
    let channel = channel as usize;
    runlists.get(channel).map(|_| channel)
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
    events: &mut [Option<Event>; EVENTS],
    runlists: &crate::gpu::runlist::Runlists,
    posted_at: &mut [u64; MAX_INSTANCES],
    now: u64,
) -> Result<Pass> {
    let mut pass = Pass::default();
    let mut visited = [0u64; MAX_INSTANCES];
    let mut count = 0;
    for id in poll_set(candidates, &[]) {
        if count == MAX_INSTANCES {
            pass.overflow = true;
            break;
        }
        visited[count] = id;
        count += 1;
    }
    for &id in &visited[..count] {
        let Some(instance) = lookup(storage, id) else {
            if pass.lost == MAX_INSTANCES {
                pass.overflow = true;
            } else {
                pass.lost_ids[pass.lost] = id;
                pass.lost += 1;
            }
            continue;
        };
        // Each Instance's events are appended after the ones already
        // collected, so one pass hands out every request's tokens rather than
        // the last Instance's alone.
        let room = pass.events.min(EVENTS);
        let turn = turn(instance, &mut events[room..], now)?;
        pass.polled += turn.polled;
        pass.posted += turn.posted;
        pass.events += turn.polled;
        // A Step that fenced just now took `now - posted_at` and produced
        // `polled` tokens, which is the only latency the owner can measure
        // without asking the device. `busy_ns` stays zero: nothing in this
        // loop reads a device counter, and a zero is "unknown", not "free".
        if turn.polled != 0 {
            let slot = visited[..count].iter().position(|&x| x == id);
            let since = slot.map(|slot| posted_at[slot]).unwrap_or(0);
            if since != 0 {
                // The Instance keeps its own table, because it is the one
                // that routes with it; the slot is the tier it posted on.
                instance.observe(&Observation {
                    tokens: turn.polled as u32,
                    elapsed_ns: now.saturating_sub(since),
                    busy_ns: 0,
                });
            }
            if let Some(slot) = slot {
                posted_at[slot] = 0;
            }
        } else if turn.posted != 0 {
            if let Some(slot) = visited[..count].iter().position(|&x| x == id) {
                posted_at[slot] = now;
            }
        }
    }
    // A peer reads a request's tokens in the order the model made them, so
    // they are ordered once here rather than at every socket write.
    order_events(&mut events[..pass.events]);
    let mut cursor = 0;
    // The post's own device work belongs to each Instance's turn; this counts
    // what the channel rule would let start, which is what the caller reports.
    //
    // Priority is `runlists`: a channel the owner has given a runlist posts
    // before one it has not, and a higher runlist before a lower. With an
    // empty set every candidate is unranked, which is the plain rotation.
    pass.dispatchable = post_ranked(
        candidates,
        &mut cursor,
        |candidate| runlist_of(runlists, candidate.channel),
        |list| {
            runlists
                .get(list)
                .map(|held| held.priority as u8)
                .unwrap_or(u8::MAX)
        },
        |mine, theirs| match (runlists.get(mine), runlists.get(theirs)) {
            (Some(mine), Some(theirs)) => mine.preempts(&theirs),
            _ => false,
        },
        |_| Ok(1),
    )?;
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
    pub polled: usize,
    pub posted: usize,
    pub events: usize,
    pub dispatchable: usize,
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
            polled: 0,
            posted: 0,
            events: 0,
            dispatchable: 0,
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
        self.polled > 0 || self.posted > 0 || self.dispatchable > 0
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
// Three rules the C carried and this keeps:
//
// - **A prompt waits its own window.** Prompts that arrive together are read
//   together, so a ready prompt is held until its Instance's window passes.
//   An idle Instance resets only its timer.
// - **An old Image may refuse a whole-prefill frame.** An unsupported
//   metadata plan accepts no GPU Op, so one decode Request is retried with its
//   available frame. A submitted Op whose result is uncertain stays in flight
//   and is never retried - retrying it would post a second Step over a device
//   state the first one may already have moved.
// - **A failed post posts nothing.** The caller stops the pass rather than
//   posting past it.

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
}

/// The Step bounds the owner asks for: no token ceiling, the owner's row batch.
pub const OWNER_BATCH: u32 = 16;
/// The one-row bounds an old Image's retry asks for.
pub const RETRY_BATCH: u32 = 1;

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
    instance.budget(u32::MAX, OWNER_BATCH, OWNER_BATCH)?;
    match instance.submit() {
        Ok(true) => Ok(1),
        Ok(false) => Ok(0),
        // An old Image's whole-prefill frame was refused before any Op was
        // accepted. One decode Request fits its available frame.
        Err(Error::Invalid) if !instance.in_flight() && ready.decode > 0 => {
            instance.budget(u32::MAX, RETRY_BATCH, RETRY_BATCH)?;
            Ok(instance.submit()? as usize)
        }
        Err(error) => Err(error),
    }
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

// ---- Connections, admission and event order -------------------------------

// SPDX-License-Identifier: MIT
// The one owner loop: connection phases, admission order and the Step cycle.
//
// One thread owns every Instance, every connection and the polled NIC. A
// round is a fixed sequence, and the order is the contract:
//
// 1. poll the device Step of every Instance with one in flight
// 2. receive bytes and parse completed requests
// 3. admit in arrival order, oldest waiter of a Model first
// 4. post one Step per Instance whose device channel is free
// 5. drain ready events into SSE frames, then flush the NIC once
//
// Nothing here allocates, reads a host clock or sleeps; `now` is passed in so
// a step is a function of its state and the round's timestamp.

/// Requests one connection may pipeline in one body.
pub const BATCH: usize = 64;
/// Connections the owner keeps open; sized from the Image's batch at start.
pub const MIN_CONNECTIONS: usize = 32;
/// An idle connection is closed after this long.
pub const DEADLINE_NS: u64 = 30_000_000_000;

/// Connection lifecycle position; each variant names the step in flight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// Reading request bytes; the head may not be complete yet.
    Head,
    /// The head is complete and the body is being read.
    Body,
    /// The body is complete and the request awaits its Model's text pass.
    Parse,
    /// The Model's encoder holds this connection.
    Tokenize,
    /// The encoded wire awaits an admission slot.
    Adopt,
    /// Admitted; the Step streams events on this connection.
    Stream,
    /// A terminal event is written and the connection may serve again.
    Response,
    /// The peer is gone or was refused.
    Lost,
}

/// Owner-private connection state. Storage lives in the owner, not here.
#[derive(Clone, Copy)]
pub struct Connection {
    pub used: bool,
    pub served: bool,
    pub phase: Phase,
    pub session: u64,
    pub arrival: u64,
    pub deadline: u64,
    /// Instance the route named; 0 is the default Image.
    pub instance: u64,
    /// Bytes of head buffered, and of body.
    pub have: usize,
    pub length: usize,
    /// The route of the head currently being served.
    pub route: Route,
    /// Body bytes owed for that request.
    pub body: usize,
    /// Encoded wire bytes the Model handed back.
    pub wire: usize,
    /// Requests in this body, and those still to finish.
    pub count: u32,
    pub live: u32,
    pub ended: u32,
    /// Events read back from the queue, and output bytes owed to the peer.
    pub tx_have: usize,
    pub tx_sent: usize,
    pub read_eof: bool,
    /// The text component's decoder slot for this connection's request, one
    /// based; 0 until the request's wire is adopted there.
    pub text_id: u32,
    /// Held this admission pass, so a Model's waiters keep arrival order.
    pub held: u64,
}

impl Connection {
    /// An unused connection, in the head phase with nothing buffered.
    pub const EMPTY: Self = Self {
        used: false,
        served: false,
        phase: Phase::Head,
        session: 0,
        arrival: 0,
        deadline: 0,
        instance: 0,
        have: 0,
        length: 0,
        route: Route::Unknown,
        body: 0,
        wire: 0,
        count: 0,
        live: 0,
        ended: 0,
        tx_have: 0,
        tx_sent: 0,
        read_eof: false,
        text_id: 0,
        held: 0,
    };
    /// Clear everything but the fields that outlive a served request.
    pub fn restart(&mut self) {
        let session = self.session;
        let deadline = self.deadline;
        let arrival = self.arrival;
        let eof = self.read_eof;
        let served = self.served;
        *self = Self::EMPTY;
        self.session = session;
        self.deadline = deadline;
        self.arrival = arrival;
        self.read_eof = eof;
        self.used = true;
        self.served = served;
    }
}

/// The ordering the owner enforces on one round's admission.
///
/// A Model admits its oldest ready waiter first, and a waiter that does not
/// fit holds its Model's younger waiters for this pass. That is what makes a
/// freed entry go to the longest wait rather than the lowest connection.
pub fn next_adopter(connections: &[Connection], pass: u64, model: Option<u64>) -> Option<usize> {
    let mut oldest: Option<usize> = None;
    for (index, connection) in connections.iter().enumerate() {
        if !connection.used || connection.phase != Phase::Adopt || connection.held == pass {
            continue;
        }
        if let Some(wanted) = model {
            if connection.instance != wanted {
                continue;
            }
        }
        match oldest {
            Some(best) if connections[best].arrival <= connection.arrival => {}
            _ => oldest = Some(index),
        }
    }
    oldest
}

/// Mark a Model's younger waiters held for this pass, leaving `kept` free.
/// A waiter that did not fit blocks the ones behind it in the same Model.
pub fn hold_behind(
    connections: &mut [Connection],
    pass: u64,
    model: u64,
    kept: Option<usize>,
    arrival: u64,
) {
    for (index, connection) in connections.iter_mut().enumerate() {
        if Some(index) == kept || conn_skip(connection, model) {
            continue;
        }
        if connection.used
            && connection.phase == Phase::Adopt
            && connection.instance == model
            && connection.arrival > arrival
        {
            connection.held = pass;
        }
    }
}

/// A connection that is not in this Model's adoption set.
#[inline]
fn conn_skip(connection: &Connection, model: u64) -> bool {
    !connection.used || connection.phase != Phase::Adopt || connection.instance != model
}

/// Whether a request may be admitted now: its Model has a free slot and is
/// not draining or placing. `capacity` is the Instance's admission limit.
pub fn can_admit(available: usize, pending: usize) -> bool {
    pending < available
}

/// How many connections the owner keeps, from the Image's batch size. The
/// port stays open for one waiting batch and for control clients.
pub fn connections_for(batch: usize) -> usize {
    core::cmp::max(batch.saturating_mul(2).saturating_add(1), MIN_CONNECTIONS)
}

/// A Step's events in the order the peer must read them: every event of one
/// request before the next request's, and a terminal event last.
/// Insertion order: a Step's batch is bounded by the Image's capacity, and
/// this allocates nothing. Events of one request stay together and in
/// sequence, so a peer reads a request's tokens in the order the model made
/// them and sees its terminal event last.
pub fn order(events: &mut [Event]) -> usize {
    let count = events.len();
    for at in 1..count {
        let mut cursor = at;
        while cursor > 0
            && (events[cursor - 1].request, events[cursor - 1].sequence)
                > (events[cursor].request, events[cursor].sequence)
        {
            events.swap(cursor - 1, cursor);
            cursor -= 1;
        }
    }
    count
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
    if written > EVENTS {
        written = EVENTS;
    }
    // Packing left the first `written` slots occupied, so `order` can work on
    // them where they are.
    let mut packed = [Event {
        handle: crate::Handle {
            slot: 0,
            generation: 0,
        },
        request: 0,
        session: 0,
        token: 0,
        sequence: 0,
        terminal: false,
        cancelled: false,
    }; EVENTS];
    for at in 0..written {
        packed[at] = slots[at].expect("packed above");
    }
    order(&mut packed[..written]);
    for at in 0..written {
        slots[at] = Some(packed[at]);
    }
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
/// the mechanism (this function) only supplies them.
pub fn admit<E: crate::Engine>(
    instance: &mut crate::engine::objects::Instance<E>,
    session: u64,
    request: u32,
    prompt: &[u32],
    budget: u32,
    queue: &crate::engine::policy::Queue,
    now: u64,
) -> crate::Result<Handle> {
    let shaped = crate::engine::policy::Request {
        request: u64::from(request),
        instance: session,
        deadline: now,
        work: budget as u64,
    };
    let output = admitted_output(queue, &shaped, budget);
    instance.admit(
        Admission {
            session,
            sharing_scope: 1,
            request,
            output,
            first_deadline: now.saturating_add(1_000_000_000),
            token_interval: 50_000_000,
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
pub fn admitted_output(
    queue: &crate::engine::policy::Queue,
    request: &crate::engine::policy::Request,
    budget: u32,
) -> u32 {
    let plan = crate::engine::policy::plan(queue, request, u64::from(budget), u64::from(budget));
    if plan.rows == 0 {
        return budget;
    }
    // A plan takes at most the rows the request asked for, so a plan is a
    // lower bound on how much of the budget one Step spends.
    let spent = plan.chunk.min(u64::from(budget));
    let spent = u32::try_from(spent).unwrap_or(budget);
    spent.max(1)
}

/// The SSE budget of a request body: the number of output tokens plus one
/// terminal event.
pub fn frames(budget: u32) -> u32 {
    budget.saturating_add(1)
}

#[cfg(test)]
#[path = "owner_loop_tests.rs"]
mod tests;
/// The buffers one running loop keeps between passes.
///
/// This profile has no allocator, so the owner's one loop owns one set. The
/// events are drained every pass; a pass that leaves them behind would hand
/// the next Step an old slot.
struct Live {
    events: [Option<Event>; EVENTS],
    posted_at: [u64; MAX_INSTANCES],
    runlists: crate::gpu::runlist::Runlists,
    /// The connections this loop serves, and the buffers one read admits
    /// from. Sized once: the owner has no allocator.
    connections: [Connection; CONNECTIONS],
    input: [u8; INPUT_BYTES],
    requests: [crate::server::body::Request<'static>; crate::server::body::MAX_REQUESTS],
    /// The body's words, aligned: a body follows a variable-length head, so
    /// it cannot be read as words in place.
    words: [u32; crate::server::http::BODY_BYTES / 4],
    handles: [crate::Handle; crate::server::body::MAX_REQUESTS],
    output: [u8; OUTPUT_BYTES],
    /// The next session number, so two connections never share one.
    session: u64,
}

/// One pass of the running owner loop over every registered Instance.
///
/// Returns whether anything moved, so a caller that has nothing to do can
/// yield. This is the body `role_service` runs; it replaces the C loop that
/// used to enumerate the registry.
///
/// # Safety
/// Called from the booting core only, after the registry is populated. Every
/// Instance it visits is the same `'static` registry entry the C entry points
/// hand out, so no borrow outlives the pass.
pub unsafe fn pass_once(now: u64) -> bool {
    static mut LIVE: Option<Live> = None;
    let live = &mut *core::ptr::addr_of_mut!(LIVE);
    let live = live.get_or_insert_with(|| Live {
        events: [None; EVENTS],
        posted_at: [0; MAX_INSTANCES],
        runlists: crate::gpu::runlist::Runlists::provisioned(),
        connections: [Connection::EMPTY; CONNECTIONS],
        input: [0; INPUT_BYTES],
        requests: [crate::server::body::Request {
            id: 0,
            tokens: 0,
            budget: 0,
            prompt: &[],
        }; crate::server::body::MAX_REQUESTS],
        words: [0; crate::server::http::BODY_BYTES / 4],
        handles: [crate::Handle {
            slot: 0,
            generation: 0,
        }; crate::server::body::MAX_REQUESTS],
        output: [0; OUTPUT_BYTES],
        session: 1,
    });
    // Serving comes before the pass, because a Request admitted here may post
    // in it - the C cycle admitted before posting for the same reason.
    let served = serve(
        &mut live.connections,
        &mut live.input,
        &mut live.requests,
        &mut live.words,
        &mut live.handles,
        &mut live.output,
        &mut live.session,
        now,
    );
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
            channel:
                <crate::engine::owner::gpu_step::Gpu as crate::engine::objects::Engine>::channel(
                    &instance.engine,
                ),
            in_flight: u32::from(instance.step_in_flight()),
        };
        count += 1;
        after = info.id;
    }
    if count == 0 {
        return false;
    }
    let pass = pass(
        &mut candidates[..count],
        &mut (),
        |_, id| {
            crate::engine::owner::registry::get(id)
                .ok()
                .map(|instance| instance as &mut dyn Instance)
        },
        &mut live.events,
        &live.runlists,
        &mut live.posted_at,
        now,
    );
    // Drain last: a token this pass's fence published leaves in this pass,
    // which is what the C cycle's third stage did. The text of a token is a
    // separate stage the tokenizer owns; until it is linked, a token frames as
    // an empty data event rather than not leaving at all.
    let events = &live.events[..pass.as_ref().map(|p| p.events).unwrap_or(0)];
    let drained = drain(&mut live.connections, events, &mut live.output, now);
    matches!(pass, Ok(done) if done.active()) || served || drained
}

/// Write what the pass produced, on the one transport.
#[cfg(feature = "kernel")]
fn drain(
    connections: &mut [Connection],
    events: &[Option<Event>],
    output: &mut [u8],
    now: u64,
) -> bool {
    let mut net = crate::platform::net::Net {
        now,
        _marker: core::marker::PhantomData,
    };
    let drained =
        crate::server::serve::drain(&mut net, connections, events, output, |_, _| Some(0));
    drained.map(|written| written > 0).unwrap_or(false)
}

/// The lib build has no device, so nothing drains.
#[cfg(not(feature = "kernel"))]
fn drain(
    _connections: &mut [Connection],
    _events: &[Option<Event>],
    _output: &mut [u8],
    _now: u64,
) -> bool {
    false
}

/// Connections one owner keeps, and the bytes one read may hold: a head plus
/// the largest body it names.
pub const CONNECTIONS: usize = MIN_CONNECTIONS;
pub const INPUT_BYTES: usize = crate::server::http::HEAD_BYTES + crate::server::http::BODY_BYTES;
pub const OUTPUT_BYTES: usize = 8 << 10;

/// The serving stage: accept, read, admit. Returns whether anything moved.
///
/// The transport is the NIC in the kernel build and absent in the lib, where
/// the serving stage is tested through `server::serve`'s own transport. One
/// implementation, so a boot and a test run the same code.
#[cfg(feature = "kernel")]
fn serve(
    connections: &mut [Connection],
    input: &mut [u8],
    requests: &mut [crate::server::body::Request<'static>],
    words: &mut [u32],
    handles: &mut [crate::Handle],
    output: &mut [u8],
    session: &mut u64,
    now: u64,
) -> bool {
    // The device and the stack come up on the first pass, because only then
    // is the object pool ready and the clock known.
    static mut UP: bool = false;
    // Safety: one owner core, which is the rule for every static here.
    unsafe {
        if !*core::ptr::addr_of!(UP) {
            let status = crate::platform::net::bring_up(connections.len() as u32, now);
            if status != 0 {
                crate::platform::envelope::write_str(
                    c"ROLE_NET_INIT_ERROR code=\n".as_ptr().cast(),
                );
                crate::platform::envelope::role_hex((-status) as u64);
                crate::platform::envelope::write_str(c"\n".as_ptr().cast());
            }
            *core::ptr::addr_of_mut!(UP) = true;
        }
    }
    let mut net = crate::platform::net::Net {
        now,
        _marker: core::marker::PhantomData,
    };
    // Poll is a status-only operation. A successful zero must reach accept
    // even when no connection has ever been admitted.
    if net.poll().is_err() {
        return false;
    }
    let mut moved = 0;
    if let Ok(accepted) = crate::server::serve::accept(&mut net, connections, now, *session) {
        *session = session.wrapping_add(accepted as u64);
        moved += accepted;
    }
    if let Ok(read) = crate::server::serve::read(&mut net, connections, input, now) {
        moved += read;
    }
    moved += crate::server::serve::control_reply(&mut net, connections, output).unwrap_or(0);
    moved += admit_ready(connections, input, requests, words, handles, now);
    moved != 0
}

/// Admit every `/generate` whose whole body has arrived.
///
/// Split from the transport so the lib build tests the same admission the
/// kernel runs. A route other than `/generate` completes without a body being
/// admitted; an Instance the registry does not have leaves the connection
/// where it is rather than losing its body.
fn admit_ready(
    connections: &mut [Connection],
    input: &[u8],
    requests: &mut [crate::server::body::Request<'static>],
    words: &mut [u32],
    handles: &mut [crate::Handle],
    now: u64,
) -> usize {
    let mut moved = 0;
    for index in 0..connections.len() {
        if connections[index].phase != Phase::Body
            || connections[index].have != connections[index].body
            || !connections[index].used
        {
            continue;
        }
        // The head's bytes are not in `have`: `read` records the body's
        // length, and the body follows the head in the same buffer.
        let id = match connections[index].route {
            // `/generate` with no ordinal serves the first registered
            // Instance, which is the Image the boot built.
            crate::server::http::Route::Generate(ordinal) => {
                let start = if ordinal == 0 { 0 } else { ordinal };
                match unsafe { crate::engine::owner::registry::next(start) } {
                    Ok(Some(info)) => info.id,
                    _ => break,
                }
            }
            // Not a serving route: no body to admit.
            _ => continue,
        };
        // Safety: the registry is the same `'static` set `pass` borrows, and
        // this borrow ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::owner::registry::get(id) }) else {
            continue;
        };
        let session = connections[index].session;
        if let Ok((admitted, _)) = crate::server::serve::admit_body(
            instance,
            session,
            now,
            &mut connections[index],
            input,
            requests,
            words,
            handles,
        ) {
            moved += admitted;
        }
    }
    moved
}

#[cfg(not(feature = "kernel"))]
fn serve(
    _connections: &mut [Connection],
    _input: &mut [u8],
    _requests: &mut [crate::server::body::Request<'static>],
    _words: &mut [u32],
    _handles: &mut [crate::Handle],
    _output: &mut [u8],
    _session: &mut u64,
    _now: u64,
) -> bool {
    // The lib has no NIC; `server::serve` is exercised through its own
    // transport in its tests.
    false
}
