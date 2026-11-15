// SPDX-License-Identifier: MIT
//! The owner's whole loop: for every Instance, poll what fenced, post what may.
//!
//! `drive.rs` decides which Instance may take a Step and `turn.rs` runs one
//! Instance's turn; this is the composition the C loop's `poll_step` /
//! `post_step` pair performed, over every Instance rather than one.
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

use crate::engine::drive::{poll_set, post, Candidate};
use crate::engine::policy::Observation;
use crate::engine::turn::{self, Instance, Turn};
use crate::engine::objects::Event;
use crate::Result;

/// The most Instances one pass visits. The registry's own limit is smaller;
/// a pass that meets more reports the rest as overflow rather than truncating
/// silently.
pub const MAX_INSTANCES: usize = 64;

/// The Event storage one loop uses, sized to the owner's row batch.
pub const EVENTS: usize = 2 * turn::OWNER_BATCH as usize;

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
        let turn = turn::turn(instance, &mut events[room..], now)?;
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
    crate::engine::sched::order_events(&mut events[..pass.events]);
    let mut cursor = 0;
    // The post's own device work belongs to each Instance's turn; this counts
    // what the channel rule would let start, which is what the caller reports.
    //
    // Priority is `runlists`: a channel the owner has given a runlist posts
    // before one it has not, and a higher runlist before a lower. With an
    // empty set every candidate is unranked, which is the plain rotation.
    pass.dispatchable = crate::engine::drive::post_ranked(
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
        let at = (0..crate::gpu::runlist::Runlists::MAX)
            .find(|at| runlists.get(*at).map(|held| held.engine == list.engine
                && held.priority == list.priority).unwrap_or(false));
        at.map(|at| candidates.iter().any(|c| c.in_flight > 0 && c.channel == at as i32))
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
    connections: [crate::engine::sched::Connection; CONNECTIONS],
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
        connections: [crate::engine::sched::Connection::EMPTY; CONNECTIONS],
        input: [0; INPUT_BYTES],
        requests: [crate::server::body::Request { id: 0, tokens: 0, budget: 0, prompt: &[] };
            crate::server::body::MAX_REQUESTS],
        words: [0; crate::server::http::BODY_BYTES / 4],
        handles: [crate::Handle { slot: 0, generation: 0 }; crate::server::body::MAX_REQUESTS],
        output: [0; OUTPUT_BYTES],
        session: 1,
    });
    // Serving comes before the pass, because a Request admitted here may post
    // in it - the C cycle admitted before posting for the same reason.
    let served = serve(&mut live.connections, &mut live.input, &mut live.requests,
        &mut live.words, &mut live.handles, &mut live.output, &mut live.session, now);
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
            channel: <crate::engine::owner::gpu_step::Gpu as crate::engine::objects::Engine>::channel(&instance.engine),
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
        |_, id| crate::engine::owner::registry::get(id)
            .ok()
            .map(|instance| instance as &mut dyn Instance),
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
    connections: &mut [crate::engine::sched::Connection],
    events: &[Option<Event>],
    output: &mut [u8],
    now: u64,
) -> bool {
    let mut net = crate::platform::net::Net { now, _marker: core::marker::PhantomData };
    let drained = crate::server::serve::drain(
        &mut net,
        connections,
        events,
        output,
        |_, _| Some(0),
    );
    drained.map(|written| written > 0).unwrap_or(false)
}

/// The lib build has no device, so nothing drains.
#[cfg(not(feature = "kernel"))]
fn drain(
    _connections: &mut [crate::engine::sched::Connection],
    _events: &[Option<Event>],
    _output: &mut [u8],
    _now: u64,
) -> bool {
    false
}

/// Connections one owner keeps, and the bytes one read may hold: a head plus
/// the largest body it names.
pub const CONNECTIONS: usize = crate::engine::sched::MIN_CONNECTIONS;
pub const INPUT_BYTES: usize = crate::server::http::HEAD_BYTES + crate::server::http::BODY_BYTES;
pub const OUTPUT_BYTES: usize = 8 << 10;

/// The serving stage: accept, read, admit. Returns whether anything moved.
///
/// The transport is the NIC in the kernel build and absent in the lib, where
/// the serving stage is tested through `server::serve`'s own transport. One
/// implementation, so a boot and a test run the same code.
#[cfg(feature = "kernel")]
fn serve(
    connections: &mut [crate::engine::sched::Connection],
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
                crate::platform::envelope::write_str(c"ROLE_NET_INIT_ERROR code=\n".as_ptr().cast());
                crate::platform::envelope::role_hex((-status) as u64);
                crate::platform::envelope::write_str(c"\n".as_ptr().cast());
            }
            *core::ptr::addr_of_mut!(UP) = true;
        }
    }
    let mut net = crate::platform::net::Net { now, _marker: core::marker::PhantomData };
    if !matches!(net.poll(), Ok(true)) && connections.iter().all(|c| !c.used) {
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
    moved += admit_ready(connections, input, requests, words, handles, now);
    let _ = output;
    moved != 0
}

/// Admit every `/generate` whose whole body has arrived.
///
/// Split from the transport so the lib build tests the same admission the
/// kernel runs. A route other than `/generate` completes without a body being
/// admitted; an Instance the registry does not have leaves the connection
/// where it is rather than losing its body.
fn admit_ready(
    connections: &mut [crate::engine::sched::Connection],
    input: &[u8],
    requests: &mut [crate::server::body::Request<'static>],
    words: &mut [u32],
    handles: &mut [crate::Handle],
    now: u64,
) -> usize {
    let mut moved = 0;
    for index in 0..connections.len() {
        if connections[index].phase != crate::engine::sched::Phase::Body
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
            instance, session, now, &mut connections[index], input, requests, words, handles,
        ) {
            moved += admitted;
        }
    }
    moved
}

#[cfg(not(feature = "kernel"))]
fn serve(
    _connections: &mut [crate::engine::sched::Connection],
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
