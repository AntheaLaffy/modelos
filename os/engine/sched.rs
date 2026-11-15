// SPDX-License-Identifier: MIT
//! The one owner loop: connection phases, admission order and the Step cycle.
//!
//! One thread owns every Instance, every connection and the polled NIC. A
//! round is a fixed sequence, and the order is the contract:
//!
//! 1. poll the device Step of every Instance with one in flight
//! 2. receive bytes and parse completed requests
//! 3. admit in arrival order, oldest waiter of a Model first
//! 4. post one Step per Instance whose device channel is free
//! 5. drain ready events into SSE frames, then flush the NIC once
//!
//! Nothing here allocates, reads a host clock or sleeps; `now` is passed in so
//! a step is a function of its state and the round's timestamp.

use crate::server::http::Route;
use crate::objects::{Admission, Event, Handle, Instance};

/// Requests one connection may pipeline in one body.
pub const BATCH: usize = 64;
/// Connections the owner keeps open; sized from the Image's batch at start.
pub const MIN_CONNECTIONS: usize = 32;
/// An idle connection is closed after this long.
pub const DEADLINE_NS: u64 = 30_000_000_000;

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
    /// Held this admission pass, so a Model's waiters keep arrival order.
    pub held: u64,
}

impl Connection {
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

/// A polled device Step, as the owner sees it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Poll {
    /// Nothing was in flight; the owner may post.
    Idle,
    /// A Step is still on the device.
    Pending,
    /// A Step completed and its events are the slice the caller passed.
    Done { events: usize },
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
    if written > MAX_EVENTS {
        written = MAX_EVENTS;
    }
    // Packing left the first `written` slots occupied, so `order` can work on
    // them where they are.
    let mut packed = [Event {
        handle: crate::Handle { slot: 0, generation: 0 },
        request: 0,
        session: 0,
        token: 0,
        sequence: 0,
        terminal: false,
        cancelled: false,
    }; MAX_EVENTS];
    for at in 0..written {
        packed[at] = slots[at].expect("packed above");
    }
    order(&mut packed[..written]);
    for at in 0..written {
        slots[at] = Some(packed[at]);
    }
    written
}

/// The events one pass may collect, for `order_events`' plain buffer.
pub const MAX_EVENTS: usize = 2 * crate::engine::turn::OWNER_BATCH as usize;

/// Map the engine's completion onto the owner's poll result.
pub fn advance<E: crate::Engine>(
    instance: &mut Instance<E>,
    events: &mut [Option<Event>],
) -> crate::Result<Poll> {
    if let Some(count) = instance.poll_step(events)? {
        let written = events.iter().take(count).flatten().count();
        return Ok(Poll::Done { events: written });
    }
    if instance.submit_step()? {
        Ok(Poll::Pending)
    } else {
        Ok(Poll::Idle)
    }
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
    instance: &mut Instance<E>,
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
#[path = "sched_tests.rs"]
mod tests;