// SPDX-License-Identifier: MIT
//! The owner loop's serving stage: accept, read, admit, then frame what a
//! pass produced. It lives with the server it drives, not with the engine,
//! so the engine owns the work and this owns the wire.
//!
//! The transport is the NIC in the kernel build and absent in the lib, where
//! `server::serve` is tested through its own transport. One implementation,
//! so a boot and a test run the same code.
use crate::server::http::Route;
use alloc::{vec, vec::Vec};

/// Write what the pass produced, on the one transport.
///
/// The lib build and a kernel-feature test build have no device, so nothing
/// drains there. That arm is inside this one function rather than a second
/// `drain` beside it: two definitions of the same signature is a place for
/// one to drift from the other, and `pass_once` must link in both builds.
pub fn drain(
    connections: &mut [Connection],
    unsent: &mut [Vec<u8>],
    events: &[Option<crate::Event>],
    output: &mut Vec<u8>,
    now: u64,
) -> bool {
    #[cfg(all(feature = "kernel", not(test)))]
    {
        let mut net = crate::net::Net {
            now,
            _marker: core::marker::PhantomData,
        };
        // The kernel build frames text in `serve::drain` from the bound text
        // component; this closure is only reached when that yields nothing,
        // and `None` then means "no event", not "an event with no text".
        crate::server::serve::drain(
            &mut net,
            connections,
            unsent,
            events,
            output,
            |_, _| None,
            |instance, event| unsafe {
                // Cancellation's owner acknowledgement already releases it;
                // successful publication only moved Completing to Done.
                if event.cancelled {
                    Ok(())
                } else {
                    crate::engine::ack_for(instance, event.session, event.handle, now)
                }
            },
        )
        .map(|written| written > 0)
        .unwrap_or(false)
    }
    #[cfg(not(all(feature = "kernel", not(test))))]
    {
        let _ = (connections, unsent, events, output, now);
        false
    }
}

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

/// One immutable management response, independent of later owner progress.
#[derive(Clone, Copy)]
pub struct ControlReply {
    pub accepted: bool,
    pub instance: u64,
    pub state: u64,
    pub live: u64,
    pub error: u32,
}
/// What a `control/policy` answer carries: the policy the Instance now runs
/// and the placement table it writes for the mechanism. A scene writes this
/// straight into `policy.json`, so it is the run's own record, not a
/// restatement of the request.
/// What a `policy-object` answer carries: the Instance the object was
/// attached to, its size and ABI version, and the placement table the
/// mechanism reads after the attachment's first round.
#[derive(Clone, Copy, Debug)]
pub struct AttachedPolicy {
    pub instance: u64,
    pub bytes: u64,
    pub version: u32,
    pub placement: crate::engine::policy::Placement,
}
#[derive(Clone, Copy, Debug)]
pub struct PolicyReply {
    pub instance: u64,
    pub policy: crate::engine::Policy,
    pub placement: crate::engine::policy::Placement,
    /// Whether the selector took effect, and why not when it did not.
    pub accepted: bool,
    pub error: u32,
}
/// Desired class and actual queue are separate frozen facts on the wire.
#[derive(Clone, Copy, Debug)]
pub struct ClassReply {
    pub instance: u64,
    pub class: Option<crate::engine::policy::schedule::Class>,
    pub vram_share: Option<u64>,
    pub channel: i32,
    pub accepted: bool,
    pub error: u32,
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
    /// The request's own deadline on the owner clock, from its
    /// `X-Deadline-Ms` (`request_deadline`); 0 when it carries none.
    /// `deadline` above is when an idle connection closes.
    pub request_deadline: u64,
    /// The request's own token interval in ns, from its
    /// `X-Token-Interval-Ms` (`token_interval`); 0 when it carries none.
    pub token_interval: u64,
    /// Instance the route named; 0 is the default Image.
    pub instance: u64,
    /// The SSE head for THIS request has been written. `served` outlives a
    /// request (it marks a keep-alive socket), so the head needs its own bit:
    /// otherwise the second request on a reused connection would stream its
    /// frames with no response head.
    pub head_sent: bool,
    /// Bytes of head buffered, and of body.
    pub have: usize,
    pub length: usize,
    /// The route of the head currently being served.
    pub route: Route,
    /// A lifecycle verb that named its Instance by model name rather than by
    /// number (`/modelos/control/park/<name>`), which the scene writes. The
    /// registry is not readable while a head is parsed, so the name is kept
    /// here and resolved when the reply is written.
    pub named: usize,
    pub name: [u8; NAMED_BYTES],
    /// Body bytes owed for that request.
    pub body: usize,
    /// Encoded wire bytes the Model handed back.
    pub wire: usize,
    /// Prompt plus output reservation in this retained encoded body.
    pub state_tokens: u32,
    /// Requests in this body, and those still to finish.
    pub count: u32,
    pub live: u32,
    /// Prefix of this body already admitted; a refused suffix retains its wire.
    pub admitted_rows: u32,
    pub ended: u32,
    /// Events read back from the queue, and output bytes owed to the peer.
    pub tx_have: usize,
    pub tx_sent: usize,
    pub read_eof: bool,
    /// The peer finished or reset this connection while it streamed:
    /// nothing more is written to it, and `cancelled` once its Requests
    /// were asked to stop (`serve::cancel_gone`).
    pub gone: bool,
    pub cancelled: bool,
    /// Nonzero while this JSON body owns text decoders. Each Event.request
    /// names its own row decoder; this first ID is only the adoption marker.
    pub text_id: u32,
    /// Held this admission pass, so a Model's waiters keep arrival order.
    pub held: u64,
    /// Frozen management reply across partial transport writes.
    pub control_reply: Option<ControlReply>,
    /// Immutable per-response snapshot; partial writes cannot post twice or
    /// change the length when the activation advances on a later pass.
    pub activation_reply: Option<crate::Result<crate::engine::LoadOperation>>,
    /// The policy reply, frozen when the route answered. It carries the name
    /// and the table a scene records, which `ControlReply` does not, and it is
    /// a copy so a later pass cannot change a body already on the wire.
    pub policy_reply: Option<PolicyReply>,
    pub class_reply: Option<ClassReply>,
    /// The answer to a policy object's attachment (`policy-object`): the
    /// Instance, the object's bytes and ABI version, and the table its
    /// mechanism reads afterwards. Frozen for the same reason.
    pub attach_reply: Option<crate::Result<AttachedPolicy>>,
    /// Terminal publication awaiting transport flush and the separate Request release.
    pub retiring: Option<crate::Event>,
    pub retiring_more: [Option<crate::Event>; crate::server::body::MAX_REQUESTS - 1],
    /// Rows already framed, including those awaiting acknowledgement.
    pub framed_rows: [Option<crate::Handle>; crate::server::body::MAX_REQUESTS],
    /// The last admission refusal on this connection, so the diagnosis is
    /// printed once its cause changes rather than every pass.
    pub refused: u32,
    /// This request was reported late (`policy::admission::Row::late`),
    /// so the report is printed once per request.
    pub late: bool,
    /// Why its Instance refused this request for good: it is answered with
    /// an explicit error (`serve::refusal_reply`) and never admitted.
    pub refusal: Option<Refusal>,
}

/// Why a waiting `/generate` is answered with an explicit error instead of
/// waiting (`serve::refusal_reply`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// No reclaimable memory could back the KV growth it waits for
    /// (`end_refused`): 507 Insufficient Storage.
    KvState { instance: u64, tokens: u32 },
    /// Its own prompt and output take more tokens than the most its
    /// Instance can hold (`Instance::state_ceiling`): 400, context exceeded.
    Context {
        instance: u64,
        tokens: u64,
        ceiling: u64,
    },
    /// Its Instance refused it for good for another reason
    /// (`Error::Invalid`): 400.
    Invalid { instance: u64 },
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
        request_deadline: 0,
        token_interval: 0,
        instance: 0,
        head_sent: false,
        have: 0,
        length: 0,
        route: Route::Unknown,
        named: 0,
        name: [0; NAMED_BYTES],
        body: 0,
        wire: 0,
        state_tokens: 0,
        count: 0,
        live: 0,
        admitted_rows: 0,
        ended: 0,
        tx_have: 0,
        tx_sent: 0,
        read_eof: false,
        gone: false,
        cancelled: false,
        text_id: 0,
        held: 0,
        control_reply: None,
        policy_reply: None,
        class_reply: None,
        attach_reply: None,
        activation_reply: None,
        retiring: None,
        retiring_more: [None; crate::server::body::MAX_REQUESTS - 1],
        framed_rows: [None; crate::server::body::MAX_REQUESTS],
        refused: 0,
        late: false,
        refusal: None,
    };
    pub fn has_retiring(&self) -> bool {
        self.retiring.is_some() || self.retiring_more.iter().any(Option::is_some)
    }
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

/// The longest model name a control path may carry. The catalogue's longest is
/// 27 bytes; the registry's field is 256.
pub const NAMED_BYTES: usize = 64;
/// Requests one connection may pipeline in one body.
pub const BATCH: usize = 64;
/// Connections the owner keeps open; sized from the Image's batch at start.
pub const MIN_CONNECTIONS: usize = 32;
/// The most connections the owner grows to under open-loop pressure.
/// Empty slots reserve table entries only, without input payload storage.
pub const MAX_CONNECTIONS: usize = 1024;
/// An idle connection is closed after this long.
pub const DEADLINE_NS: u64 = 30_000_000_000;

/// The deadline a request's head carries, on the owner clock: `now` plus
/// its `X-Deadline-Ms` (`http::deadline_ms`), or 0 when it carries none.
pub fn request_deadline(head: &[u8], now: u64) -> u64 {
    crate::server::http::deadline_ms(head).map_or(0, |ms| {
        now.saturating_add(ms.saturating_mul(1_000_000)).max(1)
    })
}

/// The token interval a request's head carries, in ns: its
/// `X-Token-Interval-Ms` (`http::token_interval_ms`), or 0 when it carries
/// none or names 0.
pub fn token_interval(head: &[u8]) -> u64 {
    crate::server::http::token_interval_ms(head).map_or(0, |ms| ms.saturating_mul(1_000_000))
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

/// The SSE budget of a request body: the number of output tokens plus one
/// terminal event.
pub fn frames(budget: u32) -> u32 {
    budget.saturating_add(1)
}

/// The buffers the serving stage keeps between passes.
///
/// The role's original allocator retains only each socket's in-flight input.
/// Serving and
/// the engine each keep their own: the server's are the wire's, and
/// `owner_loop::Live` holds what a pass advances.
pub struct Live {
    pub engine: crate::engine::OwnerLive,
    /// The connections this stage serves, and the buffers one read admits
    /// from. Growth retains existing sessions and partial input.
    connections: Vec<Connection>,
    input: Vec<Vec<u8>>,
    requests: [crate::server::body::Request<'static>; crate::server::body::MAX_REQUESTS],
    /// The body's words, aligned: a body follows a variable-length head, so
    /// it cannot be read as words in place.
    words: Vec<u32>,
    handles: [crate::Handle; crate::server::body::MAX_REQUESTS],
    output: Vec<u8>,
    /// Per connection, the framed bytes its transport has not taken yet
    /// (`serve::drain`); they leave before any later frame.
    unsent: Vec<Vec<u8>>,
    /// The next session number, so two connections never share one.
    session: u64,
    last_engine_error: Option<crate::Error>,
}

impl Live {
    /// Bootstrap the sole serving tables. In the role, all allocations use
    /// the existing allocator backed by original ObjectMemory/pinned regions.
    pub fn new() -> Self {
        Self {
            engine: crate::engine::OwnerLive::new(),
            connections: vec![Connection::EMPTY; MIN_CONNECTIONS],
            input: vec![Vec::new(); MIN_CONNECTIONS],
            requests: [crate::server::body::Request {
                id: 0,
                tokens: 0,
                budget: 0,
                prompt: &[],
            }; crate::server::body::MAX_REQUESTS],
            words: vec![0; crate::server::http::BODY_BYTES / 4],
            handles: [crate::Handle {
                slot: 0,
                generation: 0,
            }; crate::server::body::MAX_REQUESTS],
            output: vec![0; OUTPUT_BYTES],
            unsent: vec![Vec::new(); MIN_CONNECTIONS],
            session: 1,
            last_engine_error: None,
        }
    }
    /// Reserve the connection tables before changing logical sizes. The callback
    /// grows decoder credits and then the same NIC stack; failure leaves
    /// every existing connection, in-flight input and publication available.
    pub fn grow(
        &mut self,
        required: Capacity,
        grow_text: impl FnOnce(usize) -> crate::Result<()>,
        grow_net: impl FnOnce(usize) -> crate::Result<()>,
    ) -> crate::Result<bool> {
        let connections = required.connections.max(self.connections.len());
        let events = required.events.max(self.engine.events.len());
        if connections == self.connections.len() && events == self.engine.events.len() {
            return Ok(false);
        }
        self.connections
            .try_reserve_exact(connections - self.connections.len())
            .map_err(|_| crate::Error::Capacity)?;
        self.input
            .try_reserve_exact(connections - self.input.len())
            .map_err(|_| crate::Error::Capacity)?;
        self.engine
            .events
            .try_reserve_exact(events - self.engine.events.len())
            .map_err(|_| crate::Error::Capacity)?;
        self.unsent
            .try_reserve_exact(connections - self.unsent.len())
            .map_err(|_| crate::Error::Capacity)?;
        grow_text(connections)?;
        grow_net(connections)?;
        self.connections.resize(connections, Connection::EMPTY);
        self.unsent.resize_with(connections, Vec::new);
        self.input.resize_with(connections, Vec::new);
        self.engine.events.resize(events, None);
        Ok(true)
    }
}

/// One turn of the running loop: accept and admit, let the engine post and
/// poll, then write what the pass published.
///
/// Serving comes before the pass, because a Request admitted here may post in
/// it - the C cycle admitted before posting for the same reason. Draining
/// comes last, so a token this pass's fence published leaves in this pass.
/// Returns whether anything moved, so a caller with nothing to do can yield.
///
/// # Safety
/// Called from the booting core only, after the registry is populated.
pub unsafe fn pass_once(live: &mut Live, now: u64) -> bool {
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_start = crate::platform::envelope::role_now_ns();
    #[cfg(all(feature = "kernel", not(test)))]
    if let Ok(required) = required_capacity() {
        if live
            .grow(required, crate::server::text_binding::reserve, |slots| {
                crate::net::grow(slots)
            })
            .unwrap_or(false)
        {
            #[cfg(target_os = "none")]
            {
                use crate::log::{put, put_hex, ring};
                let mut line = [0u8; 160];
                let mut at = put(&mut line, 0, b"ROLE_SERVICE_CAPACITY connections=");
                at = put_hex(&mut line, at, live.connections.len() as u64);
                at = put(&mut line, at, b" events=");
                at = put_hex(&mut line, at, live.engine.events.len() as u64);
                at = put(&mut line, at, b"; original_allocator_and_tcp_state\n");
                ring::record(&line[..at]);
            }
        }
    }
    // A full table defers the next passive open rather than refusing it, so
    // the arrival survives only as long as its own retransmissions do. The
    // count is taken every pass: a table that had to defer a SYN is grown to
    // the room the deferral asks for, once, and the arrivals already waiting
    // are then accepted on their next retransmission.
    #[cfg(all(feature = "kernel", not(test)))]
    {
        let deferred = crate::net::take_deferred_syns();
        if let Some(want) = Capacity::grown_for(live.connections.len(), deferred) {
            let required = Capacity {
                connections: want,
                events: 0,
            };
            #[cfg(target_os = "none")]
            let before = live.connections.len();
            if live
                .grow(required, crate::server::text_binding::reserve, |slots| {
                    crate::net::grow(slots)
                })
                .unwrap_or(false)
            {
                #[cfg(target_os = "none")]
                {
                    use crate::log::{put, put_hex, ring};
                    let mut line = [0u8; 192];
                    let mut at = put(&mut line, 0, b"ROLE_SERVICE_PRESSURE connections=");
                    at = put_hex(&mut line, at, before as u64);
                    at = put(&mut line, at, b"->");
                    at = put_hex(&mut line, at, live.connections.len() as u64);
                    at = put(&mut line, at, b" deferred=");
                    at = put_hex(&mut line, at, deferred);
                    at = put(&mut line, at, b"; original_allocator_and_tcp_state\n");
                    ring::record(&line[..at]);
                }
            }
        }
    }
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_capacity = crate::platform::envelope::role_now_ns();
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
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_network = crate::platform::envelope::role_now_ns();
    let pass = crate::engine::pass_once(&mut live.engine, now);
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_engine = crate::platform::envelope::role_now_ns();
    // A pass that failed published what it reached before failing, and the
    // drain still runs: a token already pledged leaves rather than waits for
    // the next pass to notice it.
    let events = match &pass {
        Ok(pass) => {
            live.last_engine_error = None;
            live.engine.published(pass)
        }
        Err(error) => {
            if live.last_engine_error != Some(*error) {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                {
                    crate::platform::envelope::write_str(
                        c"ROLE_ENGINE_PASS_ERROR code=".as_ptr().cast(),
                    );
                    crate::platform::envelope::role_hex(*error as u64);
                    crate::platform::envelope::write_str(
                        c"; original_owners_retained\n".as_ptr().cast(),
                    );
                }
                live.last_engine_error = Some(*error);
            }
            // pass clears this buffer before polling; it contains only this
            // pass's fenced publications, even when a later post refused.
            &live.engine.events[..]
        }
    };
    let drained = drain(
        &mut live.connections,
        &mut live.unsent,
        events,
        &mut live.output,
        now,
    );
    release_inputs(&live.connections, &mut live.input);
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    {
        let end = crate::platform::envelope::role_now_ns();
        crate::engine::owner_loop::note_owner_timing(
            true,
            end,
            [
                timing_capacity.saturating_sub(timing_start),
                timing_network.saturating_sub(timing_capacity),
                timing_engine.saturating_sub(timing_network),
                end.saturating_sub(timing_engine),
            ],
        );
    }
    matches!(pass, Ok(done) if done.active()) || served || drained
}

/// Each connection retains the original parser's full head/body capacity.
pub const INPUT_BYTES: usize = crate::server::http::HEAD_BYTES + crate::server::http::BODY_BYTES;
/// Serving storage demand from registered Images, independent of model names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub connections: usize,
    pub events: usize,
}
impl Capacity {
    /// Images contribute their Request batch and publication widths. One
    /// waiting cohort and the control port share the same connection table.
    pub fn from_images(images: impl IntoIterator<Item = (usize, usize)>) -> crate::Result<Self> {
        let (mut requests, mut events) = (0usize, 0usize);
        for (batch, publications) in images {
            requests = requests.checked_add(batch).ok_or(crate::Error::Capacity)?;
            events = events
                .checked_add(publications)
                .ok_or(crate::Error::Capacity)?;
        }
        let connections = requests
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or(crate::Error::Capacity)?;
        Ok(Self {
            connections: connections.max(MIN_CONNECTIONS),
            events: events.max(crate::engine::OWNER_EVENTS),
        })
    }
    /// The table sized to admit what the stack had to defer, or `None` when
    /// the present table already does.
    ///
    /// A deferred SYN is not refused: the peer retransmits it after its own
    /// retransmission timeout, so whether the arrival survives is decided by
    /// the client's patience, not by the server. `2 * batch + 1` slots admit
    /// one running batch and one waiting one, which is every arrival of a
    /// closed cohort and far fewer than an open-loop trace offers at once;
    /// past the table every arrival waits seconds per retry. Growth is by the
    /// whole deferred count and rounded to a power of two, so one step
    /// answers a burst instead of one slot per closing connection.
    pub fn grown_for(current: usize, deferred: u64) -> Option<usize> {
        let deferred = usize::try_from(deferred).ok()?;
        if deferred == 0 {
            return None;
        }
        let want = current.checked_add(deferred)?.next_power_of_two();
        let want = want.min(MAX_CONNECTIONS);
        (want > current).then_some(want)
    }
}
/// Registry-owned Image facts; called only by the serialized serving owner.
#[cfg(all(feature = "kernel", not(test)))]
unsafe fn required_capacity() -> crate::Result<Capacity> {
    let (mut requests, mut events, mut after) = (0usize, 0usize, 0u64);
    while let Some(info) = crate::engine::instance_next(after)? {
        after = info.id;
        if let Ok(instance) = crate::engine::instance_by_id(info.id) {
            requests = requests
                .checked_add(instance.image().bounds().max_batch)
                .ok_or(crate::Error::Capacity)?;
            events = events
                .checked_add(instance.event_capacity())
                .ok_or(crate::Error::Capacity)?;
        }
    }
    Capacity::from_images([(requests, events)])
}
/// Release a completed request's bytes, including its allocation. Partial
/// reads and encoded requests awaiting admission retain their own buffer.
pub fn release_inputs(connections: &[Connection], input: &mut [Vec<u8>]) {
    for (connection, bytes) in connections.iter().zip(input) {
        if !connection.used || connection.have == 0 {
            *bytes = Vec::new();
        }
    }
}

/// What the stage buffers for one connection's frames.
pub const OUTPUT_BYTES: usize = 8 << 10;

/// The serving stage: accept, read, admit. Returns whether anything moved.
///
/// The transport is the NIC in the kernel build and absent in the lib, where
/// the serving stage is tested through `server::serve`'s own transport. One
/// implementation, so a boot and a test run the same code.
#[cfg(all(feature = "kernel", not(test)))]
pub fn serve(
    connections: &mut [Connection],
    input: &mut [Vec<u8>],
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
    // Whether the stack came up, recorded so the readiness line is printed
    // only for a stack that can carry it.
    static mut UP_OK: bool = false;
    // Safety: one owner core, which is the rule for every static here.
    unsafe {
        if !*core::ptr::addr_of!(UP) {
            let status = crate::net::bring_up(connections.len() as u32, now);
            if status != 0 {
                crate::platform::envelope::write_str(
                    c"ROLE_NET_INIT_ERROR code=\n".as_ptr().cast(),
                );
                crate::platform::envelope::role_hex((-status) as u64);
                crate::platform::envelope::write_str(c"\n".as_ptr().cast());
            }
            *core::ptr::addr_of_mut!(UP_OK) = status == 0;
            *core::ptr::addr_of_mut!(UP) = true;
        }
        // The line the harness waits on before it dials, printed once. It
        // says the stack is up and the owner can answer for an Instance: a
        // dialer reads the Instance snapshot first, so a readiness line
        // printed before any Image registered would send it to an empty
        // table (`{"models":[]}`) while the boot was still reading. The C
        // printed it at the same seam, after its default model existed.
        static mut READY: bool = false;
        if *core::ptr::addr_of!(UP_OK) && !*core::ptr::addr_of!(READY) {
            if crate::engine::first_instance().is_some() {
                crate::platform::envelope::write_str(
                    c"SERVE_READY port=8000 owner_http=1 polled_tcp=1 core_lock=0 loopback=0 cpl=0 mm=none text_helper=1\n".as_ptr().cast());
                *core::ptr::addr_of_mut!(READY) = true;
            }
        }
    }
    let mut net = crate::net::Net {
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
    // A client that went away stops its Requests, as vLLM and SGLang abort
    // on a disconnect, so a turn nobody reads frees its slot.
    moved += crate::server::serve::cancel_gone(&mut net, connections, |instance, session| unsafe {
        crate::engine::cancel_session_for(instance, session)
    });
    moved += crate::server::serve::control_reply(&mut net, connections, input, output).unwrap_or(0);
    moved += crate::server::serve::refusal_reply(&mut net, connections, output).unwrap_or(0);
    moved += admit_ready(connections, input, requests, words, handles, now);
    moved += crate::server::serve::retire_connections(
        connections,
        |index, reset| {
            if reset {
                crate::net::abort(index)
            } else {
                crate::net::close(index)
            }
        },
        crate::net::reclaim_idle,
    );
    moved != 0
}

/// Exact once-counted reservation demand of this Instance's waiting wires.
/// Active Requests are charged by Memory already and are excluded here.
pub fn pending_state_tokens(connections: &[Connection], instance: u64) -> u64 {
    connections
        .iter()
        .filter(|c| {
            c.used
                && c.instance == instance
                && ((c.phase == Phase::Adopt && c.live == 0)
                    || (c.phase == Phase::Stream && c.admitted_rows < c.count))
        })
        .map(|c| u64::from(c.state_tokens))
        .sum()
}

/// The largest single reservation demand among the same waiting wires: a
/// KV growth past the Instance's VRAM share is for a request its pool cannot
/// hold, never for the sum (`Resources::growth_may_use_ram`).
pub fn largest_state_tokens(connections: &[Connection], instance: u64) -> u64 {
    connections
        .iter()
        .filter(|c| {
            c.used
                && c.instance == instance
                && ((c.phase == Phase::Adopt && c.live == 0)
                    || (c.phase == Phase::Stream && c.admitted_rows < c.count))
        })
        .map(|c| u64::from(c.state_tokens))
        .max()
        .unwrap_or(0)
}

/// End the largest waiting `/generate` of each Instance whose KV growth
/// nothing reclaimable could back (`Instance::take_state_refusal`, from
/// `Retained::grow_room`): it leaves the Instance's pending demand, so the
/// growth retries for the rest, and `serve::refusal_reply` answers it with
/// an explicit error instead of leaving it to wait forever. Returns how
/// many were ended.
pub fn end_refused(connections: &mut [Connection]) -> usize {
    let waiting = |c: &Connection| {
        c.used
            && c.phase == Phase::Adopt
            && c.live == 0
            && c.state_tokens != 0
            && c.refusal.is_none()
    };
    let mut ended = 0;
    for index in 0..connections.len() {
        if !waiting(&connections[index]) {
            continue;
        }
        let id = connections[index].instance;
        // Safety: the registry is the same `'static` set `pass` borrows, and
        // this borrow ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::instance_by_id(id) }) else {
            continue;
        };
        if !instance.state_refused() {
            continue;
        }
        let largest = (0..connections.len())
            .filter(|&at| waiting(&connections[at]) && connections[at].instance == id)
            .max_by_key(|&at| (connections[at].state_tokens, core::cmp::Reverse(at)));
        let Some(at) = largest else {
            continue;
        };
        let _ = instance.take_state_refusal();
        let c = &mut connections[at];
        c.refusal = Some(Refusal::KvState {
            instance: id,
            tokens: c.state_tokens,
        });
        c.state_tokens = 0;
        ended += 1;
    }
    ended
}

/// Admit every complete `/generate`, including retained encoded waiters.
/// A capacity refusal keeps its disjoint input span until the same owner can
/// reserve backing. Retrying admission sends no HTTP bytes and opens no text ID.
///
/// Split from the transport so the lib build tests the same admission the
/// kernel runs. A route other than `/generate` completes without a body being
/// admitted; an Instance the registry does not have leaves the connection
/// where it is rather than losing its body.
///
/// Bodies whose Instance is resident or parked go in the order of the SLO
/// table (`policy::admission::table`, experiments.md RQ1): by deadline
/// across models, a parked model's by when its measured wake must start. A
/// parked model wakes now or defers its wake behind earlier-due requests;
/// a request that can no longer meet its deadline is reported late
/// (`ROLE_ADMIT_LATE`) and still served.
pub fn admit_ready(
    connections: &mut [Connection],
    input: &mut [Vec<u8>],
    requests: &mut [crate::server::body::Request<'static>],
    words: &mut [u32],
    handles: &mut [crate::Handle],
    now: u64,
) -> usize {
    // A growth nothing could make room for ends its largest waiting request.
    let mut moved = end_refused(connections);
    // The SLO table's rows: every complete body whose Instance is resident
    // or parked. One that is waking or in another state hands on its
    // deadline and waits, as before.
    let mut rows = Vec::new();
    for index in 0..connections.len() {
        if crate::server::serve::body_range(&connections[index]).is_none()
            || connections[index].refusal.is_some()
        {
            continue;
        }
        // The header and the complete declared body are buffered. Pipelined
        // bytes, if any, are outside the exact slice the decoder consumes.
        let id = match connections[index].route {
            // `/generate` with no ordinal serves the first registered
            // Instance, which is the Image the boot built.
            crate::server::http::Route::Generate(ordinal) => {
                if ordinal == 0 {
                    match unsafe { crate::engine::first_instance() } {
                        Some(id) => id,
                        None => break,
                    }
                } else {
                    ordinal
                }
            }
            // Not a serving route: no body to admit.
            _ => continue,
        };
        // Safety: the registry is the same `'static` set `pass` borrows, and
        // this borrow ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::instance_by_id(id) }) else {
            continue;
        };
        let parked = match instance.state() {
            crate::InstanceState::Ready => false,
            crate::InstanceState::Retained => true,
            _ => {
                instance.note_waiting_deadline(connections[index].request_deadline);
                continue;
            }
        };
        let deadline = connections[index].request_deadline;
        rows.push(crate::engine::policy::admission::Row::new(
            crate::engine::policy::admission::Pending {
                key: index,
                instance: id,
                deadline: (deadline != 0).then_some(deadline),
                parked,
                wake_ns: instance.budget_measured(now).wake_ns,
            },
        ));
    }
    // SLO-aware admission across models: by deadline across Instances, and
    // from each parked model's measured wake whether it wakes now, defers
    // behind earlier-due requests, or is late. Every body is still served.
    crate::engine::policy::admission::table(now, &mut rows);
    for row in rows {
        let (index, id) = (row.pending.key, row.pending.instance);
        // Safety: as above; this borrow too ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::instance_by_id(id) }) else {
            continue;
        };
        if row.late && !connections[index].late {
            connections[index].late = true;
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            unsafe {
                use crate::platform::envelope::{role_hex, write_str};
                write_str(c"ROLE_ADMIT_LATE instance=".as_ptr().cast());
                role_hex(id);
                write_str(c" deadline=".as_ptr().cast());
                role_hex(connections[index].request_deadline);
                write_str(c" now=".as_ptr().cast());
                role_hex(now);
                write_str(c" wake_ns=".as_ptr().cast());
                role_hex(row.pending.wake_ns);
                write_str(c"\n".as_ptr().cast());
            }
        }
        // A parked model is activated by this existing request's demand when
        // the table says wake. Keep its original buffered body while the
        // Image's real Steps run. While it waits, its deadline is the
        // Instance's: the VRAM budget wakes the parked Instance whose
        // waiting request is due first (`policy::budget::wake_next`).
        if row.pending.parked
            && row.decision == crate::engine::policy::admission::Decision::Wake
            && instance.state() == crate::InstanceState::Retained
            && instance.activate().is_ok()
        {
            moved += 1;
        }
        // A parked or waking Instance still gets its body decoded through
        // the one admission path below: the Instance refuses it with
        // Error::State, which keeps the body's state demand
        // (`serve::keeps_demand`), and a cold wake sizes its state from that
        // demand (`pending_cold_state`). R14d: no body of a not-Ready Instance
        // was decoded, so the 27B woke at its parked 8,192 tokens and then
        // waited for one 9.13 GB extent to grow into.
        if instance.state() != crate::InstanceState::Ready {
            instance.note_waiting_deadline(connections[index].request_deadline);
        }
        let session = connections[index].session;
        let Some(own) = input.get_mut(index) else {
            continue;
        };
        let outcome = crate::server::serve::admit_body(
            (id, instance),
            session,
            now,
            &mut connections[index],
            own,
            requests,
            words,
            handles,
        );
        match outcome {
            Ok((admitted, _)) => {
                moved += admitted;
            }
            Err(error) => {
                // A refused admission leaves the body buffered, so a later
                // pass retries it. Say which Instance and why once per
                // connection, or a request that is never admitted stays
                // silent: that is how the graph Image's request waited out
                // its whole timeout with a bound Instance and no log line.
                if connections[index].refused != error as u32 {
                    connections[index].refused = error as u32;
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    unsafe {
                        // Direct to the role envelope: `ring::record` only
                        // buffers, and a request that is never admitted
                        // relies on a later request's flush, so a ring line
                        // here would never be read.
                        use crate::platform::envelope::{role_hex, write_str};
                        write_str(c"ROLE_ADMIT_REFUSED code=".as_ptr().cast());
                        role_hex(error as u64);
                        write_str(c" instance=".as_ptr().cast());
                        role_hex(id);
                        write_str(c" phase=".as_ptr().cast());
                        role_hex(connections[index].phase as u64);
                        write_str(c" have=".as_ptr().cast());
                        role_hex(connections[index].have as u64);
                        write_str(c" body=".as_ptr().cast());
                        role_hex(connections[index].body as u64);
                        write_str(c"\n".as_ptr().cast());
                    }
                }
            }
        }
    }
    // All connections have had their admission turn. Publish one current
    // observation, rather than adding the same failed attempt every pass.
    let _ = unsafe {
        crate::engine::update_state_demand(|id| {
            (
                pending_state_tokens(connections, id),
                largest_state_tokens(connections, id),
            )
        })
    };
    moved
}

/// The lib's serving stub: no NIC exists outside the kernel build, so a
/// `not(kernel)` build reports no progress and the real `server::serve` is
/// exercised through its own tests.
#[cfg(any(not(feature = "kernel"), test))]
pub fn serve(
    _connections: &mut [Connection],
    _input: &mut [Vec<u8>],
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

#[cfg(test)]
#[path = "stage_tests.rs"]
mod tests;
