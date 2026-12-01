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

/// Connection lifecycle position; each variant names the step in flight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// Reading request bytes; the head may not be complete yet.
    Head,
    /// The head is complete and the body is being read.
    Body,
    /// The encoded wire awaits an admission slot.
    Adopt = 4,
    /// Admitted; the Step streams events on this connection.
    Stream,
    /// A terminal event is written and the connection may serve again.
    Response,
    /// The peer is gone or was refused.
    Lost,
}

/// Owner-private connection state. Storage lives in the owner, not here.
pub struct Connection {
    pub used: bool,
    pub served: bool,
    pub phase: Phase,
    pub session: u64,
    /// Deadline from X-Deadline-Ms on the owner clock, or zero.
    pub request_deadline: u64,
    /// The request's own token interval in ns, from its
    /// `X-Token-Interval-Ms`. Zero means the request carries no interval.
    pub token_interval: u64,
    /// Instance the route named; 0 is the default Image.
    pub instance: u64,
    /// The SSE head for THIS request has been written.
    pub head_sent: bool,
    /// Bytes of head buffered, and of body.
    pub have: usize,
    pub length: usize,
    /// The route of the head currently being served.
    pub route: Route,
    /// A lifecycle verb that named its Instance by model name rather than by number
    /// (`/modelos/control/park/<name>`), which the scene writes.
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
    pub released: u32,
    /// Events read back from the queue, and output bytes owed to the peer.
    pub read_eof: bool,
    /// The peer finished or reset this connection while it streamed: nothing more is written to
    /// it, and `cancelled` once its Requests were asked to stop (`serve::cancel_gone`).
    pub gone: bool,
    pub cancelled: bool,
    /// Nonzero while this JSON body owns text decoders. Each Event.request
    /// names its own row decoder; this first ID is only the adoption marker.
    pub text_id: u32,
    /// Terminal events stay here through transport flush and Request release.
    pub terminal_rows: [Option<crate::Event>; crate::server::body::MAX_REQUESTS],
    /// The last admission refusal on this connection, so the diagnosis is
    /// printed once its cause changes rather than every pass.
    pub refused: u32,
    /// This request was reported late (`policy::admission::Row::late`),
    /// so the report is printed once per request.
    pub late: bool,
    /// A socket owns its original buffered request bytes, including any following request.
    pub input: Vec<u8>,
    /// Framed bytes its transport has yet to accept.
    pub unsent: Vec<u8>,
    /// Why its Instance refused this request for good: it is answered with
    /// an explicit error (`serve::reply`) and never admitted.
    pub refusal: Option<Refusal>,
}

/// Why a waiting `/generate` is answered with an explicit error instead of
/// waiting (`serve::reply`).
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
        released: 0,
        read_eof: false,
        gone: false,
        cancelled: false,
        text_id: 0,
        terminal_rows: [None; crate::server::body::MAX_REQUESTS],
        refused: 0,
        late: false,
        input: Vec::new(),
        unsent: Vec::new(),
        refusal: None,
    };
    /// Retire the served request and keep bytes belonging to the next request.
    pub fn restart(&mut self) {
        let end = self.length + if self.wire != 0 { self.wire } else { self.body };
        let have = self.have.saturating_sub(end);
        let input = if have == 0 {
            Vec::new()
        } else {
            let mut input = core::mem::take(&mut self.input);
            input.copy_within(end..self.have, 0);
            input.truncate(have);
            input
        };
        *self = Self {
            session: self.session,
            read_eof: self.read_eof,
            used: true,
            served: self.served,
            have,
            input,
            ..Self::EMPTY
        };
    }
}

/// The longest model name a control path may carry. The catalogue's longest is
/// 27 bytes; the registry's field is 256.
pub const NAMED_BYTES: usize = 64;
/// Connections the owner keeps open; sized from the Image's batch at start.
pub const MIN_CONNECTIONS: usize = 32;
/// The most connections the owner grows to under open-loop pressure.
/// Empty slots reserve table entries only, without input payload storage.
pub const MAX_CONNECTIONS: usize = 1024;

/// The buffers the serving stage keeps between passes.
pub struct Live {
    pub engine: crate::engine::OwnerLive,
    /// The connections this stage serves, and the buffers one read admits
    /// from. Growth retains existing sessions and partial input.
    connections: Vec<Connection>,
    /// The body's words, aligned: a body follows a variable-length head, so
    /// it cannot be read as words in place.
    words: Vec<u32>,
    output: Vec<u8>,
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
            connections: (0..MIN_CONNECTIONS).map(|_| Connection::EMPTY).collect(),
            words: vec![0; crate::server::http::BODY_BYTES / 4],
            output: vec![0; OUTPUT_BYTES],
            session: 1,
            last_engine_error: None,
        }
    }
    /// Reserve the connection tables before changing logical sizes.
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
        self.engine
            .events
            .try_reserve_exact(events - self.engine.events.len())
            .map_err(|_| crate::Error::Capacity)?;
        grow_text(connections)?;
        grow_net(connections)?;
        self.connections.resize_with(connections, || Connection::EMPTY);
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
    {
        let before = live.connections.len();
        let deferred = crate::net::take_deferred_syns();
        let mut required = required_capacity().unwrap_or(Capacity { connections: before, events: 0 });
        required.connections = required.connections.max(Capacity::grown_for(before, deferred).unwrap_or(before));
        if live.grow(required, crate::server::text_binding::reserve, |slots| crate::net::grow(slots)).unwrap_or(false) {
            crate::log::print_fields(b"ROLE_SERVICE_CAPACITY", &[
                (b" connections=", live.connections.len() as u64),
                (b" events=", live.engine.events.len() as u64),
                (b" before=", before as u64), (b" deferred=", deferred),
            ]);
        }
    }
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_capacity = crate::platform::envelope::role_now_ns();
    #[cfg(all(feature = "kernel", not(test)))]
    let served = serve(live, now);
    #[cfg(not(all(feature = "kernel", not(test))))]
    let served = false;
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_network = crate::platform::envelope::role_now_ns();
    let pass = crate::engine::pass_once(&mut live.engine, now);
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    let timing_engine = crate::platform::envelope::role_now_ns();
    let events = match &pass {
        Ok(pass) => {
            live.last_engine_error = None;
            live.engine.published(pass)
        }
        Err(error) => {
            if live.last_engine_error != Some(*error) {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                {
                    crate::log::print_fields(b"ROLE_ENGINE_PASS_ERROR", &[(b" code=", *error as u64)]);
                }
                live.last_engine_error = Some(*error);
            }
            // pass clears this buffer before polling; it contains only this
            // pass's fenced publications, even when a later post refused.
            &live.engine.events[..]
        }
    };
    #[cfg(all(feature = "kernel", not(test)))]
    let drained = crate::server::serve::drain(
        &mut crate::net::Net { now }, &mut live.connections, events, &mut live.output,
        |_, _| None,
        |instance, event| {
            if event.cancelled { Ok(()) }
            else { crate::engine::ack_for(instance, event.session, event.handle, now) }
        },
        crate::server::text_binding::event, |id| crate::server::text_binding::drop(id),
    ).is_ok_and(|written| written > 0);
    #[cfg(not(all(feature = "kernel", not(test))))]
    let drained = false;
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
        let (requests, events) = images.into_iter().fold((0, 0), |(r, e), (batch, publications)| {
            (r + batch, e + publications)
        });
        Ok(Self {
            connections: (requests * 2 + 1).max(MIN_CONNECTIONS),
            events: events.max(crate::engine::OWNER_EVENTS),
        })
    }
    /// The table sized to admit what the stack had to defer, or `None` when the present table
    /// already does.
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
    while let Some(info) = crate::engine::owner::registry::next(after)? {
        after = info.id;
        if let Ok(instance) = crate::engine::owner::registry::get(info.id) {
            requests += instance.image().bounds().max_batch;
            events += instance.event_capacity();
        }
    }
    Capacity::from_images([(requests, events)])
}
/// What the stage buffers for one connection's frames.
pub const OUTPUT_BYTES: usize = 8 << 10;

/// The serving stage: accept, read, admit.
#[cfg(all(feature = "kernel", not(test)))]
fn serve(live: &mut Live, now: u64) -> bool {
    let Live { connections, words, output, session, .. } = live;
    // The device and the stack come up on the first pass, because only then
    // is the object pool ready and the clock known.
    static mut UP: Option<bool> = None;
    static mut READY: bool = false;
    unsafe {
        let up = &mut *core::ptr::addr_of_mut!(UP);
        if up.is_none() {
            let status = crate::net::bring_up(connections.len() as u32, now);
            if status != 0 {
                crate::log::print_fields(b"ROLE_NET_INIT_ERROR", &[(b" code=", (-status) as u64)]);
            }
            *up = Some(status == 0);
        }
        if *up == Some(true) && !*core::ptr::addr_of!(READY) && crate::engine::first_instance().is_some() {
            crate::platform::envelope::write_str(
                c"SERVE_READY port=8000 owner_http=1 polled_tcp=1 core_lock=0 loopback=0 cpl=0 mm=none text_helper=1\n".as_ptr().cast());
            *core::ptr::addr_of_mut!(READY) = true;
        }
    }
    let mut net = crate::net::Net { now };
    // Poll is a status-only operation. A successful zero must reach accept
    // even when no connection has ever been admitted.
    if net.poll().is_err() {
        return false;
    }
    let mut moved = 0;
    if let Ok(accepted) = crate::server::serve::accept(&mut net, connections, *session) {
        *session = session.wrapping_add(accepted as u64);
        moved += accepted;
    }
    if let Ok(read) = crate::server::serve::read(&mut net, connections, now) {
        moved += read;
    }
    // A client that went away stops its Requests, as vLLM and SGLang abort
    // on a disconnect, so a turn nobody reads frees its slot.
    moved += crate::server::serve::cancel_gone(&mut net, connections, |instance, session| unsafe {
        crate::engine::cancel_session_for(instance, session)
    });
    moved += crate::server::serve::reply(&mut net, connections, output).unwrap_or(0);
    moved += admit_ready(connections, words, now);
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

/// Total and largest reservations still awaiting this Instance.
pub fn state_demand(connections: &[Connection], instance: u64) -> (u64, u64) {
    connections.iter().filter(|c| {
        c.used && c.instance == instance
            && ((c.phase == Phase::Adopt && c.live == 0)
                || (c.phase == Phase::Stream && c.admitted_rows < c.count))
    }).map(|c| u64::from(c.state_tokens))
      .fold((0, 0), |(total, largest), tokens| (total + tokens, largest.max(tokens)))
}

/// End the largest waiting `/generate` of each Instance whose KV growth nothing reclaimable
/// could back (`Instance::take_state_refusal`, from `Retained::grow_room`): it leaves the
/// Instance's pending demand, so the growth retries for the rest, and `serve::reply` answers it
/// with an explicit error instead of leaving it to wait forever.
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
        let Ok(instance) = (unsafe { crate::engine::owner::registry::get(id) }) else {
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
pub fn admit_ready(
    connections: &mut [Connection],
    words: &mut [u32],
    now: u64,
) -> usize {
    // A growth nothing could make room for ends its largest waiting request.
    let mut moved = end_refused(connections);
    // The SLO table's rows: every complete body whose Instance is resident or parked.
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
        let Ok(instance) = (unsafe { crate::engine::owner::registry::get(id) }) else {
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
    crate::engine::policy::admission::table(now, &mut rows);
    for row in rows {
        let (index, id) = (row.pending.key, row.pending.instance);
        // Safety: as above; this borrow too ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::owner::registry::get(id) }) else {
            continue;
        };
        if row.late && !connections[index].late {
            connections[index].late = true;
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            crate::log::print_fields(b"ROLE_ADMIT_LATE", &[
                (b" instance=", id), (b" deadline=", connections[index].request_deadline),
                (b" now=", now), (b" wake_ns=", row.pending.wake_ns),
            ]);
        }
        // A parked model is activated by this existing request's demand when the table says
        // wake.
        if row.pending.parked
            && row.decision == crate::engine::policy::admission::Decision::Wake
            && instance.state() == crate::InstanceState::Retained
            && instance.activate().is_ok()
        {
            moved += 1;
        }
        if instance.state() != crate::InstanceState::Ready {
            instance.note_waiting_deadline(connections[index].request_deadline);
        }
        let outcome = crate::server::serve::admit_body(
            (id, instance),
            now,
            &mut connections[index],
            words,
        );
        match outcome {
            Ok((admitted, _)) => {
                moved += admitted;
            }
            Err(error) => {
                // A refused admission leaves the body buffered, so a later pass retries it.
                if connections[index].refused != error as u32 {
                    connections[index].refused = error as u32;
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    crate::log::print_fields(b"ROLE_ADMIT_REFUSED", &[
                        (b" code=", error as u64), (b" instance=", id),
                        (b" phase=", connections[index].phase as u64),
                        (b" have=", connections[index].have as u64), (b" body=", connections[index].body as u64),
                    ]);
                }
            }
        }
    }
    // All connections have had their admission turn. Publish one current
    // observation, rather than adding the same failed attempt every pass.
    let _ = unsafe { crate::engine::update_state_demand(|id| state_demand(connections, id)) };
    moved
}

#[cfg(test)]
#[path = "stage_tests.rs"]
mod tests;
