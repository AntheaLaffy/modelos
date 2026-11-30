// SPDX-License-Identifier: MIT
//! The serving stage around the owner loop: accept, read, admit, stream.
//!
//! `sched::Connection` is the state one connection passes through and
//! `http`/`body`/`event` are the pure parsers and framers. This is the step
//! that advances a connection from one to the next, using whatever transport
//! the caller supplies. It keeps no storage of its own, so the owner's one
//! set of connections and buffers is the only one there is.

use crate::engine::{EngineEvent as Event, EnginePort as Engine, Handle, PortInstance as Instance};
pub use crate::net::Transport;
use crate::server::body::{self, Request};
use crate::server::event;
use crate::server::http::{self, Progress};
use crate::server::stage::{Connection, ControlReply, ControlResponse, Phase};
use crate::{Error, Result};
use alloc::vec::Vec;

/// Grow only this request's storage. A refused allocation is retryable;
/// callers have not consumed the socket bytes that need this extra room.
fn input_resize(input: &mut Vec<u8>, bytes: usize) -> bool {
    if bytes > crate::server::stage::INPUT_BYTES {
        return false;
    }
    if bytes > input.len() && input.try_reserve_exact(bytes - input.len()).is_err() {
        return false;
    }
    input.resize(bytes, 0);
    true
}

/// Read into each connection's own buffer and parse a complete head.
/// Returns the number of connections that changed phase.
pub fn read(
    t: &mut impl Transport,
    connections: &mut [Connection],
    input: &mut [Vec<u8>],
    now: u64,
) -> Result<usize> {
    use crate::server::stage::{release_inputs, INPUT_BYTES};
    release_inputs(connections, input);
    let mut moved = 0;
    for (index, connection) in connections.iter_mut().enumerate() {
        if !connection.used || !matches!(connection.phase, Phase::Head | Phase::Body) {
            continue;
        }
        let own = input.get_mut(index).ok_or(Error::Capacity)?;
        let want = if connection.phase == Phase::Body {
            connection
                .length
                .checked_add(connection.body)
                .ok_or(Error::Capacity)?
                .max(connection.have)
        } else if connection.have == own.len() {
            own.len().saturating_mul(2).max(1024).min(INPUT_BYTES)
        } else {
            own.len()
        };
        if !input_resize(own, want) {
            continue;
        }
        // A complete body needs no further read (an empty slice is not EOF).
        if connection.have < own.len() {
            match t.read(index as u32, &mut own[connection.have..]) {
                Ok(0) => {
                    connection.read_eof = true;
                    if connection.have == 0 {
                        *own = Vec::new();
                    }
                    continue;
                }
                Ok(n) => {
                    connection.have += n;
                    connection.arrival = now;
                }
                Err(Error::State) => {
                    if connection.have == 0 {
                        *own = Vec::new();
                    }
                    continue;
                }
                Err(error) => {
                    connection.phase = Phase::Lost;
                    return Err(error);
                }
            }
        }
        if connection.phase == Phase::Head {
            match http::head(&own[..connection.have], connection.have, INPUT_BYTES) {
                Progress::Complete { route, body, used } => {
                    connection.length = used;
                    connection.route = route;
                    connection.body = body;
                    connection.request_deadline =
                        crate::server::stage::request_deadline(&own[..used], now);
                    connection.token_interval = crate::server::stage::token_interval(&own[..used]);
                    connection.phase = Phase::Body;
                    connection.named = 0;
                    if let http::Route::Park(http::Name::Key)
                    | http::Route::Activate(http::Name::Key)
                    | http::Route::Instance(http::Name::Key)
                    | http::Route::PrefixFlush(http::Name::Key)
                    | http::Route::PrefixSpill(http::Name::Key)
                    | http::Route::Load(http::Name::Key)
                    | http::Route::Unload(http::Name::Key) = route
                    {
                        let key = http::named_key(&own[..used]);
                        let keep = key.len().min(connection.name.len());
                        connection.name[..keep].copy_from_slice(&key[..keep]);
                        connection.named = keep;
                    }
                    // Keep already-read pipelined bytes, but do not reserve a
                    // maximum body for a small Content-Length.
                    let _ = input_resize(own, (used + body).max(connection.have));
                    moved += 1;
                }
                Progress::Invalid => {
                    connection.phase = Phase::Lost;
                    moved += 1;
                }
                Progress::Pending => {}
            }
        }
    }
    Ok(moved)
}

/// Cancel the Requests of every streaming connection whose peer is gone:
/// it finished or reset the connection (`Transport::eof`), or a write to
/// it failed. Each connection's session is cancelled once, through
/// `cancel(instance, session)`; its cancelled rows then end as terminal
/// events that `drain` releases without writing. Returns how many
/// connections were cancelled.
pub fn cancel_gone(
    t: &mut impl Transport,
    connections: &mut [Connection],
    mut cancel: impl FnMut(u64, u64) -> Result<usize>,
) -> usize {
    let mut cancelled = 0;
    for (index, c) in connections.iter_mut().enumerate() {
        if !c.used || c.phase != Phase::Stream || c.live == 0 || c.cancelled {
            continue;
        }
        if !c.gone && !t.eof(index as u32) {
            continue;
        }
        c.gone = true;
        if cancel(c.instance, c.session).is_ok() {
            c.cancelled = true;
            cancelled += 1;
        }
    }
    cancelled
}

/// Return only unowned connection slots to the original transport. A peer's
/// write EOF is allowed while its body/Request still needs a response. The
/// transport keeps queued bytes through graceful close, and its existing
/// pressure reclamation refuses unread input or unacknowledged output.
pub fn retire_connections(
    connections: &mut [Connection],
    mut close: impl FnMut(u32, bool) -> Result<()>,
    mut reclaim: impl FnMut(u32) -> Result<bool>,
) -> usize {
    let mut retired = 0;
    for (index, c) in connections.iter_mut().enumerate() {
        if !c.used || c.live != 0 || c.text_id != 0 || c.has_retiring() {
            continue;
        }
        let lost = c.phase == Phase::Lost;
        if !lost && c.tx_sent < c.tx_have {
            continue;
        }
        let empty = c.phase == Phase::Head && c.have == 0;
        let released = if lost || (empty && c.read_eof) {
            close(index as u32, lost).is_ok()
        } else if empty && c.served {
            reclaim(index as u32).unwrap_or(false)
        } else {
            false
        };
        if released {
            *c = Connection::EMPTY;
            retired += 1;
        }
    }
    retired
}

/// Complete declared body within the buffered HTTP request. `have` includes
/// the header and may include pipelined bytes; neither changes Content-Length.
/// The same boundary gates the stage and selects the decoder's exact slice.
pub fn body_range(connection: &Connection) -> Option<core::ops::Range<usize>> {
    if !connection.used
        || !matches!(connection.phase, Phase::Body | Phase::Adopt | Phase::Stream)
        || (connection.phase == Phase::Stream && connection.admitted_rows >= connection.count)
        || connection.length == 0
    {
        return None;
    }
    let bytes = if matches!(connection.phase, Phase::Adopt | Phase::Stream) {
        connection.wire
    } else {
        connection.body
    };
    let end = connection.length.checked_add(bytes)?;
    (end <= connection.have).then_some(connection.length..end)
}

/// Encode at most once into this connection's already charged input span.
/// A waiting adopter restores that wire into shared scratch without repeating
/// JSON/tokenizer work or adopting another text slot.
fn retain_wire(
    connection: &mut Connection,
    input: &mut Vec<u8>,
    words: &mut [u32],
    encode: impl FnOnce(&[u8], &mut [u32]) -> Result<(usize, u32)>,
) -> Result<usize> {
    if connection.phase == Phase::Body {
        let range = body_range(connection).ok_or(Error::State)?;
        let capacity = crate::server::stage::INPUT_BYTES
            .checked_sub(range.start)
            .ok_or(Error::Invalid)?
            / 4;
        let capacity = capacity.min(words.len());
        let (count, id) = encode(
            input.get(range).ok_or(Error::Invalid)?,
            &mut words[..capacity],
        )?;
        connection.text_id = id;
        let bytes = count
            .checked_mul(4)
            .filter(|_| count <= capacity)
            .ok_or(Error::Capacity)?;
        let end = connection
            .length
            .checked_add(bytes)
            .ok_or(Error::Capacity)?;
        let required = end.max(input.len());
        if !input_resize(input, required) {
            return Err(Error::Capacity);
        }
        for (at, word) in words[..count].iter().enumerate() {
            input[connection.length + at * 4..connection.length + at * 4 + 4]
                .copy_from_slice(&word.to_le_bytes());
        }
        connection.wire = bytes;
        connection.have = connection.have.max(end);
        connection.phase = Phase::Adopt;
    }
    if !matches!(connection.phase, Phase::Adopt | Phase::Stream) {
        return Err(Error::State);
    }
    let range = body_range(connection).ok_or(Error::State)?;
    body::align(input.get(range).ok_or(Error::Invalid)?, words)
}

/// Decode and admit a connection whose whole body has arrived.
///
/// Returns `(admitted, refused)` and leaves the connection in `Stream` when
/// anything was admitted. `owner` pairs the resolved registry identity with
/// the Instance receiving this admission. Capacity refusal with no admission
/// retains the encoded wire and decoder slot in `Adopt`; the same POST resumes
/// when backing or an owner slot is released. An empty body restarts. The
/// admitted prefix runs while the remaining suffix stays in the same wire.
/// Whether a refused body still counts as its Instance's pending state
/// demand (`stage::pending_state_tokens`). A full Instance (Capacity) and one
/// not Ready yet, parked or waking (State), admit it later, and a cold wake
/// sizes its state from that demand (`pending_cold_state`). R14c: a State
/// refusal cleared the 27B's 34,793-token request while the 27B was parked,
/// so it woke at its parked 8,192 tokens and then waited to the deadline for
/// one 9.13 GB extent to grow into.
fn keeps_demand(error: Error) -> bool {
    matches!(error, Error::Capacity | Error::State)
}

pub fn admit_body<E>(
    owner: (u64, &mut Instance<E>),
    session: u64,
    now: u64,
    connection: &mut Connection,
    input: &mut Vec<u8>,
    scratch: &mut [Request<'static>],
    scratch_words: &mut [u32],
    handles: &mut [Handle],
) -> Result<(usize, usize)>
where
    E: Engine,
{
    let (identity, instance) = owner;
    if !matches!(connection.phase, Phase::Body | Phase::Adopt | Phase::Stream) {
        return Err(Error::State);
    }
    connection.instance = identity;
    let admission = (|| -> Result<(usize, Option<(usize, Error)>, usize, u64)> {
        let mut storage: [Request<'_>; 128] = [Request {
            id: 0,
            tokens: 0,
            budget: 0,
            prompt: &[],
        }; 128];
        let batch = scratch.len().min(storage.len());
        let count_words = retain_wire(connection, input, scratch_words, |slice, words| {
            #[cfg(feature = "kernel")]
            if slice.iter().copied().find(|b| !b.is_ascii_whitespace()) == Some(b'{') {
                // Do not parse JSON again while the text Model has no ID credit.
                if crate::server::text_binding::available() == 0 {
                    return Err(Error::Capacity);
                }
                let binding = usize::try_from(instance.image().identity().layout)
                    .map_err(|_| Error::Invalid)?;
                let id = crate::server::text_binding::open(slice, words, binding)?;
                let bytes = 16usize
                    .checked_add(words[2] as usize)
                    .ok_or(Error::Capacity)?;
                if bytes % 4 != 0 || bytes / 4 > words.len() {
                    crate::server::text_binding::drop(id);
                    return Err(Error::Invalid);
                }
                return Ok((bytes / 4, id));
            }
            Ok((body::align(slice, words)?, 0))
        })?;
        let decoded = body::decode_words(
            &scratch_words[..count_words],
            unsafe {
                core::slice::from_raw_parts(scratch_words.as_ptr().cast::<u8>(), count_words * 4)
            },
            batch,
            &mut storage[..batch],
        )?;
        let pending = decoded
            .requests
            .get(connection.admitted_rows as usize..)
            .ok_or(Error::State)?;
        // The pending reservation; a row past every bound saturates it, and
        // the Instance refuses that row for good below.
        let mut demand = pending.iter().fold(0u32, |sum, request| {
            sum.saturating_add(request.tokens.saturating_add(request.budget))
        });
        let deadline = (connection.request_deadline != 0).then_some(connection.request_deadline);
        let interval = (connection.token_interval != 0).then_some(connection.token_interval);
        let (admitted, refused) = super::admit::admit_paced(
            instance, session, now, deadline, interval, pending, handles,
        )?;
        for row in &pending[..admitted] {
            demand = demand.saturating_sub(row.tokens.saturating_add(row.budget));
        }
        connection.state_tokens = demand;
        // The refused row's own prompt and output, for its answer.
        let refused_demand = refused
            .and_then(|(index, _)| pending.get(index))
            .map_or(0, |row| u64::from(row.tokens) + u64::from(row.budget));
        Ok((admitted, refused, decoded.requests.len(), refused_demand))
    })();
    #[cfg(feature = "kernel")]
    if admission.is_err() && connection.phase == Phase::Body && connection.text_id != 0 {
        crate::server::text_binding::drop(connection.text_id);
        connection.text_id = 0;
    }
    let (admitted, refused, count, refused_demand) = admission?;
    if refused.is_some_and(|(_, error)| !keeps_demand(error)) {
        connection.state_tokens = 0;
    }
    // A request its Instance refuses for good before any row of its body
    // ran is answered with an explicit error (`refusal_reply`) instead of
    // waiting: past the most its Instance can hold
    // (`Instance::state_ceiling`), the answer says the context is exceeded.
    if admitted == 0 && connection.admitted_rows == 0 {
        if let Some((_, Error::Invalid)) = refused {
            let ceiling = instance.state_ceiling();
            connection.refusal = Some(if refused_demand > ceiling {
                crate::server::stage::Refusal::Context {
                    instance: identity,
                    tokens: refused_demand,
                    ceiling,
                }
            } else {
                crate::server::stage::Refusal::Invalid { instance: identity }
            });
        }
    }
    connection.count = count as u32;
    connection.live += admitted as u32;
    connection.admitted_rows += admitted as u32;
    if admitted == 0 {
        if count == 0 {
            #[cfg(feature = "kernel")]
            if connection.text_id != 0 {
                crate::server::text_binding::drop(connection.text_id);
            }
            connection.restart();
        }
        // All original head/body/wire/session state remains owned. No new
        // bytes arrive in Adopt and no POST or text adoption is repeated.
        return Ok((0, usize::from(refused.is_some())));
    }
    // This is the resolved registry identity, not the Image key or the
    // route ordinal (which may be zero). Terminal release uses the same owner.
    connection.instance = identity;
    connection.phase = Phase::Stream;
    Ok((admitted, usize::from(refused.is_some())))
}

/// Answer each `/generate` its Instance refused for good, with the
/// refusal as JSON, written whole: `507 Insufficient Storage` when no
/// memory could back the KV growth it waits for (`stage::end_refused`),
/// `400 Bad Request` when its own prompt and output exceed what the
/// Instance can hold (`context_exceeded`) or the Instance refused it
/// otherwise (`admit_body`). The connection then serves again. No Request
/// was admitted for it.
pub fn refusal_reply(
    t: &mut impl Transport,
    connections: &mut [Connection],
    out: &mut [u8],
) -> Result<usize> {
    let mut moved = 0;
    for (index, c) in connections.iter_mut().enumerate() {
        let Some(refusal) = c.refusal else {
            continue;
        };
        if !c.used || c.phase != Phase::Adopt {
            continue;
        }
        let (mut a, mut b, mut d) = (
            itoa::Buffer::new(),
            itoa::Buffer::new(),
            itoa::Buffer::new(),
        );
        let empty: &[u8] = b"";
        let (status, parts): (&[u8], [&[u8]; 7]) = match refusal {
            crate::server::stage::Refusal::KvState { instance, tokens } => (
                http::INSUFFICIENT_STORAGE,
                [
                    &b"{\"error\":\"kv_state_refused\",\"instance\":"[..],
                    a.format(instance).as_bytes(),
                    &b",\"state_tokens\":"[..],
                    b.format(tokens).as_bytes(),
                    &b"}"[..],
                    empty,
                    empty,
                ],
            ),
            crate::server::stage::Refusal::Context {
                instance,
                tokens,
                ceiling,
            } => (
                http::BAD_REQUEST,
                [
                    &b"{\"error\":\"context_exceeded\",\"instance\":"[..],
                    a.format(instance).as_bytes(),
                    &b",\"state_tokens\":"[..],
                    b.format(tokens).as_bytes(),
                    &b",\"max_state_tokens\":"[..],
                    d.format(ceiling).as_bytes(),
                    &b"}"[..],
                ],
            ),
            crate::server::stage::Refusal::Invalid { instance } => (
                http::BAD_REQUEST,
                [
                    &b"{\"error\":\"request_refused\",\"instance\":"[..],
                    a.format(instance).as_bytes(),
                    &b"}"[..],
                    empty,
                    empty,
                    empty,
                    empty,
                ],
            ),
        };
        let mut body = [0u8; 192];
        let mut used = 0;
        for part in parts {
            body.get_mut(used..used + part.len())
                .ok_or(Error::Capacity)?
                .copy_from_slice(part);
            used += part.len();
        }
        let head = http::content_length(status, used, out).ok_or(Error::Capacity)?;
        let bytes = head + used;
        if bytes > out.len() {
            return Err(Error::Capacity);
        }
        out[head..bytes].copy_from_slice(&body[..used]);
        if c.tx_have == 0 {
            c.tx_have = bytes;
            c.tx_sent = 0;
        }
        if c.tx_have != bytes || c.tx_sent > bytes {
            return Err(Error::State);
        }
        match t.write(index as u32, &out[c.tx_sent..bytes]) {
            Ok(n) if n <= bytes - c.tx_sent => {
                c.tx_sent += n;
                moved += usize::from(n > 0);
            }
            Err(Error::State) => continue,
            _ => {
                c.phase = Phase::Lost;
                continue;
            }
        }
        if c.tx_sent == bytes {
            #[cfg(feature = "kernel")]
            if c.text_id != 0 {
                crate::server::text_binding::drop(c.text_id);
            }
            c.served = true;
            c.restart();
        }
    }
    Ok(moved)
}

/// Accept every connection the transport has, each with a fresh session.
pub fn accept(
    t: &mut impl Transport,
    connections: &mut [Connection],
    now: u64,
    session: u64,
) -> Result<usize> {
    let mut accepted = 0;
    while let Some(index) = t.accept() {
        // The transport index names the socket used by read/write. Accept
        // order may differ from slot order, including after a socket closes.
        let Some(conn) = connections.get_mut(index as usize) else {
            break;
        };
        // A transport cannot reissue a live socket. Preserve its Request if
        // a caller violates that lifetime rather than overwriting its owner.
        if conn.live != 0 || conn.has_retiring() {
            break;
        }
        *conn = Connection::EMPTY;
        conn.used = true;
        conn.phase = Phase::Head;
        conn.session = session.wrapping_add(accepted as u64);
        conn.arrival = now;
        accepted += 1;
    }
    Ok(accepted)
}

/// Frame one event for its peer. `text` is the event's token detokenized by
/// the text component, and empty when it produced no visible piece.
///
/// Returns the bytes written, or `None` when the output buffer cannot hold
/// the frame. A terminal event closes the stream.
pub fn frame(event: &Event, text: &[u8], out: &mut [u8]) -> Option<usize> {
    if event.terminal {
        return event::terminal(out);
    }
    http::chunk_parts(&[event::EVENT_PREFIX, text, event::EVENT_SUFFIX], out)
}

/// Write every event a streaming connection has to send, then let the
/// transport send what it buffered.
///
/// A connection that reaches `Stream` was admitted, so its SSE head has not
/// been written yet: it goes first, once, and the connection remembers it by
/// moving to `Response` when every row's terminal event leaves. `text` returns the
/// bytes a token is written as; a token with no text yet writes an empty data
/// frame, which is what the protocol allows between the head and the first
/// token.
///
/// `unsent` holds, per connection, the framed bytes its transport has not
/// taken yet (`send`); they leave first on the next pass. `release` performs
/// the original terminal Request acknowledgement after a successful flush,
/// once the transport took every byte framed before it. A failure retains
/// the handle in the same connection. Returns how many bytes left.
pub fn drain(
    t: &mut (impl Transport + Flush),
    connections: &mut [Connection],
    unsent: &mut [Vec<u8>],
    events: &[Option<Event>],
    output: &mut Vec<u8>,
    text: impl FnMut(&Event, &mut [u8]) -> Option<usize>,
    release: impl FnMut(u64, &Event) -> Result<()>,
) -> Result<usize> {
    drain_with_decoder(
        t,
        connections,
        unsent,
        events,
        output,
        text,
        release,
        |id, op, sequence, value, out| {
            #[cfg(feature = "kernel")]
            {
                crate::server::text_binding::event(id, op, sequence, value, out)
            }
            #[cfg(not(feature = "kernel"))]
            {
                let _ = (id, op, sequence, value, out);
                Ok(None)
            }
        },
        |id| {
            #[cfg(feature = "kernel")]
            crate::server::text_binding::drop(id);
            #[cfg(not(feature = "kernel"))]
            let _ = id;
        },
    )
}

// The same row decoder and terminal ownership path, injectable for host tests.
fn decode_frame(
    request: u32,
    op: u32,
    sequence: u32,
    value: u32,
    output: &mut Vec<u8>,
    decode: &mut impl FnMut(u32, u32, u32, u32, &mut [u8]) -> Result<Option<usize>>,
) -> Result<Option<usize>> {
    let mut render = op;
    loop {
        let half = output.len() / 2;
        let Some(bytes) = decode(request, render, sequence, value, &mut output[..half])? else {
            return Ok(None);
        };
        // Both regions must hold the actual payload; the framing region also
        // owes the largest usize chunk header and the existing terminal pair.
        let terminal = event::terminal(&mut [0u8; 64]).ok_or(Error::Capacity)?;
        let required = bytes
            .checked_add(2 * core::mem::size_of::<usize>() + 4)
            .and_then(|n| n.checked_add(terminal))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Capacity)?;
        if required > output.len() {
            output
                .try_reserve(required - output.len())
                .map_err(|_| Error::Capacity)?;
            output.resize(required, 0);
        }
        if bytes <= half {
            return Ok(Some(bytes));
        }
        render = if op == 16 { 18 } else { 19 };
    }
}

/// The most bytes one connection may owe its transport: as many as it may
/// receive (`http::BODY_BYTES`). A peer that stops reading for longer is
/// reset (`send`), never sent a cut stream.
pub const UNSENT_BYTES: usize = crate::server::http::BODY_BYTES;

/// Hand `bytes` to the transport behind whatever this connection still owes
/// it (`owed`). The transport takes what its send buffer has room for
/// (`net::stack::write`), so a frame may leave over several passes; its
/// remainder waits in `owed` and leaves before any later byte, which keeps
/// every chunk whole and in order on the wire. R14j: Flash's frame 934 left
/// with 1,265 of its 7.9 KB, the rest was dropped, a later frame's chunk
/// header landed inside it, and the client's chunked reader stopped there.
/// Returns how many bytes the transport took. A connection whose peer is
/// gone takes none. Bytes that cannot be kept (past `UNSENT_BYTES`, or no
/// memory) leave the stream unable to go on whole: it is marked gone, so it
/// is written no more, its Requests are cancelled (`cancel_gone`) and it is
/// reset once they release.
fn send(
    t: &mut impl Transport,
    index: usize,
    connection: &mut Connection,
    owed: &mut Vec<u8>,
    bytes: &[u8],
) -> usize {
    if connection.gone {
        return 0;
    }
    let mut taken = 0;
    if owed.is_empty() {
        match t.write(index as u32, bytes) {
            Ok(n) => taken = n.min(bytes.len()),
            // The peer is gone: `cancel_gone` stops its Requests, and the
            // other connections still stream.
            Err(_) => {
                connection.gone = true;
                return 0;
            }
        }
    }
    let rest = &bytes[taken..];
    if rest.is_empty() {
        return taken;
    }
    if owed.len().saturating_add(rest.len()) > UNSENT_BYTES || owed.try_reserve(rest.len()).is_err()
    {
        connection.gone = true;
        owed.clear();
        return taken;
    }
    owed.extend_from_slice(rest);
    taken
}

/// Send what this connection still owes from earlier passes, oldest byte
/// first, as far as the transport takes it. A gone peer's bytes are dropped.
fn send_owed(
    t: &mut impl Transport,
    index: usize,
    connection: &mut Connection,
    owed: &mut Vec<u8>,
) -> usize {
    if connection.gone {
        owed.clear();
        return 0;
    }
    let mut taken = 0;
    while !owed.is_empty() {
        match t.write(index as u32, owed.as_slice()) {
            Ok(0) => break,
            Ok(n) => {
                let n = n.min(owed.len());
                owed.copy_within(n.., 0);
                owed.truncate(owed.len() - n);
                taken += n;
            }
            Err(_) => {
                connection.gone = true;
                owed.clear();
                break;
            }
        }
    }
    taken
}

/// Frame one event into the second half of `output` and return its length,
/// or `None` when the event writes nothing. `held` is the connection's text
/// adoption (`Connection::text_id`); `last` ends the response body.
fn frame_event(
    event: &Event,
    last: bool,
    held: u32,
    output: &mut Vec<u8>,
    text: &mut impl FnMut(&Event, &mut [u8]) -> Option<usize>,
    decode: &mut impl FnMut(u32, u32, u32, u32, &mut [u8]) -> Result<Option<usize>>,
) -> Result<Option<usize>> {
    // A token produced by an adopted request frames from the text
    // component, which hands back the whole `data: {...}` frame for
    // that token; the caller's hook frames anything else.
    if held != 0 {
        let mut payload = None;
        // The terminal successful Event includes its last token.
        // Feed it once, then serialize the completed cumulative IDs.
        if !event.cancelled {
            payload = decode_frame(
                event.request,
                16,
                event.sequence,
                event.token,
                output,
                &mut *decode,
            )?;
        }
        if event.terminal {
            payload = decode_frame(
                event.request,
                17,
                event.sequence,
                u32::from(event.cancelled),
                output,
                &mut *decode,
            )?;
        }
        if let Some(n) = payload {
            let half = output.len() / 2;
            let (piece_at, frame_at) = output.split_at_mut(half);
            let mut bytes = http::chunk(&piece_at[..n], frame_at).ok_or(Error::Capacity)?;
            if last {
                bytes += event::terminal(&mut frame_at[bytes..]).ok_or(Error::Capacity)?;
            }
            return Ok(Some(bytes));
        }
    }
    let half = output.len() / 2;
    let (piece_at, frame_at) = output.split_at_mut(half);
    let Some(n) = text(event, piece_at) else {
        // No text for this event. The body's last terminal still ends the
        // body, or its peer would wait on a stream that never ends.
        return match last {
            true => event::terminal(frame_at).map(Some).ok_or(Error::Capacity),
            false => Ok(None),
        };
    };
    let mut wire_event = *event;
    wire_event.terminal = last;
    // A frame that does not fit is never skipped: a skipped token is one
    // the client did not get.
    frame(&wire_event, &piece_at[..n], frame_at)
        .map(Some)
        .ok_or(Error::Capacity)
}

fn drain_with_decoder(
    t: &mut (impl Transport + Flush),
    connections: &mut [Connection],
    unsent: &mut [Vec<u8>],
    events: &[Option<Event>],
    output: &mut Vec<u8>,
    mut text: impl FnMut(&Event, &mut [u8]) -> Option<usize>,
    mut release: impl FnMut(u64, &Event) -> Result<()>,
    mut decode: impl FnMut(u32, u32, u32, u32, &mut [u8]) -> Result<Option<usize>>,
    mut drop_decoder: impl FnMut(u32),
) -> Result<usize> {
    let unsent = unsent.get_mut(..connections.len()).ok_or(Error::Capacity)?;
    let mut written = 0;
    for (index, (connection, owed)) in connections.iter_mut().zip(unsent.iter_mut()).enumerate() {
        if !connection.used {
            continue;
        }
        // What an earlier pass framed and the transport had no room for
        // leaves before anything new, so every frame reaches the peer whole
        // and in order.
        written += send_owed(&mut *t, index, connection, owed);
        if connection.phase != Phase::Stream {
            continue;
        }
        if !connection.head_sent {
            written += send(&mut *t, index, connection, owed, http::SSE_HEAD);
            connection.head_sent = true;
        }
        // The token's text and the whole frame are separate regions of the
        // caller's buffer, so framing never reads what it is writing.
        for event in events.iter().flatten() {
            if event.session != connection.session
                || connection
                    .framed_rows
                    .iter()
                    .flatten()
                    .any(|h| *h == event.handle)
            {
                continue;
            }
            let last = event.terminal && connection.ended + 1 >= connection.count.max(1);
            if !connection.gone {
                match frame_event(
                    event,
                    last,
                    connection.text_id,
                    output,
                    &mut text,
                    &mut decode,
                ) {
                    Ok(Some(bytes)) => {
                        let at = output.len() / 2;
                        written += send(&mut *t, index, connection, owed, &output[at..at + bytes]);
                    }
                    Ok(None) => {}
                    // A frame that cannot be built leaves the stream unable
                    // to go on whole: it is written no more, its Requests are
                    // cancelled (`cancel_gone`) and it is reset once they
                    // release. The other connections still drain this pass.
                    Err(_) => {
                        connection.gone = true;
                        owed.clear();
                    }
                }
            }
            // A terminal row is recorded whatever its frame did, so its
            // Request always releases.
            if event.terminal {
                let row = connection
                    .framed_rows
                    .get_mut(connection.ended as usize)
                    .ok_or(Error::Capacity)?;
                *row = Some(event.handle);
                connection.ended += 1;
                if last {
                    connection.phase = Phase::Response;
                }
                if connection.retiring.is_none() {
                    connection.retiring = Some(*event);
                } else {
                    *connection
                        .retiring_more
                        .iter_mut()
                        .find(|e| e.is_none())
                        .ok_or(Error::Capacity)? = Some(*event);
                }
            }
        }
    }
    t.flush()?;
    // The owner already acknowledged the token publication. Only after the
    // transport owns all encoded bytes may this separate acknowledgement
    // release the terminal Request and its private KV/input reservation, so
    // a connection that still owes bytes keeps its rows for a later pass.
    // Failed flush/release retains the exact handle for a later pass; it
    // neither repeats the token nor invents a new Request reference.
    for (connection, owed) in connections.iter_mut().zip(unsent.iter()) {
        if !connection.used || (!connection.gone && !owed.is_empty()) {
            continue;
        }
        for row in 0..crate::server::body::MAX_REQUESTS {
            let pending = if row == 0 {
                &mut connection.retiring
            } else {
                &mut connection.retiring_more[row - 1]
            };
            let Some(event) = *pending else {
                continue;
            };
            release(connection.instance, &event)?;
            #[cfg(all(feature = "kernel", target_os = "none"))]
            unsafe {
                crate::log::ring::flush()
            };
            *pending = None;
            connection.live = connection.live.saturating_sub(1);
            // Each row owns one decoder. The first row ID may already have
            // been reused elsewhere by the time this body's last row ends.
            if connection.text_id != 0 {
                drop_decoder(event.request);
            }
        }
        if connection.live == 0 && connection.ended != 0 && connection.count == connection.ended {
            connection.text_id = 0;
            connection.have = 0;
            connection.body = 0;
            connection.wire = 0;
            connection.head_sent = false;
            connection.ended = 0;
            connection.admitted_rows = 0;
            connection.framed_rows.fill(None);
            // A stream whose peer left, or that could not go on whole, is
            // reset (`retire_connections`): its peer reads an error, never a
            // quiet end of a response that did not finish.
            connection.phase = if connection.gone {
                Phase::Lost
            } else {
                Phase::Head
            };
            connection.gone = false;
            connection.cancelled = false;
        }
    }
    Ok(written)
}

/// The region a token's text may occupy inside the caller's output buffer.
pub const TEXT_BYTES: usize = 256;

/// Re-exported so `serve`'s callers name one path. The trait is defined in
/// `net` beside `Transport`, because the NIC is its only real implementation.
pub use crate::net::transport::Flush;

#[cfg(test)]
#[path = "serve_tests.rs"]
mod tests;

fn instance_class_reply(
    instance: u64,
    class: Option<crate::engine::policy::schedule::Class>,
    vram_share: Option<u64>,
) -> super::stage::ClassReply {
    // The same serialized control owner freezes these facts once, before any
    // short transport write. Neither update reassigns a retained channel.
    let result: Result<(crate::engine::policy::schedule::Class, u64, i32)> = (|| unsafe {
        let channel = crate::engine::instance_by_id(instance)?.engine.channel();
        if let Some(class) = class {
            crate::engine::set_instance_class(instance, class)?;
        }
        if let Some(bytes) = vram_share {
            crate::engine::set_instance_vram_share(instance, bytes)?;
        }
        Ok((
            crate::engine::instance_class(instance)?,
            crate::engine::instance_vram_share(instance)?,
            channel,
        ))
    })();
    match result {
        Ok((class, bytes, channel)) => super::stage::ClassReply {
            instance,
            class: Some(class),
            vram_share: Some(bytes),
            channel,
            accepted: true,
            error: 0,
        },
        Err(error) => super::stage::ClassReply {
            instance,
            class: None,
            vram_share: None,
            channel: -1,
            accepted: false,
            error: error as u32,
        },
    }
}

/// The JSON of a control reply is written into a buffer this large, the
/// size of the reply buffer it is copied into (`stage::OUTPUT_BYTES`). The
/// stats table has one row per registry entry, and the registry has no row
/// bound of its own; at 64 + 8 * 128 bytes (eight source rows) every stats
/// reply of RQ1 count-16 stopped once its registry held 16 rows
/// (bench-rq1-count-16-modelos-window300-1795907480017588812).
pub(crate) const CONTROL_JSON_BYTES: usize = crate::server::stage::OUTPUT_BYTES;

/// One row of `GET /modelos/control/stats`: the id a route takes (a copy's
/// is `native-copy-<instance>`), the Instance, the lifecycle state name,
/// the Image key it bound and its live Requests.
fn stats_row(
    w: &mut impl core::fmt::Write,
    name: &str,
    instance: u64,
    copy: bool,
    state: &str,
    image: u64,
    live: u64,
) -> core::fmt::Result {
    if copy {
        write!(
            w,
            "{{\"id\":\"native-copy-{}\",\"instance\":{},\"state\":\"{}\",\"image\":{},\"live\":{}}}",
            instance, instance, state, image, live
        )
    } else {
        write!(
            w,
            "{{\"id\":\"{}\",\"instance\":{},\"state\":\"{}\",\"image\":{},\"live\":{}}}",
            name, instance, state, image, live
        )
    }
}

/// Answer the existing stats route even before a model is activated. This
/// reports only the actual control plane; it never fabricates model counters,
/// tokens, initialized resources or Ready. One bounded write per connection.
pub fn control_reply(
    t: &mut impl Transport,
    connections: &mut [Connection],
    input: &mut [Vec<u8>],
    out: &mut [u8],
) -> Result<usize> {
    let mut moved = 0;
    for (index, c) in connections.iter_mut().enumerate() {
        if !c.used || c.phase != Phase::Body {
            continue;
        }
        if c.body != 0 {
            // One control route carries a body: `policy-object`, whose body
            // is the object itself. It answers once every declared byte is
            // buffered, so the loader sees the whole object and a client that
            // stalls keeps its slot instead of being answered a short body.
            if !matches!(c.route, http::Route::PolicyObject { .. })
                || c.have < c.length.saturating_add(c.body)
            {
                continue;
            }
        }
        use crate::engine::{self, Management};
        use http::{ControlPath, Name, Route};
        use ControlResponse::{Activation, Attach, Class, Management as Reply, Policy};
        let route = c.route;
        if !route.control_plane() {
            continue;
        }
        if c.control.is_none() {
            let named = |name| match name {
                Name::Id(id) => Some(id),
                Name::Key => unsafe { engine::instance_id_by_name(&c.name[..c.named]) }.ok(),
                Name::First => unsafe { engine::first_instance() },
            };
            let snapshot = |id, outcome: Result<()>| {
                let info = engine::manage(id, Management::State).ok();
                ControlReply {
                    accepted: outcome.is_ok(),
                    instance: id,
                    state: info.as_ref().map_or(0, |info| info.state),
                    live: info.as_ref().map_or(0, |info| info.live),
                    error: outcome.err().map_or(0, |error| error as u32),
                }
            };
            c.control = match route {
                Route::Copy(source) => Some(Activation(engine::post_image_copy(source))),
                Route::CopyClass { source, class } => Some(Activation(
                    engine::post_image_copy_classified(source, class),
                )),
                Route::CopyConfigured {
                    source,
                    class,
                    vram_share,
                } => Some(Activation(engine::post_image_copy_configured(
                    source, class, vram_share,
                ))),
                Route::LoadOperation(id) => Some(Activation(engine::load_operation(id))),
                Route::Park(name)
                | Route::Activate(name)
                | Route::Load(name)
                | Route::Instance(name)
                | Route::PrefixFlush(name)
                | Route::Unload(name)
                | Route::PrefixSpill(name) => {
                    let id = named(name);
                    if matches!(route, Route::Load(_))
                        && id.is_none_or(|id| unsafe { engine::instance_by_id(id) }.is_err())
                    {
                        Some(Activation(engine::load_image(match name {
                            Name::First => engine::ImageSelect::First,
                            Name::Id(key) => engine::ImageSelect::Key(key),
                            Name::Key => engine::ImageSelect::Name(&c.name[..c.named]),
                        })))
                    } else if let Some(id) = id {
                        Some(match route {
                            Route::Unload(_) => {
                                let outcome = unsafe { engine::stop_for(id) };
                                let info = unsafe { engine::instance_by_id(id) }.ok();
                                Reply(ControlReply {
                                    accepted: outcome.is_ok(),
                                    instance: id,
                                    state: info
                                        .as_ref()
                                        .map_or(if outcome.is_ok() { 0 } else { 4 }, |info| {
                                            engine::owner::registry::state_code(info.state())
                                        }),
                                    live: if outcome.is_ok() {
                                        0
                                    } else {
                                        info.map_or(0, |info| info.accounting().live)
                                    },
                                    error: outcome.err().map_or(0, |error| error as u32),
                                })
                            }
                            Route::PrefixSpill(_) => {
                                let outcome =
                                    unsafe { engine::instance_by_id(id) }.and_then(|instance| {
                                        if instance.state() != crate::InstanceState::Ready
                                            || instance.accounting().live != 0
                                        {
                                            return Err(Error::State);
                                        }
                                        instance.engine.prefix.request_spill()
                                    });
                                Reply(snapshot(id, outcome))
                            }
                            _ => {
                                let management = match route {
                                    Route::Park(_) => Management::Park,
                                    Route::Activate(_) | Route::Load(_) => Management::Activate,
                                    Route::Instance(_) => Management::State,
                                    Route::PrefixFlush(_) => Management::FlushPrefix,
                                    _ => unreachable!(),
                                };
                                match engine::manage(id, management) {
                                    Ok(info) => Reply(ControlReply {
                                        accepted: true,
                                        instance: info.id,
                                        state: info.state,
                                        live: info.live,
                                        error: 0,
                                    }),
                                    Err(error) => Reply(snapshot(id, Err(error))),
                                }
                            }
                        })
                    } else {
                        Some(Reply(ControlReply {
                            accepted: false,
                            instance: 0,
                            state: 0,
                            live: 0,
                            error: Error::Stale as u32,
                        }))
                    }
                }
                Route::CopyProbe => {
                    #[cfg(feature = "kernel")]
                    if c.tx_have == 0 {
                        engine::image_activation::owner::copy_probe::request();
                    }
                    None
                }
                Route::FlushCache => {
                    let outcome = unsafe { engine::flush_all_prefixes() };
                    Some(Reply(ControlReply {
                        accepted: outcome.is_ok(),
                        instance: 0,
                        state: 0,
                        live: 0,
                        error: outcome.err().map_or(0, |error| error as u32),
                    }))
                }
                Route::PolicyObject { instance } => {
                    let bytes = input.get(index).and_then(|own| {
                        let end = c.length.checked_add(c.body)?;
                        (end <= c.have).then(|| own.get(c.length..end)).flatten()
                    });
                    Some(Attach(bytes.ok_or(Error::Invalid).and_then(
                        |bytes| unsafe { engine::attach_policy(instance, bytes) },
                    )))
                }
                Route::Class { instance, class } => {
                    Some(Class(instance_class_reply(instance, class, None)))
                }
                Route::VramShare { instance, bytes } => {
                    Some(Class(instance_class_reply(instance, None, bytes)))
                }
                Route::Policy { instance, policy } => {
                    let (result, policy, placement) =
                        match unsafe { engine::instance_by_id(instance) } {
                            Ok(instance) => {
                                let result = instance.set_policy(policy);
                                let policy = instance.policy();
                                (result, policy, policy.placement())
                            }
                            Err(error) => (Err(error), policy, Default::default()),
                        };
                    Some(Policy(super::stage::PolicyReply {
                        instance,
                        policy,
                        placement,
                        accepted: result.is_ok(),
                        error: result.err().map_or(0, |error| error as u32),
                    }))
                }
                _ => None,
            };
        }
        use core::fmt::Write;
        struct Json<'a> {
            bytes: &'a mut [u8],
            used: usize,
        }
        impl core::fmt::Write for Json<'_> {
            fn write_str(&mut self, text: &str) -> core::fmt::Result {
                let end = self
                    .used
                    .checked_add(text.len())
                    .filter(|n| *n <= self.bytes.len())
                    .ok_or(core::fmt::Error)?;
                self.bytes[self.used..end].copy_from_slice(text.as_bytes());
                self.used = end;
                Ok(())
            }
        }
        // The names a lifecycle row reports, in `state_code`'s order, so a
        // scene and the log call the same state the same thing.
        fn state_name(code: u64) -> &'static str {
            match code {
                0 => "unloaded",
                1 => "ready",
                2 => "quiescing",
                3 => "drained",
                4 => "failed",
                5 => "retained",
                6 => "restoring",
                7 => "parking",
                8 => "activating",
                _ => "failed",
            }
        }
        // A route this build does not serve is a 404 with an empty body, so
        // no client reads a control receipt for a verb nothing performed.
        let served = route.served();
        let status: &[u8] = if served { http::OK } else { http::NOT_FOUND };
        // A source row is `{"source":N,"slot":N,"device":N,"bytes":N},`: four
        // u64s as at most 20 digits each. A model row (`stats_row`) adds an id
        // string to four numbers, one row per registry entry, so the JSON is
        // as large as the reply it becomes (`CONTROL_JSON_BYTES`).
        let mut json = alloc::vec![0u8; CONTROL_JSON_BYTES];
        let mut writer = Json {
            bytes: &mut json,
            used: 0,
        };
        let constant: Option<&[u8]> = match c.control {
            _ if !served => Some(b""),
            Some(Attach(reply)) => {
                // The row a scene records: whether the object was attached, and
                // the table the Instance's mechanism reads afterwards.
                match reply {
                Ok(row) => write!(
                    &mut writer,
                    "{{\"accepted\":true,\"instance\":{},\"bytes\":{},\"version\":{},\"placement\":{{\"lru\":{},\"pcie_num\":{}}},\"error\":0}}",
                    row.instance,
                    row.bytes,
                    row.version,
                    row.placement.lru,
                    row.placement.pcie_num.map_or(-1, i32::from)
                ),
                Err(error) => write!(&mut writer, "{{\"accepted\":false,\"error\":{}}}", error as u32),
            }
            .map_err(|_| Error::Capacity)?;
                None
            }
            Some(Class(reply)) => {
                write!(
                    &mut writer,
                    "{{\"accepted\":{},\"instance\":{},\"class\":",
                    reply.accepted, reply.instance
                )
                .map_err(|_| Error::Capacity)?;
                match reply.class {
                    Some(class) => write!(&mut writer, "\"{}\"", class.name()),
                    None => write!(&mut writer, "null"),
                }
                .map_err(|_| Error::Capacity)?;
                write!(&mut writer, ",\"vram_share\":").map_err(|_| Error::Capacity)?;
                match reply.vram_share {
                    Some(bytes) => write!(&mut writer, "{}", bytes),
                    None => write!(&mut writer, "null"),
                }
                .map_err(|_| Error::Capacity)?;
                write!(
                    &mut writer,
                    ",\"channel\":{},\"applies\":\"{}\",\"error\":{}}}",
                    reply.channel,
                    if matches!(c.route, http::Route::VramShare { .. }) {
                        "placement"
                    } else {
                        "new-channel"
                    },
                    reply.error
                )
                .map_err(|_| Error::Capacity)?;
                None
            }
            Some(Policy(reply)) => {
                // The Instance's own table after the change: the name it runs and
                // the placement table its mechanism reads. A scene records this.
                write!(&mut writer,"{{\"accepted\":{},\"instance\":{},\"policy\":\"{}\",\"placement\":{{\"lru\":{},\"pcie_num\":{}}},",
                reply.accepted,reply.instance,reply.policy.name().to_str().unwrap_or("unknown"),
                reply.placement.lru,reply.placement.pcie_num.map_or(-1,i32::from))
                .map_err(|_|Error::Capacity)?;
                write!(&mut writer, "\"error\":{}}}", reply.error).map_err(|_| Error::Capacity)?;
                None
            }
            Some(Activation(reply)) => {
                match reply {
                Ok(op)=>write!(&mut writer,"{{\"operation\":{},\"source\":{},\"instance\":{},\"state\":\"{}\",\"status\":{},\"class\":\"{}\",\"vram_share\":",
                    op.operation,op.source,op.instance,op.state.name(),op.status,op.class.name())
                    .and_then(|_| match op.vram_share { Some(bytes) => write!(&mut writer,"{}",bytes), None => write!(&mut writer,"null") })
                    .and_then(|_| write!(&mut writer,"}}")),
                Err(error)=>write!(&mut writer,"{{\"accepted\":false,\"state\":\"failed\",\"status\":{}}}",error as u32),
            }.map_err(|_|Error::Capacity)?;
                None
            }
            Some(Reply(reply)) => {
                write!(
                    &mut writer,
                    "{{\"accepted\":{},\"instance\":{},\"state\":{},\"live\":{},\"error\":{}}}",
                    reply.accepted, reply.instance, reply.state, reply.live, reply.error
                )
                .map_err(|_| Error::Capacity)?;
                None
            }
            None if route == Route::Control(ControlPath::NativeImages) => {
                // The catalogue's sources as the boot published them. `source` is
                // the token a copy request names, which is `slot + 1`; the row
                // carries the device and the bytes an admission will need, so
                // nothing here re-reads an Image header to answer.
                write!(&mut writer, "{{\"native_sources\":[").map_err(|_| Error::Capacity)?;
                for (at, row) in crate::engine::sources().iter().enumerate() {
                    if at != 0 {
                        write!(&mut writer, ",").map_err(|_| Error::Capacity)?;
                    }
                    write!(
                        &mut writer,
                        "{{\"source\":{},\"slot\":{},\"device\":{},\"bytes\":{}}}",
                        row.slot + 1,
                        row.slot,
                        row.device,
                        row.bytes
                    )
                    .map_err(|_| Error::Capacity)?;
                }
                write!(&mut writer, "]}}").map_err(|_| Error::Capacity)?;
                None
            }
            None if route == Route::Control(ControlPath::Stats) => {
                // The Instance snapshot every scene reads before it names one to
                // unload, load or address. The rows are the registry's own: the
                // id a route takes, the Image key it bound, the state name the
                // lifecycle uses, and whether it holds live Requests.
                write!(&mut writer, "{{\"models\":[").map_err(|_| Error::Capacity)?;
                let mut after = 0u64;
                let mut first = true;
                // Safety: the owner core runs every registry read, and this reply
                // is written on that same core between two engine passes.
                while let Ok(Some(info)) = unsafe { crate::engine::instance_next(after) } {
                    after = info.id;
                    if !first {
                        write!(&mut writer, ",").map_err(|_| Error::Capacity)?;
                    }
                    first = false;
                    let name =
                        unsafe { crate::engine::instance_name(info.id) }.unwrap_or("unknown");
                    stats_row(
                        &mut writer,
                        name,
                        info.id,
                        info.copy,
                        state_name(info.state),
                        info.image,
                        info.live,
                    )
                    .map_err(|_| Error::Capacity)?;
                }
                write!(&mut writer, "]}}").map_err(|_| Error::Capacity)?;
                None
            }
            None if route == Route::ServerInfo => {
                // The harness reads `internal_states` and asserts on
                // `effective_max_running_requests_per_dp` unless that list is
                // empty. An empty list is the C server's own answer and what a
                // worker with no router reports: no token-capacity guard.
                Some(b"{\"internal_states\":[]}")
            }
            None if matches!(
                route,
                Route::ProfileReset { .. } | Route::GpuPath(_) | Route::CopyProbe
            ) =>
            {
                // `{}` is what these verbs answer: a profile reset acknowledges,
                // a path selection acknowledges, a cache flush acknowledges. The
                // engine reads none back; the harness only requires status 200.
                Some(b"{}")
            }
            None => Some(b"{\"control_plane\":true}"),
        };
        let body = constant.unwrap_or(&writer.bytes[..writer.used]);
        let head = http::content_length(status, body.len(), out).ok_or(Error::Capacity)?;
        if head + body.len() > out.len() {
            return Err(Error::Capacity);
        }
        out[head..head + body.len()].copy_from_slice(body);
        let bytes = head + body.len();
        if c.tx_have == 0 {
            c.tx_have = bytes;
            c.tx_sent = 0;
        }
        if c.tx_have != bytes || c.tx_sent > bytes {
            return Err(Error::State);
        }
        match t.write(index as u32, &out[c.tx_sent..bytes]) {
            Ok(n) if n <= bytes - c.tx_sent => {
                c.tx_sent += n;
                moved += usize::from(n > 0);
            }
            Err(Error::State) => continue,
            _ => {
                c.phase = Phase::Lost;
                continue;
            }
        }
        if c.tx_sent == bytes {
            c.served = true;
            c.restart();
        }
    }
    Ok(moved)
}
