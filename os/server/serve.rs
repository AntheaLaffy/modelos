// SPDX-License-Identifier: MIT
//! The serving stage around the owner loop: accept, read, admit, stream.
//!
//! `sched::Connection` is the state one connection passes through and
//! `http`/`body`/`event` are the pure parsers and framers. This is the step
//! that advances a connection from one to the next, using whatever transport
//! the caller supplies. It keeps no storage of its own, so the owner's one
//! set of connections and buffers is the only one there is.

use crate::engine::{EngineEvent as Event, EnginePort as Engine, PortInstance as Instance};
pub use crate::net::Transport;
use crate::server::body::{self, Request};
use crate::server::http::{self, Progress};
use crate::server::stage::{Connection, Phase, Refusal};
use crate::{Error, Result};
use alloc::vec::Vec;
use core::fmt::{self, Write};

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
pub fn read(t: &mut impl Transport, connections: &mut [Connection], now: u64) -> Result<usize> {
    use crate::server::stage::INPUT_BYTES;
    let mut moved = 0;
    for (index, connection) in connections.iter_mut().enumerate() {
        if !connection.used || !matches!(connection.phase, Phase::Head | Phase::Body) {
            continue;
        }
        let own = &mut connection.input;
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
                        continue;
                    }
                }
                Ok(n) => {
                    connection.have += n;
                    connection.arrival = now;
                }
                Err(Error::State) => {
                    if connection.have == 0 {
                        *own = Vec::new();
                        continue;
                    }
                }
                Err(error) => {
                    connection.phase = Phase::Lost;
                    return Err(error);
                }
            }
        }
        if connection.phase == Phase::Head {
            match http::head(&own[..connection.have], connection.have, INPUT_BYTES) {
                Progress::Complete {
                    route,
                    body,
                    used,
                    name,
                    deadline_ms,
                    token_interval_ms,
                } => {
                    connection.length = used;
                    connection.route = route;
                    connection.body = body;
                    connection.request_deadline = deadline_ms.map_or(0, |ms| {
                        now.saturating_add(ms.saturating_mul(1_000_000)).max(1)
                    });
                    connection.token_interval =
                        token_interval_ms.unwrap_or(0).saturating_mul(1_000_000);
                    connection.name[..name.len()].copy_from_slice(name);
                    connection.named = name.len();
                    connection.phase = Phase::Body;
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
        if !c.used || c.live != 0 || c.text_id != 0 {
            continue;
        }
        let lost = c.phase == Phase::Lost;
        if !lost && !c.unsent.is_empty() {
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
        let old_end = range.end;
        let input = &mut connection.input;
        let (count, id) = encode(
            input.get(range).ok_or(Error::Invalid)?,
            &mut words[..capacity],
        )?;
        connection.text_id = id;
        let bytes = count
            .checked_mul(4)
            .filter(|_| count <= capacity)
            .ok_or(Error::Capacity)?;
        let end = connection.length + bytes;
        let required = end + (connection.have - old_end);
        if required > input.len() {
            input
                .try_reserve_exact(required - input.len())
                .map_err(|_| Error::Capacity)?;
            input.resize(required, 0);
        }
        input.copy_within(old_end..connection.have, end);
        for (raw, word) in input[connection.length..end]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(words)
        {
            *raw = word.to_le_bytes();
        }
        connection.wire = bytes;
        connection.have = required;
        connection.phase = Phase::Adopt;
        return Ok(count);
    }
    let range = body_range(connection).ok_or(Error::State)?;
    body::align(connection.input.get(range).ok_or(Error::Invalid)?, words)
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
/// demand (`stage::state_demand`). A full Instance (Capacity) and one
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
    now: u64,
    connection: &mut Connection,
    scratch_words: &mut [u32],
) -> Result<(usize, usize)>
where
    E: Engine,
{
    let (identity, instance) = owner;
    if !matches!(connection.phase, Phase::Body | Phase::Adopt | Phase::Stream) {
        return Err(Error::State);
    }
    connection.instance = identity;
    let admission = (|| -> Result<(usize, Option<Error>, usize, u64)> {
        let mut storage: [Request<'_>; 128] = [Request {
            id: 0,
            tokens: 0,
            budget: 0,
            prompt: &[],
        }; body::MAX_REQUESTS];
        let count_words = retain_wire(connection, scratch_words, |slice, words| {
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
        let decoded = body::decode(
            &scratch_words[..count_words],
            body::MAX_REQUESTS,
            &mut storage,
        )?;
        let pending = &decoded[connection.admitted_rows as usize..];
        let deadline = (connection.request_deadline != 0).then_some(connection.request_deadline);
        let interval = (connection.token_interval != 0).then_some(connection.token_interval);
        let queue = instance.queue();
        let mut admitted = 0;
        let mut refused = None;
        for row in pending {
            match crate::engine::admit_paced(
                instance,
                connection.session,
                row.id,
                row.prompt,
                row.budget,
                &queue,
                now,
                deadline,
                interval,
            ) {
                Ok(handle) => {
                    crate::log::defer_note(
                        b"ROLE_REQUEST_ADMITTED session=",
                        &[
                            (b"", connection.session),
                            (b" request=", u64::from(row.id)),
                            (b" handle=", u64::from(handle.slot)),
                            (b" generation=", u64::from(handle.generation)),
                            (b" prompt=", row.prompt.len() as u64),
                            (b" output=", u64::from(row.budget)),
                            (b" now_ns=", now),
                            (b" image_layout=", instance.image().identity().layout),
                        ],
                    );
                    admitted += 1;
                }
                Err(error) => {
                    refused = Some(error);
                    break;
                }
            }
        }
        connection.state_tokens = pending[admitted..].iter().fold(0u32, |sum, row| {
            sum.saturating_add(row.tokens.saturating_add(row.budget))
        });
        let refused_demand = pending
            .get(admitted)
            .map_or(0, |row| u64::from(row.tokens) + u64::from(row.budget));
        Ok((admitted, refused, decoded.len(), refused_demand))
    })();
    #[cfg(feature = "kernel")]
    if admission.is_err() && connection.phase == Phase::Body && connection.text_id != 0 {
        crate::server::text_binding::drop(connection.text_id);
        connection.text_id = 0;
    }
    let (admitted, refused, count, refused_demand) = admission?;
    if refused.is_some_and(|error| !keeps_demand(error)) {
        connection.state_tokens = 0;
    }
    // A request its Instance refuses for good before any row of its body
    // ran is answered with an explicit error (`refusal_reply`) instead of
    // waiting: past the most its Instance can hold
    // (`Instance::state_ceiling`), the answer says the context is exceeded.
    if admitted == 0 && connection.admitted_rows == 0 {
        if refused == Some(Error::Invalid) {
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
    if admitted != 0 {
        connection.phase = Phase::Stream;
    }
    Ok((admitted, usize::from(refused.is_some())))
}

// A control or refusal response uses the connection's ordinary pending bytes.
// Its snapshot is complete before the first transport attempt.
fn queue_reply(connection: &mut Connection, status: &[u8], body: &[u8]) -> Result<()> {
    let mut head = [0; 128];
    let count = http::content_length(status, body.len(), &mut head).ok_or(Error::Capacity)?;
    connection
        .unsent
        .try_reserve(count + body.len())
        .map_err(|_| Error::Capacity)?;
    connection.unsent.extend_from_slice(&head[..count]);
    connection.unsent.extend_from_slice(body);
    Ok(())
}

fn write_reply(t: &mut impl Transport, index: usize, connection: &mut Connection) -> usize {
    let count = match t.write(index as u32, &connection.unsent) {
        Ok(n) if n <= connection.unsent.len() => n,
        Err(Error::State) => return 0,
        _ => {
            lose_reply(connection);
            return 0;
        }
    };
    let left = connection.unsent.len() - count;
    connection.unsent.copy_within(count.., 0);
    connection.unsent.truncate(left);
    if left == 0 {
        #[cfg(feature = "kernel")]
        if connection.text_id != 0 {
            crate::server::text_binding::drop(connection.text_id);
        }
        connection.served = true;
        connection.restart();
    }
    usize::from(count != 0)
}

fn lose_reply(connection: &mut Connection) {
    connection.phase = Phase::Lost;
    connection.unsent.clear();
    if connection.live == 0 {
        #[cfg(feature = "kernel")]
        if connection.text_id != 0 {
            crate::server::text_binding::drop(connection.text_id);
        }
        connection.text_id = 0;
    }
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
        if conn.live != 0 {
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
        return http::terminal(out);
    }
    http::chunk_parts(&[b"data: ", text, b"\n\n"], out)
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
    events: &[Option<Event>],
    output: &mut Vec<u8>,
    text: impl FnMut(&Event, &mut [u8]) -> Option<usize>,
    release: impl FnMut(u64, &Event) -> Result<()>,
) -> Result<usize> {
    drain_with_decoder(
        t,
        connections,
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
        let terminal = http::SSE_END.len();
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
fn send(t: &mut impl Transport, index: usize, connection: &mut Connection, bytes: &[u8]) -> usize {
    let owed = &mut connection.unsent;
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
fn send_owed(t: &mut impl Transport, index: usize, connection: &mut Connection) -> usize {
    let owed = &mut connection.unsent;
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
                bytes += http::terminal(&mut frame_at[bytes..]).ok_or(Error::Capacity)?;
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
            true => http::terminal(frame_at).map(Some).ok_or(Error::Capacity),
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
    events: &[Option<Event>],
    output: &mut Vec<u8>,
    mut text: impl FnMut(&Event, &mut [u8]) -> Option<usize>,
    mut release: impl FnMut(u64, &Event) -> Result<()>,
    mut decode: impl FnMut(u32, u32, u32, u32, &mut [u8]) -> Result<Option<usize>>,
    mut drop_decoder: impl FnMut(u32),
) -> Result<usize> {
    let mut written = 0;
    for (index, connection) in connections.iter_mut().enumerate() {
        if !connection.used || !matches!(connection.phase, Phase::Stream | Phase::Response) {
            continue;
        }
        // What an earlier pass framed and the transport had no room for
        // leaves before anything new, so every frame reaches the peer whole
        // and in order.
        written += send_owed(&mut *t, index, connection);
        if connection.phase != Phase::Stream {
            continue;
        }
        if !connection.head_sent {
            written += send(&mut *t, index, connection, http::SSE_HEAD);
            connection.head_sent = true;
        }
        // The token's text and the whole frame are separate regions of the
        // caller's buffer, so framing never reads what it is writing.
        for event in events.iter().flatten() {
            if event.session != connection.session
                || connection.terminal_rows[..connection.ended as usize]
                    .iter()
                    .flatten()
                    .any(|row| row.handle == event.handle)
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
                        written += send(&mut *t, index, connection, &output[at..at + bytes]);
                    }
                    Ok(None) => {}
                    // A frame that cannot be built leaves the stream unable
                    // to go on whole: it is written no more, its Requests are
                    // cancelled (`cancel_gone`) and it is reset once they
                    // release. The other connections still drain this pass.
                    Err(_) => {
                        connection.gone = true;
                        connection.unsent.clear();
                    }
                }
            }
            // A terminal row is recorded whatever its frame did, so its
            // Request always releases.
            if event.terminal {
                let row = connection
                    .terminal_rows
                    .get_mut(connection.ended as usize)
                    .ok_or(Error::Capacity)?;
                *row = Some(*event);
                connection.ended += 1;
                if last {
                    connection.phase = Phase::Response;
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
    for connection in connections.iter_mut() {
        if !connection.used || (!connection.gone && !connection.unsent.is_empty()) {
            continue;
        }
        for event in connection.terminal_rows
            [connection.released as usize..connection.ended as usize]
            .iter()
            .flatten()
        {
            release(connection.instance, event)?;
            #[cfg(all(feature = "kernel", target_os = "none"))]
            unsafe {
                crate::log::ring::flush()
            };
            connection.released += 1;
            connection.live = connection.live.saturating_sub(1);
            // Each row owns one decoder. The first row ID may already have
            // been reused elsewhere by the time this body's last row ends.
            if connection.text_id != 0 {
                drop_decoder(event.request);
            }
        }
        if connection.live == 0 && connection.ended != 0 && connection.count == connection.ended {
            let gone = connection.gone;
            connection.restart();
            if gone {
                connection.phase = Phase::Lost;
            }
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

struct Json<'a> {
    bytes: &'a mut [u8],
    used: usize,
}

impl Write for Json<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.used + text.len();
        self.bytes
            .get_mut(self.used..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(text.as_bytes());
        self.used = end;
        Ok(())
    }
}

fn write_management(
    json: &mut Json<'_>,
    instance: u64,
    state: u64,
    live: u64,
    error: Option<Error>,
) -> fmt::Result {
    write!(json, "{{\"accepted\":{},\"instance\":{instance},\"state\":{state},\"live\":{live},\"error\":{}}}",
        error.is_none(), error.map_or(0, |error| error as u32))
}

fn write_operation(
    json: &mut Json<'_>,
    outcome: Result<crate::engine::LoadOperation>,
) -> fmt::Result {
    match outcome {
        Ok(op) => {
            write!(json, "{{\"operation\":{},\"source\":{},\"instance\":{},\"state\":\"{}\",\"status\":{},\"class\":\"{}\",\"vram_share\":",
                op.operation, op.source, op.instance, op.state.name(), op.status, op.class.name())?;
            if let Some(bytes) = op.vram_share {
                write!(json, "{bytes}")?;
            } else {
                json.write_str("null")?;
            }
            json.write_str("}")
        }
        Err(error) => write!(
            json,
            "{{\"accepted\":false,\"state\":\"failed\",\"status\":{}}}",
            error as u32
        ),
    }
}

fn write_class(
    json: &mut Json<'_>,
    instance: u64,
    class: Option<crate::engine::policy::schedule::Class>,
    share: Option<u64>,
    applies: &str,
) -> fmt::Result {
    use crate::engine;
    let result: Result<_> = (|| unsafe {
        let channel = engine::instance_by_id(instance)?.engine.channel();
        if let Some(class) = class {
            engine::set_instance_class(instance, class)?;
        }
        if let Some(share) = share {
            engine::set_instance_vram_share(instance, share)?;
        }
        Ok((
            engine::instance_class(instance)?,
            engine::instance_vram_share(instance)?,
            channel,
        ))
    })();
    match result {
        Ok((class, share, channel)) => write!(json, "{{\"accepted\":true,\"instance\":{instance},\"class\":\"{}\",\"vram_share\":{share},\"channel\":{channel},\"applies\":\"{applies}\",\"error\":0}}", class.name()),
        Err(error) => write!(json, "{{\"accepted\":false,\"instance\":{instance},\"class\":null,\"vram_share\":null,\"channel\":-1,\"applies\":\"{applies}\",\"error\":{}}}", error as u32),
    }
}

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

fn write_control(json: &mut Json<'_>, connection: &Connection) -> fmt::Result {
    use crate::engine::{self, Management};
    use http::{ControlPath, Name, Route};
    let route = connection.route;
    let name = &connection.name[..connection.named];
    match route {
        Route::Copy(source) => write_operation(json, engine::post_image_copy(source)),
        Route::CopyClass { source, class } => {
            write_operation(json, engine::post_image_copy_classified(source, class))
        }
        Route::CopyConfigured {
            source,
            class,
            vram_share,
        } => write_operation(
            json,
            engine::post_image_copy_configured(source, class, vram_share),
        ),
        Route::LoadOperation(id) => write_operation(json, engine::load_operation(id)),
        Route::Park(selector)
        | Route::Activate(selector)
        | Route::Load(selector)
        | Route::Instance(selector)
        | Route::PrefixFlush(selector)
        | Route::Unload(selector)
        | Route::PrefixSpill(selector) => {
            let id = match selector {
                Name::Id(id) => Some(id),
                Name::Key => unsafe { engine::instance_id_by_name(name) }.ok(),
                Name::First => unsafe { engine::first_instance() },
            };
            if matches!(route, Route::Load(_))
                && id.is_none_or(|id| unsafe { engine::instance_by_id(id) }.is_err())
            {
                return write_operation(
                    json,
                    engine::load_image(match selector {
                        Name::First => engine::ImageSelect::First,
                        Name::Id(key) => engine::ImageSelect::Key(key),
                        Name::Key => engine::ImageSelect::Name(name),
                    }),
                );
            }
            let Some(id) = id else {
                return write_management(json, 0, 0, 0, Some(Error::Invalid));
            };
            let error = match route {
                Route::Unload(_) => {
                    let outcome = unsafe { engine::stop_for(id) };
                    let info = unsafe { engine::instance_by_id(id) }.ok();
                    let state = info
                        .as_ref()
                        .map_or(if outcome.is_ok() { 0 } else { 4 }, |info| {
                            engine::owner::registry::state_code(info.state())
                        });
                    let live = if outcome.is_ok() {
                        0
                    } else {
                        info.map_or(0, |info| info.accounting().live)
                    };
                    return write_management(json, id, state, live, outcome.err());
                }
                Route::PrefixSpill(_) => unsafe { engine::instance_by_id(id) }
                    .and_then(|instance| {
                        if instance.state() != crate::InstanceState::Ready
                            || instance.accounting().live != 0
                        {
                            return Err(Error::State);
                        }
                        instance.engine.prefix.request_spill()
                    })
                    .err(),
                _ => {
                    let management = match route {
                        Route::Park(_) => Management::Park,
                        Route::Activate(_) | Route::Load(_) => Management::Activate,
                        Route::Instance(_) => Management::State,
                        Route::PrefixFlush(_) => Management::FlushPrefix,
                        _ => unreachable!(),
                    };
                    match engine::manage(id, management) {
                        Ok(info) => {
                            return write_management(json, info.id, info.state, info.live, None)
                        }
                        Err(error) => Some(error),
                    }
                }
            };
            let info = engine::manage(id, Management::State).ok();
            write_management(
                json,
                id,
                info.as_ref().map_or(0, |info| info.state),
                info.as_ref().map_or(0, |info| info.live),
                error,
            )
        }
        Route::FlushCache => {
            write_management(json, 0, 0, 0, unsafe { engine::flush_all_prefixes() }.err())
        }
        Route::PolicyObject { instance } => {
            let body = connection
                .input
                .get(connection.length..connection.length + connection.body);
            match body.ok_or(Error::Invalid).and_then(|bytes| unsafe { engine::attach_policy(instance, bytes) }) {
                Ok(row) => write!(json, "{{\"accepted\":true,\"instance\":{},\"bytes\":{},\"version\":{},\"placement\":{{\"lru\":{},\"pcie_num\":{}}},\"error\":0}}",
                    row.instance, row.bytes, row.version, row.placement.lru, row.placement.pcie_num.map_or(-1, i32::from)),
                Err(error) => write!(json, "{{\"accepted\":false,\"error\":{}}}", error as u32),
            }
        }
        Route::Class { instance, class } => write_class(json, instance, class, None, "new-channel"),
        Route::VramShare { instance, bytes } => {
            write_class(json, instance, None, bytes, "placement")
        }
        Route::Policy { instance, policy } => {
            let (result, policy, placement) = match unsafe { engine::instance_by_id(instance) } {
                Ok(instance) => {
                    let result = instance.set_policy(policy);
                    let policy = instance.policy();
                    (result, policy, policy.placement())
                }
                Err(error) => (Err(error), policy, Default::default()),
            };
            write!(json, "{{\"accepted\":{},\"instance\":{instance},\"policy\":\"{}\",\"placement\":{{\"lru\":{},\"pcie_num\":{}}},\"error\":{}}}",
                result.is_ok(), policy.name().to_str().unwrap_or("unknown"), placement.lru,
                placement.pcie_num.map_or(-1, i32::from), result.err().map_or(0, |error| error as u32))
        }
        Route::Control(ControlPath::NativeImages) => {
            json.write_str("{\"native_sources\":[")?;
            for (i, row) in engine::sources().iter().enumerate() {
                if i != 0 {
                    json.write_char(',')?;
                }
                write!(
                    json,
                    "{{\"source\":{},\"slot\":{},\"device\":{},\"bytes\":{}}}",
                    row.slot + 1,
                    row.slot,
                    row.device,
                    row.bytes
                )?;
            }
            json.write_str("]}")
        }
        Route::Control(ControlPath::Stats) => {
            const STATES: &[&str] = &[
                "unloaded",
                "ready",
                "quiescing",
                "drained",
                "failed",
                "retained",
                "restoring",
                "parking",
                "activating",
            ];
            json.write_str("{\"models\":[")?;
            let mut after = 0;
            while let Ok(Some(info)) = unsafe { engine::instance_next(after) } {
                if after != 0 {
                    json.write_char(',')?;
                }
                after = info.id;
                let name = unsafe { engine::instance_name(info.id) }.unwrap_or("unknown");
                let state = STATES.get(info.state as usize).copied().unwrap_or("failed");
                stats_row(json, name, info.id, info.copy, state, info.image, info.live)?;
            }
            json.write_str("]}")
        }
        Route::CopyProbe => {
            #[cfg(feature = "kernel")]
            engine::image_activation::owner::copy_probe::request();
            json.write_str("{}")
        }
        Route::ServerInfo => json.write_str("{\"internal_states\":[]}"),
        Route::ProfileReset { .. } | Route::GpuPath(_) => json.write_str("{}"),
        _ => json.write_str("{\"control_plane\":true}"),
    }
}

/// Frame and send one control or refusal response per connection.
pub fn reply(
    t: &mut impl Transport,
    connections: &mut [Connection],
    out: &mut [u8],
) -> Result<usize> {
    let mut moved = 0;
    for (index, c) in connections.iter_mut().enumerate() {
        let control = c.phase == Phase::Body
            && c.route.control_plane()
            && (c.body == 0
                || matches!(c.route, http::Route::PolicyObject { .. })
                    && c.have >= c.length.saturating_add(c.body));
        let refusal = (c.phase == Phase::Adopt).then_some(c.refusal).flatten();
        if !c.used || (!control && refusal.is_none()) {
            continue;
        }
        if c.unsent.is_empty() {
            let mut json = Json {
                bytes: out,
                used: 0,
            };
            let (status, written) = match refusal {
                Some(Refusal::KvState { instance, tokens }) => (
                    http::INSUFFICIENT_STORAGE,
                    write!(&mut json, "{{\"error\":\"kv_state_refused\",\"instance\":{instance},\"state_tokens\":{tokens}}}"),
                ),
                Some(Refusal::Context { instance, tokens, ceiling }) => (
                    http::BAD_REQUEST,
                    write!(&mut json, "{{\"error\":\"context_exceeded\",\"instance\":{instance},\"state_tokens\":{tokens},\"max_state_tokens\":{ceiling}}}"),
                ),
                Some(Refusal::Invalid { instance }) => (
                    http::BAD_REQUEST,
                    write!(&mut json, "{{\"error\":\"request_refused\",\"instance\":{instance}}}"),
                ),
                None if c.route.served() => (http::OK, write_control(&mut json, c)),
                None => (http::NOT_FOUND, Ok(())),
            };
            if written.is_err() || queue_reply(c, status, &json.bytes[..json.used]).is_err() {
                lose_reply(c);
                return Err(Error::Capacity);
            }
        }
        moved += write_reply(t, index, c);
    }
    Ok(moved)
}
