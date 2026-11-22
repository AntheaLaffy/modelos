// SPDX-License-Identifier: MIT
//! The SSE frames `/generate` writes: one per token, then the terminal pair.
//!
//! The wire format is the one the C owner emitted, unchanged: each output
//! token is `data: <text>\n\n`, and a finished request ends with
//! `data: [DONE]\n\n` followed by the chunked body's terminating zero chunk.
//! A reader written against the old server keeps working, which is why the
//! bytes are pinned by test rather than paraphrased here.

/// One token's frame, as the body of a single HTTP chunk.
pub const EVENT_PREFIX: &[u8] = b"data: ";
/// Closes one event, one blank line after the payload.
pub const EVENT_SUFFIX: &[u8] = b"\n\n";

/// The terminal event a finished request ends with.
pub const DONE: &[u8] = b"[DONE]";

/// What one event frame costs, before the chunk header.
pub const fn event_bytes(text: usize) -> usize {
    EVENT_PREFIX.len() + text + EVENT_SUFFIX.len()
}

/// Write one token's event into `out`. Returns the frame's length, or `None`
/// when `out` is too small to hold it - the owner then waits for a flush
/// instead of truncating a token.
pub fn event(text: &[u8], out: &mut [u8]) -> Option<usize> {
    let total = event_bytes(text.len());
    if out.len() < total {
        return None;
    }
    out[..EVENT_PREFIX.len()].copy_from_slice(EVENT_PREFIX);
    let at = EVENT_PREFIX.len();
    out[at..at + text.len()].copy_from_slice(text);
    let tail = at + text.len();
    out[tail..tail + EVENT_SUFFIX.len()].copy_from_slice(EVENT_SUFFIX);
    Some(total)
}

/// The frames a finished request ends with: the done event as one chunk, then
/// the zero chunk that ends the body.
pub fn terminal(out: &mut [u8]) -> Option<usize> {
    let mut scratch = [0u8; 64];
    let frame = event(DONE, &mut scratch)?;
    let written = crate::server::http::chunk(&scratch[..frame], out)?;
    let end = written + crate::server::http::CHUNK_END.len();
    if out.len() < end {
        return None;
    }
    out[written..end].copy_from_slice(crate::server::http::CHUNK_END);
    Some(end)
}

/// A token's text may contain bytes an SSE reader treats as a frame boundary.
/// A newline inside the payload would split one event into two, so it is
/// escaped the way the C owner did: the payload is JSON-encoded upstream, so
/// `\n` never appears raw. This reports whether `text` is safe as it stands.
pub fn safe(text: &[u8]) -> bool {
    !text.iter().any(|&byte| byte == b'\n' || byte == b'\r')
}

#[cfg(test)]
#[path = "event_tests.rs"]
mod tests;
