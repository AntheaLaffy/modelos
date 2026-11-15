// SPDX-License-Identifier: MIT
//! The text component, as the serving stage's token producer.
//!
//! `os/server/text` is the one part of the server built over `std`: it carries
//! the tokenizer and the SSE encoders, built as a staticlib and merged into the
//! role's runtime object. Its entries are `mos_text_*`, so this module is the
//! whole of the binding - one call per method, and a result code turned into
//! the crate's `Error`.
//!
//! `http_event` is the stage `serve::drain` frames from: it takes a token and
//! hands back the frame the peer receives, already `data: {...}\n\n`.

use crate::{Error, Result};

extern "C" {
    /// Bind one Image's tokenizer part to `binding`, with `slots` decoder
    /// slots.
    fn mos_text_init(json: *const u8, bytes: usize, slots: usize, binding: usize) -> i32;
    /// The encoder's wire for a whole body, written into `output`.
    fn mos_text_http_prepare(body: *const u8, bytes: usize, output: *mut u8, capacity: usize, binding: usize) -> i32;
    /// Adopt a prepared wire, giving each row its decoder slot; the slot is
    /// written back into the row's first word, one based.
    fn mos_text_http_adopt(wire: *mut u8, bytes: usize, binding: usize) -> i32;
    /// One decoder slot's next frame: `op` 16 is a token, 17 the terminator
    /// with `value` 0 for length and 1 for an abort.
    fn mos_text_http_event(id: u32, op: u32, value: u32, output: *mut u8, capacity: usize) -> i32;
    /// Slots a request can still be given.
    fn mos_text_http_available() -> usize;
    /// Release the decoder `id` names, so the slot serves a later request.
    fn mos_text_http_drop(id: u32);
}

/// The frame a token is written as, into `out`.
///
/// `Ok(None)` when the component has nothing to say about the token, which
/// happens only if the slot was released under the event.
pub fn event(id: u32, op: u32, value: u32, out: &mut [u8]) -> Result<Option<usize>> {
    // Safety: `out` is the caller's writable slice and `capacity` is its
    // length, which is the contract the entry states.
    let bytes = unsafe { mos_text_http_event(id, op, value, out.as_mut_ptr(), out.len()) };
    if bytes >= 0 {
        return Ok(Some(bytes as usize));
    }
    match bytes {
        // No slot for this id: the request already finished.
        -7 => Ok(None),
        other => Err(status_of(other)),
    }
}

/// Bind one Image's tokenizer part. Called once, at `text_owner`.
pub fn init(part: &[u8], slots: usize, binding: usize) -> Result<()> {
    // Safety: `part` is the Image's live mapped bytes, which outlive the call
    // because the component copies what it needs.
    let status = unsafe { mos_text_init(part.as_ptr(), part.len(), slots, binding) };
    if status == 0 {
        Ok(())
    } else {
        Err(status_of(status))
    }
}

/// A body's wire, prepared for this tokenizer and adopted with a decoder slot
/// per row. Returns the first row's slot, one based.
///
/// The wire is the component's own `#[repr(C)]` word stream: a prepared row
/// carries the prompt's tokens and budget, and adoption writes the decoder
/// slot into its first word. `wire` must be word-aligned, which is why it is
/// a `&mut [u32]`.
pub fn open(body: &[u8], wire: &mut [u32], binding: usize) -> Result<u32> {
    let mut bytes = wire.len() * 4;
    // Safety: `body` is readable for its length and `wire` is writable for
    // `bytes`, which is what both entries state.
    let prepared = unsafe {
        mos_text_http_prepare(body.as_ptr(), body.len(), wire.as_mut_ptr().cast(), bytes, binding)
    };
    if prepared < 0 {
        return Err(status_of(prepared));
    }
    bytes = prepared as usize;
    // Safety: as above; the prepared length is what the component wrote.
    let adopted = unsafe { mos_text_http_adopt(wire.as_mut_ptr().cast(), bytes, binding) };
    if adopted < 0 {
        return Err(status_of(adopted));
    }
    // The first row's slot is at word 4: the header is four words, and each
    // row begins with the slot adoption wrote.
    if bytes < 20 {
        return Err(Error::Invalid);
    }
    Ok(wire[4])
}

/// Slots still available for a new request.
pub fn available() -> usize {
    // Safety: no arguments; the component only reads its own table.
    unsafe { mos_text_http_available() }
}

/// Release a request's decoder slot.
pub fn drop(id: u32) {
    // Safety: as above.
    unsafe { mos_text_http_drop(id) }
}

/// A component result code, as the crate's failure class.
///
/// The component numbers its own failures: -5 is a frame that did not fit,
/// -6 a state it refuses and -7 an id with no slot (which `event` reports as
/// `Ok(None)`). The numbers are the component's, checked here rather than
/// passed through, so the serving stage reads one error type.
fn status_of(code: i32) -> Error {
    match -code {
        5 => Error::Capacity,
        6 => Error::State,
        _ => Error::Invalid,
    }
}