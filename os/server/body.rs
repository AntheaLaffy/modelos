// SPDX-License-Identifier: MIT
//! The `/generate` body: a word-aligned batch of Requests, validated whole.
//!
//! A body is little-endian `u32` words throughout:
//!
//! ```text
//! word 0   magic      0x31534f4d  ("MOS1")
//! word 1   version    9
//! word 2   payload    body bytes beyond the 16-byte header
//! word 3   count      Requests in this body, 1..=batch
//! then, `count` times:
//!   word    id        Request identifier, nonzero, unique in the body
//!   word    tokens    prompt length
//!   word    budget    output tokens requested
//!   words   prompt[tokens]
//! ```
//!
//! Everything is checked before anything is admitted: a body that is short,
//! has a bad magic, a wrong payload length, a count beyond the Instance's
//! admission capacity, a repeated nonzero id, a zero budget, or a Request
//! whose prompt runs past the body is refused as a whole. Admission then sees
//! a body it can trust, and a partially-admitted batch never exists.
//!
//! An id of 0 is the tokenizer's before adoption: the text component writes
//! digits and assigns each Request its slot, so the owner reads ids only
//! after the adopt. Two nonzero ids the same is still a fault, because one
//! of them would be unreachable.

use crate::{Error, Result};

/// `"MOS1"` in the byte order the body uses.
pub const MAGIC: u32 = 0x3153_4f4d;
/// The body version this decoder accepts.
pub const VERSION: u32 = 9;
/// Words before the first Request: magic, version, payload, count.
pub const HEADER_WORDS: usize = 4;
/// Words per Request before its prompt: id, tokens, budget.
pub const REQUEST_WORDS: usize = 3;

/// One Request as the body carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request<'a> {
    pub id: u32,
    pub tokens: u32,
    pub budget: u32,
    pub prompt: &'a [u32],
}

/// A body's Requests, borrowing the body's own words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Body<'a> {
    pub requests: &'a [Request<'a>],
    /// The words the body occupied, for a caller that keeps the raw bytes.
    pub words: usize,
}

/// The body as words. A length that is not a multiple of four cannot be a
/// valid body, because every field is a word.
pub fn words(body: &[u8]) -> Result<&[u32]> {
    if body.len() < HEADER_WORDS * 4 || body.len() % 4 != 0 {
        return Err(Error::Invalid);
    }
    // Safety: alignment is handled by reading bytes; length is a multiple of
    // four and the source is at least that long. The result borrows `body`.
    let address = body.as_ptr() as usize;
    if address % 4 != 0 {
        // A body copied into an unaligned buffer is still decodable, just not
        // as a slice; the caller's buffers are words, so refuse the odd case
        // rather than allocate in a no-alloc runtime.
        return Err(Error::Invalid);
    }
    Ok(unsafe { core::slice::from_raw_parts(body.as_ptr() as *const u32, body.len() / 4) })
}

/// Decode and validate a body. `batch` is the Instance's admission capacity,
/// which bounds `count`; `storage` holds the decoded Requests and must have
/// room for `count`. The runtime has no allocator, so the caller brings it.
pub fn decode<'a>(
    body: &'a [u8],
    batch: usize,
    storage: &'a mut [Request<'a>],
) -> Result<Body<'a>> {
    decode_words(words(body)?, body, batch, storage)
}

/// The same validation over words the caller already has aligned.
///
/// `body` is the bytes those words came from, for the payload bound; the
/// words may be a copy, which is what a body after an unaligned HTTP head
/// needs. `decode` is this function plus `words`.
pub fn decode_words<'a>(
    raw: &'a [u32],
    body: &[u8],
    batch: usize,
    storage: &'a mut [Request<'a>],
) -> Result<Body<'a>> {
    if raw[0] != MAGIC || raw[1] != VERSION {
        return Err(Error::Invalid);
    }
    // The payload word counts everything after the 16-byte header.
    if raw[2] as usize != body.len() - HEADER_WORDS * 4 {
        return Err(Error::Invalid);
    }
    let count = raw[3] as usize;
    if count == 0 || count > batch {
        return Err(Error::Invalid);
    }
    if count > MAX_REQUESTS {
        return Err(Error::Capacity);
    }

    if storage.len() < count {
        return Err(Error::Capacity);
    }
    let mut at = HEADER_WORDS;
    for index in 0..count {
        if at + REQUEST_WORDS > raw.len() {
            return Err(Error::Invalid);
        }
        let id = raw[at];
        let tokens = raw[at + 1] as usize;
        let budget = raw[at + 2];
        let start = at + REQUEST_WORDS;
        // Empty prompts, zero output budgets and body overruns are refused
        // before any row is admitted.
        // Adoption assigns an ID from the serving owner's decoder table,
        // which can outgrow the number of rows in this one body. The ID is
        // an identity, never an index into `storage`.
        if tokens == 0 || budget == 0 || start + tokens > raw.len() {
            return Err(Error::Invalid);
        }
        // Ids name Requests within one session once assigned, so a repeated
        // nonzero id would leave the second Request unreachable. Zero is
        // every row before adoption, so it repeats by definition.
        if id != 0 && storage[..index].iter().any(|earlier| earlier.id == id) {
            return Err(Error::Invalid);
        }
        storage[index] = Request {
            id,
            tokens: tokens as u32,
            budget,
            prompt: &raw[start..start + tokens],
        };
        at = start + tokens;
    }
    // Trailing words mean the body and its declared payload disagree.
    if at != raw.len() {
        return Err(Error::Invalid);
    }
    Ok(Body {
        requests: &storage[..count],
        words: raw.len(),
    })
}

/// The body's bytes as words, copied into the caller's storage.
///
/// A body follows an HTTP head in the same buffer, so its start is not
/// word-aligned and it cannot be read as a `u32` slice in place. This copies
/// each word into storage the caller owns - no allocation, and the decoder's
/// own `decode` then validates it unchanged. Returns the word count, which is
/// also `decode`'s payload bound.
pub fn align(body: &[u8], out: &mut [u32]) -> Result<usize> {
    let count = body.len() / 4;
    if body.len() % 4 != 0 || count > out.len() {
        return Err(Error::Capacity);
    }
    for (at, chunk) in body.chunks_exact(4).enumerate() {
        out[at] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(count)
}

/// The Requests one body may carry, matching the owner's per-session limit.
pub const MAX_REQUESTS: usize = 128;

#[cfg(test)]
#[path = "body_tests.rs"]
mod tests;
