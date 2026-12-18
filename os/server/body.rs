// SPDX-License-Identifier: MIT
//! The `/generate` body: a word-aligned batch of Requests, validated whole.
//!
//! A body is little-endian `u32` words throughout:
//!
//! ```text
//! word 0   magic      0x31534f4d  ("MOS1")
//! word 1   version    10
//! word 2   payload    body bytes beyond the 16-byte header
//! word 3   count      Requests in this body, 1..=batch
//! then, `count` times:
//!   word    id        Request identifier, nonzero, unique in the body
//!   word    tokens    prompt length
//!   word    budget    output tokens requested
//!   words   sampling  temperature and top_p as f32 bits, seed low and high words
//!   words   prompt[tokens]
//! ```
//!
//! Validate the complete wire layout before admitting its rows. A refused
//! admission retains its suffix. Text encoding assigns decoder IDs before Core reads the wire.

use crate::engine::Sampling;
use crate::{Error, Result};

/// `"MOS1"` in the byte order the body uses.
pub const MAGIC: u32 = 0x3153_4f4d;
/// The body version this decoder accepts.
pub const VERSION: u32 = 10;
/// Words before the first Request: magic, version, payload, count.
pub const HEADER_WORDS: usize = 4;
/// Words per Request before its prompt: id, tokens, budget, temperature, top_p, seed low and high.
pub const REQUEST_WORDS: usize = 7;

/// One Request as the body carries it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Request<'a> {
    pub id: u32,
    pub budget: u32,
    pub sampling: Sampling,
    pub prompt: &'a [u32],
}

/// Validate a complete body on first entry (`pending == None`). Later calls
/// decode only its retained, already-validated suffix of `pending` rows.
pub fn decode<'a>(
    raw: &'a [u32],
    pending: Option<usize>,
    storage: &'a mut [Request<'a>],
) -> Result<&'a [Request<'a>]> {
    let validate = pending.is_none();
    let (raw, count) = if let Some(count) = pending {
        (raw, count)
    } else {
        if raw.len() < HEADER_WORDS
            || raw[0] != MAGIC
            || raw[1] != VERSION
            || raw[2] as usize != (raw.len() - HEADER_WORDS) * size_of::<u32>()
            || raw[3] == 0 || raw[3] as usize > MAX_REQUESTS
        {
            return Err(Error::Invalid);
        }
        (&raw[HEADER_WORDS..], raw[3] as usize)
    };
    if storage.len() < count {
        return Err(Error::Capacity);
    }
    let mut at = 0;
    for index in 0..count {
        if validate && at + REQUEST_WORDS > raw.len() {
            return Err(Error::Invalid);
        }
        let id = raw[at];
        let tokens = raw[at + 1] as usize;
        let budget = raw[at + 2];
        let sampling = Sampling {
            temperature: f32::from_bits(raw[at + 3]),
            top_p: f32::from_bits(raw[at + 4]),
            seed: u64::from(raw[at + 5]) | u64::from(raw[at + 6]) << 32,
        };
        let start = at + REQUEST_WORDS;
        // Empty prompts, zero output budgets and body overruns are refused before any row is
        // admitted.
        if validate && (tokens == 0 || budget == 0 || !sampling.is_valid() || start + tokens > raw.len()) {
            return Err(Error::Invalid);
        }
        // Ids name Requests within one session once assigned, so a repeated nonzero id would
        // leave the second Request unreachable.
        if validate && id != 0 && storage[..index].iter().any(|earlier| earlier.id == id) {
            return Err(Error::Invalid);
        }
        storage[index] = Request {
            id,
            budget,
            sampling,
            prompt: &raw[start..start + tokens],
        };
        at = start + tokens;
    }
    // Trailing words mean the body and its declared payload disagree.
    if validate && at != raw.len() {
        return Err(Error::Invalid);
    }
    Ok(&storage[..count])
}

/// The Requests one body may carry, matching the owner's per-session limit.
pub const MAX_REQUESTS: usize = 128;

#[cfg(test)]
#[path = "body_tests.rs"]
mod tests;
