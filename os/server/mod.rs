// SPDX-License-Identifier: MIT
//! The one HTTP server inside the Image: connection framing, the routes the
//! owner answers, and the SSE frames `/generate` writes.
pub mod body;
pub mod http;
pub mod serve;
/// The owner loop's serving stage: accept, read, admit, drain.
pub mod stage;
/// The token producer `stage::drain` frames from: the `mos_text_*` binding.
pub mod text_binding;

#[cfg(test)]
#[path = "http_tests.rs"]
mod http_tests;

/// Initialize an admitted Image's text binding once, in the server that owns it.
/// The startup caller supplies the Image identity and keeps tokenizer bytes
/// alive for this call; reactivation reuses the already retained text binding.
pub fn register_text(tokenizer: &[u8], key: u64) -> crate::Result<()> {
    text_binding::reserve_heap(tokenizer.len())?;
    text_binding::init(tokenizer, stage::MIN_CONNECTIONS, key as usize)
}
