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
pub fn register_text(tokenizer: &[u8], key: u64, native: bool) -> crate::Result<()> {
    let binding = key as usize;
    text_binding::reserve_heap(tokenizer.len())?;
    text_binding::init(tokenizer, stage::MIN_CONNECTIONS, binding)?;
    let (retained, free) = if native { text_binding::memory_stats() } else { (0, 0) };
    let fields = [
        (b" binding=" as &[u8], binding as u64), (b" bytes=", tokenizer.len() as u64),
        (b" retained_object_bytes=", retained as u64), (b" free_payload_bytes=", free as u64),
    ];
    crate::log::print_fields(
        if native { b"ROLE_NATIVE_TEXT ready" } else { b"ROLE_GRAPH_TEXT ready" },
        &fields[..if native { 4 } else { 2 }],
    );
    Ok(())
}
