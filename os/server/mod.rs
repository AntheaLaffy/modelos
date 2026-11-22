// SPDX-License-Identifier: MIT
//! The one HTTP server inside the Image: connection framing, the routes the
//! owner answers, and the SSE frames `/generate` writes.
pub mod admit;
pub mod body;
pub mod event;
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
/// The startup caller supplies the Image identity/name and keeps tokenizer bytes
/// alive for this call; reactivation reuses the already retained text binding.
pub fn register_text(tokenizer: &[u8], key: u64, name: &[u8], native: bool) -> crate::Result<()> {
    let binding = usize::try_from(key).map_err(|_| crate::Error::Invalid)?;
    text_binding::reserve_heap(tokenizer.len())?;
    text_binding::init(tokenizer, stage::MIN_CONNECTIONS, binding, name)?;
    // Same owner-core diagnostics as before; this is no model readiness proof.
    unsafe {
        use crate::log::{role_hex, write_str};
        write_str(
            match native {
                true => c"ROLE_NATIVE_TEXT ready binding=",
                false => c"ROLE_GRAPH_TEXT ready binding=",
            }
            .as_ptr()
            .cast(),
        );
        role_hex(binding as u64);
        write_str(c" bytes=".as_ptr().cast());
        role_hex(tokenizer.len() as u64);
        // A native Image's binding is a KV-prefix producer, so its retained
        // bytes are the object and payload split; a graph Image keeps a
        // running bank per slot and has no payload of its own to report.
        if native {
            let (retained, free) = text_binding::memory_stats();
            write_str(c" retained_object_bytes=".as_ptr().cast());
            role_hex(retained as u64);
            write_str(c" free_payload_bytes=".as_ptr().cast());
            role_hex(free as u64);
        }
        write_str(c"; model_execution_pending\n".as_ptr().cast());
    }
    Ok(())
}
