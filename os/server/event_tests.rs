// SPDX-License-Identifier: MIT
//! Events: the SSE frames a completion publishes.
extern crate std;

use super::*;

#[test]
fn a_token_frame_is_the_wire_format_the_c_owner_emitted() {
    let mut out = [0u8; 64];
    let n = event(b"hello", &mut out).unwrap();
    assert_eq!(&out[..n], b"data: hello\n\n");
}

#[test]
fn a_frame_that_does_not_fit_is_refused_not_truncated() {
    let mut small = [0u8; 8];
    assert_eq!(event(b"hello", &mut small), None);
    let mut exact = [0u8; 13];
    assert_eq!(event(b"hello", &mut exact), Some(13));
}
#[test]
fn the_terminal_frames_end_the_chunked_body() {
    let mut out = [0u8; 64];
    let n = terminal(&mut out).unwrap();
    let payload = event_bytes(DONE.len());
    // 14 payload bytes is "e" in hex, then the zero chunk ends the body.
    assert!(out[..n].starts_with(b"e\r\ndata: [DONE]"));
    assert!(out[..n].ends_with(b"0\r\n\r\n"));
    assert_eq!(payload, 14);
}

#[test]
fn a_terminal_that_does_not_fit_is_refused() {
    let mut small = [0u8; 10];
    assert_eq!(terminal(&mut small), None);
}

#[test]
fn a_payload_with_a_raw_newline_is_not_safe_as_a_frame() {
    assert!(safe(b"hello"));
    assert!(!safe(b"a\nb"));
    assert!(!safe(b"a\rb"));
}
