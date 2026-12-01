// SPDX-License-Identifier: MIT
//! HTTP: request line, head and route.
extern crate std;

use super::*;

fn head(text: &str) -> (std::vec::Vec<u8>, usize) {
    let bytes = text.as_bytes().to_vec();
    let have = bytes.len();
    (bytes, have)
}

#[test]
fn a_complete_generate_head_carries_the_two_scheduling_headers() {
    for (headers, deadline, interval) in [
        ("X-Deadline-Ms: 2000\r\nX-Token-Interval-Ms: 100\r\n", Some(2000), Some(100)),
        ("x-deadline-ms: 0\r\n", Some(0), None),
        ("", None, None),
        ("X-Deadline-Ms: soon\r\nX-Token-Interval-Ms: fast\r\n", None, None),
        ("X-Deadline-Ms: 1\r\nX-Deadline-Ms: 2\r\n", None, None),
        ("X-Token-Interval-Ms: 1\r\nX-Token-Interval-Ms: 2\r\n", None, None),
        ("X-Deadline-Ms: 18446744073709551616\r\n", None, None),
    ] {
        let (bytes, have) = head(&std::format!("POST /generate/3 HTTP/1.1\r\n{headers}\r\n"));
        let http::Progress::Complete { deadline_ms, token_interval_ms, .. } =
            http::head(&bytes, have, http::HEAD_BYTES) else { panic!("complete HTTP head") };
        assert_eq!((deadline_ms, token_interval_ms), (deadline, interval));
    }
}

#[test]
fn a_control_route_needs_no_body_and_a_doubled_length_is_a_conflict() {
    let (bytes, have) = head("POST /modelos/control/drain HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, body, .. } => {
            assert_eq!(route, http::Route::Control(http::ControlPath::Other));
            assert_eq!(body, 0);
        }
        other => panic!("expected a complete head, got {:?}", other),
    }
    let (bytes, have) =
        head("POST /generate HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n");
    assert_eq!(
        http::head(&bytes, have, http::HEAD_BYTES),
        http::Progress::Invalid
    );
}

#[test]
fn transfer_encoding_is_a_framing_conflict_for_the_owner() {
    let (bytes, have) = head("POST /generate HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n");
    assert_eq!(
        http::head(&bytes, have, http::HEAD_BYTES),
        http::Progress::Invalid
    );
}

#[test]
fn a_json_response_states_its_own_length() {
    let mut out = [0u8; 128];
    let n = http::content_length(http::OK, 5, &mut out).unwrap();
    let text = std::str::from_utf8(&out[..n]).unwrap();
    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(text.contains("Content-Length: 5\r\n"));
    assert!(text.ends_with("\r\n\r\n"));
}

#[test]
fn an_sse_frame_is_one_chunk_with_its_size_in_hex() {
    let mut out = [0u8; 128];
    let n = http::chunk_parts(&[b"data: x\n\n"], &mut out).unwrap();
    // 9 payload bytes is 9 in hex, so the size line is "9\r\n".
    assert_eq!(&out[..n], b"9\r\ndata: x\n\n\r\n");
    let mut small = [0u8; 4];
    assert!(http::chunk_parts(&[b"data: x\n\n"], &mut small).is_none());
}
#[test]
fn runtime_creation_routes_separate_source_tokens_from_operation_ids() {
    assert_eq!(
        http::route(b"POST /modelos/control/copies/post HTTP/1.1"),
        http::Route::Copy {
            source: None,
            class: None,
            vram_share: None
        }
    );
    assert_eq!(
        http::route(b"POST /modelos/control/copies/post/7 HTTP/1.1"),
        http::Route::Copy {
            source: Some(7),
            class: None,
            vram_share: None
        }
    );
    assert_eq!(
        http::route(b"GET /modelos/control/loads/19 HTTP/1.1"),
        http::Route::LoadOperation(19)
    );
    for line in [
        b"POST /modelos/control/copies/post/0 HTTP/1.1".as_slice(),
        b"POST /modelos/control/copies/post/model HTTP/1.1",
        b"GET /modelos/control/loads/0 HTTP/1.1",
        b"GET /modelos/control/loads/1/2 HTTP/1.1",
    ] {
        assert_eq!(http::route(line), http::Route::Unknown);
    }
}

#[test]
fn vram_shares_use_u64_bytes_and_creation_keeps_class_with_share() {
    use crate::engine::policy::schedule::Class;
    for bytes in [0, 2147483648, u64::MAX] {
        let line = std::format!("POST /modelos/control/vram-share/17/{bytes} HTTP/1.1");
        assert_eq!(
            http::route(line.as_bytes()),
            http::Route::VramShare {
                instance: 17,
                bytes: Some(bytes)
            }
        );
        let line = std::format!("POST /modelos/control/copies/post/9/batch/{bytes} HTTP/1.1");
        assert_eq!(
            http::route(line.as_bytes()),
            http::Route::Copy {
                source: Some(9),
                class: Some(Class::Batch),
                vram_share: Some(bytes)
            }
        );
        let line = std::format!("POST /modelos/control/copies/post/class/latency/{bytes} HTTP/1.1");
        assert_eq!(
            http::route(line.as_bytes()),
            http::Route::Copy {
                source: None,
                class: Some(Class::Latency),
                vram_share: Some(bytes)
            }
        );
    }
    assert_eq!(
        http::route(b"GET /modelos/control/vram-share/17 HTTP/1.1"),
        http::Route::VramShare {
            instance: 17,
            bytes: None
        }
    );
    for line in [
        b"POST /modelos/control/vram-share/0/0 HTTP/1.1".as_slice(),
        b"POST /modelos/control/vram-share/17/-1 HTTP/1.1",
        b"POST /modelos/control/vram-share/17/18446744073709551616 HTTP/1.1",
        b"POST /modelos/control/vram-share/17/0/2 HTTP/1.1",
        b"GET /modelos/control/vram-share/17/0 HTTP/1.1",
        b"POST /modelos/control/copies/post/9/high/1 HTTP/1.1",
        b"POST /modelos/control/copies/post/0/batch/1 HTTP/1.1",
        b"POST /modelos/control/copies/post/9/batch/18446744073709551616 HTTP/1.1",
    ] {
        assert_eq!(http::route(line), http::Route::Unknown);
    }
}
