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
            assert_eq!(route, http::Route::Unknown);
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
fn every_lifecycle_route_names_its_verb_and_its_instance() {
    use http::{Name, Route, Verb};
    for (verb, text) in [
        (Verb::Park, "park"),
        (Verb::Activate, "activate"),
        (Verb::PrefixFlush, "prefix-flush"),
        (Verb::Load, "load"),
        (Verb::Unload, "unload"),
        (Verb::PrefixSpill, "prefix-spill"),
    ] {
        let line = |rest: &str| std::format!("POST /modelos/control/{text}{rest} HTTP/1.1");
        // By registry ordinal, or by a model name the connection carries.
        assert_eq!(
            http::route(line("/7").as_bytes()),
            Route::Lifecycle(verb, Name::Id(7))
        );
        assert_eq!(
            http::route(line("/qwen").as_bytes()),
            Route::Lifecycle(verb, Name::Key)
        );
        // Ordinal zero, a nested path and an empty operand name no Instance.
        for rest in ["/0", "/1/2", "/", "/0123456789012345678901234567890123456789"] {
            assert_eq!(http::route(line(rest).as_bytes()), Route::Unknown, "{text}{rest}");
        }
        // Naming no Instance means the boot's first one, but only for the
        // verbs that take it.
        let bare = http::route(line("").as_bytes());
        match verb {
            Verb::Park | Verb::Load | Verb::Unload => {
                assert_eq!(bare, Route::Lifecycle(verb, Name::First))
            }
            _ => assert_eq!(bare, Route::Unknown),
        }
        // A lifecycle command is a POST.
        let get = std::format!("GET /modelos/control/{text}/7 HTTP/1.1");
        assert_eq!(http::route(get.as_bytes()), Route::Unknown);
    }
    assert_eq!(
        http::route(b"GET /modelos/control/state/7 HTTP/1.1"),
        Route::Lifecycle(Verb::State, Name::Id(7))
    );
    assert_eq!(
        http::route(b"POST /modelos/control/state/7 HTTP/1.1"),
        Route::Unknown
    );
}

#[test]
fn policy_class_and_control_routes_parse_their_operands() {
    use crate::engine::{policy::schedule::Class, Policy};
    use http::Route;
    for (method, route) in [("POST", Route::Train(7)), ("GET", Route::Training(7)),
        ("DELETE", Route::CancelTraining(7))] {
        assert_eq!(http::route(std::format!("{method} /modelos/control/training/7 HTTP/1.1").as_bytes()), route);
        assert_eq!(http::route(std::format!("{method} /modelos/control/training/0 HTTP/1.1").as_bytes()), Route::Unknown);
    }
    assert_eq!(
        http::route(b"POST /modelos/control/policy/3/deadline HTTP/1.1"),
        Route::Policy { instance: 3, policy: Policy::Deadline }
    );
    assert_eq!(
        http::route(b"POST /modelos/control/policy/3/round-robin HTTP/1.1"),
        Route::Policy { instance: 3, policy: Policy::RoundRobin }
    );
    assert_eq!(
        http::route(b"POST /modelos/control/policy-object/5 HTTP/1.1"),
        Route::PolicyObject { instance: 5 }
    );
    for line in [
        b"POST /modelos/control/policy/3/fastest HTTP/1.1".as_slice(),
        b"POST /modelos/control/policy/0/deadline HTTP/1.1",
        b"POST /modelos/control/policy/3 HTTP/1.1",
        b"GET /modelos/control/policy/3/deadline HTTP/1.1",
        b"POST /modelos/control/policy-object/0 HTTP/1.1",
    ] {
        assert_eq!(http::route(line), Route::Unknown);
    }
    assert_eq!(
        http::route(b"POST /modelos/control/class/4/batch HTTP/1.1"),
        Route::Class { instance: 4, class: Some(Class::Batch) }
    );
    assert_eq!(
        http::route(b"GET /modelos/control/class/4 HTTP/1.1"),
        Route::Class { instance: 4, class: None }
    );
    for line in [
        b"POST /modelos/control/class/4/fast HTTP/1.1".as_slice(),
        b"POST /modelos/control/class/4 HTTP/1.1",
        b"POST /modelos/control/class/0/batch HTTP/1.1",
        b"GET /modelos/control/class/4/batch HTTP/1.1",
    ] {
        assert_eq!(http::route(line), Route::Unknown);
    }
    assert_eq!(
        http::route(b"GET /modelos/control/stats HTTP/1.1"),
        Route::ControlStats
    );
    assert_eq!(
        http::route(b"GET /modelos/control/native-images HTTP/1.1"),
        Route::NativeImages
    );
}

#[test]
fn the_harness_routes_and_unknown_paths() {
    use http::Route;
    assert_eq!(http::route(b"GET /server_info HTTP/1.1"), Route::ServerInfo);
    assert_eq!(http::route(b"POST /flush_cache HTTP/1.1"), Route::FlushCache);
    assert_eq!(http::route(b"GET /modelos_stats HTTP/1.1"), Route::Stats);
    assert_eq!(http::route(b"POST /generate HTTP/1.1"), Route::Generate(0));
    assert_eq!(http::route(b"POST /generate/5 HTTP/1.1"), Route::Generate(5));
    for line in [
        b"POST /modelos_profile/reset HTTP/1.1".as_slice(),
        b"POST /modelos_profile/kernels HTTP/1.1",
        b"POST /modelos_gpu_path/auto HTTP/1.1",
        b"POST /modelos_gpu_path/native HTTP/1.1",
    ] {
        assert_eq!(http::route(line), Route::Ack);
    }
    // The wrong method, a bad operand and a path nobody serves are Unknown,
    // which the owner answers 404 to.
    for line in [
        b"POST /server_info HTTP/1.1".as_slice(),
        b"GET /flush_cache HTTP/1.1",
        b"GET /generate HTTP/1.1",
        b"POST /generate/x HTTP/1.1",
        b"POST /modelos_gpu_path/sideways HTTP/1.1",
        b"GET /nowhere HTTP/1.1",
        b"POST /modelos/control/drain HTTP/1.1",
    ] {
        let route = http::route(line);
        assert_eq!(route, Route::Unknown);
        assert!(!route.served());
    }
    assert!(http::NOT_FOUND.starts_with(b"HTTP/1.1 404 "));
    assert!(Route::ServerInfo.served() && Route::ServerInfo.control_plane());
    assert!(Route::Generate(0).served() && !Route::Generate(0).control_plane());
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

#[test]
fn a_partial_head_waits_until_the_buffer_is_full_and_then_is_refused() {
    let text = b"POST /generate HTTP/1.1\r\nContent-Len";
    assert_eq!(http::head(text, text.len(), 64), http::Progress::Pending);
    assert_eq!(http::head(text, text.len(), text.len()), http::Progress::Invalid);
    // Only the first `have` bytes are the head, however long the buffer is.
    let full = b"POST /generate HTTP/1.1\r\n\r\n";
    assert_eq!(http::head(full, 10, 64), http::Progress::Pending);
    assert_eq!(http::head(b"\x01\x02 nonsense\r\n\r\n", 15, 64), http::Progress::Invalid);
}

#[test]
fn a_body_length_must_be_one_decimal_that_fits() {
    let body = |value: &str| {
        let (bytes, have) =
            head(&std::format!("POST /generate HTTP/1.1\r\nContent-Length: {value}\r\n\r\n"));
        match http::head(&bytes, have, http::HEAD_BYTES) {
            http::Progress::Complete { body, used, .. } => Some((body, used == have)),
            http::Progress::Invalid => None,
            other => panic!("unexpected {other:?}"),
        }
    };
    assert_eq!(body("0"), Some((0, true)));
    assert_eq!(body("1234"), Some((1234, true)));
    assert_eq!(body("-1"), None);
    assert_eq!(body("12x"), None);
    assert_eq!(body(""), None);
    assert_eq!(body("18446744073709551616"), None);
    assert_eq!(body("00000000000000000001"), None);
}

#[test]
fn a_head_with_more_headers_than_the_parser_holds_is_refused() {
    let line = |count: usize| {
        let mut text = std::string::String::from("GET /health HTTP/1.1\r\n");
        for i in 0..count {
            text.push_str(&std::format!("X-{i}: v\r\n"));
        }
        text.push_str("\r\n");
        text
    };
    let (bytes, have) = head(&line(64));
    assert!(matches!(
        http::head(&bytes, have, 4096),
        http::Progress::Complete { .. }
    ));
    let (bytes, have) = head(&line(65));
    assert_eq!(http::head(&bytes, have, 4096), http::Progress::Invalid);
}

#[test]
fn ordinals_are_whole_decimal_u64s() {
    assert_eq!(http::ordinal(b"0"), Some(0));
    assert_eq!(http::ordinal(b"18446744073709551615"), Some(u64::MAX));
    assert_eq!(http::ordinal(b"18446744073709551616"), None);
    assert_eq!(http::ordinal(b""), None);
    assert_eq!(http::ordinal(b"7 "), None);
    assert_eq!(http::ordinal(b"+7"), None);
}

#[test]
fn a_json_head_needs_room_for_its_whole_text_and_the_end_event_is_fixed() {
    let mut out = [0u8; 256];
    let n = http::content_length(http::NOT_FOUND, 1234, &mut out).unwrap();
    let text = std::str::from_utf8(&out[..n]).unwrap();
    assert!(text.starts_with("HTTP/1.1 404 Not Found\r\n"));
    assert!(text.contains("Content-Length: 1234\r\n"));
    assert!(http::content_length(http::OK, 1234, &mut out[..n]).is_some());
    assert!(http::content_length(http::NOT_FOUND, 1234, &mut out[..n - 1]).is_none());

    let mut end = [0u8; 64];
    let n = http::terminal(&mut end).unwrap();
    assert_eq!(&end[..n], b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n");
    assert!(http::terminal(&mut end[..n - 1]).is_none());
}

#[test]
fn chunk_parts_join_in_order_and_size_the_chunk_in_unpadded_hex() {
    let mut out = [0u8; 64];
    let n = http::chunk_parts(&[b"ab", b"", b"cde"], &mut out).unwrap();
    assert_eq!(&out[..n], b"5\r\nabcde\r\n");
    let n = http::chunk_parts(&[], &mut out).unwrap();
    assert_eq!(&out[..n], b"0\r\n\r\n");
    let sixteen = [b'x'; 16];
    let n = http::chunk_parts(&[&sixteen[..10], &sixteen[10..]], &mut out).unwrap();
    assert_eq!(&out[..n], b"10\r\nxxxxxxxxxxxxxxxx\r\n");
    // Exactly the frame fits; one byte less does not.
    assert!(http::chunk_parts(&[&sixteen], &mut out[..n]).is_some());
    assert!(http::chunk_parts(&[&sixteen], &mut out[..n - 1]).is_none());
}
