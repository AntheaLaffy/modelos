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
fn a_generate_head_completes_only_at_the_blank_line() {
    let (full, have) = head("POST /generate HTTP/1.1\r\nContent-Length: 7\r\n\r\n");
    assert_eq!(
        http::head(&full, have - 4, http::HEAD_BYTES),
        http::Progress::Pending
    );
    match http::head(&full, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, used, body } => {
            assert_eq!(route, http::Route::Generate(0));
            assert_eq!(used, have);
            assert_eq!(body, 7);
        }
        other => panic!("expected a complete head, got {:?}", other),
    }
}

#[test]
fn a_generate_head_may_carry_its_deadline() {
    assert_eq!(
        http::deadline_ms(
            b"POST /generate/3 HTTP/1.1\r\nContent-Length: 4\r\nX-Deadline-Ms: 250\r\n\r\n"
        ),
        Some(250)
    );
    assert_eq!(
        http::deadline_ms(b"POST /generate HTTP/1.1\r\nx-deadline-ms: 0\r\n\r\n"),
        Some(0)
    );
    for head in [
        b"POST /generate HTTP/1.1\r\nContent-Length: 4\r\n\r\n".as_slice(),
        b"POST /generate HTTP/1.1\r\nX-Deadline-Ms: soon\r\n\r\n",
        b"POST /generate HTTP/1.1\r\nX-Deadline-Ms: 1\r\nX-Deadline-Ms: 2\r\n\r\n",
        b"POST /generate HTTP/1.1\r\nX-Deadline-Ms: 18446744073709551616\r\n\r\n",
        b"POST /generate HTTP/1.1\r\nX-Deadline-Ms: 25",
    ] {
        assert_eq!(http::deadline_ms(head), None);
    }
}

#[test]
fn a_generate_head_may_carry_its_token_interval() {
    assert_eq!(
        http::token_interval_ms(
            b"POST /generate/3 HTTP/1.1\r\nX-Deadline-Ms: 2000\r\nX-Token-Interval-Ms: 100\r\n\r\n"
        ),
        Some(100)
    );
    assert_eq!(
        http::deadline_ms(
            b"POST /generate/3 HTTP/1.1\r\nX-Deadline-Ms: 2000\r\nX-Token-Interval-Ms: 100\r\n\r\n"
        ),
        Some(2000),
        "each header is its own"
    );
    for head in [
        b"POST /generate HTTP/1.1\r\nX-Deadline-Ms: 250\r\n\r\n".as_slice(),
        b"POST /generate HTTP/1.1\r\nX-Token-Interval-Ms: fast\r\n\r\n",
        b"POST /generate HTTP/1.1\r\nX-Token-Interval-Ms: 1\r\nX-Token-Interval-Ms: 2\r\n\r\n",
    ] {
        assert_eq!(http::token_interval_ms(head), None);
    }
    assert_eq!(
        crate::server::stage::token_interval(
            b"POST /generate HTTP/1.1\r\nX-Token-Interval-Ms: 100\r\n\r\n"
        ),
        100_000_000
    );
    assert_eq!(
        crate::server::stage::token_interval(b"POST /generate HTTP/1.1\r\n\r\n"),
        0
    );
}

#[test]
fn a_routed_generate_carries_the_instance_ordinal() {
    let (bytes, have) = head("POST /generate/12 HTTP/1.1\r\nContent-Length: 3\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, body, .. } => {
            assert_eq!(route, http::Route::Generate(12));
            assert_eq!(body, 3);
        }
        other => panic!("expected a complete head, got {:?}", other),
    }
}

#[test]
fn a_pipelined_request_survives_the_one_before_it() {
    // `used` must end at the first head so the owner can keep the second.
    let (bytes, have) =
        head("GET /modelos_stats HTTP/1.1\r\n\r\nGET /modelos_stats HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { used, body, .. } => {
            assert_eq!(body, 0);
            assert_eq!(used, 31);
            assert_eq!(&bytes[used..], b"GET /modelos_stats HTTP/1.1\r\n\r\n");
        }
        other => panic!("expected a complete head, got {:?}", other),
    }
}

#[test]
fn a_head_that_fills_its_buffer_without_ending_is_invalid() {
    let bytes = std::vec![b'A'; 8];
    assert_eq!(http::head(&bytes, 8, 8), http::Progress::Invalid);
    assert_eq!(http::head(&bytes, 4, 8), http::Progress::Pending);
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
fn the_profile_and_gpu_path_routes_parse() {
    let (bytes, have) = head("POST /modelos_profile/kernels HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, .. } => {
            assert_eq!(route, http::Route::ProfileReset { kernels: true })
        }
        other => panic!("expected a complete head, got {:?}", other),
    }
    // The one control path whose answer is a list, told apart at classification
    // so its reply never re-parses the line.
    let (bytes, have) = head("GET /modelos/control/native-images HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, .. } => {
            assert_eq!(route, http::Route::Control(http::ControlPath::NativeImages))
        }
        other => panic!("expected a complete head, got {:?}", other),
    }
    let (bytes, have) = head("GET /modelos/control/drain HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, .. } => {
            assert_eq!(route, http::Route::Control(http::ControlPath::Other))
        }
        other => panic!("expected a complete head, got {:?}", other),
    }
    // `stats` is a control path, not the engine counters: a prefix match on
    // `/modelos/control/` alone answered it with the Image list.
    let (bytes, have) = head("GET /modelos/control/stats HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, .. } => {
            assert_eq!(route, http::Route::Control(http::ControlPath::Stats))
        }
        other => panic!("expected a complete head, got {:?}", other),
    }
    let (bytes, have) = head("POST /modelos_gpu_path/native HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, .. } => assert_eq!(route, http::Route::GpuPath(2)),
        other => panic!("expected a complete head, got {:?}", other),
    }
    let (bytes, have) = head("POST /modelos_gpu_path/elsewhere HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, .. } => assert_eq!(route, http::Route::Unknown),
        other => panic!("expected a complete head, got {:?}", other),
    }
}

#[test]
fn the_sglang_dialect_routes_parse() {
    // What the sglang harness posts and reads before it can measure a batch.
    // Both were C-era routes the Rust port dropped, so a closed scene got 404
    // and its client exited before issuing a request.
    let (bytes, have) = head("POST /flush_cache HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, .. } => assert_eq!(route, http::Route::FlushCache),
        other => panic!("expected a complete head, got {:?}", other),
    }
    let (bytes, have) = head("GET /server_info HTTP/1.1\r\n\r\n");
    match http::head(&bytes, have, http::HEAD_BYTES) {
        http::Progress::Complete { route, .. } => assert_eq!(route, http::Route::ServerInfo),
        other => panic!("expected a complete head, got {:?}", other),
    }
    for route in [http::Route::FlushCache, http::Route::ServerInfo] {
        assert!(
            route.control_plane(),
            "{:?} is answered by the control plane",
            route
        );
        assert!(route.served(), "{:?} is served", route);
    }
}

#[test]
fn an_ordinal_rejects_overflow_and_non_digits() {
    assert_eq!(http::ordinal(b"0"), Some(0));
    assert_eq!(http::ordinal(b"18446744073709551615"), Some(u64::MAX));
    assert_eq!(http::ordinal(b"18446744073709551616"), None);
    assert_eq!(http::ordinal(b"1a"), None);
    assert_eq!(http::ordinal(b""), None);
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
    let n = http::chunk(b"data: x\n\n", &mut out).unwrap();
    // 9 payload bytes is 9 in hex, so the size line is "9\r\n".
    assert_eq!(&out[..n], b"9\r\ndata: x\n\n\r\n");
    let mut small = [0u8; 4];
    assert!(http::chunk(b"data: x\n\n", &mut small).is_none());
}
#[test]
fn lifecycle_routes_name_an_existing_nonzero_instance() {
    use http::Name;
    assert_eq!(
        http::route(b"POST /modelos/control/park/17 HTTP/1.1"),
        http::Route::Park(Name::Id(17))
    );
    assert_eq!(
        http::route(b"POST /modelos/control/activate/17 HTTP/1.1"),
        http::Route::Activate(Name::Id(17))
    );
    assert_eq!(
        http::route(b"GET /modelos/control/state/17 HTTP/1.1"),
        http::Route::Instance(Name::Id(17))
    );
    assert_eq!(
        http::route(b"POST /modelos/control/park/0 HTTP/1.1"),
        http::Route::Unknown
    );
    assert_eq!(
        http::route(b"POST /modelos/control/prefix-flush/17 HTTP/1.1"),
        http::Route::PrefixFlush(Name::Id(17))
    );
    assert_eq!(
        http::route(b"POST /modelos/control/prefix-flush/0 HTTP/1.1"),
        http::Route::Unknown
    );
}

#[test]
fn runtime_creation_routes_separate_source_tokens_from_operation_ids() {
    assert_eq!(
        http::route(b"POST /modelos/control/copies/post HTTP/1.1"),
        http::Route::Copy(None)
    );
    assert_eq!(
        http::route(b"POST /modelos/control/copies/post/7 HTTP/1.1"),
        http::Route::Copy(Some(7))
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
fn lifecycle_routes_take_a_model_name_or_the_one_instance() {
    // A scene writes the model name (`perf.py` quotes it from the stats row)
    // because the registry's number is not the scene's to know; a single-model
    // boot writes the bare verb, which is the one Instance it created.
    use http::Name;
    for (line, want) in [
        (
            b"POST /modelos/control/park/Qwen3.8-Flash-Next HTTP/1.1".as_slice(),
            http::Route::Park(Name::Key),
        ),
        (
            b"POST /modelos/control/load/Qwen3-0.6B HTTP/1.1".as_slice(),
            http::Route::Load(Name::Key),
        ),
        (
            b"POST /modelos/control/unload/native-copy-3 HTTP/1.1".as_slice(),
            http::Route::Unload(Name::Key),
        ),
        (
            b"POST /modelos/control/park HTTP/1.1".as_slice(),
            http::Route::Park(Name::First),
        ),
        (
            b"POST /modelos/control/load HTTP/1.1".as_slice(),
            http::Route::Load(Name::First),
        ),
        (
            b"POST /modelos/control/unload HTTP/1.1".as_slice(),
            http::Route::Unload(Name::First),
        ),
    ] {
        assert_eq!(
            http::route(line),
            want,
            "{}",
            core::str::from_utf8(line).unwrap()
        );
    }
    assert_eq!(
        http::named_key(b"POST /modelos/control/park/Qwen3.8-Flash-Next HTTP/1.1"),
        b"Qwen3.8-Flash-Next"
    );
    assert_eq!(
        http::named_key(b"GET /modelos/control/state/x HTTP/1.1"),
        b"x"
    );
}

#[test]
fn prefix_spill_selects_one_named_instance_and_is_not_a_flush() {
    assert_eq!(
        http::route(b"POST /modelos/control/prefix-spill/17 HTTP/1.1"),
        http::Route::PrefixSpill(http::Name::Id(17))
    );
    assert_eq!(
        http::route(b"POST /modelos/control/prefix-spill/Qwen3.8-27B-NVFP4 HTTP/1.1"),
        http::Route::PrefixSpill(http::Name::Key)
    );
    assert_eq!(
        http::route(b"POST /modelos/control/prefix-spill/0 HTTP/1.1"),
        http::Route::Unknown
    );
    assert!(http::Route::PrefixSpill(http::Name::Id(17)).control_plane());
    assert!(http::Route::PrefixSpill(http::Name::Id(17)).served());
}

#[test]
fn policy_routes_name_a_policy_by_the_names_the_engine_runs() {
    use crate::Policy;
    // Every committed Flash scene posts `POST …/policy/<i>/<name>`, and a 404
    // here stops the run before its first request (job `bench-flash-sharegpt-
    // 1client-1795112338316796967`).
    assert_eq!(
        http::route(b"POST /modelos/control/policy/3/round-robin HTTP/1.1"),
        http::Route::Policy {
            instance: 3,
            policy: Policy::RoundRobin
        }
    );
    assert_eq!(
        http::route(b"POST /modelos/control/policy/2/lru HTTP/1.1"),
        http::Route::Policy {
            instance: 2,
            policy: Policy::Lru
        }
    );
    for line in [
        // A name this build does not run is refused rather than accepted and
        // ignored: a results line would record it as the run's policy.
        b"POST /modelos/control/policy/3/frequency HTTP/1.1".as_slice(),
        b"POST /modelos/control/policy/3/strata HTTP/1.1",
        // A policy writes its placement table; there is no knob to set.
        b"POST /modelos/control/policy/3/knob/cpu_share/450 HTTP/1.1",
        // Instance 0 is the registry's "unloaded", never a row to address.
        b"POST /modelos/control/policy/0/round-robin HTTP/1.1",
    ] {
        assert_eq!(
            http::route(line),
            http::Route::Unknown,
            "{}",
            core::str::from_utf8(line).unwrap()
        );
    }
}

#[test]
fn the_policy_object_route_names_the_instance_its_body_attaches_to() {
    // The one control route whose body is a thing rather than a request: the
    // `.so` itself, POSTed to an Instance by number. A name form would need
    // the head's name bytes and the body's length at one boundary, so only
    // the registry's own ordinal is accepted.
    assert_eq!(
        http::route(b"POST /modelos/control/policy-object/3 HTTP/1.1"),
        http::Route::PolicyObject { instance: 3 }
    );
    assert!(http::Route::PolicyObject { instance: 3 }.control_plane());
    assert!(http::Route::PolicyObject { instance: 3 }.served());
    for line in [
        b"POST /modelos/control/policy-object/0 HTTP/1.1".as_slice(),
        b"POST /modelos/control/policy-object/x HTTP/1.1",
        b"POST /modelos/control/policy-object/3/lru HTTP/1.1",
    ] {
        assert_eq!(
            http::route(line),
            http::Route::Unknown,
            "{}",
            core::str::from_utf8(line).unwrap()
        );
    }
}

#[test]
fn the_copy_probe_is_a_served_control_route() {
    assert_eq!(
        http::route(b"POST /modelos/control/probe/copy HTTP/1.1"),
        http::Route::CopyProbe
    );
    assert!(http::Route::CopyProbe.control_plane() && http::Route::CopyProbe.served());
    assert_eq!(
        http::route(b"POST /modelos/control/probe/other HTTP/1.1"),
        http::Route::Control(http::ControlPath::Other)
    );
}

#[test]
fn workload_class_routes_keep_creation_sources_and_instance_ids_distinct() {
    use crate::engine::policy::schedule::Class;
    assert_eq!(
        http::route(b"POST /modelos/control/class/17/batch HTTP/1.1"),
        http::Route::Class {
            instance: 17,
            class: Some(Class::Batch)
        }
    );
    assert_eq!(
        http::route(b"GET /modelos/control/class/17 HTTP/1.1"),
        http::Route::Class {
            instance: 17,
            class: None
        }
    );
    assert_eq!(
        http::route(b"POST /modelos/control/copies/post/7/batch HTTP/1.1"),
        http::Route::CopyClass {
            source: Some(7),
            class: Class::Batch
        }
    );
    assert_eq!(
        http::route(b"POST /modelos/control/copies/post/class/latency HTTP/1.1"),
        http::Route::CopyClass {
            source: None,
            class: Class::Latency
        }
    );
    for line in [
        b"POST /modelos/control/class/0/batch HTTP/1.1".as_slice(),
        b"POST /modelos/control/class/17/high HTTP/1.1",
        b"POST /modelos/control/copies/post/0/batch HTTP/1.1",
        b"POST /modelos/control/copies/post/7/batch/more HTTP/1.1",
        b"GET /modelos/control/class/17/batch HTTP/1.1",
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
            http::Route::CopyConfigured {
                source: Some(9),
                class: Class::Batch,
                vram_share: bytes
            }
        );
        let line = std::format!("POST /modelos/control/copies/post/class/latency/{bytes} HTTP/1.1");
        assert_eq!(
            http::route(line.as_bytes()),
            http::Route::CopyConfigured {
                source: None,
                class: Class::Latency,
                vram_share: bytes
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
