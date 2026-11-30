//! Serving: connection storage and framing over a transport.
extern crate std;
use super::*;
use crate::server::stage::{Connection, Phase};

/// A transport that hands out prepared byte streams, one per connection.
struct Wired {
    streams: std::vec::Vec<std::vec::Vec<u8>>,
    accepted: std::vec::Vec<u32>,
    written: std::vec::Vec<u8>,
    fail_flush: bool,
}
impl Transport for Wired {
    fn accept(&mut self) -> Option<u32> {
        if self.accepted.len() >= self.streams.len() {
            return None;
        }
        let index = self.accepted.len() as u32;
        self.accepted.push(index);
        Some(index)
    }
    fn read(&mut self, index: u32, out: &mut [u8]) -> Result<usize> {
        let Some(bytes) = self.streams.get_mut(index as usize) else {
            return Ok(0);
        };
        let n = bytes.len().min(out.len());
        out[..n].copy_from_slice(&bytes[..n]);
        bytes.drain(..n);
        Ok(n)
    }
    fn write(&mut self, _: u32, bytes: &[u8]) -> Result<usize> {
        self.written.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn eof(&mut self, index: u32) -> bool {
        self.streams
            .get(index as usize)
            .map_or(true, |b| b.is_empty())
    }
}
impl Flush for Wired {
    fn flush(&mut self) -> Result<()> {
        if self.fail_flush {
            Err(Error::State)
        } else {
            Ok(())
        }
    }
}
fn wired(head: &[u8]) -> Wired {
    Wired {
        streams: std::vec![head.to_vec()],
        accepted: std::vec::Vec::new(),
        written: std::vec::Vec::new(),
        fail_flush: false,
    }
}

#[test]
fn cumulative_decoder_frames_grow_the_same_buffer_and_release_after_terminal_flush() {
    use core::cell::Cell;
    let mut t = wired(b"");
    let mut connections = [Connection::EMPTY];
    let c = &mut connections[0];
    c.used = true;
    c.phase = Phase::Stream;
    c.session = 7;
    c.instance = 9;
    c.text_id = 101;
    c.count = 1;
    c.live = 1;
    let event = Event {
        handle: Handle {
            slot: 0,
            generation: 1,
        },
        request: 101,
        session: 7,
        token: 42,
        sequence: 1,
        terminal: true,
        cancelled: false,
    };
    let token = std::format!("data: {{\"text\":\"{}\"}}\n\n", "x".repeat(10000));
    let finish = std::format!(
        "data: {{\"text\":\"{}\",\"finish\":true}}\n\n",
        "x".repeat(12000)
    );
    let fed = Cell::new(0);
    let ended = Cell::new(0);
    let released = Cell::new(0);
    let dropped = Cell::new(0);
    let mut output = std::vec![0u8; 8192];
    drain_with_decoder(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &[Some(event)],
        &mut output,
        |_, _| None,
        |instance, observed| {
            assert_eq!((instance, observed.handle), (9, event.handle));
            released.set(released.get() + 1);
            Ok(())
        },
        |id, op, sequence, value, out| {
            assert_eq!((id, sequence), (101, 1));
            let payload = match op {
                16 => {
                    assert_eq!(value, 42);
                    fed.set(fed.get() + 1);
                    token.as_bytes()
                }
                18 => token.as_bytes(),
                17 => {
                    assert_eq!(value, 0);
                    ended.set(ended.get() + 1);
                    finish.as_bytes()
                }
                19 => finish.as_bytes(),
                _ => panic!("unexpected decoder operation"),
            };
            if payload.len() <= out.len() {
                out[..payload.len()].copy_from_slice(payload);
            }
            Ok(Some(payload.len()))
        },
        |id| {
            assert_eq!(id, 101);
            assert_eq!(released.get(), 1);
            dropped.set(dropped.get() + 1);
        },
    )
    .unwrap();
    assert!(output.len() > 8192);
    assert_eq!(
        (fed.get(), ended.get(), released.get(), dropped.get()),
        (1, 1, 1, 1)
    );
    assert!(t
        .written
        .windows(finish.len())
        .any(|bytes| bytes == finish.as_bytes()));
    assert!(t.written.ends_with(b"0\r\n\r\n"));
    assert_eq!(connections[0].phase, Phase::Head);
}

#[test]
fn a_complete_head_moves_the_connection_to_its_body() {
    let mut input = std::vec![std::vec::Vec::new(); 2];
    let mut connections = [Connection::EMPTY; 2];
    let mut t = wired(b"POST /generate HTTP/1.1\r\nContent-Length: 4\r\n\r\n");
    assert_eq!(accept(&mut t, &mut connections, 1, 100), Ok(1));
    assert_eq!(connections[0].phase, Phase::Head);
    assert_eq!(read(&mut t, &mut connections, &mut input, 2), Ok(1));
    assert_eq!(connections[0].phase, Phase::Body);
    assert_eq!(connections[0].body, 4, "the head's Content-Length");
    assert!(
        body_range(&connections[0]).is_none(),
        "a head alone grants no body"
    );
}

#[test]
fn an_unknown_route_is_read_not_refused() {
    // A well-formed head on a route the owner does not serve still moves to
    // its body: the owner answers 404 for it rather than dropping the read.
    let mut input = std::vec![std::vec::Vec::new(); 1];
    let mut connections = [Connection::EMPTY; 1];
    let mut t = wired(b"GET /nothing HTTP/1.1\r\n\r\n");
    accept(&mut t, &mut connections, 1, 100).unwrap();
    read(&mut t, &mut connections, &mut input, 2).unwrap();
    assert_eq!(connections[0].phase, Phase::Body);
    assert_eq!(connections[0].route, crate::server::http::Route::Unknown);
    assert_eq!(connections[0].body, 0);
}

#[test]
fn a_full_connection_table_keeps_the_socket_waiting() {
    let mut input = std::vec![0u8; 64];
    let mut connections = [Connection::EMPTY; 1];
    let mut t = Wired {
        streams: std::vec![b"a".to_vec(), b"b".to_vec()],
        accepted: std::vec::Vec::new(),
        written: std::vec::Vec::new(),
        fail_flush: false,
    };
    assert_eq!(
        accept(&mut t, &mut connections, 1, 100),
        Ok(1),
        "one slot, one accept"
    );
    assert_eq!(connections[0].phase, Phase::Head);
    let _ = &mut input;
}

#[test]
fn a_streaming_connection_writes_its_head_once_then_its_frames() {
    // A connection that reached `Stream` has been admitted and has not yet
    // been answered. The head goes first, once, then one data frame per
    // event; the terminal event ends the body and the connection's turn.
    let mut connections = [Connection::EMPTY; 1];
    connections[0].used = true;
    connections[0].phase = Phase::Stream;
    connections[0].session = 7;
    let mut events = [None; 3];
    for (at, sequence) in [0u32, 1, 2].into_iter().enumerate() {
        events[at] = Some(Event {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            session: 7,
            token: sequence as u32,
            sequence,
            terminal: at == 2,
            cancelled: false,
        });
    }
    let mut output = std::vec![0u8; 1024];
    let mut t = Wired {
        streams: std::vec::Vec::new(),
        accepted: std::vec::Vec::new(),
        written: std::vec::Vec::new(),
        fail_flush: false,
    };
    let written = drain(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &events,
        &mut output,
        |_, out| {
            out[..2].copy_from_slice(b"hi");
            Some(2)
        },
        |_, _| Ok(()),
    )
    .unwrap();
    assert!(written > 0, "something left");
    assert!(t.written.starts_with(http::SSE_HEAD), "the head goes first");
    assert_eq!(
        t.written
            .windows(http::SSE_HEAD.len())
            .filter(|w| *w == http::SSE_HEAD)
            .count(),
        1,
        "the head is written once, not per event"
    );
    assert_eq!(
        connections[0].phase,
        Phase::Response,
        "the terminal event ends the stream"
    );
    assert_eq!(connections[0].ended, 1);
    // Draining again writes no second head and no second terminal frame.
    let before = t.written.len();
    drain(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &events,
        &mut output,
        |_, _| Some(0),
        |_, _| Ok(()),
    )
    .unwrap();
    assert_eq!(t.written.len(), before, "nothing more left");
}

#[test]
fn a_hook_that_yields_nothing_writes_no_event() {
    // `pass_once` passes `|_, _| None` on the kernel path, reached when the
    // text component yields no bytes. `None` must skip the event, not frame
    // an empty one: an empty `data:` chunk is a token the client did not get.
    let mut connections = [Connection::EMPTY; 1];
    connections[0].used = true;
    connections[0].phase = Phase::Stream;
    connections[0].session = 7;
    let mut events = [None; 1];
    events[0] = Some(Event {
        handle: Handle {
            slot: 0,
            generation: 1,
        },
        request: 1,
        session: 7,
        token: 3,
        sequence: 0,
        terminal: false,
        cancelled: false,
    });
    let mut output = std::vec![0u8; 1024];
    let mut t = Wired {
        streams: std::vec::Vec::new(),
        accepted: std::vec::Vec::new(),
        written: std::vec::Vec::new(),
        fail_flush: false,
    };
    let written = drain(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &events,
        &mut output,
        |_, _| None,
        |_, _| Ok(()),
    )
    .unwrap();
    assert_eq!(written, http::SSE_HEAD.len(), "the head and no event");
    assert_eq!(&t.written, http::SSE_HEAD);
}

#[test]
fn a_terminal_event_frames_as_the_stream_s_end() {
    let mut out = std::vec![0u8; 64];
    let event = Event {
        handle: Handle {
            slot: 0,
            generation: 1,
        },
        request: 1,
        session: 1,
        token: 5,
        sequence: 0,
        terminal: true,
        cancelled: false,
    };
    assert_eq!(
        frame(&event, b"", &mut out),
        crate::server::event::terminal(&mut [0u8; 64])
    );
    let piece = Event {
        terminal: false,
        ..event
    };
    let written = frame(&piece, b"hi", &mut out).expect("a data frame fits");
    assert_eq!(&out[..written], b"a\r\ndata: hi\n\n\r\n");
}

#[test]
fn a_body_after_its_head_decodes_and_admits() {
    use crate::server::body::{MAGIC, VERSION};
    use crate::server::stage::{Connection, Phase};
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    let words: [u32; 8] = [MAGIC, VERSION, 16, 1, 7, 1, 3, 42];
    let head = b"POST /generate HTTP/1.1\r\n\r\n";
    let mut input = std::vec![0u8; 256];
    input[..head.len()].copy_from_slice(head);
    for (at, w) in words.iter().enumerate() {
        input[head.len() + at * 4..head.len() + at * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let mut conn = Connection::EMPTY;
    conn.used = true;
    conn.phase = Phase::Body;
    conn.have = head.len() + words.len() * 4;
    conn.length = head.len();
    conn.body = words.len() * 4;
    let mut requests: [Request<'static>; 2] = [Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    }; 2];
    let mut words = std::vec![0u32; crate::server::http::BODY_BYTES / 4];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 2];
    let got = admit_body(
        (19, &mut instance),
        5,
        10,
        &mut conn,
        &mut input,
        &mut requests,
        &mut words,
        &mut handles,
    );
    assert_eq!(got, Ok((1, 0)));
    assert_eq!(
        conn.instance, 19,
        "resolved registry ID retained for terminal release"
    );
}

#[test]
fn control_plane_reply_survives_short_writes_and_again_without_a_model() {
    let mut input = std::vec![std::vec::Vec::new(); 1];
    struct Short {
        bytes: std::vec::Vec<u8>,
        again: bool,
    }
    impl Transport for Short {
        fn accept(&mut self) -> Option<u32> {
            None
        }
        fn read(&mut self, _: u32, _: &mut [u8]) -> Result<usize> {
            Err(Error::State)
        }
        fn eof(&mut self, _: u32) -> bool {
            false
        }
        fn write(&mut self, _: u32, b: &[u8]) -> Result<usize> {
            if self.again {
                self.again = false;
                return Err(Error::State);
            }
            let n = b.len().min(3);
            self.bytes.extend_from_slice(&b[..n]);
            Ok(n)
        }
    }
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    // The engine counter frame: its answer is fixed text, so this test is
    // about the reply's short writes and its repeat, not about a table whose
    // rows other tests in this binary also register. An unhandled control
    // path answers 404 with no body, which is a different assertion.
    c[0].route = crate::server::http::Route::Stats;
    let mut t = Short {
        bytes: std::vec::Vec::new(),
        again: true,
    };
    let mut out = std::vec![0u8; 256];
    assert_eq!(control_reply(&mut t, &mut c, &mut input, &mut out), Ok(0));
    assert_eq!(c[0].tx_sent, 0);
    for _ in 0..100 {
        control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
        if c[0].phase == Phase::Head {
            break;
        }
    }
    let body = b"{\"control_plane\":true}";
    let mut expected = [0u8; 256];
    let n = crate::server::http::content_length(crate::server::http::OK, body.len(), &mut expected)
        .unwrap();
    expected[n..n + body.len()].copy_from_slice(body);
    assert_eq!(t.bytes, &expected[..n + body.len()]);
    assert!(c[0].served);
    assert_eq!(c[0].phase, Phase::Head);
    let old = t.bytes.len();
    assert_eq!(control_reply(&mut t, &mut c, &mut input, &mut out), Ok(0));
    assert_eq!(t.bytes.len(), old);
}

#[test]
fn copy_and_unheld_load_receipts_post_once_and_survive_short_writes() {
    let mut input = std::vec![std::vec::Vec::new(); 1];
    let _serial = crate::platform::objects::SERIAL
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    unsafe {
        crate::engine::owner::loading::publish(71, 701, b"http-created-image").unwrap();
    }
    struct Short {
        bytes: std::vec::Vec<u8>,
        again: bool,
    }
    impl Transport for Short {
        fn accept(&mut self) -> Option<u32> {
            None
        }
        fn read(&mut self, _: u32, _: &mut [u8]) -> Result<usize> {
            Err(Error::State)
        }
        fn eof(&mut self, _: u32) -> bool {
            false
        }
        fn write(&mut self, _: u32, bytes: &[u8]) -> Result<usize> {
            if core::mem::take(&mut self.again) {
                return Err(Error::State);
            }
            let n = bytes.len().min(7);
            self.bytes.extend_from_slice(&bytes[..n]);
            Ok(n)
        }
    }
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::CopyConfigured {
        source: Some(71),
        class: crate::engine::policy::schedule::Class::Batch,
        vram_share: u64::MAX,
    };
    let mut t = Short {
        bytes: std::vec::Vec::new(),
        again: true,
    };
    let mut out = std::vec![0u8; 512];
    assert_eq!(control_reply(&mut t, &mut c, &mut input, &mut out), Ok(0));
    let Some(ControlResponse::Activation(Ok(op))) = c[0].control else {
        panic!("copy operation must stay queued");
    };
    assert_eq!(op.class, crate::engine::policy::schedule::Class::Batch);
    assert_eq!(op.vram_share, Some(u64::MAX));
    unsafe {
        crate::engine::owner::loading::begin(op.operation).unwrap();
    }
    for _ in 0..200 {
        control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
        if c[0].phase == Phase::Head {
            break;
        }
    }
    assert_eq!(c[0].phase, Phase::Head);
    let response = std::string::String::from_utf8(t.bytes).unwrap();
    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(response.contains("\"state\":\"queued\""));
    assert!(!response.contains("\"state\":\"loading\""));
    assert_eq!(
        crate::engine::load_operation(op.operation + 1),
        Err(Error::Stale)
    );
    // A later GET observes progress, while the earlier response stayed stable.
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::LoadOperation(op.operation);
    let mut query = wired(b"");
    control_reply(&mut query, &mut c, &mut input, &mut out).unwrap();
    assert!(std::string::String::from_utf8_lossy(&query.written).contains("\"state\":\"loading\""));
    // The load route reaches the same queue even though no Instance holds
    // this published Image. It creates an ordinary Instance, not a copy.
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::Load(crate::server::http::Name::Key);
    let name = b"http-created-image";
    c[0].name[..name.len()].copy_from_slice(name);
    c[0].named = name.len();
    assert!(response.contains("\"class\":\"batch\""));
    assert!(response.contains("\"vram_share\":18446744073709551615"));
    let mut load = wired(b"");
    control_reply(&mut load, &mut c, &mut input, &mut out).unwrap();
    let loaded = crate::engine::load_operation(op.operation + 1).unwrap();
    assert_eq!(loaded.source, 71);
    assert!(!loaded.copy);
    assert_eq!(loaded.instance, 0);
    assert!(std::string::String::from_utf8_lossy(&load.written).contains("\"state\":\"queued\""));
    unsafe {
        crate::engine::owner::loading::fail(op.operation, Error::State);
    }
    unsafe {
        crate::engine::owner::loading::fail(loaded.operation, Error::State);
    }
}
#[test]
fn an_unhandled_control_path_answers_404_and_no_receipt() {
    let mut input = std::vec![std::vec::Vec::new(); 1];
    // Every control path a scene writes, handled or not, must produce an
    // answer: a silent owner is a client waiting out its timeout, and a 200
    // is a client that believes a verb it asked for happened.
    for route in [
        crate::server::http::Route::Control(crate::server::http::ControlPath::Other),
        crate::server::http::Route::Unknown,
    ] {
        let mut c = [Connection::EMPTY];
        c[0].used = true;
        c[0].phase = Phase::Body;
        c[0].route = route;
        let mut t = wired(b"");
        let mut out = std::vec![0u8; 256];
        control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
        assert_eq!(c[0].phase, Phase::Head, "the answer completed: {route:?}");
        assert_eq!(t.written, b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n", "{route:?}");
    }
}
#[test]
fn the_native_images_route_lists_what_the_boot_published() {
    let mut input = std::vec![std::vec::Vec::new(); 1];
    // Two rows, in the boot's own order. `source` is `slot + 1` because that
    // is the token `POST /modelos/control/copies/post/<source>` names, and a
    // scene that reads this list must be able to use a row without a second
    // conversion step.
    unsafe {
        crate::engine::owner::publish_source(4, 1, 1_381_466_112);
        crate::engine::owner::publish_source(5, 2, 16_453_160_960);
    }
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    c[0].route =
        crate::server::http::Route::Control(crate::server::http::ControlPath::NativeImages);
    let mut t = wired(b"");
    let mut out = std::vec![0u8; 512];
    for _ in 0..100 {
        control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
        if c[0].phase == Phase::Head {
            break;
        }
    }
    let text = std::string::String::from_utf8_lossy(&t.written).into_owned();
    assert!(
        text.contains(concat!(
            "{\"native_sources\":[",
            "{\"source\":5,\"slot\":4,\"device\":1,\"bytes\":1381466112},",
            "{\"source\":6,\"slot\":5,\"device\":2,\"bytes\":16453160960}]}"
        )),
        "reply was {text}"
    );
}

#[test]
fn stats_reply_does_not_admit_generate_or_claim_model_readiness() {
    let mut input = std::vec![std::vec::Vec::new(); 1];
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::Generate(0);
    let mut t = wired(b"");
    let mut out = std::vec![0u8; 256];
    assert_eq!(control_reply(&mut t, &mut c, &mut input, &mut out), Ok(0));
    assert!(t.written.is_empty());
    assert_eq!(c[0].phase, Phase::Body);
    c[0].route = crate::server::http::Route::Stats;
    assert_eq!(
        control_reply(&mut t, &mut c, &mut input, &mut [0u8; 2]),
        Err(Error::Capacity)
    );
    assert!(t.written.is_empty());
    assert_eq!(c[0].tx_have, 0);
}

#[test]
fn fragmented_body_admits_without_consuming_the_pipelined_request() {
    use crate::server::body::{MAGIC, VERSION};
    let body: std::vec::Vec<u8> = [MAGIC, VERSION, 16, 1, 7, 1, 3, 42]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let head = b"POST /generate HTTP/1.1\r\nContent-Length: 32\r\n\r\n";
    let next = b"GET /modelos_stats HTTP/1.1\r\n\r\n";
    let mut t = wired(head);
    let mut input = std::vec![std::vec::Vec::new(); 1];
    let mut connections = [Connection::EMPTY; 1];
    accept(&mut t, &mut connections, 1, 41).unwrap();
    read(&mut t, &mut connections, &mut input, 2).unwrap();
    assert_eq!(connections[0].length, head.len());
    assert!(body_range(&connections[0]).is_none());
    t.streams[0].extend_from_slice(&body[..12]);
    read(&mut t, &mut connections, &mut input, 3).unwrap();
    assert!(body_range(&connections[0]).is_none());
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    let mut requests = [Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    }; 2];
    let mut words = [0u32; 128];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 2];
    assert_eq!(
        admit_body(
            (19, &mut instance),
            41,
            3,
            &mut connections[0],
            &mut input[0],
            &mut requests,
            &mut words,
            &mut handles
        ),
        Err(Error::State)
    );
    assert_eq!(instance.accounting().live, 0);
    t.streams[0].extend_from_slice(&body[12..]);
    t.streams[0].extend_from_slice(next);
    read(&mut t, &mut connections, &mut input, 4).unwrap();
    let end = head.len() + body.len();
    assert_eq!(body_range(&connections[0]), Some(head.len()..end));
    assert_ne!(
        connections[0].have, connections[0].body,
        "header and pipelined bytes are not body bytes"
    );
    assert_eq!(
        admit_body(
            (19, &mut instance),
            41,
            4,
            &mut connections[0],
            &mut input[0],
            &mut requests,
            &mut words,
            &mut handles
        ),
        Ok((1, 0))
    );
    assert_eq!(connections[0].phase, Phase::Stream);
    assert_eq!(instance.accounting().live, 1);
    assert_eq!(t.streams[0], next);
}

#[test]
fn terminal_request_releases_only_after_flush_and_retries_the_same_handle() {
    let event = Event {
        handle: Handle {
            slot: 4,
            generation: 8,
        },
        request: 9,
        session: 7,
        token: 3,
        sequence: 128,
        terminal: true,
        cancelled: false,
    };
    let mut connections = [Connection::EMPTY];
    connections[0].used = true;
    connections[0].phase = Phase::Stream;
    connections[0].instance = 2;
    connections[0].session = 7;
    connections[0].live = 1;
    let mut t = wired(b"");
    t.fail_flush = true;
    let mut output = std::vec![0u8; 1024];
    let mut attempts = 0;
    assert_eq!(
        drain(
            &mut t,
            &mut connections,
            &mut [std::vec::Vec::new()],
            &[Some(event)],
            &mut output,
            |_, _| Some(0),
            |_, _| {
                attempts += 1;
                Ok(())
            }
        ),
        Err(Error::State)
    );
    assert_eq!(attempts, 0);
    assert_eq!(connections[0].live, 1);
    assert_eq!(connections[0].terminal_rows[0].unwrap().handle, event.handle);
    let framed = t.written.clone();
    t.fail_flush = false;
    assert_eq!(
        drain(
            &mut t,
            &mut connections,
            &mut [std::vec::Vec::new()],
            &[],
            &mut output,
            |_, _| None,
            |id, e| {
                assert_eq!(id, 2);
                assert_eq!(e.handle, event.handle);
                attempts += 1;
                Err(Error::State)
            }
        ),
        Err(Error::State)
    );
    assert_eq!(connections[0].live, 1);
    assert!(connections[0].released < connections[0].ended);
    drain(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &[],
        &mut output,
        |_, _| None,
        |id, e| {
            assert_eq!((id, e.session, e.handle), (2, 7, event.handle));
            attempts += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(attempts, 2);
    assert_eq!(connections[0].live, 0);
    assert_eq!(connections[0].released, connections[0].ended);
    assert_eq!(t.written, framed);
    drain(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &[],
        &mut output,
        |_, _| None,
        |_, _| panic!("terminal released twice"),
    )
    .unwrap();
}

#[test]
fn interleaved_bodies_keep_each_connections_original_bytes() {
    let heads = [
        b"POST /generate/1 HTTP/1.1\r\nContent-Length: 4\r\n\r\n".as_slice(),
        b"POST /generate/3 HTTP/1.1\r\nContent-Length: 7\r\n\r\n".as_slice(),
    ];
    let mut t = Wired {
        streams: heads.iter().map(|h| h.to_vec()).collect(),
        accepted: std::vec::Vec::new(),
        written: std::vec::Vec::new(),
        fail_flush: false,
    };
    let mut connections = [Connection::EMPTY; 2];
    let mut input = std::vec![std::vec::Vec::new(); 2];
    assert_eq!(accept(&mut t, &mut connections, 1, 100), Ok(2));
    read(&mut t, &mut connections, &mut input, 2).unwrap();
    t.streams[0].extend_from_slice(b"AB");
    t.streams[1].extend_from_slice(b"1234567");
    read(&mut t, &mut connections, &mut input, 3).unwrap();
    assert!(body_range(&connections[0]).is_none());
    assert!(body_range(&connections[1]).is_some());
    t.streams[0].extend_from_slice(b"CD");
    read(&mut t, &mut connections, &mut input, 4).unwrap();
    for (i, expected) in [b"ABCD".as_slice(), b"1234567".as_slice()]
        .iter()
        .enumerate()
    {
        let own = &input[i];
        assert_eq!(&own[body_range(&connections[i]).unwrap()], *expected);
    }
}

#[test]
fn a_keep_alive_socket_reads_its_next_request_after_a_terminal_response() {
    // The response head says keep-alive, so the client reuses the socket. A
    // connection left in `Response` is one `read` skips, and the client then
    // waits out its timeout on bytes nobody reads.
    let event = Event {
        handle: Handle {
            slot: 4,
            generation: 8,
        },
        request: 9,
        session: 7,
        token: 3,
        sequence: 128,
        terminal: true,
        cancelled: false,
    };
    let mut connections = [Connection::EMPTY];
    connections[0].used = true;
    connections[0].served = true;
    connections[0].phase = Phase::Stream;
    connections[0].session = 7;
    connections[0].count = 1;
    connections[0].live = 1;
    let mut t = wired(b"");
    let mut output = std::vec![0u8; 1024];
    drain(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &[Some(event)],
        &mut output,
        |_, _| Some(0),
        |_, _| Ok(()),
    )
    .unwrap();
    assert_eq!(
        connections[0].phase,
        Phase::Head,
        "a completed keep-alive response leaves the socket readable"
    );
    assert_eq!(connections[0].live, 0);
    assert!(
        !connections[0].head_sent,
        "the next request writes its own head"
    );
    assert!(connections[0].served, "the socket stays served");
    // The second request on the same socket must also finish: `drain` writes
    // one terminal per response, and leaving `ended` set from the first would
    // drop the second's, so its client waits out its timeout on a stream that
    // never ends.
    let next = Event {
        handle: Handle {
            slot: 4,
            generation: 9,
        },
        request: 10,
        session: 7,
        token: 4,
        sequence: 3,
        terminal: true,
        cancelled: false,
    };
    connections[0].phase = Phase::Stream;
    connections[0].count = 1;
    connections[0].live = 1;
    let sent = t.written.len();
    drain(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &[Some(next)],
        &mut output,
        |_, _| Some(0),
        |_, _| Ok(()),
    )
    .unwrap();
    assert_eq!(
        connections[0].ended, 0,
        "the second response's terminal left and the socket recycled again"
    );
    assert!(
        t.written.len() > sent,
        "the second response wrote its terminator"
    );
    assert!(
        t.written[sent..].ends_with(b"0\r\n\r\n"),
        "the client's stream ends a second time"
    );
}

#[test]
fn accept_uses_the_transports_socket_index_and_reuses_a_drained_slot() {
    struct SocketOrder {
        order: std::collections::VecDeque<u32>,
    }
    impl Transport for SocketOrder {
        fn accept(&mut self) -> Option<u32> {
            self.order.pop_front()
        }
        fn read(&mut self, _: u32, _: &mut [u8]) -> Result<usize> {
            Err(Error::State)
        }
        fn write(&mut self, _: u32, bytes: &[u8]) -> Result<usize> {
            Ok(bytes.len())
        }
        fn eof(&mut self, _: u32) -> bool {
            false
        }
    }
    let mut t = SocketOrder {
        order: [2, 0].into_iter().collect(),
    };
    let mut connections = [Connection::EMPTY; 3];
    assert_eq!(accept(&mut t, &mut connections, 1, 100), Ok(2));
    assert_eq!(connections[2].session, 100);
    assert_eq!(connections[0].session, 101);
    assert!(!connections[1].used);
    connections[2].phase = Phase::Response;
    connections[2].served = true;
    t.order.push_back(2);
    assert_eq!(accept(&mut t, &mut connections, 2, 102), Ok(1));
    assert_eq!(connections[2].session, 102);
    assert_eq!(connections[2].phase, Phase::Head);
    assert!(!connections[2].served);
}

#[test]
fn a_full_instance_retains_the_original_body_until_a_slot_is_released() {
    use crate::engine::Admission;
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 1);
    let mut occupied = std::vec::Vec::new();
    for request in 1..=8 {
        occupied.push(
            instance
                .admit(
                    Admission {
                        session: 1,
                        sharing_scope: 0,
                        request,
                        output: 1,
                        first_deadline: 100,
                        token_interval: 1,
                    },
                    &[1],
                )
                .unwrap(),
        );
    }
    let wire = [body::MAGIC, body::VERSION, 16, 1, 7, 1, 3, 42];
    let mut input = std::vec![0u8; 512];
    input[0] = b'H';
    for (at, word) in wire.iter().enumerate() {
        input[1 + at * 4..1 + at * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let original = input.clone();
    let mut conn = Connection::EMPTY;
    conn.used = true;
    conn.phase = Phase::Body;
    conn.session = 41;
    conn.length = 1;
    conn.have = 33;
    conn.body = 32;
    conn.arrival = 9;
    let mut requests = [Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    }; 1];
    let mut words = [0u32; 128];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 1];
    assert_eq!(
        admit_body(
            (19, &mut instance),
            41,
            10,
            &mut conn,
            &mut input,
            &mut requests,
            &mut words,
            &mut handles
        ),
        Ok((0, 1))
    );
    assert_eq!(
        body_range(&conn),
        Some(1..33),
        "a refused POST still owns its original body"
    );
    assert_eq!(conn.session, 41);
    assert_eq!(conn.arrival, 9);
    assert_eq!(conn.instance, 19);
    assert_eq!(instance.accounting().live, 8);
    assert_eq!(conn.state_tokens, 4);
    assert_eq!(crate::server::stage::pending_state_tokens(&[conn], 19), 4);
    assert_eq!(instance.reserved_state_tokens(1), Ok(16));
    assert_eq!(instance.reserved_state_tokens(16), Ok(128));
    instance.withdraw_admission(1, occupied[0]).unwrap();
    words.fill(0xdeadbeef);
    assert_eq!(
        admit_body(
            (19, &mut instance),
            41,
            11,
            &mut conn,
            &mut input,
            &mut requests,
            &mut words,
            &mut handles
        ),
        Ok((1, 0))
    );
    assert_eq!(conn.phase, Phase::Stream);
    assert_eq!(conn.instance, 19);
    assert_eq!(instance.accounting().live, 8);
    assert_eq!(input, original);
    assert_eq!(instance.reserved_state_tokens(1), Ok(18));
    assert_eq!(crate::server::stage::pending_state_tokens(&[conn], 19), 0);
}

#[test]
fn a_waiting_adopter_reuses_its_exact_wire_and_text_slot() {
    let wire = [body::MAGIC, body::VERSION, 16, 1, 7, 1, 3, 42];
    let mut input = std::vec![0u8; 512];
    input[0] = b'H';
    input[1..3].copy_from_slice(b"{}");
    let mut conn = Connection::EMPTY;
    conn.used = true;
    conn.phase = Phase::Body;
    conn.length = 1;
    conn.body = 2;
    conn.have = 3;
    conn.session = 41;
    let mut words = [0u32; 128];
    let mut encodes = 0;
    assert_eq!(
        retain_wire(&mut conn, &mut input, &mut words, |json, out| {
            encodes += 1;
            assert_eq!(json, b"{}");
            out[..wire.len()].copy_from_slice(&wire);
            Ok((wire.len(), 43))
        }),
        Ok(wire.len())
    );
    assert_eq!(conn.phase, Phase::Adopt);
    assert_eq!(conn.text_id, 43);
    words.fill(0xdeadbeef);
    assert_eq!(
        retain_wire(&mut conn, &mut input, &mut words, |_, _| panic!(
            "already prepared/adopted"
        )),
        Ok(wire.len())
    );
    assert_eq!(&words[..wire.len()], &wire);
    assert_eq!(conn.text_id, 43);
    assert_eq!(encodes, 1);
}

#[test]
fn completed_http_eof_reuses_one_slot_beyond_the_service_capacity() {
    let mut connections = [Connection::EMPTY];
    let mut input = std::vec![std::vec::Vec::new(); 1];
    let mut output = std::vec![0u8; 1024];
    let mut closed = std::vec::Vec::new();
    for session in 1..=crate::server::stage::MIN_CONNECTIONS * 3 {
        let mut t = wired(b"GET /server_info HTTP/1.1\r\n\r\n");
        assert_eq!(
            accept(&mut t, &mut connections, session as u64, session as u64),
            Ok(1)
        );
        assert_eq!(connections[0].session, session as u64);
        read(&mut t, &mut connections, &mut input, session as u64).unwrap();
        assert!(control_reply(&mut t, &mut connections, &mut input, &mut output).unwrap() > 0);
        assert_eq!(connections[0].phase, Phase::Head);
        read(&mut t, &mut connections, &mut input, session as u64).unwrap();
        assert!(connections[0].read_eof);
        assert_eq!(
            retire_connections(
                &mut connections,
                |index, reset| {
                    assert!(!reset);
                    closed.push(index);
                    Ok(())
                },
                |_| panic!("EOF closes gracefully before pressure reclamation")
            ),
            1
        );
        assert!(!connections[0].used);
    }
    assert_eq!(closed.len(), crate::server::stage::MIN_CONNECTIONS * 3);
}

#[test]
fn connection_retirement_preserves_waiting_wires_live_and_terminal_owners() {
    let mut base = Connection::EMPTY;
    base.used = true;
    base.served = true;
    base.read_eof = true;
    let mut live = base;
    live.phase = Phase::Stream;
    live.live = 1;
    let mut wire = base;
    wire.phase = Phase::Adopt;
    wire.have = 16;
    let mut decoder = base;
    decoder.text_id = 7;
    let mut partial = base;
    partial.have = 3;
    let mut queued = base;
    queued.tx_have = 10;
    queued.tx_sent = 4;
    let mut terminal = base;
    terminal.live = 1;
    terminal.ended = 1;
    terminal.phase = Phase::Response;
    terminal.terminal_rows[0] = Some(Event {
        handle: Handle {
            slot: 1,
            generation: 3,
        },
        request: 9,
        session: 2,
        token: 17,
        sequence: 128,
        terminal: true,
        cancelled: false,
    });
    let mut connections = [live, wire, decoder, partial, queued, terminal];
    assert_eq!(
        retire_connections(
            &mut connections,
            |_, _| panic!("retained owner"),
            |_| panic!("retained owner")
        ),
        0
    );
    assert!(connections.iter().all(|c| c.used));
    assert_eq!(connections[2].text_id, 7);
    assert_eq!(connections[5].terminal_rows[0].unwrap().handle.generation, 3);
}

#[test]
fn failed_close_and_unacknowledged_keepalive_retry_without_losing_the_slot() {
    let mut c = Connection::EMPTY;
    c.used = true;
    c.served = true;
    c.read_eof = true;
    c.session = 19;
    let mut connections = [c];
    assert_eq!(
        retire_connections(&mut connections, |_, _| Err(Error::State), |_| panic!()),
        0
    );
    assert_eq!(connections[0].session, 19);
    assert!(connections[0].read_eof);
    connections[0].read_eof = false;
    assert_eq!(
        retire_connections(&mut connections, |_, _| panic!(), |_| Ok(false)),
        0
    );
    assert!(connections[0].used);
    assert_eq!(
        retire_connections(
            &mut connections,
            |_, _| panic!(),
            |index| {
                assert_eq!(index, 0);
                Ok(true)
            }
        ),
        1
    );
    assert!(!connections[0].used);
    connections[0] = c;
    connections[0].phase = Phase::Lost;
    assert_eq!(
        retire_connections(
            &mut connections,
            |index, reset| {
                assert_eq!(index, 0);
                assert!(reset);
                Ok(())
            },
            |_| panic!()
        ),
        1
    );
}

#[test]
fn one_http_batch_routes_sixteen_decoders_and_finishes_after_every_row_ack() {
    use std::cell::RefCell;
    let mut c = Connection::EMPTY;
    c.used = true;
    c.phase = Phase::Stream;
    c.session = 77;
    c.instance = 19;
    c.count = 16;
    c.live = 16;
    c.admitted_rows = 16;
    c.text_id = 101;
    let mut connections = [c];
    let mut t = wired(b"");
    let mut output = std::vec![0u8; 4096];
    let seen = RefCell::new([0u32; 16]);
    let finished = RefCell::new([false; 16]);
    let released = RefCell::new(std::vec::Vec::new());
    let dropped = RefCell::new(std::vec::Vec::new());
    let decode =
        |id: u32, op: u32, _sequence: u32, value: u32, out: &mut [u8]| -> Result<Option<usize>> {
            let at = (id - 101) as usize;
            assert!(at < 16);
            if op == 16 {
                seen.borrow_mut()[at] += 1;
                assert!(seen.borrow()[at] <= 128);
                assert_eq!(value, at as u32);
            } else {
                assert_eq!(op, 17);
                assert!(!finished.borrow()[at]);
                finished.borrow_mut()[at] = true;
            }
            out[..10].copy_from_slice(b"data: {}\n\n");
            Ok(Some(10))
        };
    let drop_row = |id| {
        assert!(released.borrow().contains(&id));
        assert!(!dropped.borrow().contains(&id));
        dropped.borrow_mut().push(id);
    };
    let mut duplicate = None;
    for step in 0..128 {
        let mut events = std::vec::Vec::new();
        for row in (0..16).rev() {
            if row == 0 && step != 0 {
                continue;
            }
            let event = Event {
                handle: Handle {
                    slot: row,
                    generation: 9,
                },
                request: 101 + row,
                session: 77,
                token: row,
                sequence: step + 1,
                terminal: row == 0 || step == 127,
                cancelled: false,
            };
            if row == 0 {
                duplicate = Some(event);
            }
            events.push(Some(event));
        }
        if step > 0 {
            events.push(duplicate);
        }
        t.fail_flush = step == 127;
        let result = drain_with_decoder(
            &mut t,
            &mut connections,
            &mut [std::vec::Vec::new()],
            &events,
            &mut output,
            |_, _| panic!("JSON decoder"),
            |instance, e| {
                assert_eq!(instance, 19);
                released.borrow_mut().push(e.request);
                Ok(())
            },
            decode,
            drop_row,
        );
        if step == 127 {
            assert_eq!(result, Err(Error::State));
        } else {
            result.unwrap();
        }
        if step == 0 {
            assert_eq!(connections[0].phase, Phase::Stream);
            assert_eq!(connections[0].live, 15);
            assert!(!t.written.windows(6).any(|w| w == b"[DONE]"));
        }
    }
    assert_eq!(seen.borrow()[0], 1);
    assert!(seen.borrow()[1..].iter().all(|n| *n == 128));
    assert!(finished.borrow().iter().all(|v| *v));
    assert_eq!(released.borrow().len(), 1);
    assert_eq!(connections[0].ended, 16);
    assert_eq!(connections[0].live, 15);
    let framed = t.written.clone();
    t.fail_flush = false;
    assert_eq!(
        drain_with_decoder(
            &mut t,
            &mut connections,
            &mut [std::vec::Vec::new()],
            &[],
            &mut output,
            |_, _| None,
            |_, e| {
                if e.request == 108 {
                    return Err(Error::State);
                }
                released.borrow_mut().push(e.request);
                Ok(())
            },
            decode,
            drop_row
        ),
        Err(Error::State)
    );
    assert!(connections[0].released < connections[0].ended);
    drain_with_decoder(
        &mut t,
        &mut connections,
        &mut [std::vec::Vec::new()],
        &[],
        &mut output,
        |_, _| None,
        |_, e| {
            assert!(!released.borrow().contains(&e.request));
            released.borrow_mut().push(e.request);
            Ok(())
        },
        decode,
        drop_row,
    )
    .unwrap();
    assert_eq!(released.borrow().len(), 16);
    assert_eq!(dropped.borrow().len(), 16);
    assert_eq!(t.written, framed);
    assert_eq!(connections[0].phase, Phase::Head);
    assert_eq!(connections[0].text_id, 0);
    assert_eq!(connections[0].released, connections[0].ended);
    assert_eq!(
        t.written
            .windows(http::SSE_HEAD.len())
            .filter(|w| *w == http::SSE_HEAD)
            .count(),
        1
    );
    assert_eq!(t.written.windows(6).filter(|w| *w == b"[DONE]").count(), 1);
    assert!(t.written.ends_with(b"0\r\n\r\n"));
}

#[test]
fn partial_batch_retries_only_its_unadmitted_suffix_while_streaming() {
    use crate::engine::Admission;
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 1);
    let mut occupied = std::vec::Vec::new();
    for request in 1..=7 {
        occupied.push(
            instance
                .admit(
                    Admission {
                        session: 1,
                        sharing_scope: 0,
                        request,
                        output: 1,
                        first_deadline: 100,
                        token_interval: 1,
                    },
                    &[1],
                )
                .unwrap(),
        );
    }
    let wire = [
        body::MAGIC,
        body::VERSION,
        32,
        2,
        101,
        1,
        3,
        42,
        102,
        1,
        4,
        43,
    ];
    let mut input = std::vec![0u8; 512];
    input[0] = b'H';
    for (at, w) in wire.iter().enumerate() {
        input[1 + 4 * at..5 + 4 * at].copy_from_slice(&w.to_le_bytes());
    }
    let original = input.clone();
    let mut c = Connection::EMPTY;
    c.used = true;
    c.phase = Phase::Body;
    c.session = 41;
    c.length = 1;
    c.body = wire.len() * 4;
    c.have = 1 + c.body;
    let mut requests = [Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    }; 2];
    let mut words = [0u32; 128];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 2];
    assert_eq!(
        admit_body(
            (19, &mut instance),
            41,
            10,
            &mut c,
            &mut input,
            &mut requests,
            &mut words,
            &mut handles
        ),
        Ok((1, 1))
    );
    let first = handles[0];
    assert_eq!(c.admitted_rows, 1);
    assert_eq!(c.count, 2);
    assert_eq!(c.live, 1);
    assert_eq!(c.phase, Phase::Stream);
    assert!(body_range(&c).is_some());
    assert_eq!(crate::server::stage::pending_state_tokens(&[c], 19), 5);
    instance.withdraw_admission(1, occupied[0]).unwrap();
    words.fill(0xdeadbeef);
    assert_eq!(
        admit_body(
            (19, &mut instance),
            41,
            11,
            &mut c,
            &mut input,
            &mut requests,
            &mut words,
            &mut handles
        ),
        Ok((1, 0))
    );
    assert_ne!(first, handles[0]);
    assert_eq!(c.admitted_rows, 2);
    assert_eq!(c.live, 2);
    assert_eq!(input, original);
    assert!(body_range(&c).is_none());
    assert_eq!(crate::server::stage::pending_state_tokens(&[c], 19), 0);
    assert_eq!(instance.accounting().live, 8);
}

#[test]
fn decoder_ids_from_grown_credit_reach_the_original_instance() {
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 1);
    let mut requests = [Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    }; 1];
    let mut words = [0u32; 16];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 1];
    for id in [129, 137, 257, u32::MAX] {
        // The text side already adopted this single row. Only its identifier
        // is large, not its row count or the receiving Image's envelope.
        let wire = [body::MAGIC, body::VERSION, 16, 1, id, 1, 3, 42];
        let mut input = std::vec![0u8; 128];
        for (at, word) in wire.iter().enumerate() {
            input[1 + at * 4..5 + at * 4].copy_from_slice(&word.to_le_bytes());
        }
        let original = input.clone();
        let mut connection = Connection::EMPTY;
        connection.used = true;
        connection.phase = Phase::Adopt;
        connection.route = http::Route::Generate(19);
        connection.session = 41;
        connection.length = 1;
        connection.body = wire.len() * 4;
        connection.wire = wire.len() * 4;
        connection.have = 1 + connection.wire;
        assert_eq!(
            admit_body(
                (19, &mut instance),
                41,
                10,
                &mut connection,
                &mut input,
                &mut requests,
                &mut words,
                &mut handles
            ),
            Ok((1, 0))
        );
        assert_eq!(connection.phase, Phase::Stream);
        assert_eq!(connection.admitted_rows, 1);
        assert_eq!(connection.count, 1);
        assert_eq!(instance.accounting().live, 1);
        assert_eq!(words[4], id);
        assert_eq!(input, original, "admission retains the exact adopted wire");
        instance.withdraw_admission(41, handles[0]).unwrap();
        assert_eq!(instance.accounting().live, 0);
    }
    assert_eq!(instance.accounting().admitted, 4);
    assert_eq!(instance.accounting().released, 4);
}
#[test]
fn a_policy_object_body_waits_for_its_whole_object_then_attaches() {
    // The one control route with a body. A client's object is buffered in
    // the connection's own input span, so the loader must see every declared
    // byte: a head-only pass answers nothing and keeps the slot, and the
    // pass that has the last byte attaches.
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::PolicyObject { instance: 3 };
    c[0].length = 48;
    c[0].body = 4;
    c[0].have = 52;
    let mut input = std::vec![std::vec::Vec::new(); 1];
    input[0].resize(52, 0);
    input[0][48..52].copy_from_slice(b"junk");
    let mut out = std::vec![0u8; 512];
    let mut t = wired(b"");
    control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
    // Answered, not left waiting: the reply's own bytes, then the slot back
    // at `Head` for the next request.
    let text = std::string::String::from_utf8_lossy(&t.written).into_owned();
    assert!(
        text.contains(&self::std::format!("\"error\":{}", Error::Invalid as u32)),
        "four bytes named no object, so nothing was loaded: {text}"
    );
    assert_eq!(c[0].phase, Phase::Head);
    // Every byte present is the same answer as a short object: the route
    // attaches nothing and says why.
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::PolicyObject { instance: 3 };
    c[0].length = 48;
    c[0].body = 4;
    c[0].have = 51;
    let mut t = wired(b"");
    control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
    assert!(
        c[0].control.is_none(),
        "a declared byte is still missing"
    );
    assert_eq!(c[0].tx_sent, 0);
}

#[test]
fn a_posted_policy_object_attaches_to_the_instance_it_names() {
    // The whole path a client takes: one registered Instance, its `.so`
    // POSTed as the body, and the Instance's table afterwards. The body is
    // the object the test builds, so this is also the proof that a policy
    // reaches a running Instance through the control port with no rebuild.
    use crate::engine::owner::registry;
    let _serial = crate::platform::objects::SERIAL
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // The registry's pool wants RAM and its list wants exclusivity; the
    // boot's own tests provision the same way.
    let ram = std::vec![0u64; (16 << 20) / 8].into_boxed_slice();
    let mut ram = ram;
    unsafe {
        crate::platform::objects::add_ram(crate::memory::Range {
            address: ram.as_mut_ptr() as u64,
            bytes: (ram.len() * 8) as u64,
        })
        .unwrap();
    }
    let header = crate::image::Envelope {
        key: 23,
        bytes: 1 << 20,
        layers: 8,
        hidden: 512,
        kv_heads: 2,
        vocab: 1000,
        family: 1,
        programs: 12,
        sequence: 32,
        output: 16,
        batch: 2,
        rows: 4,
    };
    let id = unsafe {
        crate::engine::owner::create_from_image(
            crate::engine::owner::Header::Native(&header),
            b"posted-policy",
            1 << 18,
            crate::Policy::Deadline,
        )
        .expect("the Image alone must be enough")
    };
    let before = unsafe { registry::get(id).unwrap().policy_table() };
    assert_eq!(
        before.pcie_num, None,
        "the Image's own table before the object"
    );
    let object = crate::engine::policy::loaded::sample();
    let head = self::std::format!(
        "POST /modelos/control/policy-object/{id} HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        object.len()
    );
    let mut wire = head.into_bytes();
    wire.extend_from_slice(object);
    let mut t = wired(&wire);
    let mut connections = [Connection::EMPTY; 1];
    let mut input = std::vec![std::vec::Vec::new(); 1];
    let mut out = std::vec![0u8; 4096];
    accept(&mut t, &mut connections, 1, 100).unwrap();
    read(&mut t, &mut connections, &mut input, 101).unwrap();
    assert_eq!(
        connections[0].route,
        crate::server::http::Route::PolicyObject { instance: id }
    );
    assert_eq!(connections[0].body, object.len());
    for now in 102..104 {
        read(&mut t, &mut connections, &mut input, now).unwrap();
        control_reply(&mut t, &mut connections, &mut input, &mut out).unwrap();
    }
    let text = std::string::String::from_utf8_lossy(&t.written).into_owned();
    assert!(text.contains("\"accepted\":true"), "{text}");
    // The object's table, at the attachment.
    let after = unsafe { registry::get(id).unwrap().policy_table() };
    assert!(after.lru);
    assert_eq!(after.pcie_num, Some(3));
    unsafe {
        registry::get(id).unwrap().quiesce().unwrap();
        registry::get(id).unwrap().retire().unwrap();
        registry::destroy(id).unwrap();
    }
}

#[test]
fn a_policy_object_reply_parses_as_the_json_the_client_reads() {
    // The row a scene records, parsed field by field like the policy reply's
    // (two boots died on a malformed status body).
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::PolicyObject { instance: 3 };
    c[0].control = Some(ControlResponse::Attach(Ok(crate::server::stage::AttachedPolicy {
        instance: 3,
        bytes: 8192,
        version: 1,
        placement: crate::engine::policy::Placement {
            lru: true,
            pcie_num: Some(3),
            pcie_auto: None,
            prefill: false,
            tail_skip: 0,
            ram_keep: 0,
        },
    })));
    let mut input = std::vec![std::vec::Vec::new(); 1];
    let mut t = wired(b"");
    let mut out = std::vec![0u8; 1024];
    for _ in 0..100 {
        control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
        if c[0].phase == Phase::Head {
            break;
        }
    }
    let text = std::string::String::from_utf8_lossy(&t.written).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").expect("a head and a body");
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    let mut depth = 0i32;
    for b in body.bytes() {
        match b {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        assert!(depth >= 0, "no closing brace precedes its opener: {body}");
    }
    assert_eq!(depth, 0, "every brace closes: {body}");
    assert_eq!(
        body,
        "{\"accepted\":true,\"instance\":3,\"bytes\":8192,\"version\":1,\"placement\":{\"lru\":true,\"pcie_num\":3},\"error\":0}",
        "the object and the table its mechanism reads"
    );
    // A refusal still answers, and carries the error code a scene reads.
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::PolicyObject { instance: 3 };
    c[0].control = Some(ControlResponse::Attach(Err(Error::Invalid)));
    let mut t = wired(b"");
    for _ in 0..100 {
        control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
        if c[0].phase == Phase::Head {
            break;
        }
    }
    let text = std::string::String::from_utf8_lossy(&t.written).into_owned();
    let (_, body) = text.split_once("\r\n\r\n").expect("a head and a body");
    assert_eq!(
        body,
        self::std::format!("{{\"accepted\":false,\"error\":{}}}", Error::Invalid as u32)
    );
}

#[test]
fn a_policy_reply_parses_as_the_json_the_client_reads() {
    let mut input = std::vec![std::vec::Vec::new(); 1];
    // The reply's bytes, not its fields: a scene parses this with
    // `json.loads` and a boot dies on the first malformed byte (two boots did,
    // `…1795114468180305384` and `…1795115005277445206`). So the writer's own
    // output is parsed here, field by field.
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    c[0].route = crate::server::http::Route::Policy {
        instance: 3,
        policy: crate::engine::Policy::Lru,
    };
    c[0].control = Some(ControlResponse::Policy(crate::server::stage::PolicyReply {
        instance: 3,
        policy: crate::engine::Policy::Lru,
        placement: crate::engine::Policy::Lru.placement(),
        accepted: true,
        error: 0,
    }));
    let mut t = wired(b"");
    let mut out = std::vec![0u8; 1024];
    for _ in 0..100 {
        control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
        if c[0].phase == Phase::Head {
            break;
        }
    }
    let text = std::string::String::from_utf8_lossy(&t.written).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").expect("a head and a body");
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    // Balanced braces and one value per name: the two defects were an
    // unclosed object and one brace too many, so both are counted here.
    let mut depth = 0i32;
    for b in body.bytes() {
        match b {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        assert!(depth >= 0, "no closing brace precedes its opener: {body}");
    }
    assert_eq!(depth, 0, "every brace closes: {body}");
    assert!(
        !body.contains("}},"),
        "one brace continues the object: {body}"
    );
    assert_eq!(
        body,
        "{\"accepted\":true,\"instance\":3,\"policy\":\"lru\",\"placement\":{\"lru\":true,\"pcie_num\":-1},\"error\":0}",
        "the policy and the table its mechanism reads"
    );
}

/// A transport whose every write fails, as a reset peer's does.
struct Reset;
impl Transport for Reset {
    fn accept(&mut self) -> Option<u32> {
        None
    }
    fn read(&mut self, _: u32, _: &mut [u8]) -> Result<usize> {
        Err(Error::Engine)
    }
    fn write(&mut self, _: u32, _: &[u8]) -> Result<usize> {
        Err(Error::Engine)
    }
    fn eof(&mut self, _: u32) -> bool {
        true
    }
}
impl Flush for Reset {
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

fn streaming(session: u64) -> Connection {
    let mut c = Connection::EMPTY;
    c.used = true;
    c.phase = Phase::Stream;
    c.instance = 2;
    c.session = session;
    c.live = 1;
    c.count = 1;
    c.admitted_rows = 1;
    c
}

#[test]
fn a_streaming_connection_whose_peer_left_cancels_its_session_once() {
    let mut connections = [streaming(7), Connection::EMPTY];
    // The Wired transport's stream for socket 0 is empty: its peer finished.
    let mut t = wired(b"");
    let mut asked = std::vec::Vec::new();
    let mut cancel = |instance: u64, session: u64| {
        asked.push((instance, session));
        Ok(1)
    };
    assert_eq!(cancel_gone(&mut t, &mut connections, &mut cancel), 1);
    assert_eq!(
        cancel_gone(&mut t, &mut connections, &mut cancel),
        0,
        "once"
    );
    assert_eq!(asked, std::vec![(2, 7)]);
    assert!(connections[0].gone && connections[0].cancelled);
}

#[test]
fn a_peer_still_sending_keeps_its_requests() {
    let mut connections = [streaming(7)];
    let mut t = wired(b"more bytes");
    let mut asked = 0;
    assert_eq!(
        cancel_gone(&mut t, &mut connections, |_, _| {
            asked += 1;
            Ok(1)
        }),
        0
    );
    assert_eq!(asked, 0);
    assert!(!connections[0].gone);
}

#[test]
fn a_reset_peer_gets_no_frames_and_its_cancelled_row_still_releases() {
    let event = Event {
        handle: Handle {
            slot: 4,
            generation: 8,
        },
        request: 9,
        session: 7,
        token: 0,
        sequence: 3,
        terminal: true,
        cancelled: true,
    };
    let mut connections = [streaming(7)];
    let mut t = Reset;
    let mut output = std::vec![0u8; 1024];
    let mut released = 0;
    assert_eq!(
        drain(
            &mut t,
            &mut connections,
            &mut [std::vec::Vec::new()],
            &[Some(event)],
            &mut output,
            |_, _| Some(0),
            |_, e| {
                assert_eq!(e.handle, event.handle);
                released += 1;
                Ok(())
            }
        ),
        Ok(0),
        "a failed write ends nobody else's stream"
    );
    assert_eq!(released, 1);
    assert_eq!(connections[0].live, 0);
    assert_eq!(
        connections[0].phase,
        Phase::Lost,
        "reset by retirement, never a quiet end of an unfinished response"
    );
}

#[test]
fn workload_class_unknown_instance_is_an_explicit_refusal() {
    let _serial = crate::platform::objects::SERIAL
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for route in [
        http::Route::Class {
            instance: u64::MAX,
            class: Some(crate::engine::policy::schedule::Class::Batch),
        },
        http::Route::VramShare {
            instance: u64::MAX,
            bytes: Some(u64::MAX),
        },
        http::Route::VramShare {
            instance: u64::MAX,
            bytes: None,
        },
    ] {
        let mut c = [Connection::EMPTY];
        c[0].used = true;
        c[0].phase = Phase::Body;
        c[0].route = route;
        let mut t = wired(b"");
        let mut input = std::vec![std::vec::Vec::new(); 1];
        let mut out = std::vec![0; 512];
        control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
        let text = std::string::String::from_utf8(t.written).unwrap();
        assert!(text.contains("\"accepted\":false"));
        assert!(text.contains("\"class\":null"));
        assert!(text.contains(&std::format!("\"error\":{}", Error::Stale as u32)));
        assert!(text.contains("\"vram_share\":null"));
    }
}

#[test]
fn a_body_refused_by_a_parked_or_full_instance_keeps_its_state_demand() {
    // Capacity: the Instance is full; State: it is parked or still waking.
    // Both admit the body later, so a cold wake must see its demand.
    assert!(keeps_demand(Error::Capacity));
    assert!(keeps_demand(Error::State));
    assert!(!keeps_demand(Error::Invalid));
    assert!(!keeps_demand(Error::Stale));
}

/// A transport whose send buffers take at most `room[index]` more bytes,
/// as the NIC's TCP state does (`net::stack::write`): a frame may leave in
/// parts, or not at all (`AGAIN`, which the NIC reports as `Ok(0)`).
struct Trickle {
    written: std::vec::Vec<std::vec::Vec<u8>>,
    room: std::vec::Vec<usize>,
}
impl Transport for Trickle {
    fn accept(&mut self) -> Option<u32> {
        None
    }
    fn read(&mut self, _: u32, _: &mut [u8]) -> Result<usize> {
        Err(Error::State)
    }
    fn write(&mut self, index: u32, bytes: &[u8]) -> Result<usize> {
        let index = index as usize;
        let n = bytes.len().min(self.room[index]);
        self.room[index] -= n;
        self.written[index].extend_from_slice(&bytes[..n]);
        Ok(n)
    }
    fn eof(&mut self, _: u32) -> bool {
        false
    }
}
impl Flush for Trickle {
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

/// The SSE frames a chunked response carries after its head, in order, and
/// whether its zero chunk ended it; `None` when a chunk is cut or a byte
/// stands outside one, where a client's chunked reader stops (R14j).
fn chunked_frames(stream: &[u8]) -> Option<(std::vec::Vec<std::string::String>, bool)> {
    let mut at = stream.strip_prefix(http::SSE_HEAD)?;
    let mut frames = std::vec::Vec::new();
    while !at.is_empty() {
        let line = at.windows(2).position(|w| w == b"\r\n")?;
        let size = usize::from_str_radix(core::str::from_utf8(&at[..line]).ok()?, 16).ok()?;
        at = &at[line + 2..];
        if size == 0 {
            return (at == b"\r\n").then_some((frames, true));
        }
        if at.get(size..size + 2)? != b"\r\n" {
            return None;
        }
        frames.push(std::string::String::from_utf8(at[..size].to_vec()).ok()?);
        at = &at[size + 2..];
    }
    Some((frames, false))
}

/// A cumulative decoder like the text component's: each token's frame
/// carries every token so far, about 8 KB near the end, as Flash's did.
fn cumulative(op: u32, sequence: u32, value: u32, out: &mut [u8]) -> Result<Option<usize>> {
    let frame = match op {
        16 | 18 => std::format!(
            "data: {{\"completion_tokens\":{sequence},\"text\":\"{}\"}}\n\n",
            "x".repeat(700 * sequence as usize)
        ),
        17 | 19 => std::format!(
            "data: {{\"completion_tokens\":{sequence},\"finish_reason\":\"{}\"}}\n\n",
            if value == 0 { "length" } else { "abort" }
        ),
        _ => panic!("unexpected decoder operation"),
    };
    if frame.len() <= out.len() {
        out[..frame.len()].copy_from_slice(frame.as_bytes());
    }
    Ok(Some(frame.len()))
}

/// One drain pass over `cumulative` decoders, recording each released row.
fn cumulative_pass(
    t: &mut Trickle,
    connections: &mut [Connection],
    unsent: &mut [std::vec::Vec<u8>],
    events: &[Option<Event>],
    output: &mut std::vec::Vec<u8>,
    released: &mut std::vec::Vec<u32>,
) {
    drain_with_decoder(
        t,
        connections,
        unsent,
        events,
        output,
        |_, _| panic!("JSON decoder"),
        |_, e| {
            released.push(e.request);
            Ok(())
        },
        |_, op, sequence, value, out| cumulative(op, sequence, value, out),
        |_| {},
    )
    .unwrap();
}

fn token(session: u64, request: u32, sequence: u32, output: u32) -> Event {
    Event {
        handle: Handle {
            slot: request,
            generation: 1,
        },
        request,
        session,
        token: sequence,
        sequence,
        terminal: sequence == output,
        cancelled: false,
    }
}

#[test]
fn a_frame_the_transport_takes_in_parts_reaches_the_peer_whole_and_in_order() {
    // R14j: Flash's frame 934 left with 1,265 of its 7.9 KB and drain
    // returned; the rest was never sent, the next frame's chunk header
    // landed inside it, the client's chunked reader stopped there and
    // closed, `cancel_gone` cancelled the Request and only then was the
    // idle Flash parked. Each frame's unsent bytes now wait on their
    // connection and leave first, and the terminal releases its Request
    // only after its own bytes left.
    const OUTPUT: u32 = 12;
    let mut c = streaming(7);
    c.text_id = 101;
    let mut connections = [c];
    let mut unsent = [std::vec::Vec::new()];
    let mut t = Trickle {
        written: std::vec![std::vec::Vec::new()],
        room: std::vec![0],
    };
    let mut output = std::vec![0u8; 8192];
    let mut released = 0;
    // Three tokens a pass while the send buffer's room changes from pass to
    // pass, down to none at all; the last passes only drain what is owed.
    let rooms = [100usize, 1265, 0, 30_000, 5, 9_000, 50, 1 << 20];
    for (pass, room) in rooms.into_iter().enumerate() {
        t.room[0] = room;
        let first = 3 * pass as u32 + 1;
        let events: std::vec::Vec<Option<Event>> = (first..first + 3)
            .filter(|s| *s <= OUTPUT)
            .map(|s| Some(token(7, 101, s, OUTPUT)))
            .collect();
        drain_with_decoder(
            &mut t,
            &mut connections,
            &mut unsent,
            &events,
            &mut output,
            |_, _| panic!("JSON decoder"),
            |instance, e| {
                assert_eq!((instance, e.request, e.sequence), (2, 101, OUTPUT));
                released += 1;
                Ok(())
            },
            |id, op, sequence, value, out| {
                assert_eq!(id, 101);
                cumulative(op, sequence, value, out)
            },
            |id| assert_eq!(id, 101),
        )
        .unwrap();
        if pass + 1 < rooms.len() {
            assert!(!unsent[0].is_empty(), "pass {pass} still owes bytes");
            assert_eq!(released, 0, "no release while its bytes are owed");
            assert_eq!(connections[0].live, 1);
        }
    }
    assert_eq!(released, 1);
    assert!(unsent[0].is_empty());
    assert_eq!(connections[0].live, 0);
    assert_eq!(connections[0].phase, Phase::Head, "the socket serves again");
    let (frames, ended) = chunked_frames(&t.written[0]).expect("every chunk whole");
    assert!(ended, "the zero chunk ends the response");
    assert_eq!(
        frames.len(),
        OUTPUT as usize + 1,
        "every token, then [DONE]"
    );
    for (at, frame) in frames[..OUTPUT as usize].iter().enumerate() {
        let head = std::format!("data: {{\"completion_tokens\":{},", at + 1);
        assert!(frame.starts_with(&head), "frame {} in order", at + 1);
    }
    assert!(frames[OUTPUT as usize - 1].contains("\"finish_reason\":\"length\""));
    assert_eq!(frames[OUTPUT as usize], "data: [DONE]\n\n");
}

#[test]
fn one_connections_short_write_leaves_the_other_streams_their_whole_pass() {
    // Before, a short write returned from drain at that connection, and
    // every connection after it lost this pass's frames and terminals.
    let mut connections = [streaming(7), streaming(8)];
    connections[0].text_id = 101;
    connections[1].text_id = 201;
    let mut unsent = [std::vec::Vec::new(), std::vec::Vec::new()];
    let mut t = Trickle {
        written: std::vec![std::vec::Vec::new(), std::vec::Vec::new()],
        room: std::vec![40, usize::MAX],
    };
    let mut output = std::vec![0u8; 8192];
    let mut released = std::vec::Vec::new();
    let events = [
        Some(token(7, 101, 1, 2)),
        Some(token(8, 201, 1, 2)),
        Some(token(7, 101, 2, 2)),
        Some(token(8, 201, 2, 2)),
    ];
    cumulative_pass(
        &mut t,
        &mut connections,
        &mut unsent,
        &events,
        &mut output,
        &mut released,
    );
    assert_eq!(
        released,
        std::vec![201],
        "the whole stream released at once"
    );
    assert_eq!(connections[1].phase, Phase::Head);
    let (frames, ended) = chunked_frames(&t.written[1]).unwrap();
    assert!(ended);
    assert_eq!(frames.len(), 3);
    assert!(!unsent[0].is_empty());
    assert_eq!(t.written[0].len(), 40, "the first 40 bytes left");
    assert_eq!(connections[0].live, 1, "its terminal waits for its bytes");
    t.room[0] = usize::MAX;
    cumulative_pass(
        &mut t,
        &mut connections,
        &mut unsent,
        &[],
        &mut output,
        &mut released,
    );
    assert_eq!(released, std::vec![201, 101]);
    let (frames, ended) = chunked_frames(&t.written[0]).unwrap();
    assert!(ended);
    assert_eq!(frames.len(), 3);
}

#[test]
fn a_peer_that_stops_reading_is_reset_once_its_rows_release_never_cut() {
    // The bytes a connection may owe are bounded by what it may receive
    // (`UNSENT_BYTES`). Past that the stream cannot go on whole: nothing
    // more is written, `cancel_gone` cancels its Request, the cancelled
    // terminal releases without a write, and retirement resets the socket,
    // so the client reads an error rather than a quiet end.
    let mut c = streaming(7);
    c.text_id = 101;
    let mut connections = [c];
    let mut unsent = [std::vec::Vec::new()];
    let mut t = Trickle {
        written: std::vec![std::vec::Vec::new()],
        room: std::vec![0],
    };
    let mut output = std::vec![0u8; 8192];
    let big = |op: u32, sequence: u32, out: &mut [u8]| -> Result<Option<usize>> {
        assert!(
            matches!(op, 16 | 18),
            "a cancelled row of a gone peer frames nothing"
        );
        let frame = std::format!(
            "data: {{\"completion_tokens\":{sequence},\"text\":\"{}\"}}\n\n",
            "x".repeat(1 << 20)
        );
        if frame.len() <= out.len() {
            out[..frame.len()].copy_from_slice(frame.as_bytes());
        }
        Ok(Some(frame.len()))
    };
    let mut released = 0;
    let frames = UNSENT_BYTES / (1 << 20) + 2;
    for sequence in 1..=frames as u32 {
        drain_with_decoder(
            &mut t,
            &mut connections,
            &mut unsent,
            &[Some(token(7, 101, sequence, 1024))],
            &mut output,
            |_, _| panic!("JSON decoder"),
            |_, _| panic!("no terminal yet"),
            |_, op, sequence, _, out| big(op, sequence, out),
            |_| {},
        )
        .unwrap();
    }
    assert!(
        connections[0].gone,
        "past UNSENT_BYTES the stream cannot go on whole"
    );
    assert!(unsent[0].is_empty());
    assert!(t.written[0].is_empty(), "no byte left, so nothing was cut");
    let mut asked = std::vec::Vec::new();
    assert_eq!(
        cancel_gone(&mut t, &mut connections, |instance, session| {
            asked.push((instance, session));
            Ok(1)
        }),
        1
    );
    assert_eq!(asked, std::vec![(2, 7)]);
    let cancelled = Event {
        token: 0,
        terminal: true,
        cancelled: true,
        ..token(7, 101, frames as u32, 1024)
    };
    drain_with_decoder(
        &mut t,
        &mut connections,
        &mut unsent,
        &[Some(cancelled)],
        &mut output,
        |_, _| panic!("JSON decoder"),
        |_, e| {
            assert!(e.cancelled);
            released += 1;
            Ok(())
        },
        |_, op, sequence, _, out| big(op, sequence, out),
        |id| assert_eq!(id, 101),
    )
    .unwrap();
    assert_eq!(released, 1);
    assert!(t.written[0].is_empty());
    assert_eq!(connections[0].live, 0);
    assert_eq!(connections[0].phase, Phase::Lost);
    let mut closed = std::vec::Vec::new();
    assert_eq!(
        retire_connections(
            &mut connections,
            |index, reset| {
                closed.push((index, reset));
                Ok(())
            },
            |_| panic!("not an idle keep-alive"),
        ),
        1
    );
    assert_eq!(
        closed,
        std::vec![(0, true)],
        "reset, the client reads an error"
    );
}

#[test]
fn a_request_whose_kv_growth_was_refused_is_answered_507_and_the_connection_serves_again() {
    let mut t = wired(b"");
    let mut connections = [Connection::EMPTY];
    let c = &mut connections[0];
    c.used = true;
    c.phase = Phase::Adopt;
    c.session = 3;
    c.instance = 9;
    c.refusal = Some(crate::server::stage::Refusal::KvState {
        instance: 9,
        tokens: 262_144,
    });
    let mut out = [0u8; 512];
    assert_eq!(refusal_reply(&mut t, &mut connections, &mut out), Ok(1));
    let text = std::str::from_utf8(&t.written).unwrap();
    assert!(
        text.starts_with("HTTP/1.1 507 Insufficient Storage\r\n"),
        "{text}"
    );
    assert!(
        text.ends_with(
            "\r\n\r\n{\"error\":\"kv_state_refused\",\"instance\":9,\"state_tokens\":262144}"
        ),
        "{text}"
    );
    let c = &connections[0];
    assert!(c.used && c.served && c.refusal.is_none());
    assert_eq!(c.phase, Phase::Head);
    assert_eq!(c.session, 3);
    assert_eq!(
        refusal_reply(&mut t, &mut connections, &mut out),
        Ok(0),
        "answered once"
    );
}

/// A `/generate` body of one request, `tokens` of prompt and `budget` of
/// output, read whole after its head and not yet admitted.
fn generate_body(input: &mut [u8], tokens: u32, budget: u32) -> Connection {
    use crate::server::body::{MAGIC, VERSION};
    let head = b"POST /generate HTTP/1.1\r\n\r\n";
    // The header's third word is the payload's bytes after it: the count,
    // then each request's id, prompt length, budget and prompt.
    let mut words = std::vec![MAGIC, VERSION, (3 + tokens) * 4, 1, 7, tokens, budget];
    words.extend(std::iter::repeat(42).take(tokens as usize));
    input[..head.len()].copy_from_slice(head);
    for (at, w) in words.iter().enumerate() {
        input[head.len() + at * 4..head.len() + at * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let mut conn = Connection::EMPTY;
    conn.used = true;
    conn.phase = Phase::Body;
    conn.have = head.len() + words.len() * 4;
    conn.length = head.len();
    conn.body = words.len() * 4;
    conn
}

#[test]
fn a_request_past_the_most_kv_its_instance_holds_is_answered_400_and_never_waits() {
    use crate::server::stage::Refusal;
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    // The model lays out one token of KV at most; this request's prompt and
    // output take four, so it can never run.
    instance.note_state_ceiling(1);
    let mut input = std::vec![0u8; 256];
    let mut conn = generate_body(&mut input, 1, 3);
    let mut requests: [Request<'static>; 2] = [Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    }; 2];
    let mut words = std::vec![0u32; crate::server::http::BODY_BYTES / 4];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 2];
    let got = admit_body(
        (19, &mut instance),
        5,
        10,
        &mut conn,
        &mut input,
        &mut requests,
        &mut words,
        &mut handles,
    );
    assert_eq!(got, Ok((0, 1)));
    assert_eq!(
        conn.refusal,
        Some(Refusal::Context {
            instance: 19,
            tokens: 4,
            ceiling: 1
        })
    );
    assert_eq!(conn.state_tokens, 0, "its demand leaves the Instance's");
    assert_eq!(crate::server::stage::pending_state_tokens(&[conn], 19), 0);
    let mut t = wired(b"");
    let mut connections = [conn];
    let mut out = [0u8; 512];
    assert_eq!(refusal_reply(&mut t, &mut connections, &mut out), Ok(1));
    let text = std::str::from_utf8(&t.written).unwrap();
    assert!(text.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{text}");
    assert!(
        text.ends_with(
            "\r\n\r\n{\"error\":\"context_exceeded\",\"instance\":19,\"state_tokens\":4,\"max_state_tokens\":1}"
        ),
        "{text}"
    );
    assert_eq!(connections[0].phase, Phase::Head);
}

#[test]
fn requests_whose_sum_passes_the_most_kv_are_each_admitted_on_their_own_demand() {
    // The model lays out six tokens of KV at most; three requests of four
    // each wait, twelve in all. None is past six alone, so the first runs at
    // once and each of the others as its own demand fits, none refused.
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 4);
    instance.note_state_ceiling(6);
    for session in [5u64, 6, 7] {
        let mut input = std::vec![0u8; 256];
        let mut conn = generate_body(&mut input, 1, 3);
        let mut requests: [Request<'static>; 2] = [Request {
            id: 0,
            tokens: 0,
            budget: 0,
            prompt: &[],
        }; 2];
        let mut words = std::vec![0u32; crate::server::http::BODY_BYTES / 4];
        let mut handles = [Handle {
            slot: 0,
            generation: 0,
        }; 2];
        let got = admit_body(
            (19, &mut instance),
            session,
            10,
            &mut conn,
            &mut input,
            &mut requests,
            &mut words,
            &mut handles,
        );
        assert_eq!(got, Ok((1, 0)), "session {session}");
        assert!(conn.refusal.is_none());
        assert_eq!(conn.phase, Phase::Stream);
    }
    assert_eq!(instance.request_counts().0, 3);
}

#[test]
fn on_demand_input_reads_the_full_four_mib_body() {
    let bytes = crate::server::http::BODY_BYTES;
    let head = std::format!("POST /generate HTTP/1.1\r\nContent-Length: {bytes}\r\n\r\n");
    let mut t = wired(head.as_bytes());
    let mut connections = [Connection::EMPTY; 2];
    let mut input = std::vec![std::vec::Vec::new(); 2];
    accept(&mut t, &mut connections, 1, 1).unwrap();
    read(&mut t, &mut connections, &mut input, 2).unwrap();
    assert_eq!(connections[0].phase, Phase::Body);
    assert_eq!(connections[0].body, bytes);
    assert_eq!(input[0].len(), head.len() + bytes);
    assert!(input[0].capacity() <= crate::server::stage::INPUT_BYTES);
    assert_eq!(input[1].capacity(), 0);
    t.streams[0].resize(bytes, b'x');
    read(&mut t, &mut connections, &mut input, 3).unwrap();
    let range = body_range(&connections[0]).unwrap();
    assert_eq!(range.len(), bytes);
    assert!(input[0][range].iter().all(|&byte| byte == b'x'));
    assert!(t.streams[0].is_empty());
    connections[0].restart();
    crate::server::stage::release_inputs(&connections, &mut input);
    assert_eq!(input[0].capacity(), 0);
}

#[test]
fn fragmented_head_grows_without_reducing_the_parser_capacity() {
    let head = std::format!(
        "GET /server_info HTTP/1.1\r\nX-Padding: {}\r\n\r\n",
        "p".repeat(3000)
    );
    let mut t = wired(head.as_bytes());
    let mut connections = [Connection::EMPTY];
    let mut input = std::vec![std::vec::Vec::new()];
    accept(&mut t, &mut connections, 1, 1).unwrap();
    read(&mut t, &mut connections, &mut input, 2).unwrap();
    assert_eq!(connections[0].phase, Phase::Head);
    assert_eq!(input[0].len(), 1024);
    read(&mut t, &mut connections, &mut input, 3).unwrap();
    assert_eq!(connections[0].phase, Phase::Head);
    read(&mut t, &mut connections, &mut input, 4).unwrap();
    assert_eq!(connections[0].phase, Phase::Body);
    assert_eq!(input[0].len(), head.len());
}

#[test]
fn stats_rows_of_a_large_registry_fit_the_control_json() {
    // RQ1 count-16 stopped answering `GET /modelos/control/stats` once its
    // registry held 16 rows: the JSON was sized for eight source rows. Rows
    // here carry the longest names and the widest numbers a row can have.
    let row = |table: &mut std::string::String, i: u64| {
        super::stats_row(
            table,
            "qwen3guard-gen-8b-finetune-15",
            u64::MAX - i,
            i % 2 == 0,
            "activating",
            u64::MAX,
            u64::MAX,
        )
        .unwrap();
    };
    let mut table = std::string::String::from("{\"models\":[");
    for i in 0..16 {
        if i > 0 {
            table.push(',');
        }
        row(&mut table, i);
    }
    assert!(table.len() > 64 + crate::engine::SOURCE_ROWS * 128);
    for i in 16..32 {
        table.push(',');
        row(&mut table, i);
    }
    table.push_str("]}");
    assert!(table.len() <= super::CONTROL_JSON_BYTES);
}
