//! Serving: connection storage and framing over a transport.
extern crate std;
use super::*;
use crate::engine::Handle;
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
    drain(
        &mut t,
        &mut connections,
        &[Some(event)],
        &mut output,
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
fn control_plane_reply_survives_short_writes_and_again_without_a_model() {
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
    assert_eq!(reply(&mut t, &mut c, &mut out), Ok(0));
    assert!(t.bytes.is_empty());
    for _ in 0..100 {
        reply(&mut t, &mut c, &mut out).unwrap();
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
    assert_eq!(reply(&mut t, &mut c, &mut out), Ok(0));
    assert_eq!(t.bytes.len(), old);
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
    let mut connections = [Connection::EMPTY; 1];
    accept(&mut t, &mut connections, 41);
    read(&mut t, &mut connections, 2).unwrap();
    assert_eq!(connections[0].length, head.len());
    assert!(body_range(&connections[0]).is_none());
    t.streams[0].extend_from_slice(&body[..12]);
    read(&mut t, &mut connections, 3).unwrap();
    assert!(body_range(&connections[0]).is_none());
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    let mut words = [0u32; 128];
    assert_eq!(
        admit_body(
            (19, &mut instance),
            3,
            &mut connections[0],
            &mut words,
        ),
        Err(Error::State)
    );
    assert_eq!(instance.accounting().live, 0);
    t.streams[0].extend_from_slice(&body[12..]);
    t.streams[0].extend_from_slice(next);
    read(&mut t, &mut connections, 4).unwrap();
    let end = head.len() + body.len();
    assert_eq!(body_range(&connections[0]), Some(head.len()..end));
    assert_ne!(
        connections[0].have, connections[0].body,
        "header and pipelined bytes are not body bytes"
    );
    assert_eq!(
        admit_body(
            (19, &mut instance),
            4,
            &mut connections[0],
            &mut words,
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
            &[Some(event)],
            &mut output,
            |_, _| {
                attempts += 1;
                Ok(())
            },
            |_, _, _, _, _| Ok(None),
            |_| {},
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
            &[],
            &mut output,
            |id, e| {
                assert_eq!(id, 2);
                assert_eq!(e.handle, event.handle);
                attempts += 1;
                Err(Error::State)
            },
            |_, _, _, _, _| Ok(None),
            |_| {},
        ),
        Err(Error::State)
    );
    assert_eq!(connections[0].live, 1);
    assert!(connections[0].released < connections[0].ended);
    drain(
        &mut t,
        &mut connections,
        &[],
        &mut output,
        |id, e| {
            assert_eq!((id, e.session, e.handle), (2, 7, event.handle));
            attempts += 1;
            Ok(())
        },
        |_, _, _, _, _| Ok(None),
        |_| {},
    )
    .unwrap();
    assert_eq!(attempts, 2);
    assert_eq!(connections[0].live, 0);
    assert_eq!(connections[0].released, connections[0].ended);
    assert_eq!(t.written, framed);
    drain(
        &mut t,
        &mut connections,
        &[],
        &mut output,
        |_, _| panic!("terminal released twice"),
        |_, _, _, _, _| Ok(None),
        |_| {},
    )
    .unwrap();
}

#[test]
fn a_waiting_adopter_reuses_its_exact_wire_and_text_slot() {
    let wire = [body::MAGIC, body::VERSION, 16, 1, 7, 1, 3, 42];
    let mut input = std::vec![0u8; 512];
    input[0] = b'H';
    input[1..3].copy_from_slice(b"{}");
    let mut conn = Connection::EMPTY;
    conn.input = input;
    conn.used = true;
    conn.phase = Phase::Body;
    conn.length = 1;
    conn.body = 2;
    conn.have = 3;
    conn.session = 41;
    let mut words = [0u32; 128];
    let mut encodes = 0;
    assert_eq!(
        retain_wire(&mut conn, &mut words, |json, out| {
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
        retain_wire(&mut conn, &mut words, |_, _| panic!(
            "already prepared/adopted"
        )),
        Ok(wire.len())
    );
    assert_eq!(&words[..wire.len()], &wire);
    assert_eq!(conn.text_id, 43);
    assert_eq!(encodes, 1);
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
        let result = drain(
            &mut t,
            &mut connections,
            &events,
            &mut output,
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
        drain(
            &mut t,
            &mut connections,
            &[],
            &mut output,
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
    drain(
        &mut t,
        &mut connections,
        &[],
        &mut output,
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
    c.input = input;
    c.used = true;
    c.phase = Phase::Body;
    c.session = 41;
    c.length = 1;
    c.body = wire.len() * 4;
    c.have = 1 + c.body;
    let mut words = [0u32; 128];
    assert_eq!(
        admit_body(
            (19, &mut instance),
            10,
            &mut c,
            &mut words,
        ),
        Ok((1, 1))
    );
    assert_eq!(c.admitted_rows, 1);
    assert_eq!(c.count, 2);
    assert_eq!(c.live, 1);
    assert_eq!(c.phase, Phase::Stream);
    assert!(body_range(&c).is_some());
    assert_eq!(crate::server::stage::state_demand(core::slice::from_ref(&c), 19).0, 5);
    instance.cancel(1, occupied[0]).unwrap();
    let mut events = [None; 16];
    instance.poll_step(&mut events).unwrap();
    instance.acknowledge(1, occupied[0], 0).unwrap();
    words.fill(0xdeadbeef);
    assert_eq!(
        admit_body(
            (19, &mut instance),
            11,
            &mut c,
            &mut words,
        ),
        Ok((1, 0))
    );
    assert_eq!(c.admitted_rows, 2);
    assert_eq!(c.live, 2);
    assert_eq!(c.input, original);
    assert!(body_range(&c).is_none());
    assert_eq!(crate::server::stage::state_demand(core::slice::from_ref(&c), 19).0, 0);
    assert_eq!(instance.accounting().live, 8);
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
    let mut out = std::vec![0u8; 4096];
    accept(&mut t, &mut connections, 100);
    read(&mut t, &mut connections, 101).unwrap();
    assert_eq!(
        connections[0].route,
        crate::server::http::Route::PolicyObject { instance: id }
    );
    assert_eq!(connections[0].body, object.len());
    for now in 102..104 {
        read(&mut t, &mut connections, now).unwrap();
        reply(&mut t, &mut connections, &mut out).unwrap();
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
            &[Some(event)],
            &mut output,
            |_, e| {
                assert_eq!(e.handle, event.handle);
                released += 1;
                Ok(())
            },
            |_, _, _, _, _| Ok(None),
            |_| {},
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
    events: &[Option<Event>],
    output: &mut std::vec::Vec<u8>,
    released: &mut std::vec::Vec<u32>,
) {
    drain(
        t,
        connections,
        events,
        output,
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
        drain(
            &mut t,
            &mut connections,
            &events,
            &mut output,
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
            assert!(!connections[0].unsent.is_empty(), "pass {pass} still owes bytes");
            assert_eq!(released, 0, "no release while its bytes are owed");
            assert_eq!(connections[0].live, 1);
        }
    }
    assert_eq!(released, 1);
    assert!(connections[0].unsent.is_empty());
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
    assert_eq!(reply(&mut t, &mut connections, &mut out), Ok(1));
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
        reply(&mut t, &mut connections, &mut out),
        Ok(0),
        "answered once"
    );
}

#[test]
fn a_waiting_requests_deadline_reaches_its_instance() {
    let mut t = wired(b"POST /generate/2 HTTP/1.1\r\nContent-Length: 0\r\nX-Deadline-Ms: 250\r\nX-Token-Interval-Ms: 100\r\n\r\n");
    let mut c = [Connection::EMPTY];
    accept(&mut t, &mut c, 1);
    read(&mut t, &mut c, 1_000).unwrap();
    let deadline = c[0].request_deadline;
    assert_eq!(deadline, 250_001_000);
    assert_eq!(c[0].token_interval, 100_000_000);
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    assert_eq!(instance.waiting_deadline(), None);
    for due in [deadline + 5, deadline, 0, deadline + 9] {
        instance.note_waiting_deadline(due);
    }
    assert_eq!(instance.waiting_deadline(), Some(deadline));
}

/// The body the control plane writes for the route `line` names.
fn control_body(line: &str) -> std::string::String {
    let mut c = Connection::EMPTY;
    c.route = http::route(line.as_bytes());
    let mut out = std::vec![0u8; 512];
    let mut json = Json {
        bytes: &mut out,
        used: 0,
    };
    write_control(&mut json, &c).unwrap();
    let used = json.used;
    std::string::String::from_utf8(out[..used].to_vec()).unwrap()
}

#[test]
fn the_harness_routes_answer_without_a_model() {
    assert_eq!(
        control_body("GET /server_info HTTP/1.1"),
        "{\"internal_states\":[]}"
    );
    for line in [
        "POST /modelos_profile/reset HTTP/1.1",
        "POST /modelos_profile/kernels HTTP/1.1",
        "POST /modelos_gpu_path/native HTTP/1.1",
    ] {
        assert_eq!(control_body(line), "{}");
    }
}

#[test]
fn control_commands_for_an_instance_nobody_holds_are_refused_in_their_own_shape() {
    // Instance numbers count up from 1, so this one is never registered.
    let none = u64::MAX;
    for verb in ["park", "activate", "prefix-flush", "unload"] {
        let body = control_body(&std::format!(
            "POST /modelos/control/{verb}/{none} HTTP/1.1"
        ));
        assert!(
            body.starts_with(&std::format!("{{\"accepted\":false,\"instance\":{none},")),
            "{verb}: {body}"
        );
    }
    let body = control_body(&std::format!("GET /modelos/control/state/{none} HTTP/1.1"));
    assert!(body.starts_with("{\"accepted\":false,"), "{body}");
    let body = control_body(&std::format!(
        "POST /modelos/control/class/{none}/batch HTTP/1.1"
    ));
    assert!(
        body.contains("\"accepted\":false")
            && body.contains("\"class\":null")
            && body.contains("\"applies\":\"new-channel\""),
        "{body}"
    );
    let body = control_body(&std::format!(
        "POST /modelos/control/vram-share/{none}/0 HTTP/1.1"
    ));
    assert!(
        body.contains("\"accepted\":false") && body.contains("\"applies\":\"placement\""),
        "{body}"
    );
    // A policy for no instance echoes what was asked and applies nothing.
    let body = control_body(&std::format!(
        "POST /modelos/control/policy/{none}/deadline HTTP/1.1"
    ));
    assert!(
        body.contains("\"accepted\":false") && body.contains("\"policy\":\"deadline\""),
        "{body}"
    );
}
