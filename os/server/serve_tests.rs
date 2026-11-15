extern crate std;
use super::*;
use crate::engine::sched::{Connection, Phase};

/// A transport that hands out prepared byte streams, one per connection.
struct Wired {
    streams: std::vec::Vec<std::vec::Vec<u8>>,
    accepted: std::vec::Vec<u32>,
    written: std::vec::Vec<u8>,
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
        self.streams.get(index as usize).map_or(true, |b| b.is_empty())
    }
}
fn wired(head: &[u8]) -> Wired {
    Wired { streams: std::vec![head.to_vec()], accepted: std::vec::Vec::new(), written: std::vec::Vec::new() }
}

#[test]
fn a_complete_head_moves_the_connection_to_its_body() {
    let mut input = [0u8; 4096];
    let mut connections = [Connection::EMPTY; 2];
    let mut t = wired(b"POST /generate HTTP/1.1\r\nContent-Length: 4\r\n\r\n");
    assert_eq!(accept(&mut t, &mut connections, 1, 100), Ok(1));
    assert_eq!(connections[0].phase, Phase::Head);
    assert_eq!(read(&mut t, &mut connections, &mut input, 2), Ok(1));
    assert_eq!(connections[0].phase, Phase::Body);
    assert_eq!(connections[0].body, 4, "the head's Content-Length");
}

#[test]
fn an_unknown_route_is_read_not_refused() {
    // A well-formed head on a route the owner does not serve still moves to
    // its body: the owner answers 404 for it rather than dropping the read.
    let mut input = [0u8; 512];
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
    let mut input = [0u8; 64];
    let mut connections = [Connection::EMPTY; 1];
    let mut t = Wired {
        streams: std::vec![b"a".to_vec(), b"b".to_vec()],
        accepted: std::vec::Vec::new(),
        written: std::vec::Vec::new(),
    };
    assert_eq!(accept(&mut t, &mut connections, 1, 100), Ok(1), "one slot, one accept");
    assert_eq!(connections[0].phase, Phase::Head);
    let _ = &mut input;
}

#[test]
fn a_terminal_event_frames_as_the_stream_s_end() {
    let mut out = [0u8; 64];
    let event = Event {
        handle: Handle { slot: 0, generation: 1 },
        request: 1,
        session: 1,
        token: 5,
        sequence: 0,
        terminal: true,
        cancelled: false,
    };
    assert_eq!(frame(&event, b"", &mut out), crate::server::event::terminal(&mut [0u8; 64]));
    let piece = Event { terminal: false, ..event };
    let written = frame(&piece, b"hi", &mut out).expect("a data frame fits");
    assert_eq!(&out[..written], b"data: hi\n\n");
}
