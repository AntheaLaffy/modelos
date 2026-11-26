// SPDX-License-Identifier: MIT
//! Port-free checks of the shared formatter and deferred ring.
extern crate std;
use super::*;
static RING_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Empty the ring between host tests without writing COM1: the tests read
/// `recorded()`, and a real flush would poll the port with asm.
fn empty() {
    unsafe { ring::flush_port_free() };
}

#[test]
fn the_ring_keeps_a_lines_bytes_and_empties_on_flush() {
    let _guard = RING_TEST.lock().unwrap();
    empty();
    ring::record(b"first\n");
    ring::record(b"second\n");
    assert_eq!(ring::recorded(), b"first\nsecond\n");
}

#[test]
fn a_line_that_does_not_fit_is_dropped_whole_and_counted() {
    let _guard = RING_TEST.lock().unwrap();
    empty();
    let full = [b'x'; ring::BYTES];
    ring::record(&full);
    ring::record(b"no room\n");
    assert_eq!(ring::recorded(), &full[..]);
    assert_eq!(ring::dropped(), 1);
}

#[test]
fn a_hex_field_is_sixteen_digits_as_role_hex_writes_them() {
    let mut line = [0u8; 32];
    let at = put_hex(&mut line, 0, 0x1f2e3d4c5b6a7988);
    assert_eq!(&line[..at], b"1f2e3d4c5b6a7988");
    let at = put(&mut line, at, b" x");
    assert_eq!(&line[..at], b"1f2e3d4c5b6a7988 x");
}

#[test]
fn the_trace_off_records_nothing() {
    let _guard = RING_TEST.lock().unwrap();
    empty();
    trace::record(
        false,
        b"TRACE_WINDOW position=",
        &[(b"", 7), (b" rows=", 2)],
    );
    assert!(ring::recorded().is_empty());
    if !trace::ON {
        // The default build: every entry is a no-op.
        trace::positions(b"TRACE_COMMIT before=", &[(b"", 1)]);
        unsafe { trace::step_objects(1, 2, &[]) };
        assert!(ring::recorded().is_empty());
    }
}

#[test]
fn the_trace_on_prints_an_objects_owner_tier_and_physical_range() {
    use crate::memory::{Kind, Location, Object, ObjectId, Tier};
    let _guard = RING_TEST.lock().unwrap();
    empty();
    let object = Object {
        id: ObjectId {
            namespace: 1,
            slot: 5,
            generation: 2,
        },
        kind: Kind::KvBlock,
        bytes: 2 << 20,
        location: Location {
            tier: Tier::Vram,
            address: 1 << 32,
        },
        version: 3,
    };
    trace::record(
        true,
        b"TRACE_OBJECT step=",
        &trace::object_fields(9, 4, &object),
    );
    trace::record(
        true,
        b"TRACE_COMMIT before=",
        &[(b"", 0x10), (b" after=", 0x12)],
    );
    assert_eq!(
        ring::recorded(),
        b"TRACE_OBJECT step=0000000000000009 owner=0000000000000004 \
object=0000000000000005 kind=0000000000000001 tier=0000000000000001 \
address=0000000100000000 bytes=0000000000200000 version=0000000000000003\n\
TRACE_COMMIT before=0000000000000010 after=0000000000000012\n"
    );
    // The widest positions line, `TRACE_WINDOW`, fits whole.
    let mut line = [0u8; trace::LINE];
    let names: [&[u8]; 8] = [
        b"",
        b" rows=",
        b" keep=",
        b" known=",
        b" generated=",
        b" lookup=",
        b" matched=",
        b" bank=",
    ];
    let values = names.map(|name| (name, u64::MAX));
    let at = fields(&mut line, b"TRACE_WINDOW position=", &values);
    assert_eq!(at, 204);
    assert!(line[..at].ends_with(b" bank=ffffffffffffffff\n"));
    empty();
}

#[test]
fn a_put_stops_at_the_end_of_the_buffer() {
    let mut line = [0u8; 4];
    let at = put(&mut line, 0, b"abcdef");
    assert_eq!(at, 4);
    assert_eq!(&line, b"abcd");
}

#[test]
fn a_rare_event_survives_a_full_round_ring_in_original_order() {
    let _guard = RING_TEST.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        super::ring::flush_port_free();
    }
    let full = alloc::vec![b'x';super::ring::BYTES];
    super::ring::record(&full);
    let event = b"ROLE_REQUEST_ADMITTED session=1\n";
    let mut received = alloc::vec::Vec::new();
    super::record_note(event, || {
        received.extend_from_slice(super::ring::recorded());
        unsafe {
            super::ring::flush_port_free();
        }
    });
    assert_eq!(&received[..full.len()], full.as_slice());
    assert_eq!(&received[full.len()..], event);
    assert_eq!(super::ring::dropped(), 0);
    assert!(super::ring::recorded().is_empty());
}
