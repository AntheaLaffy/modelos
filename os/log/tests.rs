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
fn a_put_stops_at_the_end_of_the_buffer() {
    let mut line = [0u8; 4];
    let at = put(&mut line, 0, b"abcdef");
    assert_eq!(at, 4);
    assert_eq!(&line, b"abcd");
}
