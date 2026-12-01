// SPDX-License-Identifier: MIT
//! Port-free checks of the shared formatter and deferred ring.
extern crate std;
use super::*;
static RING_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Empty the ring between host tests without writing COM1: the tests read
/// `recorded()`, and a real flush would poll the port with asm.
fn empty() {
    use core::sync::atomic::Ordering::Release;
    ring::TAIL.store(0, Release);
    ring::PARTIAL.store(false, Release);
    ring::HEAD.store(0, Release);
    ring::DROPPED.store(0, Release);
}

/// The bytes recorded since the last flush.
fn recorded() -> &'static [u8] {
    use core::sync::atomic::Ordering::Relaxed;
    let used = ring::HEAD.load(Relaxed) as usize;
    let tail = ring::TAIL.load(Relaxed) as usize;
    // Safety: the tests hold `RING_TEST`, so they are the ring's only writer.
    unsafe {
        core::slice::from_raw_parts(core::ptr::addr_of!(ring::DATA).cast::<u8>().add(tail), used - tail)
    }
}

/// Lines dropped since the last flush.
fn dropped() -> u64 {
    ring::DROPPED.load(core::sync::atomic::Ordering::Relaxed)
}

#[test]
fn the_ring_keeps_a_lines_bytes_and_empties_on_flush() {
    let _guard = RING_TEST.lock().unwrap();
    empty();
    ring::record(b"first\n");
    ring::record(b"second\n");
    assert_eq!(recorded(), b"first\nsecond\n");
}

#[test]
fn a_line_that_does_not_fit_is_dropped_whole_and_counted() {
    let _guard = RING_TEST.lock().unwrap();
    empty();
    let full = [b'x'; ring::BYTES];
    ring::record(&full);
    ring::record(b"no room\n");
    assert_eq!(recorded(), &full[..]);
    assert_eq!(dropped(), 1);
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
    assert!(recorded().is_empty());
    if !trace::ON {
        // The default build: every entry is a no-op.
        trace::positions(b"TRACE_COMMIT before=", &[(b"", 1)]);
        unsafe { trace::step_objects(1, &[]) };
        assert!(recorded().is_empty());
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
        &trace::object_fields(9, &object),
    );
    trace::record(
        true,
        b"TRACE_COMMIT before=",
        &[(b"", 0x10), (b" after=", 0x12)],
    );
    assert_eq!(
        recorded(),
        b"TRACE_OBJECT step=0000000000000009 \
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
    empty();
    let full = alloc::vec![b'x';super::ring::BYTES];
    super::ring::record(&full);
    let event = b"ROLE_REQUEST_ADMITTED session=1\n";
    let mut received = alloc::vec::Vec::new();
    super::record_note(event, || {
        received.extend_from_slice(recorded());
        empty();
    });
    assert_eq!(&received[..full.len()], full.as_slice());
    assert_eq!(&received[full.len()..], event);
    assert_eq!(dropped(), 0);
    assert!(recorded().is_empty());
}

#[test]
fn only_an_enabled_usable_uart_fifo_grants_a_conservative_batch() {
    for status in [0x00, 0x40, 0x80, 0xc0, 0xe0] {
        for interrupt in 0..16 {
            let capacity = fifo_capacity(status | interrupt);
            assert_eq!(capacity, if status >= 0xc0 { 16 } else { 1 });
        }
    }
}

#[test]
fn serial_batches_wait_for_empty_credit_and_preserve_every_byte_in_order() {
    use core::cell::{Cell, RefCell};
    for capacity in [1, 16] {
        for bytes in [0, 1, 15, 16, 17, 31, 32, 33, ring::BYTES] {
            let source: alloc::vec::Vec<u8> = (0..bytes).map(|n| (n % 251) as u8).collect();
            let polls = Cell::new(0usize);
            let writes = Cell::new(0usize);
            let received = RefCell::new(alloc::vec::Vec::new());
            serial_batches(
                &source,
                capacity,
                || {
                    let count = polls.get() + 1;
                    polls.set(count);
                    count % 3 == 0
                },
                |chunk| {
                    let count = writes.get() + 1;
                    assert_eq!(polls.get(), count * 3, "wait for actual empty credit");
                    assert!(!chunk.is_empty() && chunk.len() <= capacity);
                    writes.set(count);
                    received.borrow_mut().extend_from_slice(chunk);
                },
            );
            assert_eq!(*received.borrow(), source);
            assert_eq!(writes.get(), bytes.div_ceil(capacity));
            assert_eq!(polls.get(), writes.get() * 3);
        }
    }
}

#[test]
fn partial_serial_drain_compacts_only_sent_storage_and_keeps_later_records() {
    let _guard = RING_TEST.lock().unwrap_or_else(|e| e.into_inner());
    empty();
    let first = alloc::vec![b'a'; ring::BYTES];
    let appended = alloc::vec![b'b'; 32];
    ring::record(&first);
    let mut received = alloc::vec::Vec::new();
    assert_eq!(ring::drain_chunk(16, |_| 0), 0); // UART not ready.
    assert_eq!(recorded(), first.as_slice());
    for _ in 0..2 {
        assert_eq!(
            ring::drain_chunk(16, |bytes| {
                received.extend_from_slice(bytes);
                bytes.len()
            }),
            16
        );
    }
    ring::record(&appended); // Compacts the remaining original bytes.
    assert_eq!(dropped(), 0);
    assert_eq!(&recorded()[..ring::BYTES - 32], &first[32..]);
    ring::finish_partial_with(|| {
        ring::drain_chunk(usize::MAX, |bytes| {
            received.extend_from_slice(bytes);
            bytes.len()
        });
    });
    assert!(recorded().is_empty());
    assert_eq!(received, [first, appended].concat());
    empty();
}

#[test]
fn direct_output_finishes_a_partial_ring_line_before_its_own_bytes() {
    let _guard = RING_TEST.lock().unwrap_or_else(|e| e.into_inner());
    empty();
    ring::record(b"original-long-record\nnext-record\n");
    let mut received = alloc::vec::Vec::new();
    ring::drain_chunk(16, |bytes| {
        received.extend_from_slice(bytes);
        bytes.len()
    });
    ring::finish_partial_with(|| {
        ring::drain_chunk(usize::MAX, |bytes| {
            received.extend_from_slice(bytes);
            bytes.len()
        });
    });
    received.extend_from_slice(b"urgent-record\n");
    assert_eq!(
        received,
        b"original-long-record\nnext-record\nurgent-record\n"
    );
    assert!(recorded().is_empty());
    empty();
}

#[test]
fn a_rejected_summary_can_retry_after_sent_storage_is_reclaimed() {
    let _guard = RING_TEST.lock().unwrap_or_else(|e| e.into_inner());
    empty();
    let full = alloc::vec![b'x'; ring::BYTES];
    assert!(ring::try_record(&full));
    assert!(!ring::try_record(b"peak\n"));
    assert_eq!(recorded(), full.as_slice());
    assert_eq!(dropped(), 1);
    let mut received = alloc::vec::Vec::new();
    ring::drain_chunk(16, |bytes| {
        received.extend_from_slice(bytes);
        bytes.len()
    });
    assert!(ring::try_record(b"peak\n"));
    ring::drain_chunk(usize::MAX, |bytes| {
        received.extend_from_slice(bytes);
        bytes.len()
    });
    assert_eq!(&received[..full.len()], full.as_slice());
    assert_eq!(&received[full.len()..], b"peak\n");
    assert!(recorded().is_empty());
    empty();
}

#[test]
fn admission_stays_in_ram_until_the_existing_retirement_flush() {
    let _guard = RING_TEST.lock().unwrap_or_else(|e| e.into_inner());
    empty();
    let admission = b"ROLE_REQUEST_ADMITTED session=1\n";
    let mut received = alloc::vec::Vec::new();
    super::record_deferred_note(admission, || {
        received.extend_from_slice(recorded());
        empty();
    });
    assert!(received.is_empty(), "admission performs no serial flush");
    assert_eq!(recorded(), admission);
    ring::record(b"original-round-fence\n");
    super::record_note(b"ROLE_REQUEST_RETIRED session=1\n", || {
        received.extend_from_slice(recorded());
        empty();
    });
    assert_eq!(
        received,
        b"ROLE_REQUEST_ADMITTED session=1\noriginal-round-fence\nROLE_REQUEST_RETIRED session=1\n"
    );
    assert_eq!(dropped(), 0);
    assert!(recorded().is_empty());
}

#[test]
fn a_deferred_admission_drains_only_when_unsent_evidence_fills_the_ring() {
    let _guard = RING_TEST.lock().unwrap_or_else(|e| e.into_inner());
    empty();
    let full = alloc::vec![b'x'; ring::BYTES];
    ring::record(&full);
    let admission = b"ROLE_REQUEST_ADMITTED session=1\n";
    let mut received = alloc::vec::Vec::new();
    super::record_deferred_note(admission, || {
        received.extend_from_slice(recorded());
        empty();
    });
    assert_eq!(received, full);
    assert_eq!(recorded(), admission);
    assert_eq!(
        dropped(),
        0,
        "the retained admission was never dropped"
    );
    empty();
    ring::record(&full);
    let mut sent = 0;
    ring::drain_chunk(64, |bytes| {
        sent = bytes.len();
        bytes.len()
    });
    super::record_deferred_note(admission, || {
        panic!("already-transmitted space is reusable")
    });
    assert_eq!(&recorded()[..full.len() - sent], &full[sent..]);
    assert!(recorded().ends_with(admission));
    assert_eq!(dropped(), 0);
    empty();
}

#[test]
fn a_repeated_note_prints_at_powers_of_two_and_a_new_one_at_once() {
    let _guard = RING_TEST.lock().unwrap();
    let printed: std::vec::Vec<u64> = (0..20).filter_map(|_| repeat_of(b"a\n")).collect();
    assert_eq!(printed, [1, 2, 4, 8, 16]);
    assert_eq!(repeat_of(b"b\n"), Some(1));
    assert_eq!(repeat_of(b"b\n"), Some(2));
}
