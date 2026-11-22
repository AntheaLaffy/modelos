// SPDX-License-Identifier: MIT
//! The transport's own geometry: the split-ring layout, the ring size it
//! needs, and the descriptor chain a submit publishes. The device is
//! simulated in place, so what these tests read is the wire the driver wrote.
extern crate std;
use super::*;

struct Wire {
    storage: std::boxed::Box<[u8; 32 * 1024]>,
}

impl Wire {
    fn new() -> Self {
        Self {
            storage: std::boxed::Box::new([0u8; 32 * 1024]),
        }
    }
    fn queue(&mut self, num: u16) -> Queue {
        let mut queue = Queue::empty();
        let base = self.storage.as_mut_ptr();
        // Safety: the allocation is 32 KiB, past all tested device ring sizes.
        unsafe { queue.bind(num, base, 0x8000_0000) };
        queue
    }
}

#[test]
fn the_used_ring_starts_on_the_page_past_the_available_ring() {
    let mut wire = Wire::new();
    let queue = wire.queue(8);
    let base = wire.storage.as_ptr() as usize;
    assert_eq!(queue.desc as usize, base);
    assert_eq!(queue.avail as usize, base + 8 * 16);
    // 8 descriptors of 16 bytes, then 6 + 16 bytes of available ring, so the
    // used ring's page begins at 128 + 22 rounded up.
    // The used ring starts one page past the ring object's start, measured
    // from the object, so the layout holds at any allocation base.
    assert_eq!(queue.used as usize - base, 4096);
    assert_eq!(queue.used as usize - base, Queue::used_offset(8));
}

#[test]
fn ring_bytes_covers_the_layout_bind_computes() {
    for num in [2u16, 4, 8, 16, 256] {
        let mut wire = Wire::new();
        let queue = wire.queue(num);
        let base = wire.storage.as_ptr() as usize;
        let end = queue.used as usize - base + 6 + num as usize * 8;
        assert_eq!(Queue::ring_bytes(num), end, "queue of {num}");
        assert!(Queue::ring_bytes(num) <= 32 * 1024);
    }
}

#[test]
fn a_submit_publishes_the_chain_and_the_available_index() {
    let mut wire = Wire::new();
    let mut queue = wire.queue(4);
    let chain = [(0x1000u64, 16u32, 0u16), (0x2000, 512, DESC_WRITE)];
    // Safety: the descriptors are the caller's and the buffers are named.
    unsafe { queue.submit(0, &chain).unwrap() };
    // Safety: the test reads what the driver just wrote.
    unsafe {
        let base = wire.storage.as_ptr();
        assert_eq!(core::ptr::read_unaligned(base.cast::<u64>()), 0x1000);
        assert_eq!(core::ptr::read_unaligned(base.add(8).cast::<u32>()), 16);
        // The first descriptor continues the chain.
        assert_eq!(core::ptr::read_unaligned(base.add(12).cast::<u16>()) & 1, 1);
        let second = base.add(16);
        assert_eq!(core::ptr::read_unaligned(second.cast::<u64>()), 0x2000);
        assert_eq!(
            core::ptr::read_unaligned(second.add(12).cast::<u16>()),
            DESC_WRITE
        );
        // The available ring names the head and publishes one entry.
        assert_eq!(
            core::ptr::read_unaligned(queue.avail.add(4).cast::<u16>()),
            0
        );
        assert_eq!(
            core::ptr::read_unaligned(queue.avail.add(2).cast::<u16>()),
            1
        );
    }
}

#[test]
fn a_short_queue_and_an_empty_chain_are_refused() {
    let mut wire = Wire::new();
    let mut queue = wire.queue(4);
    // Safety: the descriptor index is inside the queue.
    unsafe {
        assert_eq!(queue.submit(4, &[(0x1000, 16, 0)]), Err(-22));
        assert_eq!(queue.submit(0, &[]), Err(-22));
        let too_long = [(0u64, 1u32, 0u16); 5];
        assert_eq!(queue.submit(0, &too_long), Err(-22));
    }
}

#[test]
fn an_empty_queue_is_not_live() {
    let queue = Queue::empty();
    assert!(!queue.live());
    let mut wire = Wire::new();
    assert!(wire.queue(8).live());
}

#[test]
fn reused_ram_initializes_device_indices_without_clearing_an_adjacent_live_ring() {
    let mut wire = Wire::new();
    wire.storage.fill(0xa5);
    let mut first = wire.queue(128);
    let extent = Queue::ring_bytes(128);
    assert!(wire.storage[..extent].iter().all(|b| *b == 0));
    assert!(wire.storage[extent..].iter().all(|b| *b == 0xa5));
    unsafe {
        assert_eq!(first.fresh(), 0);
        first.submit(0, &[(0x10000, 512, DESC_WRITE)]).unwrap();
        assert_eq!(
            core::ptr::read_volatile(first.avail.add(2).cast::<u16>()),
            1
        );
        let mut second = Queue::empty();
        second.bind(128, wire.storage.as_mut_ptr().add(8192), 0x80002000);
        assert!(wire.storage[8192..8192 + extent].iter().all(|b| *b == 0));
        assert!(wire.storage[extent..8192].iter().all(|b| *b == 0xa5));
        assert!(wire.storage[8192 + extent..].iter().all(|b| *b == 0xa5));
        assert_eq!(second.fresh(), 0);
        assert_eq!(
            core::ptr::read_volatile(second.avail.add(2).cast::<u16>()),
            0
        );
        assert_eq!(
            core::ptr::read_volatile(first.avail.add(2).cast::<u16>()),
            1
        );
        assert_eq!(core::ptr::read_unaligned(first.desc.cast::<u64>()), 0x10000);
    }
}
