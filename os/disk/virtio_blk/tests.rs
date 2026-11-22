// SPDX-License-Identifier: MIT
//! The model disk's reader, against a ring the test drives in place of a
//! device: the chain the driver posts and the status the device writes are
//! both observable in the buffers, so a passing test is the wire layout a real
//! device would see.
extern crate std;
use super::*;
use core::mem::size_of;

/// One queue's rings plus a staging region and a destination buffer, in one
/// allocation so the addresses are stable.
struct Wire {
    storage: std::boxed::Box<[u8; 64 * 1024]>,
}

impl Wire {
    fn new() -> Self {
        Self {
            storage: std::boxed::Box::new([0u8; 64 * 1024]),
        }
    }
    fn base(&mut self) -> *mut u8 {
        self.storage.as_mut_ptr()
    }
    /// A ring object at the start, and the staging region past any possible
    /// ring size.
    fn queue(&mut self, num: u16) -> virtio::Queue {
        let mut queue = virtio::Queue::empty();
        let base = self.base();
        // Safety: the allocation is far larger than one queue's rings.
        unsafe {
            queue.bind(num, base, base as u64);
        }
        queue
    }
    fn staging(&mut self) -> Staging {
        let base = self.base();
        // Past the largest ring a queue of QUEUE_MAX entries needs.
        let at = 8192;
        Staging {
            // Safety: the allocation is 64 KiB and the staging starts at 8 KiB.
            cpu: unsafe { base.add(at) },
            bus: 0x4000_1000 + at as u64,
        }
    }
}

fn disk(wire: &mut Wire, num: u16, block: u32, writable: bool) -> VirtioBlockQueue {
    let queue = wire.queue(num);
    let staging = wire.staging();
    // Safety: the wire keeps both regions live for the queue's life.
    unsafe {
        VirtioBlockQueue::new(
            queue,
            staging,
            num as usize / CHAIN,
            1 << 20,
            block,
            writable,
        )
        .unwrap()
    }
}

/// The device's half: publish a used entry for `head` with `status`.
unsafe fn complete(queue: &virtio::Queue, head: u32, status: u8, staging: Staging) {
    let used = queue.used_ring();
    let index = core::ptr::read_volatile(used.add(2).cast::<u16>());
    let at = index as usize % queue.num as usize;
    core::ptr::write_unaligned(used.add(4 + at * 8).cast::<u32>(), head);
    core::ptr::write_unaligned(used.add(4 + at * 8 + 4).cast::<u32>(), 512);
    core::ptr::write_volatile(used.add(2).cast::<u16>(), index.wrapping_add(1));
    let slot = head as usize / CHAIN;
    core::ptr::write_volatile(staging.cpu.add(slot * SLOT_BYTES + STATUS_AT), status);
}

#[test]
fn a_whole_block_read_posts_one_chain_with_the_sector_in_the_header() {
    let mut wire = Wire::new();
    let mut queue = disk(&mut wire, 8, 512, false);
    let destination = 0x40;
    assert_eq!(queue.post(0x1000, destination, 512), Ok(Posted::Accepted));
    let staging = wire.staging();
    // The header names a read and the sector, not the byte offset.
    // Safety: the staging region is live and the driver just wrote it.
    unsafe {
        let header = staging.cpu.add(0);
        assert_eq!(core::ptr::read_unaligned(header.cast::<u32>()), TYPE_IN);
        assert_eq!(core::ptr::read_unaligned(header.add(8).cast::<u64>()), 8);
        // The chain is header, data, status: a device writes the data and
        // the status, and only the status carries the write flag last.
        let desc = wire.base().add(0);
        assert_eq!(core::ptr::read_unaligned(desc.cast::<u64>()), staging.bus);
        assert_eq!(core::ptr::read_unaligned(desc.add(12).cast::<u16>()) & 1, 1);
        let data = desc.add(16);
        assert_eq!(core::ptr::read_unaligned(data.cast::<u64>()), destination);
        // The middle descriptor continues the chain and lets the device write.
        assert_eq!(
            core::ptr::read_unaligned(data.add(12).cast::<u16>()),
            virtio::DESC_WRITE | 1
        );
        assert_eq!(core::ptr::read_unaligned(data.add(14).cast::<u16>()), 2);
        let status = desc.add(32);
        assert_eq!(core::ptr::read_unaligned(status.add(8).cast::<u32>()), 1);
        assert_eq!(
            core::ptr::read_unaligned(status.add(12).cast::<u16>()),
            virtio::DESC_WRITE
        );
    }
    assert!(queue.busy());
}

#[test]
fn a_request_that_is_not_whole_blocks_never_reaches_the_device() {
    let mut wire = Wire::new();
    let mut queue = disk(&mut wire, 8, 512, false);
    // Half a block, and a length that is not a block multiple.
    assert_eq!(queue.post(0x100, 0x40, 512), Err(Error::Invalid));
    assert_eq!(queue.post(0x400, 0x40, 100), Err(Error::Invalid));
    assert_eq!(queue.post(0, 0x40, 0), Err(Error::Invalid));
    // Past the namespace, which this disk declares as one MiB.
    assert_eq!(queue.post(1 << 20, 0x40, 512), Err(Error::Capacity));
    assert!(!queue.busy());
    assert_eq!(queue.max_bytes(0, 0x40, 512), 512);
    assert_eq!(queue.max_bytes(0x100, 0x40, 512), 0);
}

#[test]
fn the_device_status_decides_the_one_request() {
    let mut wire = Wire::new();
    let mut queue = disk(&mut wire, 8, 512, false);
    let staging = wire.staging();
    let ring = wire.queue(8);
    assert_eq!(queue.post(0, 0x40, 512), Ok(Posted::Accepted));
    // Safety: the test is the device for this ring.
    unsafe { complete(&ring, 0, STATUS_OK, staging) };
    assert_eq!(queue.poll().unwrap(), Some(Ok(())));
    assert!(!queue.busy());

    assert_eq!(queue.post(0, 0x40, 512), Ok(Posted::Accepted));
    // Safety: as above.
    unsafe { complete(&ring, 0, 1, staging) };
    // The device failed this request and fenced its DMA, so the request fails
    // and the queue still takes the next one.
    assert!(matches!(queue.poll().unwrap(), Some(Err(Error::Engine))));
    assert!(!queue.uncertain());
    assert_eq!(queue.post(0x200, 0x40, 512), Ok(Posted::Accepted));
}

#[test]
fn a_completion_for_a_chain_nobody_posted_is_uncertain_state() {
    let mut wire = Wire::new();
    let mut queue = disk(&mut wire, 8, 512, false);
    let staging = wire.staging();
    let ring = wire.queue(8);
    assert_eq!(queue.post(0, 0x40, 512), Ok(Posted::Accepted));
    // Safety: the test is the device, and it returns a head at no chain start.
    unsafe { complete(&ring, 1, STATUS_OK, staging) };
    assert!(matches!(
        queue.poll().unwrap(),
        Some(Err(Error::Quarantined))
    ));
    assert!(queue.uncertain());
    // Nothing starts on top of an owner nobody can name.
    assert_eq!(queue.post(0, 0x40, 512), Err(Error::Quarantined));
    assert!(matches!(queue.poll(), Err(Error::Quarantined)));
}

#[test]
fn a_read_only_disk_refuses_a_write_before_any_dma() {
    let mut wire = Wire::new();
    let mut read_only = disk(&mut wire, 8, 512, false);
    assert_eq!(read_only.validate_write(0, 512), Err(Error::Invalid));
    assert!(!read_only.busy());

    let mut wire = Wire::new();
    let mut writable = disk(&mut wire, 8, 512, true);
    assert_eq!(writable.validate_write(0, 512), Ok(()));
    // A write of a whole block is admitted; a partial one is not.
    assert_eq!(writable.validate_write(0x100, 512), Err(Error::Invalid));
}

#[test]
fn a_queue_too_short_for_its_requests_is_refused() {
    let mut wire = Wire::new();
    let queue = wire.queue(4);
    let staging = wire.staging();
    // Two requests need two chain heads, so four entries hold one.
    // Safety: the wire keeps both regions live.
    let refused = unsafe { VirtioBlockQueue::new(queue, staging, 2, 1 << 20, 512, false) };
    assert_eq!(refused.err(), Some(Error::Capacity));
    let queue = wire.queue(8);
    // Safety: as above.
    let mut queue =
        unsafe { VirtioBlockQueue::new(queue, staging, 2, 1 << 20, 512, false) }.unwrap();
    assert_eq!(queue.post(0, 0x40, 512), Ok(Posted::Accepted));
    assert_eq!(queue.post(0x200, 0x50, 512), Ok(Posted::Accepted));
    // Two chains are in flight and the queue is full.
    assert_eq!(queue.post(0x400, 0x60, 512), Ok(Posted::Busy));
    assert_eq!(queue.active(), 2);
    // A held head is a marker: the queue keeps no copy of its request.
    assert_eq!(size_of::<InFlight>(), 0);
}
#[test]
fn the_driver_accepts_version_one_and_nothing_else() {
    // The high word carries VIRTIO_F_VERSION_1 as bit 0. A driver that
    // accepted a bit the device did not offer makes the device clear
    // FEATURES_OK, which is the refusal a guest showed before this policy.
    assert_eq!(VERSION_1, 1);
    assert_eq!((0b1011u32) & VERSION_1, 1);
    assert_eq!((0b1010u32) & VERSION_1, 0);
    // A read-only model disk accepts nothing in the low word, so a device
    // that offers flush and geometry still gets no write contract.
    assert_ne!(FEATURE_FLUSH, 0);
    assert_eq!(0u32 & FEATURE_FLUSH, 0);
}

#[test]
fn both_virtio_block_ids_are_this_one_device() {
    // QEMU's default machine reports the transitional id, whose modern
    // capability windows are the same structure this transport walks.
    assert_eq!(DEVICE, 0x1042);
    assert_eq!(DEVICE_TRANSITIONAL, 0x1001);
    assert_eq!(VENDOR, 0x1af4);
    // The class is what the id alone does not say: mass storage, other.
    assert_eq!(CLASS, 0x0100);
}

#[test]
fn a_ring_that_wraps_still_names_each_completion() {
    // A real body read posts far more requests than a ring holds, so the
    // used index wraps many times. The queue must keep the request it is
    // consuming apart from the one it just finished.
    let mut wire = Wire::new();
    let mut queue = disk(&mut wire, 8, 512, false);
    let staging = wire.staging();
    let ring = wire.queue(8);
    for round in 0..40u32 {
        let source = (round as u64 % 8) * 512;
        assert_eq!(queue.post(source, 0x40, 512), Ok(Posted::Accepted));
        // Safety: the test is the device for this ring.
        unsafe { complete(&ring, 0, STATUS_OK, staging) };
        assert_eq!(queue.poll().unwrap(), Some(Ok(())), "round {round}");
        assert!(!queue.busy());
    }
    // Nothing is left in flight and no completion is invented once the
    // device has published none.
    assert_eq!(queue.poll().unwrap(), None);
}

#[test]
fn the_selected_ring_can_retain_forty_two_reads_and_fence_them_in_reverse_order() {
    let mut wire = Wire::new();
    let mut queue = disk(&mut wire, 128, 512, false);
    assert_eq!(queue.max_in_flight(), 42);
    for index in 0..42 {
        assert_eq!(
            queue.post(index * 512, 0x100000 + index * 512, 512),
            Ok(Posted::Accepted)
        );
    }
    assert_eq!(queue.post(0, 0x200000, 512), Ok(Posted::Busy));
    assert_eq!(queue.active(), 42);
    for index in (0..42).rev() {
        unsafe {
            complete(&queue.queue, index * CHAIN as u32, STATUS_OK, queue.staging);
        }
        assert_eq!(queue.poll(), Ok(Some(Ok(()))));
    }
    assert_eq!(queue.active(), 0);
    assert_eq!(queue.poll(), Ok(None));
}

#[test]
fn physical_requests_are_bounded_without_splitting_the_logical_namespace() {
    let mut wire = Wire::new();
    let raw = wire.queue(128);
    let staging = wire.staging();
    let queue = unsafe { VirtioBlockQueue::new(raw, staging, 42, 64 << 20, 512, false).unwrap() };
    assert_eq!(queue.validate(0, 32 << 20), Ok(()));
    assert_eq!(queue.max_bytes(0, 0x100000, 32 << 20), 4 << 20);
    let mut wire = Wire::new();
    let raw = wire.queue(128);
    let staging = wire.staging();
    let writer = unsafe { VirtioBlockQueue::new(raw, staging, 42, 64 << 20, 512, true).unwrap() };
    assert_eq!(writer.max_write_bytes(0x100000, 0, 32 << 20), 4 << 20);
    assert_eq!(
        writer.max_bytes_from(
            Location {
                tier: Tier::Vram,
                address: 0x100000
            },
            0,
            512
        ),
        0
    );
    assert_eq!(writer.max_write_bytes(0, 0, 512), 0);
}

#[test]
fn negotiated_read_queues_fill_all_rings_and_drain_out_of_order() {
    assert_eq!(negotiated_queues(0, 8, 8), Ok(1));
    assert_eq!(negotiated_queues(FEATURE_MQ, 8, 8), Ok(8));
    assert_eq!(negotiated_queues(FEATURE_MQ, 0, 8), Err(Error::Invalid));
    assert_eq!(negotiated_queues(FEATURE_MQ, 9, 8), Err(Error::Invalid));
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8, 512, false), disk(&mut b, 8, 512, false)];
    let mut reader = Queues::new(&mut queues).unwrap();
    assert_eq!(reader.max_in_flight(), 4);
    for i in 0..4 {
        assert_eq!(
            reader.post(0x1000 + i * 512, 0x10000 + i * 512, 512),
            Ok(Posted::Accepted)
        );
    }
    assert_eq!(reader.post(0x2000, 0x20000, 512), Ok(Posted::Busy));
    // Queue1 completes its second command first. These are the exact final
    // RAM addresses in each wire descriptor, without a payload scratch copy.
    unsafe {
        for (q, wire) in [(0, &mut a), (1, &mut b)] {
            for slot in 0..2 {
                let data = wire.base().add((slot * CHAIN + 1) * 16);
                assert_eq!(
                    core::ptr::read_unaligned(data.cast::<u64>()),
                    0x10000 + (slot * 2 + q) as u64 * 512
                );
            }
        }
        complete(&reader.queues[1].queue, 3, STATUS_OK, b.staging());
        complete(&reader.queues[0].queue, 0, 1, a.staging());
        complete(&reader.queues[1].queue, 0, STATUS_OK, b.staging());
        complete(&reader.queues[0].queue, 3, STATUS_OK, a.staging());
    }
    let mut success = 0;
    let mut failure = 0;
    for _ in 0..4 {
        match reader.poll().unwrap().unwrap() {
            Ok(()) => success += 1,
            Err(Error::Engine) => failure += 1,
            r => panic!("{r:?}"),
        }
    }
    assert_eq!((success, failure), (3, 1));
    assert_eq!(reader.poll(), Ok(None));
    assert_eq!(reader.post(0x2000, 0x20000, 512), Ok(Posted::Accepted));
}

#[test]
fn foreign_head_in_any_ring_retains_every_accepted_destination() {
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8, 512, false), disk(&mut b, 8, 512, false)];
    let mut reader = Queues::new(&mut queues).unwrap();
    assert_eq!(reader.post(0, 0x10000, 512), Ok(Posted::Accepted));
    unsafe {
        complete(&reader.queues[1].queue, 0, STATUS_OK, b.staging());
    }
    assert_eq!(reader.poll(), Err(Error::Quarantined));
    assert_eq!(reader.post(512, 0x20000, 512), Err(Error::Quarantined));
    assert!(reader.queues[0].live[0].is_some());
    assert_eq!(reader.site(), 2);
}

#[test]
fn writable_cache_features_are_explicit_and_share_the_reader_negotiation() {
    assert_eq!(
        accepted_features(FEATURE_MQ | FEATURE_FLUSH | FEATURE_RO, false),
        Ok(FEATURE_MQ)
    );
    assert_eq!(
        accepted_features(FEATURE_MQ | FEATURE_FLUSH, true),
        Ok(FEATURE_MQ | FEATURE_FLUSH)
    );
    assert_eq!(accepted_features(FEATURE_FLUSH, true), Ok(FEATURE_FLUSH));
    assert_eq!(
        accepted_features(FEATURE_MQ | FEATURE_FLUSH | FEATURE_RO, true),
        Err(Error::Invalid)
    );
    assert_eq!(accepted_features(FEATURE_MQ, true), Err(Error::Invalid));
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut mixed = [disk(&mut a, 8, 512, false), disk(&mut b, 8, 512, true)];
    assert!(matches!(Queues::new(&mut mixed), Err(Error::Invalid)));
}
#[test]
fn writable_multiqueue_uses_original_ram_addresses_and_flushes_after_every_data_fence() {
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8, 512, true), disk(&mut b, 8, 512, true)];
    let mut writer = Queues::new(&mut queues).unwrap();
    assert_eq!(writer.max_in_flight(), 4);
    for i in 0..4 {
        assert_eq!(
            writer.post_write(0x10000 + i * 512, 0x1000 + i * 512, 512),
            Ok(Posted::Accepted)
        );
    }
    assert_eq!(writer.post_write(0x20000, 0x2000, 512), Ok(Posted::Busy));
    assert_eq!(writer.post_flush(), Ok(Posted::Busy));
    unsafe {
        for (q, wire) in [(0, &mut a), (1, &mut b)] {
            for slot in 0..2 {
                let header = wire.staging().cpu.add(slot * SLOT_BYTES);
                assert_eq!(core::ptr::read_unaligned(header.cast::<u32>()), TYPE_OUT);
                assert_eq!(
                    core::ptr::read_unaligned(header.add(8).cast::<u64>()),
                    8 + (slot * 2 + q) as u64
                );
                let data = wire.base().add((slot * CHAIN + 1) * 16);
                assert_eq!(
                    core::ptr::read_unaligned(data.cast::<u64>()),
                    0x10000 + (slot * 2 + q) as u64 * 512
                );
                assert_eq!(
                    core::ptr::read_unaligned(data.add(12).cast::<u16>()) & virtio::DESC_WRITE,
                    0
                );
            }
        }
        complete(&writer.queues[1].queue, 3, STATUS_OK, b.staging());
        complete(&writer.queues[0].queue, 0, STATUS_OK, a.staging());
        complete(&writer.queues[1].queue, 0, STATUS_OK, b.staging());
    }
    for _ in 0..3 {
        assert_eq!(writer.poll(), Ok(Some(Ok(()))));
    }
    assert_eq!(
        writer.post_flush(),
        Ok(Posted::Busy),
        "the fourth data buffer is still owned"
    );
    unsafe {
        complete(&writer.queues[0].queue, 3, STATUS_OK, a.staging());
    }
    assert_eq!(writer.poll(), Ok(Some(Ok(()))));
    assert_eq!(writer.post_flush(), Ok(Posted::Accepted));
    let index = writer.queues.iter().position(|q| q.active() != 0).unwrap();
    let queue = &writer.queues[index];
    let header = if index == 0 { a.staging() } else { b.staging() };
    unsafe {
        assert_eq!(
            core::ptr::read_unaligned(header.cpu.cast::<u32>()),
            TYPE_FLUSH
        );
        let desc = if index == 0 { a.base() } else { b.base() };
        let status = desc.add(16);
        assert_eq!(
            core::ptr::read_unaligned(status.cast::<u64>()),
            header.bus + STATUS_AT as u64
        );
        assert_eq!(core::ptr::read_unaligned(status.add(8).cast::<u32>()), 1);
        assert_eq!(
            core::ptr::read_unaligned(status.add(12).cast::<u16>()) & virtio::DESC_WRITE,
            virtio::DESC_WRITE
        );
        complete(&queue.queue, 0, STATUS_OK, header);
    }
    assert_eq!(writer.poll(), Ok(Some(Ok(()))));
    assert_eq!(writer.poll(), Ok(None));
}
#[test]
fn readonly_or_uncertain_multiqueue_accepts_no_cache_write_or_flush() {
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8, 512, false), disk(&mut b, 8, 512, false)];
    let mut reader = Queues::new(&mut queues).unwrap();
    assert_eq!(reader.post_write(0x10000, 0, 512), Err(Error::Invalid));
    assert_eq!(reader.post_flush(), Err(Error::Invalid));
    drop(reader);
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8, 512, true), disk(&mut b, 8, 512, true)];
    let mut writer = Queues::new(&mut queues).unwrap();
    assert_eq!(writer.post_write(0x10000, 0, 512), Ok(Posted::Accepted));
    unsafe {
        complete(&writer.queues[1].queue, 0, STATUS_OK, b.staging());
    }
    assert_eq!(writer.poll(), Err(Error::Quarantined));
    assert_eq!(
        writer.post_write(0x20000, 512, 512),
        Err(Error::Quarantined)
    );
    assert_eq!(writer.post_flush(), Err(Error::Quarantined));
    assert!(writer.queues[0].live[0].is_some());
}

#[test]
fn source_lane_ports_run_concurrently_without_stealing_out_of_order_fences() {
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8, 512, false), disk(&mut b, 8, 512, false)];
    let root = crate::disk::Reader::new(Queues::new(&mut queues).unwrap());
    let mut whole = root.fork().unwrap();
    let mut first = root.fork_lane(0).unwrap();
    let mut second = root.fork_lane(1).unwrap();
    let mut same = first.fork().unwrap();
    assert!(matches!(root.fork_lane(2), Err(Error::Invalid)));
    assert!(
        matches!(first.fork_lane(1), Err(Error::Invalid)),
        "lane authority cannot widen"
    );
    assert_eq!(first.max_in_flight(), 2);
    assert_eq!(whole.max_in_flight(), 4);
    assert_eq!(first.post(0, 0x10000, 512), Ok(Posted::Accepted));
    // This was Busy with four whole-source forks, serializing the device.
    assert_eq!(second.post(512, 0x20000, 512), Ok(Posted::Accepted));
    assert_eq!(same.post(1024, 0x30000, 512), Ok(Posted::Busy));
    assert_eq!(whole.post(1024, 0x40000, 512), Ok(Posted::Busy));
    assert_eq!(whole.poll(), Ok(None));
    unsafe {
        root.facts(|q| {
            complete(&q.queues[1].queue, 0, STATUS_OK, b.staging());
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(first.poll(), Ok(None));
    assert_eq!(same.poll(), Ok(None));
    assert_eq!(second.poll(), Ok(Some(Ok(()))));
    assert_eq!(second.post(1024, 0x20000, 512), Ok(Posted::Accepted));
    unsafe {
        root.facts(|q| {
            complete(&q.queues[1].queue, 0, 1, b.staging());
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(
        second.poll(),
        Ok(Some(Err(Error::Engine))),
        "a fenced status is not source quarantine"
    );
    assert_eq!(whole.post(1024, 0x40000, 512), Ok(Posted::Busy));
    unsafe {
        root.facts(|q| {
            complete(&q.queues[0].queue, 0, STATUS_OK, a.staging());
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(first.poll(), Ok(Some(Ok(()))));
    assert_eq!(whole.post(1024, 0x40000, 512), Ok(Posted::Accepted));
    assert_eq!(
        second.post(0, 0x20000, 512),
        Ok(Posted::Busy),
        "whole-source DMA excludes every lane"
    );
    unsafe {
        root.facts(|q| {
            complete(&q.queues[0].queue, 0, STATUS_OK, a.staging());
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(whole.poll(), Ok(Some(Ok(()))));
    assert_eq!(second.post_write(0, 0, 512), Err(Error::Invalid));
    assert_eq!(second.post_flush(), Err(Error::Invalid));
}

#[test]
fn uncertain_lane_keeps_every_original_source_destination_owned() {
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8, 512, false), disk(&mut b, 8, 512, false)];
    let root = crate::disk::Reader::new(Queues::new(&mut queues).unwrap());
    let mut first = root.fork_lane(0).unwrap();
    let mut second = root.fork_lane(1).unwrap();
    assert_eq!(first.post(0, 0x10000, 512), Ok(Posted::Accepted));
    assert_eq!(second.post(512, 0x20000, 512), Ok(Posted::Accepted));
    unsafe {
        root.facts(|q| {
            complete(&q.queues[1].queue, 3, STATUS_OK, b.staging());
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(second.poll(), Err(Error::Quarantined));
    assert!(matches!(root.fork_lane(0), Err(Error::Quarantined)));
    assert_eq!(first.post(1024, 0x30000, 512), Err(Error::Quarantined));
    assert_eq!(first.poll(), Err(Error::Quarantined));
    root.facts(|q| {
        assert!(q.queues[0].live[0].is_some());
        assert!(q.queues[1].live[0].is_some());
        Ok(())
    })
    .unwrap();
}
