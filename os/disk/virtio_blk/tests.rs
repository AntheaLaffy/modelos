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

fn ram(address: u64) -> crate::memory::Location {
    crate::memory::Location {
        tier: crate::memory::Tier::Ram,
        address,
    }
}
fn disk(wire: &mut Wire, num: u16) -> VirtioBlockQueue {
    unsafe { VirtioBlockQueue::new(wire.queue(num), wire.staging(), num as usize / CHAIN).unwrap() }
}
fn disks(queues: &mut [VirtioBlockQueue]) -> ModelDisk<'_> {
    ModelDisk {
        _device: virtio::Device::empty(), queues, post: 0, poll: 0, bytes: 1 << 20,
        _held: core::array::from_fn(|_| unsafe {
            crate::memory::MemoryRegion::allocate_ram(crate::memory::Kind::Program, 4096, 4096).unwrap()
        }),
        read_domain: ReadDomain { range_added: false, object: None, pin: None },
    }
}

/// The device's half: publish a used entry for `head` with `status`.
unsafe fn complete(queue: &virtio::Queue, head: u32, status: u8, staging: Staging) {
    let used = staging.cpu.sub(8192).add(virtio::Queue::used_offset(queue.num));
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
    let mut queue = disk(&mut wire, 8);
    let destination = 0x40;
    assert_eq!(queue.post(0x1000, crate::memory::Location {
            tier: crate::memory::Tier::Ram,
            address: destination,
        }, 512), Ok(Posted::Accepted));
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
    assert_eq!(queue.active(), 1);
}

#[test]
fn the_device_status_decides_the_one_request() {
    let mut wire = Wire::new();
    let mut queue = disk(&mut wire, 8);
    let staging = wire.staging();
    let ring = wire.queue(8);
    assert_eq!(queue.post(0, crate::memory::Location {
            tier: crate::memory::Tier::Ram,
            address: 0x40,
        }, 512), Ok(Posted::Accepted));
    // Safety: the test is the device for this ring.
    unsafe { complete(&ring, 0, STATUS_OK, staging) };
    assert_eq!(queue.poll().unwrap(), Some(Ok(())));
    assert_eq!(queue.active(), 0);

    assert_eq!(queue.post(0, crate::memory::Location {
            tier: crate::memory::Tier::Ram,
            address: 0x40,
        }, 512), Ok(Posted::Accepted));
    // Safety: as above.
    unsafe { complete(&ring, 0, 1, staging) };
    // The device failed this request and fenced its DMA, so the request fails
    // and the queue still takes the next one.
    assert!(matches!(queue.poll().unwrap(), Some(Err(Error::Engine))));
    assert_eq!(queue.post(0x200, ram(0x40), 512), Ok(Posted::Accepted));
}

#[test]
fn negotiated_read_queues_fill_all_rings_and_drain_out_of_order() {
    let _pool = crate::platform::objects::HostPool::new(1 << 16);
    assert_eq!(negotiated_queues(0, 8, 8), Ok(1));
    assert_eq!(negotiated_queues(FEATURE_MQ, 8, 8), Ok(8));
    assert_eq!(negotiated_queues(FEATURE_MQ, 0, 8), Err(Error::Invalid));
    assert_eq!(negotiated_queues(FEATURE_MQ, 9, 8), Err(Error::Invalid));
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8), disk(&mut b, 8)];
    let mut reader = disks(&mut queues);
    assert_eq!(reader.max_in_flight(), 4);
    for i in 0..4 {
        assert_eq!(
            reader.post(0x1000 + i * 512, ram(0x10000 + i * 512), 512),
            Ok(Posted::Accepted)
        );
    }
    assert_eq!(reader.post(0x2000, ram(0x20000), 512), Ok(Posted::Busy));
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
    assert_eq!(reader.post(0x2000, ram(0x20000), 512), Ok(Posted::Accepted));
}

#[test]
fn writable_multiqueue_uses_original_ram_addresses_and_flushes_after_every_data_fence() {
    let _pool = crate::platform::objects::HostPool::new(1 << 16);
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8), disk(&mut b, 8)];
    let mut writer = disks(&mut queues);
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
fn source_lane_ports_run_concurrently_without_stealing_out_of_order_fences() {
    let _pool = crate::platform::objects::HostPool::new(1 << 16);
    let (mut a, mut b) = (Wire::new(), Wire::new());
    let mut queues = [disk(&mut a, 8), disk(&mut b, 8)];
    let root = crate::disk::Reader::new(disks(&mut queues));
    let mut whole = root.fork();
    let mut first = root.fork_port(Some(0));
    let mut second = root.fork_port(Some(1));
    let mut same = first.fork();
    assert_eq!(first.max_in_flight(), 2);
    assert_eq!(whole.max_in_flight(), 4);
    assert_eq!(first.post(0, ram(0x10000), 512), Ok(Posted::Accepted));
    // This was Busy with four whole-source forks, serializing the device.
    assert_eq!(second.post(512, ram(0x20000), 512), Ok(Posted::Accepted));
    assert_eq!(same.post(1024, ram(0x30000), 512), Ok(Posted::Busy));
    assert_eq!(whole.post(1024, ram(0x40000), 512), Ok(Posted::Busy));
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
    assert_eq!(second.post(1024, ram(0x20000), 512), Ok(Posted::Accepted));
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
    assert_eq!(whole.post(1024, ram(0x40000), 512), Ok(Posted::Busy));
    unsafe {
        root.facts(|q| {
            complete(&q.queues[0].queue, 0, STATUS_OK, a.staging());
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(first.poll(), Ok(Some(Ok(()))));
    assert_eq!(whole.post(1024, ram(0x40000), 512), Ok(Posted::Accepted));
    assert_eq!(
        second.post(0, ram(0x20000), 512),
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
}

#[test]
fn write_authority_is_explicit_in_the_accepted_features() {
    // Read-only: only MQ is carried over, and flush is never negotiated.
    assert_eq!(accepted_features(0, false), Ok(0));
    assert_eq!(accepted_features(FEATURE_MQ | FEATURE_FLUSH | FEATURE_RO, false), Ok(FEATURE_MQ));
    // Writable: a flush-capable, writable device negotiates flush.
    assert_eq!(accepted_features(FEATURE_FLUSH, true), Ok(FEATURE_FLUSH));
    assert_eq!(accepted_features(FEATURE_FLUSH | FEATURE_MQ, true), Ok(FEATURE_FLUSH | FEATURE_MQ));
    // Writable is refused on a read-only device and on one with no flush.
    assert_eq!(accepted_features(FEATURE_FLUSH | FEATURE_RO, true), Err(Error::Invalid));
    assert_eq!(accepted_features(FEATURE_MQ, true), Err(Error::Invalid));
}
