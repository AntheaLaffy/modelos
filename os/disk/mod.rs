// SPDX-License-Identifier: MIT
//! Bidirectional disk/RAM model-object moves through one polled transport.
//! ObjectMemory owns both locations; transport geometry is not a Step Op.
//! Completion ownership follows each admitted polled queue; no filesystem or page cache.
use crate::{
    memory::{Location, Tier},
    step::{Completion, Device, Op, Posted, Ticket},
};
use crate::{Error, Result, Work};
mod extents;
pub use extents::{Extent, ExtentQueue};
mod namespace;
pub use namespace::CacheQueue;
mod reader;
pub use reader::Reader;
mod movement;
pub use movement::{MoveStatus, ObjectMove};

pub mod nvme;
mod nvme_block;
#[cfg(feature = "kernel")]
pub mod weights;
pub use nvme_block::{DmaAddress, DmaTransfer, NvmeBlockQueue};
mod peer;
pub use peer::{PeerDma, Visibility};

/// Why a device could not be brought up or read.
///
/// A device layer has its own refusals, separate from `crate::Error`'s
/// object classes, because they are what the hardware said: the transport
/// keeps `i32` errno numbers beside it only as the number a serial log has
/// always printed (`code`, below), never as the error a caller matches on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The PCIe function, its BAR or its capability registers are absent.
    Missing,
    /// A buffer, allocation or controller resource ran out.
    Capacity,
    /// A field, a length or an alignment was not what the device demands.
    Invalid,
    /// The device or queue was already busy with the command it retains.
    Busy,
    /// The controller or a queue reported a failure it cannot classify.
    Io,
    /// The command did not complete within the boot I/O budget.
    Timeout,
    /// The device wrote a value the transport did not expect.
    State,
    /// A virtio block device has no write authority.
    ReadOnly,
    /// One completion reported a status word of its own.
    Status(u16),
}
impl Refusal {
    /// A transport layer's own `-errno` code, as this device's class.
    pub const fn from_code(code: i32) -> Self {
        match -code {
            12 | 28 => Refusal::Capacity,
            16 => Refusal::Busy,
            19 => Refusal::Missing,
            22 => Refusal::Invalid,
            95 => Refusal::ReadOnly,
            110 => Refusal::Timeout,
            _ => Refusal::Io,
        }
    }
    /// The number a serial log prints for this class. The NVMe path has
    /// always reported Linux' errno values, so the numbers stay what a
    /// reader of `ROLE_NVME_ERROR`/`ROLE_DISK_ERROR` already knows.
    pub const fn code(self) -> u64 {
        match self {
            Refusal::Io => (-5i64) as u64,
            Refusal::Capacity => (-12i64) as u64,
            Refusal::Busy => (-16i64) as u64,
            Refusal::Missing => (-19i64) as u64,
            Refusal::Invalid => (-22i64) as u64,
            Refusal::State | Refusal::Status(_) => (-5i64) as u64,
            Refusal::ReadOnly => (-95i64) as u64,
            Refusal::Timeout => (-110i64) as u64,
        }
    }
}

/// Byte addresses in the disk/RAM tiers, not files or sectors. A transport
/// handles its alignment/bounce rules without writing outside the object.
pub trait BlockQueue {
    /// Data commands this transport can retain concurrently. Single-buffer
    /// adapters keep one; a physical ring reports its actual chain capacity.
    /// A Move still completes once, after every accepted command has fenced.
    fn max_in_flight(&self) -> usize {
        1
    }

    /// Independent physical read queues with separate completion streams.
    /// An untagged whole-namespace completion must never be assigned to a
    /// different port. Single-queue transports keep the original defaults.
    fn read_lanes(&self) -> usize {
        1
    }
    fn read_lane_capacity(&self, lane: usize) -> usize {
        if lane == 0 {
            self.max_in_flight()
        } else {
            0
        }
    }
    fn post_read_lane(
        &mut self,
        lane: usize,
        source: u64,
        destination: Location,
        bytes: u32,
    ) -> Result<Posted> {
        if lane != 0 {
            return Err(Error::Invalid);
        }
        self.post_to(source, destination, bytes)
    }
    fn poll_read_lane(&mut self, lane: usize) -> Result<Option<Result<()>>> {
        if lane != 0 {
            return Err(Error::Invalid);
        }
        self.poll()
    }

    /// Which check in this queue quarantined it, 0 while it is healthy. A
    /// device above the queue can only report that the queue refused; the
    /// queue is where the reason is known.
    fn site(&self) -> u8 {
        0
    }

    /// Validate the complete logical object before accepting a Move ticket.
    /// A transport's source namespace is independent of chunk geometry.
    fn validate(&self, _source: u64, _bytes: u64) -> Result<()> {
        Ok(())
    }
    /// Maximum physical slice at this address, including transport alignment.
    fn max_bytes(&self, _source: u64, _destination: u64, _bytes: u32) -> u32 {
        u32::MAX
    }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted>;
    /// Writable destinations must be an exclusively owned cache namespace,
    /// never an immutable Image/model input. Read-only queues reject here
    /// before any Move ticket or DMA is accepted.
    fn validate_write(&self, _destination: u64, _bytes: u64) -> Result<()> {
        Err(Error::Invalid)
    }
    fn max_write_bytes(&self, _source: u64, _destination: u64, _bytes: u32) -> u32 {
        0
    }
    /// RAM -> disk on the SAME queue. It must retain the RAM source through
    /// completion; implementations must not read-modify-write outside the
    /// admitted cache extent to accommodate an unaligned write.
    fn post_write(&mut self, _source: u64, _destination: u64, _bytes: u32) -> Result<Posted> {
        Err(Error::Invalid)
    }
    /// Ordered persistence fence after every write slice has completed.
    /// Flush is a queued command and completes through the same poll method.
    fn post_flush(&mut self) -> Result<Posted> {
        Err(Error::Invalid)
    }
    /// Typed memory-side admission. Transports without peer support reject
    /// VRAM before accepting any Move; raw VRAM offsets are never RAM PAs.
    fn validate_memory(&self, location: Location, bytes: u64, _device_writes: bool) -> Result<()> {
        if location.tier != Tier::Ram || bytes == 0 || location.address.checked_add(bytes).is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    fn max_bytes_to(&self, source: u64, destination: Location, bytes: u32) -> u32 {
        if destination.tier != Tier::Ram {
            0
        } else {
            self.max_bytes(source, destination.address, bytes)
        }
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        if destination.tier != Tier::Ram {
            return Err(Error::Invalid);
        }
        self.post(source, destination.address, bytes)
    }
    fn max_bytes_from(&self, source: Location, destination: u64, bytes: u32) -> u32 {
        if source.tier != Tier::Ram {
            0
        } else {
            self.max_write_bytes(source.address, destination, bytes)
        }
    }
    fn post_from(&mut self, source: Location, destination: u64, bytes: u32) -> Result<Posted> {
        if source.tier != Tier::Ram {
            return Err(Error::Invalid);
        }
        self.post_write(source.address, destination, bytes)
    }
    /// Completion of any accepted data/flush command.
    /// Outer error: ownership uncertain. Inner error: operation failed but fenced.
    fn poll(&mut self) -> Result<Option<Result<()>>>;
}
// An owner may retain a heterogeneous admitted device without replacing its
// transport. Forward every capability, including geometry and peer admission.
impl<Q: BlockQueue + ?Sized> BlockQueue for alloc::boxed::Box<Q> {
    fn max_in_flight(&self) -> usize {
        (**self).max_in_flight()
    }
    fn read_lanes(&self) -> usize {
        (**self).read_lanes()
    }
    fn read_lane_capacity(&self, lane: usize) -> usize {
        (**self).read_lane_capacity(lane)
    }
    fn post_read_lane(&mut self, lane: usize, s: u64, d: Location, n: u32) -> Result<Posted> {
        (**self).post_read_lane(lane, s, d, n)
    }
    fn poll_read_lane(&mut self, lane: usize) -> Result<Option<Result<()>>> {
        (**self).poll_read_lane(lane)
    }
    fn site(&self) -> u8 {
        (**self).site()
    }
    fn validate(&self, s: u64, n: u64) -> Result<()> {
        (**self).validate(s, n)
    }
    fn max_bytes(&self, s: u64, d: u64, n: u32) -> u32 {
        (**self).max_bytes(s, d, n)
    }
    fn post(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        (**self).post(s, d, n)
    }
    fn validate_write(&self, d: u64, n: u64) -> Result<()> {
        (**self).validate_write(d, n)
    }
    fn max_write_bytes(&self, s: u64, d: u64, n: u32) -> u32 {
        (**self).max_write_bytes(s, d, n)
    }
    fn post_write(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        (**self).post_write(s, d, n)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        (**self).post_flush()
    }
    fn validate_memory(&self, l: Location, n: u64, w: bool) -> Result<()> {
        (**self).validate_memory(l, n, w)
    }
    fn max_bytes_to(&self, s: u64, d: Location, n: u32) -> u32 {
        (**self).max_bytes_to(s, d, n)
    }
    fn post_to(&mut self, s: u64, d: Location, n: u32) -> Result<Posted> {
        (**self).post_to(s, d, n)
    }
    fn max_bytes_from(&self, s: Location, d: u64, n: u32) -> u32 {
        (**self).max_bytes_from(s, d, n)
    }
    fn post_from(&mut self, s: Location, d: u64, n: u32) -> Result<Posted> {
        (**self).post_from(s, d, n)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        (**self).poll()
    }
}
struct Transfer {
    ticket: Ticket,
    source: u64,
    destination: u64,
    remaining: u64,
    write: bool,
    memory_tier: Tier,
    /// The clock when the transport accepted this transfer: the completion's
    /// `busy_ns` is the time the device held it.
    posted_ns: u64,
}
pub struct DiskDevice<Q> {
    queue: Q,
    active: Option<Transfer>,
    flight: usize,
    flushing: bool,
    error: Option<Error>,
    max_bytes: u32,
    quarantined: bool,
    /// Which check quarantined this device. A poll error carries no class, so
    /// the owner reads this to say what actually refused it.
    site: u8,
    /// The class the queue itself returned when it quarantined this device,
    /// kept next to `site` because `poll` reports only "uncertain".
    cause: u8,
}
impl<Q: BlockQueue> DiskDevice<Q> {
    pub fn new(queue: Q, max_bytes: u32) -> Result<Self> {
        if max_bytes == 0 || queue.max_in_flight() == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            queue,
            active: None,
            flight: 0,
            flushing: false,
            error: None,
            max_bytes,
            quarantined: false,
            site: 0,
            cause: 0,
        })
    }
    /// A transport accepted at least one command that has not completed.
    /// This observation alone grants no cancellation, reuse or placement.
    pub fn in_flight(&self) -> bool {
        self.flight != 0
    }
    /// Which check quarantined this device, 0 while it is healthy.
    pub fn site(&self) -> u8 {
        self.site
    }
    /// The queue's own error class at that check.
    pub fn cause(&self) -> u8 {
        self.cause
    }
    /// Which check quarantined the queue BELOW this device's own checks: a
    /// device reports "the queue refused", and the queue knows why.
    pub fn queue_site(&self) -> u8 {
        self.queue.site()
    }
    /// `(remaining, in flight)` of the transfer this device holds, for a
    /// deadline that must say whether the device is moving or stuck.
    /// `(0,0)` means no transfer is active.
    /// No accepted command, transfer or uncertain outcome still owns this port.
    pub fn idle(&self) -> bool {
        self.active.is_none() && self.flight == 0 && !self.flushing && !self.quarantined
    }
    pub fn progress(&self) -> (u64, usize) {
        match self.active.as_ref() {
            Some(transfer) => (transfer.remaining, self.flight),
            None => (0, 0),
        }
    }
    /// Full admission check before a Step borrows the reservation. No I/O.
    fn validate_plan(&self, plan: &crate::memory::Move) -> Result<bool> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        let object = plan.object();
        let destination = plan.destination();
        let write = match (object.location.tier, destination.tier) {
            (Tier::Disk, Tier::Ram | Tier::Vram) => false,
            (Tier::Ram | Tier::Vram, Tier::Disk) => true,
            // Each refusal names its own class, so a post that fails says
            // which admission check refused it: State for the tier pair,
            // Capacity for a zero-length object, Stale for an overflow.
            _ => return Err(Error::State),
        };
        if object.bytes == 0 {
            return Err(Error::Capacity);
        }
        if object.location.address.checked_add(object.bytes).is_none()
            || destination.address.checked_add(object.bytes).is_none()
        {
            return Err(Error::Stale);
        }
        if write {
            self.queue
                .validate_write(destination.address, object.bytes)?;
            self.queue
                .validate_memory(object.location, object.bytes, false)?;
        } else {
            self.queue.validate(object.location.address, object.bytes)?;
            self.queue
                .validate_memory(destination, object.bytes, true)?;
        }
        Ok(write)
    }
    /// Quarantine at `site`. The FIRST quarantine is the one that matters:
    /// every later call sees `quarantined` already set and would otherwise
    /// overwrite the marker with its own position, which names the caller
    /// rather than the check that failed.
    fn uncertain_at(&mut self, site: u8) -> Error {
        if !self.quarantined {
            self.quarantined = true;
            self.site = site;
        }
        Error::Quarantined
    }
    /// Quarantine at `site`, keeping the queue's own class.
    fn uncertain_from(&mut self, site: u8, cause: Error) -> Error {
        if !self.quarantined {
            self.quarantined = true;
            self.site = site;
            self.cause = cause as u8;
        }
        Error::Quarantined
    }
    fn finish(&mut self, result: Result<()>) -> Option<Completion> {
        let now = unsafe { crate::platform::envelope::role_now_ns() };
        self.active.take().map(|r| Completion {
            ticket: r.ticket,
            result,
            busy_ns: now.saturating_sub(r.posted_ns),
        })
    }
}
impl<Q: BlockQueue> Device for DiskDevice<Q> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if self.active.is_some() {
            return Ok(Posted::Busy);
        }
        let Op::Move { plan } = op else {
            return Err(Error::Invalid);
        };
        let write = self.validate_plan(plan)?;
        let object = plan.object();
        let destination = plan.destination();
        self.active = Some(Transfer {
            ticket,
            source: object.location.address,
            destination: destination.address,
            remaining: object.bytes,
            write,
            memory_tier: if write {
                object.location.tier
            } else {
                destination.tier
            },
            posted_ns: unsafe { crate::platform::envelope::role_now_ns() },
        });
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if self.active.is_none() {
            return Ok(None);
        }
        // Each pass drains/posts at most the device's declared command
        // capacity. Never wait inside this pass for a completion to arrive.
        let depth = self.queue.max_in_flight();
        for _ in 0..depth {
            if self.flight == 0 {
                break;
            }
            match self.queue.poll() {
                Ok(None) => break,
                Err(e) => return Err(self.uncertain_from(2, e)),
                Ok(Some(result)) => {
                    self.flight -= 1;
                    if let Err(error) = result {
                        self.error.get_or_insert(error);
                    }
                    if self.flushing {
                        self.flushing = false;
                        let result = self.error.take().map_or(Ok(()), Err);
                        return Ok(self.finish(result));
                    }
                }
            }
        }
        if self.error.is_some() {
            // A failed slice is fenced; the OTHER accepted slices still own
            // their destination and the full Move until their completions.
            if self.flight != 0 {
                return Ok(None);
            }
            let error = self.error.take().unwrap();
            return Ok(self.finish(Err(error)));
        }
        if self.active.as_ref().unwrap().remaining == 0 {
            if self.flight != 0 {
                return Ok(None);
            }
            if !self.active.as_ref().unwrap().write {
                return Ok(self.finish(Ok(())));
            }
            match self.queue.post_flush() {
                Ok(Posted::Busy) => {}
                Ok(Posted::Accepted) => {
                    self.flight = 1;
                    self.flushing = true;
                }
                Err(_) => return Err(self.uncertain_at(3)),
            }
            return Ok(None);
        }
        for _ in self.flight..depth {
            let r = self.active.as_ref().unwrap();
            if r.remaining == 0 {
                break;
            }
            let requested = r.remaining.min(self.max_bytes as u64) as u32;
            let limit = if r.write {
                self.queue.max_bytes_from(
                    Location {
                        tier: r.memory_tier,
                        address: r.source,
                    },
                    r.destination,
                    requested,
                )
            } else {
                self.queue.max_bytes_to(
                    r.source,
                    Location {
                        tier: r.memory_tier,
                        address: r.destination,
                    },
                    requested,
                )
            };
            let bytes = requested.min(limit);
            if bytes == 0 {
                return Err(self.uncertain_at(4));
            }
            let result = if r.write {
                self.queue.post_from(
                    Location {
                        tier: r.memory_tier,
                        address: r.source,
                    },
                    r.destination,
                    bytes,
                )
            } else {
                self.queue.post_to(
                    r.source,
                    Location {
                        tier: r.memory_tier,
                        address: r.destination,
                    },
                    bytes,
                )
            };
            match result {
                Ok(Posted::Busy) => break,
                Ok(Posted::Accepted) => {
                    self.flight += 1;
                    let r = self.active.as_mut().unwrap();
                    r.source += bytes as u64;
                    r.destination += bytes as u64;
                    r.remaining -= bytes as u64;
                }
                Err(_) => return Err(self.uncertain_at(5)),
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Queue {
        next: usize,
        ready: bool,
        active: bool,
    }
    impl BlockQueue for Queue {
        fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
            assert!(!self.active);
            let expected = [(5120, 4096, 512), (5632, 4608, 512), (6144, 5120, 512)];
            assert_eq!((source, destination, bytes), expected[self.next]);
            self.next += 1;
            self.active = true;
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            assert!(self.active);
            if !self.ready {
                return Ok(None);
            }
            self.ready = false;
            self.active = false;
            Ok(Some(Ok(())))
        }
    }
    #[test]
    fn object_move_retains_placement_until_all_chunks_fence() {
        let mut d = DiskDevice::new(
            Queue {
                next: 0,
                ready: false,
                active: false,
            },
            512,
        )
        .unwrap();
        use crate::memory::{Kind, ObjectMemory, Range};
        let mut memory = ObjectMemory::<4, 4>::new(21);
        memory
            .add_range(
                Tier::Disk,
                Range {
                    address: 5120,
                    bytes: 1536,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 4096,
                    bytes: 1536,
                },
            )
            .unwrap();
        let id = memory.allocate(Kind::Expert, Tier::Disk, 1536, 1).unwrap();
        let plan = memory.begin_move(id, Tier::Ram, 1).unwrap();
        let op = Op::Move { plan: &plan };
        let ticket = Ticket { step: 2, op: 0 };
        assert_eq!(d.post(ticket, &op, &[]), Ok(Posted::Accepted));
        assert!(d.poll().unwrap().is_none());
        assert!(d.poll().unwrap().is_none());
        assert_eq!(d.post(ticket, &op, &[]), Ok(Posted::Busy));
        for _ in 0..2 {
            d.queue.ready = true;
            assert!(d.poll().unwrap().is_none());
        }
        d.queue.ready = true;
        let c = d.poll().unwrap().unwrap();
        assert_eq!(c.ticket, ticket);
        assert_eq!(c.result, Ok(()));
        assert_eq!(d.queue.next, 3);
        assert!(d.poll().unwrap().is_none());
        assert_eq!(memory.get(id).unwrap().location.tier, Tier::Disk);
        assert_eq!(memory.pin(id).unwrap_err(), crate::memory::Error::Busy);
        memory.commit_move(plan).unwrap();
        assert_eq!(memory.get(id).unwrap().location.tier, Tier::Ram);
    }
}

#[cfg(test)]
mod write_tests;

/// The System NVMe device's sole PCI/startup/ImageSource adapter.
#[cfg(feature = "kernel")]
pub mod nvme_device;
/// The catalogue model disks' sole BlockQueue reader.
pub mod virtio_blk;

#[cfg(test)]
mod pipeline_tests {
    extern crate std;
    use super::*;
    use std::{collections::VecDeque, vec::Vec};
    struct Ring {
        posted: Vec<(u64, u64, u32)>,
        ready: VecDeque<Result<()>>,
        live: usize,
        flushes: usize,
    }
    impl BlockQueue for Ring {
        fn max_in_flight(&self) -> usize {
            3
        }
        fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
            if self.live == 3 {
                return Ok(Posted::Busy);
            }
            self.posted.push((source, destination, bytes));
            self.live += 1;
            Ok(Posted::Accepted)
        }
        fn validate_write(&self, _: u64, _: u64) -> Result<()> {
            Ok(())
        }
        fn max_write_bytes(&self, _: u64, _: u64, bytes: u32) -> u32 {
            bytes
        }
        fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
            self.post(source, destination, bytes)
        }
        fn post_flush(&mut self) -> Result<Posted> {
            assert_eq!(self.live, 0, "flush cannot precede outstanding data");
            self.live = 1;
            self.flushes += 1;
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            Ok(self.ready.pop_front().map(|result| {
                self.live -= 1;
                result
            }))
        }
    }
    #[test]
    fn reads_overlap_but_a_failed_move_waits_for_every_accepted_dma() {
        use crate::memory::{Kind, ObjectMemory, Range};
        let mut memory = ObjectMemory::<4, 4>::new(41);
        memory
            .add_range(
                Tier::Disk,
                Range {
                    address: 5120,
                    bytes: 2048,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 4096,
                    bytes: 2048,
                },
            )
            .unwrap();
        let id = memory.allocate(Kind::Expert, Tier::Disk, 2048, 1).unwrap();
        let plan = memory.begin_move(id, Tier::Ram, 1).unwrap();
        let mut device = DiskDevice::new(
            Ring {
                posted: Vec::new(),
                ready: VecDeque::new(),
                live: 0,
                flushes: 0,
            },
            512,
        )
        .unwrap();
        let ticket = Ticket { step: 42, op: 0 };
        assert_eq!(
            device.post(ticket, &Op::Move { plan: &plan }, &[]),
            Ok(Posted::Accepted)
        );
        assert_eq!(device.poll(), Ok(None));
        assert_eq!(
            device.queue.posted,
            [(5120, 4096, 512), (5632, 4608, 512), (6144, 5120, 512)]
        );
        assert_eq!(device.poll(), Ok(None)); // yields with all three still live
        device.queue.ready.push_back(Ok(()));
        assert_eq!(device.poll(), Ok(None));
        assert_eq!(device.queue.posted[3], (6656, 5632, 512));
        assert_eq!(device.queue.live, 3);
        device.queue.ready.push_back(Err(Error::Engine));
        device.queue.ready.push_back(Ok(()));
        assert_eq!(device.poll(), Ok(None));
        assert_eq!(device.queue.live, 1);
        assert_eq!(memory.pin(id).unwrap_err(), crate::memory::Error::Busy);
        device.queue.ready.push_back(Ok(()));
        let completed = device.poll().unwrap().unwrap();
        assert_eq!(completed.ticket, ticket);
        assert_eq!(completed.result, Err(Error::Engine));
        assert_eq!(device.queue.live, 0);
        assert_eq!(memory.get(id).unwrap().location.tier, Tier::Disk);
        memory.abort_move(plan).unwrap();
        assert!(memory.pin(id).is_ok());
    }
    #[test]
    fn cache_writes_fill_the_ring_then_wait_for_data_and_queued_flush() {
        use crate::memory::{Kind, ObjectMemory, Range};
        let mut memory = ObjectMemory::<4, 4>::new(42);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 4096,
                    bytes: 2048,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Disk,
                Range {
                    address: 5120,
                    bytes: 2048,
                },
            )
            .unwrap();
        let id = memory.allocate(Kind::Expert, Tier::Ram, 2048, 1).unwrap();
        let plan = memory.begin_move(id, Tier::Disk, 1).unwrap();
        let mut device = DiskDevice::new(
            Ring {
                posted: Vec::new(),
                ready: VecDeque::new(),
                live: 0,
                flushes: 0,
            },
            512,
        )
        .unwrap();
        let ticket = Ticket { step: 43, op: 0 };
        assert_eq!(
            device.post(ticket, &Op::Move { plan: &plan }, &[]),
            Ok(Posted::Accepted)
        );
        assert_eq!(device.poll(), Ok(None));
        assert_eq!(device.queue.live, 3);
        assert_eq!(
            device.queue.posted,
            [(4096, 5120, 512), (4608, 5632, 512), (5120, 6144, 512)]
        );
        device.queue.ready.push_back(Ok(()));
        assert_eq!(device.poll(), Ok(None));
        assert_eq!(device.queue.live, 3);
        assert_eq!(device.queue.posted[3], (5632, 6656, 512));
        for _ in 0..2 {
            device.queue.ready.push_back(Ok(()));
        }
        assert_eq!(device.poll(), Ok(None));
        assert_eq!(device.queue.flushes, 0);
        assert_eq!(memory.pin(id).unwrap_err(), crate::memory::Error::Busy);
        device.queue.ready.push_back(Ok(()));
        assert_eq!(device.poll(), Ok(None));
        assert_eq!(device.queue.flushes, 1);
        assert_eq!(device.queue.live, 1);
        assert_eq!(memory.pin(id).unwrap_err(), crate::memory::Error::Busy);
        device.queue.ready.push_back(Ok(()));
        let completion = device.poll().unwrap().unwrap();
        assert_eq!(completion.ticket, ticket);
        assert_eq!(completion.result, Ok(()));
        assert_eq!(memory.get(id).unwrap().location.tier, Tier::Ram);
        memory.commit_move(plan).unwrap();
        assert_eq!(memory.get(id).unwrap().location.tier, Tier::Disk);
    }
}
