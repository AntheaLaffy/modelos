// SPDX-License-Identifier: MIT
//! Bidirectional disk/RAM model-object moves through one polled transport.
//! ObjectMemory owns both locations; transport geometry is not a Step Op.
//! The transport is an exclusive polled queue; no filesystem or page cache.
use crate::{
    memory::Tier,
    step::{Completion, Device, Op, Posted, Ticket},
};
use crate::{Error, Result, Work};
#[path = "extents.rs"]
mod extents;
pub use extents::{Extent, ExtentQueue};
mod namespace;
pub use namespace::CacheQueue;
mod movement;
pub use movement::{ObjectMove, MoveStatus};

#[cfg(feature = "role-block")]
mod role {
    use super::*;
    use core::ffi::c_void;
    #[repr(C)]
    struct Used {
        cookie: u64,
        result: i32,
    }
    extern "C" {
        fn mos_strata_object_read_post(
            disk: *mut c_void,
            cookie: u64,
            source: u64,
            destination: u64,
            bytes: u32,
        ) -> i32;
        fn mos_strata_object_read_poll(disk: *mut c_void, used: *mut Used) -> i32;
        fn mos_strata_object_read_limit(disk: *mut c_void, source: u64, destination: u64, bytes: u32) -> u32;
        fn mos_strata_object_write_validate(disk: *mut c_void, destination: u64, bytes: u64) -> i32;
        fn mos_strata_object_write_limit(disk: *mut c_void, source: u64, destination: u64, bytes: u32) -> u32;
        fn mos_strata_object_write_post(disk: *mut c_void, cookie: u64, source: u64, destination: u64, bytes: u32) -> i32;
        fn mos_strata_object_flush_post(disk: *mut c_void, cookie: u64) -> i32;
    }
    /// The existing fixed-memory, IRQ-free block queue in strata-storage.c.
    pub struct RoleBlockQueue {
        disk: *mut c_void,
        next: u64,
        first: u64,
        inflight: u32,
    }
    impl RoleBlockQueue {
        /// # Safety
        /// The caller owns this open role-backend queue exclusively until all
        /// commands fence. Every DMA operand is an admitted, exclusively owned,
        /// physical model-object range valid through completion. No legacy blocking
        /// reader or close may run concurrently with this adapter.
        pub unsafe fn from_raw(disk: *mut c_void) -> Result<Self> {
            if disk.is_null() {
                return Err(Error::Invalid);
            }
            Ok(Self {
                disk,
                next: 1,
                first: 1,
                inflight: 0,
            })
        }
    }
    impl RoleBlockQueue {
        fn posted(&mut self, result: i32, next: u64) -> Result<Posted> {
            match result {
                0 => {
                    if self.inflight == 0 { self.first = self.next; }
                    self.inflight += 1;
                    self.next = next;
                    Ok(Posted::Accepted)
                }
                -16 => Ok(Posted::Busy),
                -22 | -30 | -95 => Err(Error::Invalid),
                _ => Err(Error::Engine),
            }
        }
    }
    impl BlockQueue for RoleBlockQueue {
        fn max_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
            unsafe { mos_strata_object_read_limit(self.disk, source, destination, bytes) }
        }
        fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
            let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            let result = unsafe {
                mos_strata_object_read_post(self.disk, self.next, source, destination, bytes)
            };
            self.posted(result, next)
        }
        fn validate_write(&self, destination: u64, bytes: u64) -> Result<()> {
            match unsafe { mos_strata_object_write_validate(self.disk, destination, bytes) } {
                0 => Ok(()),
                _ => Err(Error::Invalid),
            }
        }
        fn max_write_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
            unsafe { mos_strata_object_write_limit(self.disk, source, destination, bytes) }
        }
        fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
            let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            let result = unsafe {
                mos_strata_object_write_post(self.disk, self.next, source, destination, bytes)
            };
            self.posted(result, next)
        }
        fn post_flush(&mut self) -> Result<Posted> {
            let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            let result = unsafe { mos_strata_object_flush_post(self.disk, self.next) };
            self.posted(result, next)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            if self.inflight == 0 { return Ok(None); }
            let mut used = Used {
                cookie: 0,
                result: 0,
            };
            match unsafe { mos_strata_object_read_poll(self.disk, &mut used) } {
                0 => Ok(None),
                1 if used.cookie >= self.first && used.cookie < self.next => {
                    self.inflight -= 1;
                    Ok(Some(if used.result == 0 {
                        Ok(())
                    } else {
                        Err(Error::Engine)
                    }))
                }
                _ => Err(Error::Quarantined),
            }
        }
    }
}
#[cfg(feature = "role-block")]
pub use role::RoleBlockQueue;

/// Byte addresses in the disk/RAM tiers, not files or sectors. A transport
/// handles its alignment/bounce rules without writing outside the object.
pub trait BlockQueue {
    /// Validate the complete logical object before accepting a Move ticket.
    /// A transport's source namespace is independent of chunk geometry.
    fn validate(&self, _source: u64, _bytes: u64) -> Result<()> {
        Ok(())
    }
    /// Maximum physical slice at this address, including transport alignment.
    fn max_bytes(&self, _source: u64, _destination: u64, _bytes: u32) -> u32 { u32::MAX }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted>;
    /// Writable destinations must be an exclusively owned cache namespace,
    /// never an immutable Image/model input. Read-only queues reject here
    /// before any Move ticket or DMA is accepted.
    fn validate_write(&self, _destination: u64, _bytes: u64) -> Result<()> {
        Err(Error::Invalid)
    }
    fn max_write_bytes(&self, _source: u64, _destination: u64, _bytes: u32) -> u32 { 0 }
    /// RAM -> disk on the SAME queue. It must retain the RAM source through
    /// completion; implementations must not read-modify-write outside the
    /// admitted cache extent to accommodate an unaligned write.
    fn post_write(&mut self, _source: u64, _destination: u64, _bytes: u32)
        -> Result<Posted> { Err(Error::Invalid) }
    /// Ordered persistence fence after every write slice has completed.
    /// Flush is a queued command and completes through the same poll method.
    fn post_flush(&mut self) -> Result<Posted> { Err(Error::Invalid) }
    /// Completion of any accepted data/flush command.
    /// Outer error: ownership uncertain. Inner error: operation failed but fenced.
    fn poll(&mut self) -> Result<Option<Result<()>>>;
}
struct Transfer {
    ticket: Ticket,
    source: u64,
    destination: u64,
    remaining: u64,
    write: bool,
}
enum Flight { Data(u32), Flush }
pub struct DiskDevice<Q> {
    queue: Q,
    active: Option<Transfer>,
    flight: Option<Flight>,
    max_bytes: u32,
    quarantined: bool,
}
impl<Q: BlockQueue> DiskDevice<Q> {
    pub fn new(queue: Q, max_bytes: u32) -> Result<Self> {
        if max_bytes == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            queue,
            active: None,
            flight: None,
            max_bytes,
            quarantined: false,
        })
    }
    /// Full admission check before a Step borrows the reservation. No I/O.
    fn validate_plan(&self, plan: &crate::memory::Move) -> Result<bool> {
        if self.quarantined { return Err(Error::Quarantined); }
        let object = plan.object();
        let destination = plan.destination();
        let write = match (object.location.tier, destination.tier) {
            (Tier::Disk, Tier::Ram) => false,
            (Tier::Ram, Tier::Disk) => true,
            _ => return Err(Error::Invalid),
        };
        if object.bytes == 0
            || object.location.address.checked_add(object.bytes).is_none()
            || destination.address.checked_add(object.bytes).is_none()
        { return Err(Error::Invalid); }
        if write { self.queue.validate_write(destination.address, object.bytes)?; }
        else { self.queue.validate(object.location.address, object.bytes)?; }
        Ok(write)
    }
    fn uncertain(&mut self) -> Error {
        self.quarantined = true;
        Error::Quarantined
    }
    fn finish(&mut self, result: Result<()>) -> Option<Completion> {
        self.active.take().map(|r| Completion {
            ticket: r.ticket,
            result,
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
        if self.flight.is_some() {
            match self.queue.poll() {
                Ok(None) => return Ok(None),
                Err(_) => return Err(self.uncertain()),
                Ok(Some(result)) => {
                    let flight = self.flight.take().unwrap();
                    if result.is_err() { return Ok(self.finish(result)); }
                    match flight {
                        Flight::Flush => return Ok(self.finish(Ok(()))),
                        Flight::Data(bytes) => {
                            let r = self.active.as_mut().unwrap();
                            r.source += bytes as u64;
                            r.destination += bytes as u64;
                            r.remaining -= bytes as u64;
                        }
                    }
                }
            }
        }
        let r = self.active.as_ref().unwrap();
        if r.remaining == 0 {
            if !r.write { return Ok(self.finish(Ok(()))); }
            match self.queue.post_flush() {
                Ok(Posted::Busy) => {}
                Ok(Posted::Accepted) => self.flight = Some(Flight::Flush),
                Err(_) => return Err(self.uncertain()),
            }
            return Ok(None);
        }
        let requested = r.remaining.min(self.max_bytes as u64) as u32;
        let limit = if r.write {
            self.queue.max_write_bytes(r.source, r.destination, requested)
        } else {
            self.queue.max_bytes(r.source, r.destination, requested)
        };
        let bytes = requested.min(limit);
        if bytes == 0 { return Err(self.uncertain()); }
        let result = if r.write {
            self.queue.post_write(r.source, r.destination, bytes)
        } else { self.queue.post(r.source, r.destination, bytes) };
        match result {
            Ok(Posted::Busy) => {}
            Ok(Posted::Accepted) => self.flight = Some(Flight::Data(bytes)),
            Err(_) => return Err(self.uncertain()),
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
