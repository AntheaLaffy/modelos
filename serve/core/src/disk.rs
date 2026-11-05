// SPDX-License-Identifier: MIT
//! A disk Op owns its destination until every extent has a used-ring fence.
//! The transport is an exclusive polled queue; no filesystem or page cache.
use crate::step::{Completion, Device, Extent, Op, Posted, Ticket};
use crate::{Error, Result, Work};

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
        fn mos_strata_disk_post(
            disk: *mut c_void,
            cookie: u64,
            sector: u64,
            destination: *mut c_void,
            bytes: usize,
        ) -> i32;
        fn mos_strata_disk_poll(disk: *mut c_void, used: *mut Used) -> i32;
    }
    /// The fixed-memory, IRQ-free virtio-blk backend in strata-storage.c.
    pub struct RoleBlockQueue {
        disk: *mut c_void,
        next: u64,
        expected: Option<u64>,
    }
    impl RoleBlockQueue {
        /// # Safety
        /// The caller owns this open role-backend queue exclusively until all
        /// reads fence. Every DMA target is an admitted, exclusively writable,
        /// fixed Image address valid through completion. No legacy blocking
        /// reader or close may run concurrently with this adapter.
        pub unsafe fn from_raw(disk: *mut c_void) -> Result<Self> {
            if disk.is_null() {
                return Err(Error::Invalid);
            }
            Ok(Self {
                disk,
                next: 1,
                expected: None,
            })
        }
    }
    impl BlockQueue for RoleBlockQueue {
        fn post(&mut self, sector: u64, destination: u64, bytes: u32) -> Result<Posted> {
            if self.expected.is_some() {
                return Ok(Posted::Busy);
            }
            let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            match unsafe {
                mos_strata_disk_post(
                    self.disk,
                    self.next,
                    sector,
                    destination as *mut c_void,
                    bytes as usize,
                )
            } {
                0 => {
                    self.expected = Some(self.next);
                    self.next = next;
                    Ok(Posted::Accepted)
                }
                -16 => Ok(Posted::Busy),
                _ => Err(Error::Engine),
            }
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            let Some(expected) = self.expected else {
                return Ok(None);
            };
            let mut used = Used {
                cookie: 0,
                result: 0,
            };
            match unsafe { mos_strata_disk_poll(self.disk, &mut used) } {
                0 => Ok(None),
                1 if used.cookie == expected => {
                    self.expected = None;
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

pub trait BlockQueue {
    fn post(&mut self, sector: u64, destination: u64, bytes: u32) -> Result<Posted>;
    /// Outer error: ownership uncertain. Inner error: read failed but fenced.
    fn poll(&mut self) -> Result<Option<Result<()>>>;
}
struct Read {
    ticket: Ticket,
    extent: usize,
    offset: u32,
    destination: u64,
}
pub struct DiskDevice<Q, const N: usize> {
    queue: Q,
    extents: [Extent; N],
    count: usize,
    active: Option<Read>,
    flight: Option<u32>,
    max_bytes: u32,
    quarantined: bool,
}
impl<Q: BlockQueue, const N: usize> DiskDevice<Q, N> {
    pub fn new(queue: Q, max_bytes: u32) -> Result<Self> {
        if max_bytes == 0 || max_bytes % 512 != 0 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            queue,
            extents: [Extent {
                sector: 0,
                bytes: 0,
            }; N],
            count: 0,
            active: None,
            flight: None,
            max_bytes,
            quarantined: false,
        })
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
impl<Q: BlockQueue, const N: usize> Device for DiskDevice<Q, N> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if self.active.is_some() {
            return Ok(Posted::Busy);
        }
        let Op::Disk {
            extents,
            destination,
        } = *op
        else {
            return Err(Error::Invalid);
        };
        if extents.len() > N {
            return Err(Error::Capacity);
        }
        let mut end = destination;
        if destination % 512 != 0 {
            return Err(Error::Invalid);
        }
        for e in extents {
            if e.bytes == 0
                || e.bytes % 512 != 0
                || e.sector.checked_add((e.bytes / 512) as u64).is_none()
            {
                return Err(Error::Invalid);
            }
            end = end.checked_add(e.bytes as u64).ok_or(Error::Invalid)?;
        }
        self.extents[..extents.len()].copy_from_slice(extents);
        self.count = extents.len();
        self.active = Some(Read {
            ticket,
            extent: 0,
            offset: 0,
            destination,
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
        if let Some(bytes) = self.flight {
            match self.queue.poll() {
                Ok(None) => return Ok(None),
                Err(_) => return Err(self.uncertain()),
                Ok(Some(result)) => {
                    self.flight = None;
                    if result.is_err() {
                        return Ok(self.finish(result));
                    }
                    let r = self.active.as_mut().unwrap();
                    r.offset += bytes;
                    r.destination += bytes as u64;
                    if r.offset == self.extents[r.extent].bytes {
                        r.extent += 1;
                        r.offset = 0;
                    }
                }
            }
        }
        let r = self.active.as_ref().unwrap();
        if r.extent == self.count {
            return Ok(self.finish(Ok(())));
        }
        let e = self.extents[r.extent];
        let bytes = (e.bytes - r.offset).min(self.max_bytes);
        match self
            .queue
            .post(e.sector + (r.offset / 512) as u64, r.destination, bytes)
        {
            Ok(Posted::Busy) => {}
            Ok(Posted::Accepted) => self.flight = Some(bytes),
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
        fn post(&mut self, sector: u64, destination: u64, bytes: u32) -> Result<Posted> {
            assert!(!self.active);
            let expected = [(10, 4096, 512), (11, 4608, 512), (30, 5120, 512)];
            assert_eq!((sector, destination, bytes), expected[self.next]);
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
    fn extent_chain_is_fenced_as_one_op_and_yields_between_chunks() {
        let mut d = DiskDevice::<_, 2>::new(
            Queue {
                next: 0,
                ready: false,
                active: false,
            },
            512,
        )
        .unwrap();
        let extents = [
            Extent {
                sector: 10,
                bytes: 1024,
            },
            Extent {
                sector: 30,
                bytes: 512,
            },
        ];
        let op = Op::Disk {
            extents: &extents,
            destination: 4096,
        };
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
    }
}
