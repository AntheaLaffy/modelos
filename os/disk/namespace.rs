// SPDX-License-Identifier: MIT
//! An exclusively admitted writable cache namespace on the existing queue.
use super::BlockQueue;
use crate::{
    memory::{self, Location, ObjectMemory, Range, Tier},
    step::Posted,
    Error, Result,
};

pub struct CacheQueue<Q> {
    queue: Q,
    base: u64,
    bytes: u64,
}
impl<Q: BlockQueue> CacheQueue<Q> {
    /// `base` is the ObjectMemory Disk namespace, not an on-device offset.
    /// Capacity and write authority come from the actual exclusive device.
    /// The caller keeps that device bound through all objects and queue users.
    pub fn new(queue: Q, base: u64, bytes: u64) -> Self {
        Self { queue, base, bytes }
    }
    /// Introduce an exclusively owned cache medium into the SAME physical
    /// object table. Validate write authority before reserving its namespace;
    /// no command or Move is posted here. A refusal returns the original queue.
    /// `namespace` describes this device's logical Disk-tier byte addresses.
    pub fn admit<const O: usize, const R: usize>(
        queue: Q,
        namespace: Range,
        memory: &mut ObjectMemory<O, R>,
    ) -> core::result::Result<Self, (Error, Q)> {
        if let Err(error) = memory.add_range(Tier::Disk, namespace) {
            let error = match error {
                memory::Error::Capacity | memory::Error::NoSpace => Error::Capacity,
                _ => Error::Invalid,
            };
            return Err((error, queue));
        }
        Ok(Self {
            queue,
            base: namespace.address,
            bytes: namespace.bytes,
        })
    }
    /// Destination bounds for the original ObjectMemory Move reservation.
    /// This value is geometry, not another allocator or device capability.
    pub fn namespace(&self) -> Range {
        Range {
            address: self.base,
            bytes: self.bytes,
        }
    }
    fn offset(&self, address: u64) -> u64 {
        address - self.base
    }
}
impl<Q: BlockQueue> BlockQueue for CacheQueue<Q> {
    fn max_in_flight(&self) -> usize {
        self.queue.max_in_flight()
    }
    fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.queue
            .post_write(source, self.offset(destination), bytes)
    }
    fn max_bytes(&self, disk: u64, memory: Location, bytes: u32) -> u32 {
        self.queue.max_bytes(self.offset(disk), memory, bytes)
    }
    fn post(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.queue
            .post(self.offset(source), destination, bytes)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        self.queue.post_flush()
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        self.queue.poll()
    }
}
