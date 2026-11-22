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
    pub fn new(queue: Q, base: u64, bytes: u64) -> Result<Self> {
        if bytes == 0 || base.checked_add(bytes).is_none() {
            return Err(Error::Invalid);
        }
        queue.validate_write(0, bytes)?;
        Ok(Self { queue, base, bytes })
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
        if namespace.bytes == 0 || namespace.address.checked_add(namespace.bytes).is_none() {
            return Err((Error::Invalid, queue));
        }
        if let Err(error) = queue.validate_write(0, namespace.bytes) {
            return Err((error, queue));
        }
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
    fn offset(&self, address: u64, bytes: u64) -> Result<u64> {
        let offset = address.checked_sub(self.base).ok_or(Error::Invalid)?;
        if bytes == 0 || offset >= self.bytes || bytes > self.bytes - offset {
            return Err(Error::Invalid);
        }
        Ok(offset)
    }
}
impl<Q: BlockQueue> BlockQueue for CacheQueue<Q> {
    fn max_in_flight(&self) -> usize {
        self.queue.max_in_flight()
    }
    fn site(&self) -> u8 {
        self.queue.site()
    }
    fn validate(&self, source: u64, bytes: u64) -> Result<()> {
        self.queue.validate(self.offset(source, bytes)?, bytes)
    }
    fn max_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.offset(source, bytes as u64)
            .map_or(0, |s| self.queue.max_bytes(s, destination, bytes))
    }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.queue
            .post(self.offset(source, bytes as u64)?, destination, bytes)
    }
    fn validate_write(&self, destination: u64, bytes: u64) -> Result<()> {
        self.queue
            .validate_write(self.offset(destination, bytes)?, bytes)
    }
    fn max_write_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.offset(destination, bytes as u64)
            .map_or(0, |d| self.queue.max_write_bytes(source, d, bytes))
    }
    fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.queue
            .post_write(source, self.offset(destination, bytes as u64)?, bytes)
    }
    fn validate_memory(&self, location: Location, bytes: u64, device_writes: bool) -> Result<()> {
        self.queue.validate_memory(location, bytes, device_writes)
    }
    fn max_bytes_to(&self, source: u64, destination: Location, bytes: u32) -> u32 {
        self.offset(source, bytes as u64)
            .map_or(0, |s| self.queue.max_bytes_to(s, destination, bytes))
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.queue
            .post_to(self.offset(source, bytes as u64)?, destination, bytes)
    }
    fn max_bytes_from(&self, source: Location, destination: u64, bytes: u32) -> u32 {
        self.offset(destination, bytes as u64)
            .map_or(0, |d| self.queue.max_bytes_from(source, d, bytes))
    }
    fn post_from(&mut self, source: Location, destination: u64, bytes: u32) -> Result<Posted> {
        self.queue
            .post_from(source, self.offset(destination, bytes as u64)?, bytes)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        self.queue.post_flush()
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        self.queue.poll()
    }
}
