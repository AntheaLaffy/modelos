// SPDX-License-Identifier: MIT
//! NVMe stays on the same BlockQueue -> DiskDevice -> Step -> ObjectMove path.
//! Typed DMA mapping and GPU cache visibility precede Memory publication.
use super::{
    nvme::{self, Controller, ControllerRegisters, Namespace, PrpLists, Submitted},
    BlockQueue,
};
use crate::{
    memory::{Location, Tier},
    step::Posted,
    Error, Result,
};
/// The bus address of an admitted RAM interval: disk DMA is CPU-only, so a RAM
/// object's physical address is the whole mapping.
fn bus(location: Location, bytes: u64) -> Result<u64> {
    if location.tier != Tier::Ram
        || location.address == 0
        || location.address.checked_add(bytes).is_none()
    {
        return Err(Error::Invalid);
    }
    Ok(location.address)
}
pub struct NvmeBlockQueue<'a, R: ControllerRegisters> {
    controller: Controller<'a, R>,
    namespace: Namespace,
    prps: PrpLists,
    /// The cookie of the command each slot holds, 0 when free.
    commands: &'a mut [u64],
    next: u64,
}
fn status(error: nvme::Error) -> Error {
    match error {
        nvme::Error::Invalid => Error::Invalid,
        nvme::Error::Capacity => Error::Capacity,
        nvme::Error::Uncertain => Error::Quarantined,
        nvme::Error::Io(_) => Error::Engine,
    }
}
impl<'a, R: ControllerRegisters> NvmeBlockQueue<'a, R> {
    /// Failed admission returns every owner, including the live controller.
    pub fn new(
        controller: Controller<'a, R>,
        prps: PrpLists,
        commands: &'a mut [u64],
    ) -> core::result::Result<Self, (Error, Controller<'a, R>, PrpLists, &'a mut [u64])> {
        let Some(namespace) = controller.namespace() else {
            return Err((Error::State, controller, prps, commands));
        };
        if prps.slots() < controller.io_depth()
            || commands.len() < controller.io_depth()
            || prps.page_bytes() != controller.page_bytes()
            || commands.iter().any(|c| *c != 0)
        {
            return Err((Error::Capacity, controller, prps, commands));
        }
        Ok(Self {
            controller,
            namespace,
            prps,
            commands,
            next: 1,
        })
    }
    /// Every accepted/uncertain DMA and GPU visibility operation remains owned.
    /// The caller must explicitly stop and drain them before recycling storage.
    pub fn into_parts(self) -> (Controller<'a, R>, PrpLists, &'a mut [u64]) {
        (self.controller, self.prps, self.commands)
    }
    pub fn active(&self) -> usize {
        self.commands.iter().filter(|c| **c != 0).count()
    }
    fn limit(&self, disk: u64, memory: Location, bytes: u32) -> u32 {
        let n = self.namespace.limit(disk, bytes);
        if n == 0 {
            return 0;
        }
        let Ok(bus) = bus(memory, n as u64) else {
            return 0;
        };
        (self.prps.max_bytes(bus).min(n as u64) & !(self.namespace.alignment() - 1)) as u32
    }
    fn post_data(
        &mut self,
        disk: u64,
        memory: Location,
        bytes: u32,
        write: bool,
    ) -> Result<Posted> {
        self.namespace
            .validate(disk, bytes as u64, write)
            .map_err(status)?;
        if self.limit(disk, memory, bytes) != bytes {
            return Err(Error::Invalid);
        }
        let Some(index) = self.commands.iter().position(|c| *c == 0) else {
            return Ok(Posted::Busy);
        };
        let bus = bus(memory, bytes as u64)?;
        let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
        let cookie = self.next;
        let namespace = self.namespace;
        let prps = &mut self.prps;
        let record = &mut self.commands[index];
        let (queue, registers) = self.controller.io().map_err(status)?;
        let result = queue
            .submit(registers, cookie, |slot| {
                let command =
                    namespace.command(disk, bytes, prps.prepare(slot, bus, bytes)?, write)?;
                *record = cookie;
                Ok(command)
            })
            .map_err(status)?;
        match result {
            Submitted::Busy => Ok(Posted::Busy),
            Submitted::Accepted => {
                self.next = next;
                Ok(Posted::Accepted)
            }
        }
    }
}
impl<R: ControllerRegisters> BlockQueue for NvmeBlockQueue<'_, R> {
    // The SQ retains one empty entry to distinguish full from empty. The
    // corresponding PRP/command records were already admitted at construction.
    fn max_in_flight(&self) -> usize {
        self.controller.io_depth().saturating_sub(1)
    }
    fn validate(&self, source: u64, bytes: u64) -> Result<()> {
        self.namespace
            .validate(source, bytes, false)
            .map_err(status)
    }
    fn max_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.limit(
            source,
            Location {
                tier: Tier::Ram,
                address: destination,
            },
            bytes,
        )
    }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.post_to(
            source,
            Location {
                tier: Tier::Ram,
                address: destination,
            },
            bytes,
        )
    }
    fn validate_write(&self, destination: u64, bytes: u64) -> Result<()> {
        self.namespace
            .validate(destination, bytes, true)
            .map_err(status)
    }
    fn max_write_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.max_bytes_from(
            Location {
                tier: Tier::Ram,
                address: source,
            },
            destination,
            bytes,
        )
    }
    fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.post_from(
            Location {
                tier: Tier::Ram,
                address: source,
            },
            destination,
            bytes,
        )
    }
    fn validate_memory(&self, location: Location, bytes: u64, _: bool) -> Result<()> {
        bus(location, bytes).map(|_| ())
    }
    fn max_bytes_to(&self, source: u64, destination: Location, bytes: u32) -> u32 {
        self.limit(source, destination, bytes)
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.post_data(source, destination, bytes, false)
    }
    fn max_bytes_from(&self, source: Location, destination: u64, bytes: u32) -> u32 {
        if !self.namespace.writable() {
            0
        } else {
            self.limit(destination, source, bytes)
        }
    }
    fn post_from(&mut self, source: Location, destination: u64, bytes: u32) -> Result<Posted> {
        self.post_data(destination, source, bytes, true)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        let command = self.namespace.flush().map_err(status)?;
        if self.active() != 0 {
            return Ok(Posted::Busy);
        }
        let Some(index) = self.commands.iter().position(|c| *c == 0) else {
            return Ok(Posted::Busy);
        };
        let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
        let cookie = self.next;
        let record = &mut self.commands[index];
        let (queue, registers) = self.controller.io().map_err(status)?;
        match queue
            .submit(registers, cookie, |_| {
                *record = cookie;
                Ok(command)
            })
            .map_err(status)?
        {
            Submitted::Busy => Ok(Posted::Busy),
            Submitted::Accepted => {
                self.next = next;
                Ok(Posted::Accepted)
            }
        }
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        let (queue, registers) = self.controller.io().map_err(status)?;
        let Some(done) = queue.poll(registers).map_err(|_| Error::Quarantined)? else {
            return Ok(None);
        };
        let Some(record) = self.commands.iter_mut().find(|c| **c == done.cookie) else {
            return Err(Error::Quarantined);
        };
        *record = 0;
        Ok(Some(if done.succeeded() {
            Ok(())
        } else {
            Err(Error::Engine)
        }))
    }
}
