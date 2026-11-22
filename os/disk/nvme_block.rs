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
/// Resolve an admitted pinned Object interval to the actual DMA bus domain.
/// For peer VRAM, prepare/finish must use real GPU data/cache fences. An NVMe
/// CQ alone does not guarantee GPU L2 visibility. Methods retain their own
/// hardware leases across false/error; the caller retains the original Move.
pub trait DmaAddress {
    fn bus(&self, location: Location, bytes: u64, device_writes: bool) -> Result<u64>;
    fn prepare(&mut self, location: Location, _bytes: u32, _device_writes: bool) -> Result<bool> {
        if location.tier == Tier::Ram {
            Ok(true)
        } else {
            Err(Error::Invalid)
        }
    }
    fn finish(&mut self, location: Location, _bytes: u32, _device_writes: bool) -> Result<bool> {
        if location.tier == Tier::Ram {
            Ok(true)
        } else {
            Err(Error::Invalid)
        }
    }
}
#[derive(Clone, Copy)]
struct Data {
    location: Location,
    bytes: u32,
    device_writes: bool,
}
/// Caller-charged command metadata, separate from the NVMe wire CID and PRPs.
/// Retained until both device DMA and any peer GPU visibility fence complete.
pub struct DmaTransfer {
    cookie: u64,
    data: Option<Data>,
    result: Option<Result<()>>,
}
impl DmaTransfer {
    pub const fn empty() -> Self {
        Self {
            cookie: 0,
            data: None,
            result: None,
        }
    }
}
pub struct NvmeBlockQueue<'a, R: ControllerRegisters, A: DmaAddress> {
    controller: Controller<'a, R>,
    namespace: Namespace,
    prps: PrpLists<'a>,
    address: A,
    commands: &'a mut [DmaTransfer],
    next: u64,
    held: bool,
}
fn status(error: nvme::Error) -> Error {
    match error {
        nvme::Error::Invalid => Error::Invalid,
        nvme::Error::Capacity => Error::Capacity,
        nvme::Error::Uncertain => Error::Quarantined,
        nvme::Error::Io(_) => Error::Engine,
    }
}
impl<'a, R: ControllerRegisters, A: DmaAddress> NvmeBlockQueue<'a, R, A> {
    /// Failed admission returns every owner, including the live controller.
    pub fn new(
        controller: Controller<'a, R>,
        prps: PrpLists<'a>,
        address: A,
        commands: &'a mut [DmaTransfer],
    ) -> core::result::Result<
        Self,
        (
            Error,
            Controller<'a, R>,
            PrpLists<'a>,
            A,
            &'a mut [DmaTransfer],
        ),
    > {
        let Some(namespace) = controller.namespace() else {
            return Err((Error::State, controller, prps, address, commands));
        };
        if prps.slots() < controller.io_depth()
            || commands.len() < controller.io_depth()
            || prps.page_bytes() != controller.page_bytes()
            || commands.iter().any(|c| c.cookie != 0)
        {
            return Err((Error::Capacity, controller, prps, address, commands));
        }
        Ok(Self {
            controller,
            namespace,
            prps,
            address,
            commands,
            next: 1,
            held: false,
        })
    }
    /// Every accepted/uncertain DMA and GPU visibility operation remains owned.
    /// The caller must explicitly stop and drain them before recycling storage.
    pub fn into_parts(self) -> (Controller<'a, R>, PrpLists<'a>, A, &'a mut [DmaTransfer]) {
        (self.controller, self.prps, self.address, self.commands)
    }
    pub fn active(&self) -> usize {
        self.commands.iter().filter(|c| c.cookie != 0).count()
    }
    pub fn uncertain(&self) -> bool {
        self.held || self.controller.uncertain()
    }
    fn hold(&mut self) -> Error {
        self.held = true;
        Error::Quarantined
    }
    fn limit(&self, disk: u64, memory: Location, bytes: u32, write: bool) -> u32 {
        if self.uncertain() {
            return 0;
        }
        let n = self.namespace.limit(disk, bytes);
        if n == 0 {
            return 0;
        }
        let bus = match self.address.bus(memory, n as u64, !write) {
            Ok(bus) => bus,
            Err(_) => return 0,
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
        if self.uncertain() {
            return Err(Error::Quarantined);
        }
        self.namespace
            .validate(disk, bytes as u64, write)
            .map_err(status)?;
        if self.limit(disk, memory, bytes, write) != bytes {
            return Err(Error::Invalid);
        }
        let Some(index) = self.commands.iter().position(|c| c.cookie == 0) else {
            return Ok(Posted::Busy);
        };
        let bus = self.address.bus(memory, bytes as u64, !write)?;
        match self.address.prepare(memory, bytes, !write) {
            Ok(false) => return Ok(Posted::Busy),
            Err(_) => return Err(self.hold()),
            Ok(true) => {}
        }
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
                *record = DmaTransfer {
                    cookie,
                    data: Some(Data {
                        location: memory,
                        bytes,
                        device_writes: !write,
                    }),
                    result: None,
                };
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
    fn visibility(&mut self) -> Result<Option<Result<()>>> {
        match finish_visible(self.commands, &mut self.address) {
            Ok(done) => Ok(done),
            Err(_) => Err(self.hold()),
        }
    }
}
fn finish_visible(
    commands: &mut [DmaTransfer],
    address: &mut impl DmaAddress,
) -> Result<Option<Result<()>>> {
    let Some(index) = commands
        .iter()
        .position(|c| c.cookie != 0 && c.result.is_some())
    else {
        return Ok(None);
    };
    if let Some(data) = commands[index].data {
        if !address.finish(data.location, data.bytes, data.device_writes)? {
            return Ok(None);
        }
    }
    let result = commands[index].result.take().unwrap();
    commands[index] = DmaTransfer::empty();
    Ok(Some(result))
}
impl<R: ControllerRegisters, A: DmaAddress> BlockQueue for NvmeBlockQueue<'_, R, A> {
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
            false,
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
    fn validate_memory(&self, location: Location, bytes: u64, device_writes: bool) -> Result<()> {
        if self.uncertain() {
            return Err(Error::Quarantined);
        }
        self.address.bus(location, bytes, device_writes).map(|_| ())
    }
    fn max_bytes_to(&self, source: u64, destination: Location, bytes: u32) -> u32 {
        self.limit(source, destination, bytes, false)
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.post_data(source, destination, bytes, false)
    }
    fn max_bytes_from(&self, source: Location, destination: u64, bytes: u32) -> u32 {
        if !self.namespace.writable() {
            0
        } else {
            self.limit(destination, source, bytes, true)
        }
    }
    fn post_from(&mut self, source: Location, destination: u64, bytes: u32) -> Result<Posted> {
        self.post_data(destination, source, bytes, true)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        if self.uncertain() {
            return Err(Error::Quarantined);
        }
        let command = self.namespace.flush().map_err(status)?;
        if self.active() != 0 {
            return Ok(Posted::Busy);
        }
        let Some(index) = self.commands.iter().position(|c| c.cookie == 0) else {
            return Ok(Posted::Busy);
        };
        let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
        let cookie = self.next;
        let record = &mut self.commands[index];
        let (queue, registers) = self.controller.io().map_err(status)?;
        match queue
            .submit(registers, cookie, |_| {
                *record = DmaTransfer {
                    cookie,
                    data: None,
                    result: None,
                };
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
        if self.uncertain() {
            return Err(Error::Quarantined);
        }
        if let Some(done) = self.visibility()? {
            return Ok(Some(done));
        }
        let (queue, registers) = self.controller.io().map_err(status)?;
        let done = match queue.poll(registers) {
            Ok(done) => done,
            Err(_) => return Err(self.hold()),
        };
        let Some(done) = done else {
            return Ok(None);
        };
        let Some(record) = self
            .commands
            .iter_mut()
            .find(|c| c.cookie == done.cookie && c.result.is_none())
        else {
            return Err(self.hold());
        };
        record.result = Some(if done.succeeded() {
            Ok(())
        } else {
            Err(Error::Engine)
        });
        self.visibility()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Peer {
        visible: bool,
        error: bool,
    }
    impl DmaAddress for Peer {
        fn bus(&self, _: Location, _: u64, _: bool) -> Result<u64> {
            Ok(0x380000000000)
        }
        fn finish(&mut self, _: Location, _: u32, _: bool) -> Result<bool> {
            if self.error {
                Err(Error::Quarantined)
            } else {
                Ok(self.visible)
            }
        }
    }
    #[test]
    fn cq_fenced_data_stays_owned_until_actual_gpu_visibility() {
        let mut commands = [DmaTransfer {
            cookie: 17,
            data: Some(Data {
                location: Location {
                    tier: Tier::Vram,
                    address: 0x200000,
                },
                bytes: 4096,
                device_writes: true,
            }),
            result: Some(Ok(())),
        }];
        let mut peer = Peer {
            visible: false,
            error: false,
        };
        assert_eq!(finish_visible(&mut commands, &mut peer), Ok(None));
        assert_eq!(commands[0].cookie, 17);
        peer.error = true;
        assert_eq!(
            finish_visible(&mut commands, &mut peer),
            Err(Error::Quarantined)
        );
        assert_eq!(commands[0].cookie, 17);
        assert_eq!(commands[0].result, Some(Ok(())));
        peer.error = false;
        peer.visible = true;
        assert_eq!(finish_visible(&mut commands, &mut peer), Ok(Some(Ok(()))));
        assert_eq!(commands[0].cookie, 0);
        commands[0] = DmaTransfer {
            cookie: 18,
            data: Some(Data {
                location: Location {
                    tier: Tier::Vram,
                    address: 0x200000,
                },
                bytes: 4096,
                device_writes: true,
            }),
            result: Some(Err(Error::Engine)),
        };
        assert_eq!(
            finish_visible(&mut commands, &mut peer),
            Ok(Some(Err(Error::Engine)))
        );
        assert_eq!(commands[0].cookie, 0);
    }
}
