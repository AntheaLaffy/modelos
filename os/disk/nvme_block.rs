// SPDX-License-Identifier: MIT
//! NVMe stays on the same BlockQueue -> DiskDevice -> Step -> ObjectMove path.
//! Typed DMA mapping and GPU cache visibility precede Memory publication.
use super::{
    nvme::{self, Controller, ControllerRegisters, Namespace, PrpLists, Submitted},
    BlockQueue, PeerDma,
};
use crate::{
    memory::Location,
    step::Posted,
    Error, Result,
};
/// Caller-charged command metadata, separate from the NVMe wire CID and PRPs.
/// Retained until both device DMA and any peer GPU visibility fence complete.
pub struct DmaTransfer {
    data: Option<(Location, u32)>,
    result: Option<Result<()>>,
}
impl DmaTransfer {
    pub const fn empty() -> Self {
        Self {
            data: None,
            result: None,
        }
    }
}
pub struct NvmeBlockQueue<'a, R: ControllerRegisters> {
    controller: Controller<'a, R>,
    namespace: Namespace,
    prps: PrpLists,
    pub(crate) address: PeerDma<'a>,
    commands: &'a mut [DmaTransfer],
}
impl From<nvme::Error> for Error {
    fn from(error: nvme::Error) -> Self {
        match error {
            nvme::Error::Invalid => Self::Invalid,
            nvme::Error::Capacity => Self::Capacity,
            nvme::Error::Uncertain | nvme::Error::Io(_) => Self::Engine,
        }
    }
}
impl<'a, R: ControllerRegisters> NvmeBlockQueue<'a, R> {
    pub fn new(
        controller: Controller<'a, R>,
        namespace: Namespace,
        prps: PrpLists,
        address: PeerDma<'a>,
        commands: &'a mut [DmaTransfer],
    ) -> Self {
        Self {
            controller,
            namespace,
            prps,
            address,
            commands,
        }
    }
    /// A completed command is released only once its GPU visibility fence holds.
    fn visibility(&mut self) -> Result<Option<Result<()>>> {
        for record in self.commands.iter_mut().filter(|c| c.result.is_some()) {
            let (location, bytes) = record.data.unwrap();
            if !self.address.visibility(location, bytes, true, false)? { continue; }
            let result = record.result.take().unwrap();
            *record = DmaTransfer::empty();
            return Ok(Some(result));
        }
        Ok(None)
    }
}
impl<R: ControllerRegisters> BlockQueue for NvmeBlockQueue<'_, R> {
    // The SQ retains one empty entry to distinguish full from empty. The
    // corresponding PRP/command records were already admitted at construction.
    fn max_in_flight(&self) -> usize {
        self.controller.io_depth().saturating_sub(1)
    }
    fn max_bytes(&self, disk: u64, memory: Location, bytes: u32) -> u32 {
        let n = self.namespace.limit(disk, self.address.max_bytes(memory, bytes));
        if n == 0 {
            return 0;
        }
        let Ok(bus) = self.address.bus(memory, n as u64, true) else {
            return 0;
        };
        (self.prps.max_bytes(bus).min(n as u64) & !(self.namespace.alignment() - 1)) as u32
    }
    fn post(&mut self, disk: u64, memory: Location, bytes: u32) -> Result<Posted> {
        let Some(index) = self.commands.iter().position(|c| c.data.is_none()) else {
            return Ok(Posted::Busy);
        };
        let bus = self.address.bus(memory, bytes as u64, true)?;
        match self.address.visibility(memory, bytes, true, true) {
            Ok(false) => return Ok(Posted::Busy),
            Err(_) => return Err(Error::Engine),
            Ok(true) => {}
        }
        let namespace = self.namespace;
        let prps = &mut self.prps;
        let record = &mut self.commands[index];
        let (queue, registers) = self.controller.io()?;
        let result = queue
            .submit(registers, index as u64, |slot| {
                let command = namespace.command(disk, bytes, prps.prepare(slot, bus, bytes)?);
                *record = DmaTransfer {
                    data: Some((memory, bytes)),
                    result: None,
                };
                Ok(command)
            })?;
        match result {
            Submitted::Busy => Ok(Posted::Busy),
            Submitted::Accepted => Ok(Posted::Accepted),
        }
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        if let Some(done) = self.visibility()? {
            return Ok(Some(done));
        }
        let (queue, registers) = self.controller.io()?;
        let Some(done) = queue.poll(registers)? else {
            return Ok(None);
        };
        // Queue already matched the device CID to this retained command slot.
        let record = &mut self.commands[done.cookie as usize];
        record.result = Some(if done.succeeded() {
            Ok(())
        } else {
            Err(Error::Engine)
        });
        self.visibility()
    }
}

#[cfg(test)]
mod conversion_tests {
    use super::{nvme, Error};
    #[test]
    fn controller_failures_cross_as_their_class_and_a_status_is_an_engine_failure() {
        assert_eq!(Error::from(nvme::Error::Invalid), Error::Invalid);
        assert_eq!(Error::from(nvme::Error::Capacity), Error::Capacity);
        assert_eq!(Error::from(nvme::Error::Uncertain), Error::Engine);
        assert_eq!(Error::from(nvme::Error::Io(0x81)), Error::Engine);
        use crate::memory::{Location, Tier};
        let dma = crate::disk::PeerDma::new();
        assert_eq!(dma.bus(Location { tier: Tier::Ram, address: 4096 }, 4096, true), Ok(4096));
        for tier in [Tier::Vram, Tier::Disk] {
            assert_eq!(dma.bus(Location { tier, address: 4096 }, 4096, true), Err(Error::Invalid));
        }
    }
}
