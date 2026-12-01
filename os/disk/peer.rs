// SPDX-License-Identifier: MIT
//! The NVMe mapper borrows the GPU's one verified BAR Window. RAM and peer
//! VRAM keep independent address domains and explicit GPU coherence fences.
use super::DmaAddress;
use crate::{
    gpu::page_tables::bar::Window,
    memory::{Location, Tier},
    Error, Result,
};
/// Implementation uses the existing GPU owner/channel to flush prior GPU
/// writes before peer reads, and make peer writes visible before GPU users.
/// It retains command/data leases on Busy/error and is idempotent for retry.
pub trait Visibility {
    fn before(&mut self, physical: u64, bytes: u32, device_writes: bool) -> Result<bool>;
    fn after(&mut self, physical: u64, bytes: u32, device_writes: bool) -> Result<bool>;
}
pub struct PeerDma<'a, R, C> {
    window: &'a Window,
    nvme: u32,
    ram: R,
    coherence: C,
}
impl<'a, R: DmaAddress, C: Visibility> PeerDma<'a, R, C> {
    pub fn bind(
        window: &'a Window,
        nvme: u32,
        ram: R,
        coherence: C,
    ) -> core::result::Result<Self, (Error, R, C)> {
        if window.nvme() != nvme {
            return Err((Error::Invalid, ram, coherence));
        }
        Ok(Self {
            window,
            nvme,
            ram,
            coherence,
        })
    }
    pub fn into_parts(self) -> (R, C) {
        (self.ram, self.coherence)
    }
}
impl<R: DmaAddress, C: Visibility> DmaAddress for PeerDma<'_, R, C> {
    fn bus(&self, location: Location, bytes: u64, device_writes: bool) -> Result<u64> {
        match location.tier {
            Tier::Ram => self.ram.bus(location, bytes, device_writes),
            Tier::Vram => self
                .window
                .bus(self.nvme, location.address, bytes)
                .map_err(|_| Error::Invalid),
            Tier::Disk => Err(Error::Invalid),
        }
    }
    fn prepare(&mut self, location: Location, bytes: u32, device_writes: bool) -> Result<bool> {
        self.bus(location, bytes as u64, device_writes)?;
        match location.tier {
            Tier::Ram => self.ram.prepare(location, bytes, device_writes),
            Tier::Vram => self
                .coherence
                .before(location.address, bytes, device_writes),
            Tier::Disk => Err(Error::Invalid),
        }
    }
    fn finish(&mut self, location: Location, bytes: u32, device_writes: bool) -> Result<bool> {
        self.bus(location, bytes as u64, device_writes)?;
        match location.tier {
            Tier::Ram => self.ram.finish(location, bytes, device_writes),
            Tier::Vram => self.coherence.after(location.address, bytes, device_writes),
            Tier::Disk => Err(Error::Invalid),
        }
    }
}
