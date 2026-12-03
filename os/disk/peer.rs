// SPDX-License-Identifier: MIT
//! The NVMe mapper borrows the GPU's one verified BAR Window. RAM and peer
//! VRAM use the x86 PCI DMA domain and explicit GPU coherence fences.
use super::DmaAddress;
use crate::{
    gpu::page_tables::bar::Window,
    memory::{Location, Tier},
    Error, Result,
};
/// Implementation uses the existing GPU owner to flush prior GPU
/// writes before peer reads, and make peer writes visible before GPU users.
/// It retains command/data leases on Busy/error and is idempotent for retry.
pub trait Visibility {
    fn before(&mut self, physical: u64, bytes: u32, device_writes: bool) -> Result<bool>;
    fn after(&mut self, physical: u64, bytes: u32, device_writes: bool) -> Result<bool>;
}
pub struct PeerDma<'a, C> {
    window: &'a Window,
    bar_bus: u64,
    coherence: C,
}
impl<'a, C: Visibility> PeerDma<'a, C> {
    /// # Safety
    /// `bar_bus` is this GPU BAR1 in the NVMe device's qualified DMA domain.
    /// Retain the peer route/IOMMU mapping through every transfer.
    pub unsafe fn bind(window: &'a Window, bar_bus: u64, coherence: C) -> Self {
        Self {
            window,
            bar_bus,
            coherence,
        }
    }
}
impl<C: Visibility> DmaAddress for PeerDma<'_, C> {
    fn bus(&self, location: Location, bytes: u64, _device_writes: bool) -> Result<u64> {
        match location.tier {
            Tier::Ram => Ok(location.address),
            Tier::Vram => self
                .window
                .bus(self.bar_bus, location.address, bytes)
                .map_err(|_| Error::Invalid),
            Tier::Disk => Err(Error::Invalid),
        }
    }
    fn max_bytes(&self, location: Location, bytes: u32) -> u32 {
        match location.tier {
            Tier::Ram => bytes,
            Tier::Vram => self.window.max_bytes(location.address, bytes as u64) as u32,
            Tier::Disk => 0,
        }
    }
    fn prepare(&mut self, location: Location, bytes: u32, device_writes: bool) -> Result<bool> {
        match location.tier {
            Tier::Ram => Ok(true),
            Tier::Vram => self
                .coherence
                .before(location.address, bytes, device_writes),
            Tier::Disk => Err(Error::Invalid),
        }
    }
    fn finish(&mut self, location: Location, bytes: u32, device_writes: bool) -> Result<bool> {
        match location.tier {
            Tier::Ram => Ok(true),
            Tier::Vram => self.coherence.after(location.address, bytes, device_writes),
            Tier::Disk => Err(Error::Invalid),
        }
    }
}

/// The one x86 NVMe DMA mapper, shared only to connect its GPU after bootstrap.
/// RAM keeps the platform's identity DMA domain before the BAR window is ready.
pub(crate) type Binding = alloc::rc::Rc<core::cell::RefCell<Option<
    PeerDma<'static, crate::gpu::device::PeerVisibility<'static>>,
>>>;
impl DmaAddress for Binding {
    fn bus(&self, location: Location, bytes: u64, writes: bool) -> Result<u64> {
        match self.borrow().as_ref() {
            Some(peer) => peer.bus(location, bytes, writes),
            None if location.tier == Tier::Ram => Ok(location.address),
            None => Err(Error::Invalid),
        }
    }
    fn max_bytes(&self, location: Location, bytes: u32) -> u32 {
        match self.borrow().as_ref() {
            Some(peer) => peer.max_bytes(location, bytes),
            None if location.tier == Tier::Ram => bytes,
            None => 0,
        }
    }
    fn prepare(&mut self, location: Location, bytes: u32, writes: bool) -> Result<bool> {
        match self.borrow_mut().as_mut() {
            Some(peer) => peer.prepare(location, bytes, writes),
            None => Ok(location.tier == Tier::Ram),
        }
    }
    fn finish(&mut self, location: Location, bytes: u32, writes: bool) -> Result<bool> {
        match self.borrow_mut().as_mut() {
            Some(peer) => peer.finish(location, bytes, writes),
            None => Ok(location.tier == Tier::Ram),
        }
    }
}
