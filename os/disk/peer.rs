// SPDX-License-Identifier: MIT
//! The NVMe mapper borrows the GPU's one verified BAR Window. RAM and peer
//! VRAM use the x86 PCI DMA domain and explicit GPU coherence fences.
use super::DmaAddress;
use crate::{
    gpu::{
        bootstrap::{execution::Booted, ports::Mapped},
        page_tables::bar::Window,
    },
    memory::{Location, Tier},
    Error, Result,
};
pub struct PeerDma<'a> {
    window: &'a Window,
    bar_bus: u64,
    coherence: *mut Booted<'a, Mapped<'a>>,
}
impl<'a> PeerDma<'a> {
    /// # Safety
    /// `bar_bus` is this GPU BAR1 in the NVMe device's qualified DMA domain.
    /// Retain the peer route/IOMMU mapping and the original boxed GPU owner
    /// through every transfer. Only its serialized owner may advance fences.
    pub unsafe fn bind(window: &'a Window, bar_bus: u64, coherence: *mut Booted<'a, Mapped<'a>>) -> Self {
        Self {
            window,
            bar_bus,
            coherence,
        }
    }
    fn visibility(&mut self, location: Location, bytes: u32, writes: bool, before: bool) -> Result<bool> {
        match location.tier {
            Tier::Ram => Ok(true),
            Tier::Vram => unsafe { (*self.coherence).peer_fence((location.address, bytes, writes, before)) }
                .map_err(|_| Error::Engine),
            Tier::Disk => Err(Error::Invalid),
        }
    }
}
impl DmaAddress for PeerDma<'_> {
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
        self.visibility(location, bytes, device_writes, true)
    }
    fn finish(&mut self, location: Location, bytes: u32, device_writes: bool) -> Result<bool> {
        self.visibility(location, bytes, device_writes, false)
    }
}

/// The one x86 NVMe DMA mapper, shared only to connect its GPU after bootstrap.
/// RAM keeps the platform's identity DMA domain before the BAR window is ready.
pub(crate) type Binding = alloc::rc::Rc<core::cell::RefCell<Option<PeerDma<'static>>>>;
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
