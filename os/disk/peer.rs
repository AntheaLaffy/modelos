// SPDX-License-Identifier: MIT
//! The NVMe mapper borrows the GPU's one verified BAR Window. RAM and peer
//! VRAM use the x86 PCI DMA domain and explicit GPU coherence fences.
use crate::{
    gpu::{
        bootstrap::{execution::Booted, ports::Mapped},
        page_tables::bar::Window,
    },
    memory::{Location, Tier},
    Error, Result,
};
/// The boot queue and GPU owner share the optional qualified route directly.
/// Resolve pinned Object intervals in the actual DMA bus domain. Peer VRAM
/// prepare/finish retain GPU data/cache fences: an NVMe CQ alone does not
/// guarantee GPU L2 visibility. Hardware leases survive false/error results;
/// the caller retains the original Move.
pub struct PeerDma<'a>(alloc::rc::Rc<core::cell::RefCell<Option<(
    &'a Window, u64, *mut Booted<'a, Mapped<'a>>,
)>>>);
impl Clone for PeerDma<'_> {
    fn clone(&self) -> Self { Self(self.0.clone()) }
}
impl<'a> PeerDma<'a> {
    pub fn new() -> Self { Self(alloc::rc::Rc::new(core::cell::RefCell::new(None))) }
    /// # Safety
    /// `bar_bus` is this GPU BAR1 in the NVMe device's qualified DMA domain.
    /// Retain the peer route/IOMMU mapping and the original boxed GPU owner
    /// through every transfer. Only its serialized owner may advance fences.
    pub unsafe fn bind(&self, window: &'a Window, bar_bus: u64, coherence: *mut Booted<'a, Mapped<'a>>) {
        *self.0.borrow_mut() = Some((window, bar_bus, coherence));
    }
    fn visibility(&mut self, location: Location, bytes: u32, writes: bool, before: bool) -> Result<bool> {
        match (location.tier, self.0.borrow_mut().as_mut()) {
            (Tier::Ram, _) => Ok(true),
            (Tier::Vram, Some((_, _, owner))) => unsafe { (**owner).peer_fence((location.address, bytes, writes, before)) }
                .map_err(|_| Error::Engine),
            (_, None) => Ok(false),
            (Tier::Disk, _) => Err(Error::Invalid),
        }
    }
    pub fn bus(&self, location: Location, bytes: u64, _device_writes: bool) -> Result<u64> {
        match location.tier {
            Tier::Ram => Ok(location.address),
            Tier::Vram => {
                let route = self.0.borrow();
                let (window, bus, _) = route.as_ref().ok_or(Error::Invalid)?;
                window.bus(*bus, location.address, bytes).map_err(|_| Error::Invalid)
            }
            Tier::Disk => Err(Error::Invalid),
        }
    }
    pub fn max_bytes(&self, location: Location, bytes: u32) -> u32 {
        match location.tier {
            Tier::Ram => bytes,
            Tier::Vram => self.0.borrow().as_ref().map_or(0,
                |(window, _, _)| window.max_bytes(location.address, bytes as u64) as u32),
            Tier::Disk => 0,
        }
    }
    pub fn prepare(&mut self, location: Location, bytes: u32, device_writes: bool) -> Result<bool> {
        self.visibility(location, bytes, device_writes, true)
    }
    pub fn finish(&mut self, location: Location, bytes: u32, device_writes: bool) -> Result<bool> {
        self.visibility(location, bytes, device_writes, false)
    }
}
