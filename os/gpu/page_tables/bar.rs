// SPDX-License-Identifier: MIT
//! Full-VRAM BAR aperture using the same VER3 PageTables implementation.
//! No payload Object reserves all VRAM: device aperture PTEs are permanent
//! driver metadata, while each actual DMA retains its existing ObjectMove.
use super::*;
/// Actual GPU BAR1 resource, BAR1 PDB and peer route in the selected NVMe DMA
/// domain. CPU resource PA and a peer DMA bus address are not interchangeable.
/// This owner is not Copy and remains retained through device reset/drain.
pub struct Resource {
    gpu: u32,
    nvme: u32,
    bus: u64,
    bytes: u64,
    vram: u64,
    offset: u64,
    root: Location,
}
impl Resource {
    /// # Safety
    /// Exclusive actual BAR1/PDB ownership, GPU device generation retained,
    /// peer path/IOMMU/ACS routing qualified for this exact NVMe PCI function.
    /// `bus` is the NVMe-domain BAR DMA base, not a CPU pointer or guessed GPU
    /// PA. All old BAR users are stopped; the supplied PDB is the real BAR1 PDB
    /// in the same verified Blackwell VER3 57-bit walk format as PageTables.
    pub unsafe fn inherit(
        gpu: u32,
        nvme: u32,
        bus: u64,
        bytes: u64,
        vram: u64,
        offset: u64,
        root: Location,
    ) -> Result<Self, Error> {
        if bus == 0
            || bus.checked_add(bytes).is_none()
            || vram == 0
            || vram & (PAGE - 1) != 0
            || offset & (PAGE - 1) != 0
            || offset.checked_add(vram).is_none_or(|end| end > bytes)
            || root.address & (PAGE - 1) != 0
            || root.address >> 52 != 0
            || root.tier == Tier::Disk
            || vram > 1 << 48
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            gpu,
            nvme,
            bus,
            bytes,
            vram,
            offset,
            root,
        })
    }
}
#[must_use = "Retain the BAR resource and PTEs through their MMU/readback fence"]
pub struct PendingWindow<F> {
    resource: Resource,
    fence: Option<F>,
    granule: u64,
    checked: u64,
}
/// Every PTE for this full VRAM range has been read back after its MMU fence.
/// Keeping it live does not imply that the NVMe path or GPU caches are coherent.
pub struct Window {
    resource: Resource,
}
impl Window {
    pub fn gpu(&self) -> u32 {
        self.resource.gpu
    }
    pub fn nvme(&self) -> u32 {
        self.resource.nvme
    }
    pub fn vram_bytes(&self) -> u64 {
        self.resource.vram
    }
    pub fn bus(&self, nvme: u32, physical: u64, bytes: u64) -> Result<u64, Error> {
        if nvme != self.resource.nvme {
            return Err(Error::Stale);
        }
        if bytes == 0
            || physical
                .checked_add(bytes)
                .is_none_or(|end| end > self.resource.vram)
        {
            return Err(Error::Invalid);
        }
        let offset = self
            .resource
            .offset
            .checked_add(physical)
            .ok_or(Error::Invalid)?;
        if offset
            .checked_add(bytes)
            .is_none_or(|end| end > self.resource.bytes)
        {
            return Err(Error::Invalid);
        }
        self.resource.bus.checked_add(offset).ok_or(Error::Invalid)
    }
}
impl<const T: usize> PageTables<T> {
    /// Use only on the inherited BAR1 PDB, with no peer user active. The same
    /// map_backing owns table preparation, rollback and uncertain writes.
    pub fn map_bar<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        resource: Resource,
        _quiescent: &Quiescent,
    ) -> Result<PendingWindow<H::Fence>, (Error, Resource)> {
        if self.root != resource.root {
            return Err((Error::Stale, resource));
        }
        let granule = if resource.offset & (LARGE - 1) == 0 {
            LARGE
        } else {
            PAGE
        };
        match self.map_backing(
            memory,
            hw,
            Location {
                tier: Tier::Vram,
                address: 0,
            },
            resource.vram,
            resource.offset,
            granule,
        ) {
            Ok(fence) => Ok(PendingWindow {
                resource,
                fence,
                granule,
                checked: 0,
            }),
            Err(error) => Err((error, resource)),
        }
    }
}
impl<F> PendingWindow<F> {
    /// Bounded polling: one MMU check and at most one 512-word leaf readback.
    /// No NVMe DMA address escapes until ALL admitted VRAM PTEs match.
    pub fn finish<const O: usize, const R: usize, const T: usize, H: Hardware<Fence = F>>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Window, (Error, Self)> {
        let result = (|| {
            if self.resource.root != tables.root {
                return Err(Error::Stale);
            }
            tables.check(self.resource.offset, self.resource.vram)?;
            if self.fence.is_none() {
                self.fence = Some(hw.invalidate(self.resource.root)?);
            }
            if !hw.completed(self.fence.as_ref().unwrap())? {
                return Err(Error::Busy);
            }
            if self.checked < self.resource.vram {
                let body = if self.granule == LARGE {
                    self.resource.vram & !(LARGE - 1)
                } else {
                    0
                };
                let (leaf, end) = if self.checked < body {
                    (LARGE, body)
                } else {
                    (PAGE, self.resource.vram)
                };
                let va = self.resource.offset + self.checked;
                let count = leaf_count(va, end - self.checked, leaf);
                let stride = leaf_stride(leaf);
                let slot = tables
                    .slot(memory, hw, va, false, leaf)?
                    .ok_or(Error::Uncertain)?;
                let mut words = [0u64; 512];
                hw.read_entries(slot, &mut words[..count * stride])?;
                for i in 0..count {
                    let expected = pte(at(Tier::Vram, self.checked + i as u64 * leaf));
                    if words[i * stride] != expected || stride == 2 && words[i * stride + 1] != 0 {
                        return Err(Error::Uncertain);
                    }
                }
                self.checked += count as u64 * leaf;
                if self.checked < self.resource.vram {
                    return Err(Error::Busy);
                }
            }
            Ok(())
        })();
        match result {
            Ok(()) => Ok(Window {
                resource: self.resource,
            }),
            Err(error) => {
                if !matches!(error, Error::Busy | Error::Stale) {
                    tables.uncertain = true;
                }
                Err((error, self))
            }
        }
    }
}
