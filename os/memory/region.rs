// SPDX-License-Identifier: MIT
//! Contiguous device bytes tied to the owner of their address space.
use super::{Error, Lease, Result};
use crate::{gpu::page_tables::Mapping, platform::objects::RamBuffer};

/// An allocation or a borrowed view of it. Address and length cannot be
/// supplied independently of the backing. Slicing borrows its owner and
/// leaves allocation and explicit DMA retirement with the original owner.
#[must_use]
pub struct MemoryRegion<B> {
    backing: B,
    address: u64,
    bytes: u64,
}

impl<B> MemoryRegion<B> {
    pub fn address(&self) -> u64 {
        self.address
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn address_at(&self, offset: u64, bytes: u64) -> Result<u64> {
        if offset > self.bytes || bytes == 0 || bytes > self.bytes - offset {
            return Err(Error::Invalid);
        }
        Ok(self.address + offset)
    }

    pub fn slice(&self, offset: u64, bytes: u64) -> Result<MemoryRegion<&B>> {
        Ok(MemoryRegion {
            address: self.address_at(offset, bytes)?,
            bytes,
            backing: &self.backing,
        })
    }
}

/// A writable projection keeps the exclusive borrow of the original charged
/// owner. Its backing can only be split by the bounded methods below.
pub struct RegionWrite<'a, B> {
    backing: &'a B,
    exclusive: core::marker::PhantomData<&'a mut B>,
}

impl MemoryRegion<CoherentRam> {
    pub fn slice_mut(
        &mut self,
        offset: u64,
        bytes: u64,
    ) -> Result<MemoryRegion<RegionWrite<'_, CoherentRam>>> {
        let address = self.address_at(offset, bytes)?;
        Ok(MemoryRegion {
            address,
            bytes,
            backing: RegionWrite {
                backing: &self.backing,
                exclusive: core::marker::PhantomData,
            },
        })
    }

    /// Borrow disjoint writable ranges of the same allocation; the full
    /// region cannot be borrowed again while either part is live.
    pub fn split_at_mut(
        &mut self,
        at: u64,
    ) -> Result<[MemoryRegion<RegionWrite<'_, CoherentRam>>; 2]> {
        if at == 0 || at >= self.bytes {
            return Err(Error::Invalid);
        }
        let part = |address, bytes| MemoryRegion {
            address,
            bytes,
            backing: RegionWrite {
                backing: &self.backing,
                exclusive: core::marker::PhantomData,
            },
        };
        Ok([
            part(self.address, at),
            part(self.address + at, self.bytes - at),
        ])
    }
}

impl MemoryRegion<&CoherentRam> {
    pub(crate) fn cpu(&self) -> *const u8 {
        let (cpu, base) = self.backing.alias();
        unsafe { cpu.add((self.address - base) as usize) }
    }
}

impl MemoryRegion<RegionWrite<'_, CoherentRam>> {
    pub(crate) fn lease_offset(&self) -> Result<(&Lease, u64)> {
        match self.backing.backing {
            CoherentRam::Allocated(owner) => {
                Ok((owner.lease()?, self.address - owner.physical().address))
            }
            #[cfg(test)]
            CoherentRam::Fixture { .. } => Err(Error::Invalid),
        }
    }

    /// The CPU alias of the exact writable projection.
    pub(crate) fn cpu_mut(&mut self) -> *mut u8 {
        let (cpu, base) = self.backing.backing.alias();
        // Both addresses are within the original directly mapped extent.
        unsafe { cpu.add((self.address - base) as usize) }
    }
}

impl<'a> MemoryRegion<&'a Mapping> {
    /// A contiguous GPU VA window of this live MMU-fenced Mapping. This
    /// borrows the Mapping and cannot create a second writable DMA owner.
    pub fn mapped(mapping: &'a Mapping, offset: u64, bytes: u64) -> Result<Self> {
        let mut region = Self {
            backing: mapping,
            address: mapping.virtual_address(),
            bytes: mapping.bytes(),
        };
        region.address = region.address_at(offset, bytes)?;
        region.bytes = bytes;
        Ok(region)
    }

    pub fn mapping(&self) -> &'a Mapping {
        self.backing
    }
}

/// Fresh coherent RAM from the original Object allocator. The device keeps
/// the allocation pin by keeping its region, even after an uncertain result.
pub enum CoherentRam {
    Allocated(RamBuffer),
    #[cfg(test)]
    Fixture {
        cpu: *mut u8,
        address: u64,
    },
}

impl MemoryRegion<CoherentRam> {
    /// # Safety
    /// Run on the original allocator owner core after direct-map setup.
    pub unsafe fn allocate_ram(kind: u32, bytes: u64, alignment: u64) -> Result<Self> {
        let len = usize::try_from(bytes).map_err(|_| Error::Invalid)?;
        if len > isize::MAX as usize {
            return Err(Error::Invalid);
        }
        let owner = RamBuffer::allocate(kind, bytes, alignment)?;
        core::ptr::write_bytes(owner.pointer(), 0, len);
        let mut region = Self::from_ram(owner);
        region.bytes = bytes;
        Ok(region)
    }

    /// Transfer an existing allocator RAM owner into a region.
    /// # Safety
    /// This is the live direct-map owner of these bytes. No separately pinned
    /// CPU or device accessor can write or outlive its hardware reservation.
    pub unsafe fn from_ram(owner: RamBuffer) -> Self {
        let range = owner.physical();
        Self {
            address: range.address,
            bytes: range.bytes,
            backing: CoherentRam::Allocated(owner),
        }
    }

    /// Allocated Object identity for MMU and byte accounting, not a new pin.
    pub(crate) fn object(&self) -> Option<super::ObjectId> {
        match &self.backing {
            CoherentRam::Allocated(owner) => Some(owner.object()),
            #[cfg(test)]
            CoherentRam::Fixture { .. } => None,
        }
    }

    /// Retire an optional owner in place, preserving it on a real refusal.
    /// # Safety
    /// As retire(); the caller retains this slot until completion or reset.
    pub(crate) unsafe fn retire_slot(slot: &mut Option<Self>) -> Result<()> {
        if let Some(owner) = slot.take() {
            if let Err((error, owner)) = owner.retire() {
                *slot = Some(owner);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Device registers use address(); CPU setup uses the actual direct alias.
    pub(crate) fn cpu(&self) -> *mut u8 {
        self.backing.alias().0
    }

    /// # Safety
    /// Every accepted hardware user has completed or been stopped by reset.
    pub unsafe fn retire(self) -> core::result::Result<(), (Error, Self)> {
        let Self {
            backing,
            address,
            bytes,
        } = self;
        match backing {
            CoherentRam::Allocated(owner) => owner.retire().map_err(|(error, owner)| {
                (
                    error,
                    Self {
                        address,
                        bytes,
                        backing: CoherentRam::Allocated(owner),
                    },
                )
            }),
            #[cfg(test)]
            CoherentRam::Fixture { .. } => Ok(()),
        }
    }

    #[cfg(test)]
    pub(crate) unsafe fn fixture<T>(cpu: *mut T, address: u64, entries: usize) -> Self {
        Self {
            address,
            bytes: core::mem::size_of::<T>() as u64 * entries as u64,
            backing: CoherentRam::Fixture {
                cpu: cpu.cast(),
                address,
            },
        }
    }
}

impl CoherentRam {
    fn alias(&self) -> (*mut u8, u64) {
        match self {
            Self::Allocated(owner) => (owner.pointer(), owner.physical().address),
            #[cfg(test)]
            Self::Fixture { cpu, address } => (*cpu, *address),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitting_one_allocation_produces_disjoint_cpu_and_device_views() {
        let mut bytes = [0u8; 32];
        let mut region = unsafe { MemoryRegion::fixture(bytes.as_mut_ptr(), 0x4000, bytes.len()) };
        assert!(region.slice(31, 2).is_err());
        assert!(region.split_at_mut(32).is_err());
        let [mut first, mut second] = region.split_at_mut(13).unwrap();
        assert_eq!((first.address(), first.bytes()), (0x4000, 13));
        assert_eq!((second.address(), second.bytes()), (0x400d, 19));
        unsafe {
            first.cpu_mut().add(12).write(1);
            second.cpu_mut().write(2);
        }
        assert_eq!(&bytes[12..14], &[1, 2]);
    }
}
