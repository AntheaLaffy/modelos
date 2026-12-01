// SPDX-License-Identifier: MIT
//! Contiguous device bytes tied to the owner of their address space.
use super::{Error, Lease, Object, ObjectId, Range, Result, Tier};
use crate::{gpu::page_tables::Mapping, platform::objects};

/// An allocation or a borrowed view of it. Address and length cannot be
/// supplied independently of the backing. Slicing borrows its owner and
/// leaves allocation and explicit DMA retirement with the original owner.
#[must_use]
pub struct MemoryRegion<B> {
    pub(super) backing: B,
    pub(super) object: Option<ObjectId>,
    pub(super) offset: u64,
    pub(super) address: u64,
    pub(super) bytes: u64,
}

impl<B> MemoryRegion<B> {
    pub fn address(&self) -> u64 {
        self.address
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn slice(&self, offset: u64, bytes: u64) -> Result<MemoryRegion<&B>> {
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return Err(Error::Invalid);
        }
        Ok(MemoryRegion {
            address: self.address + offset,
            bytes,
            backing: &self.backing,
            object: self.object,
            offset: self.offset + offset,
        })
    }
}

/// A writable projection keeps the exclusive borrow of the original charged
/// owner. The owner constructs all byte ranges before posting DMA.
pub struct RegionWrite<'a, B> {
    backing: &'a B,
    exclusive: core::marker::PhantomData<&'a mut B>,
}

impl<B> MemoryRegion<B> {
    pub fn slice_mut(
        &mut self,
        offset: u64,
        bytes: u64,
    ) -> Result<MemoryRegion<RegionWrite<'_, B>>> {
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return Err(Error::Invalid);
        }
        let address = self.address + offset;
        Ok(MemoryRegion {
            address,
            bytes,
            object: self.object,
            offset: self.offset + offset,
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
    ) -> Result<[MemoryRegion<RegionWrite<'_, B>>; 2]> {
        if at == 0 || at >= self.bytes {
            return Err(Error::Invalid);
        }
        let part = |address, bytes| MemoryRegion {
            address,
            bytes,
            object: self.object,
            offset: self.offset + address - self.address,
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
        self.backing.cpu_at(self.address)
    }
}

impl MemoryRegion<RegionWrite<'_, CoherentRam>> {
    /// The CPU alias of the exact writable projection.
    pub(crate) fn cpu_mut(&mut self) -> *mut u8 {
        self.backing.backing.cpu_at(self.address)
    }
}

impl<'a> MemoryRegion<&'a Mapping> {
    /// A contiguous GPU VA window of this live MMU-fenced Mapping. This
    /// borrows the Mapping and cannot create a second writable DMA owner.
    pub fn mapped(mapping: &'a Mapping, offset: u64, bytes: u64) -> Result<Self> {
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > mapping.bytes()) {
            return Err(Error::Invalid);
        }
        Ok(Self {
            backing: mapping,
            object: Some(mapping.object()),
            offset: mapping.object_offset() + offset,
            address: mapping.virtual_address() + offset,
            bytes,
        })
    }

    pub fn mapping(&self) -> &'a Mapping {
        self.backing
    }
}

/// Coherent RAM retains its original allocator pin and CPU direct-map alias.
pub enum CoherentRam {
    Allocated {
        lease: Option<Lease>,
    },
    #[cfg(test)]
    Fixture { cpu: *mut u8, address: u64 },
}

impl MemoryRegion<CoherentRam> {
    /// Allocate RAM without touching its contents.
    /// # Safety
    /// Original allocator owner core after direct-map setup. Do not expose
    /// bytes to readers until initialized, or retire while a device owns them.
    pub unsafe fn allocate(kind: u32, bytes: u64, alignment: u64) -> Result<Self> {
        let id = objects::ram_alloc(kind, bytes, alignment)?;
        match Self::from_object(id, bytes) {
            Ok(region) => Ok(region),
            Err(error) => {
                objects::object_free(id)?;
                Err(error)
            }
        }
    }

    /// Allocate and zero the exact device-visible range on the owner core.
    /// # Safety
    /// As for allocate.
    pub unsafe fn allocate_ram(kind: u32, bytes: u64, alignment: u64) -> Result<Self> {
        let len = usize::try_from(bytes).map_err(|_| Error::Invalid)?;
        if len > isize::MAX as usize {
            return Err(Error::Invalid);
        }
        let mut region = Self::allocate(kind, bytes, alignment)?;
        core::ptr::write_bytes(region.pointer(), 0, len);
        region.bytes = bytes;
        Ok(region)
    }

    /// Pin an existing RAM allocation and retain its real CPU mapping.
    /// # Safety
    /// As for allocate. The original owner has handed off CPU/DMA access.
    pub unsafe fn from_object(id: ObjectId, need: u64) -> Result<Self> {
        objects::with_memory(|memory| {
            let object = memory.get(id)?;
            if need == 0 || need > object.bytes || !Self::ram(object) {
                return Err(Error::Invalid);
            }
            Ok(Self::pinned(object, memory.pin(id)?))
        })
    }

    /// Restore a refused relocation's original pin, without repinning.
    /// # Safety
    /// As for from_object.
    pub unsafe fn from_lease(lease: Lease) -> core::result::Result<Self, (Error, Lease)> {
        match objects::with_memory(|memory| memory.pinned(&lease)) {
            Ok(object) if Self::ram(object) => Ok(Self::pinned(object, lease)),
            Ok(_) => Err((Error::Invalid, lease)),
            Err(error) => Err((error, lease)),
        }
    }

    fn ram(object: Object) -> bool {
        object.location.tier == Tier::Ram
            && objects::ram_extent_valid(object.location.address, object.bytes)
    }

    fn pinned(object: Object, lease: Lease) -> Self {
        let base = object.location.address;
        Self {
            object: Some(object.id),
            offset: 0,
            backing: CoherentRam::Allocated { lease: Some(lease) },
            address: base,
            bytes: object.bytes,
        }
    }

    /// Transfer the pin to the original relocation transaction.
    /// # Safety
    /// All CPU, GPU and DMA users of the old region have drained.
    pub unsafe fn into_lease(mut self) -> core::result::Result<Lease, (Error, Self)> {
        match &mut self.backing {
            CoherentRam::Allocated { lease, .. } => lease.take().ok_or((Error::Stale, self)),
            #[cfg(test)]
            CoherentRam::Fixture { .. } => Err((Error::Invalid, self)),
        }
    }

    pub fn object(&self) -> ObjectId {
        self.object.unwrap()
    }

    /// Borrow the original pin retained by this allocation.
    pub(crate) fn lease(&self) -> Result<&Lease> {
        match &self.backing {
            CoherentRam::Allocated { lease, .. } => lease.as_ref().ok_or(Error::Stale),
            #[cfg(test)]
            CoherentRam::Fixture { .. } => Err(Error::Invalid),
        }
    }

    pub fn physical(&self) -> Range {
        Range {
            address: self.address,
            bytes: self.bytes,
        }
    }

    pub fn pointer(&self) -> *mut u8 {
        self.backing.cpu_at(self.address)
    }

    /// Return the original allocation after all accepted readers drain.
    /// # Safety
    /// Every accepted hardware user has completed or been stopped by reset.
    pub unsafe fn retire(mut self) -> core::result::Result<(), (Error, Self)> {
        match &mut self.backing {
            CoherentRam::Allocated { lease } => {
                if let Some(pin) = lease.take() {
                    if let Err((error, pin)) = objects::with_memory(|m| m.try_unpin(pin)) {
                        *lease = Some(pin);
                        return Err((error, self));
                    }
                }
                objects::object_free(self.object.unwrap()).map_err(|error| (error, self))
            }
            #[cfg(test)]
            CoherentRam::Fixture { .. } => Ok(()),
        }
    }

    /// Preserve the same owner in its slot if retirement is refused.
    /// # Safety
    /// As for retire.
    pub unsafe fn retire_slot(slot: &mut Option<Self>) -> Result<()> {
        if let Some(owner) = slot.take() {
            if let Err((error, owner)) = owner.retire() {
                *slot = Some(owner);
                return Err(error);
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) unsafe fn fixture<T>(cpu: *mut T, address: u64, entries: usize) -> Self {
        Self {
            address,
            bytes: core::mem::size_of::<T>() as u64 * entries as u64,
            object: None,
            offset: 0,
            backing: CoherentRam::Fixture { cpu: cpu.cast(), address },
        }
    }
}

impl CoherentRam {
    fn cpu_at(&self, at: u64) -> *mut u8 {
        match self {
            Self::Allocated { lease: Some(_), .. } => (objects::map_base() + at) as *mut u8,
            Self::Allocated { lease: None, .. } => core::ptr::null_mut(),
            #[cfg(test)]
            Self::Fixture { cpu, address } => unsafe { cpu.add((at - address) as usize) },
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
        for (offset, length) in [(0, 0), (32, 1), (31, 2), (u64::MAX, 2)] {
            assert!(matches!(region.slice(offset, length), Err(Error::Invalid)));
            assert!(matches!(region.slice_mut(offset, length), Err(Error::Invalid)));
        }
        for at in [0, 32, 33, u64::MAX] {
            assert!(matches!(region.split_at_mut(at), Err(Error::Invalid)));
        }
        assert_eq!(region.slice(31, 1).unwrap().address(), 0x401f);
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
