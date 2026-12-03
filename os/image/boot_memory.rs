// SPDX-License-Identifier: MIT
//! Image activation owns original system-disk RAM placements in the SAME
//! ObjectMemory table. This binding layer is outside the allocator.
//! The catalogue supplies extents; the existing allocator reserves them and
//! original non-Copy pins retain them. No payload bytes or Ready are produced.
use crate::image::{BootCatalogue, BootRamDescriptor as RamDescriptor};
use crate::memory::{Error, Kind, Lease, Object, ObjectId, ObjectMemory, Result, Tier};
/// Caller-charged dynamic bookkeeping for one original RAM descriptor.
/// A slot never owns a second allocator, mapping or copied source payload.
pub struct Slot {
    descriptor: Option<RamDescriptor>,
    object: Option<ObjectId>,
    lease: Option<Lease>,
}
impl Slot {
    /// Unoccupied metadata. Initial storage must contain only these slots.
    pub const FREE: Self = Self {
        descriptor: None,
        object: None,
        lease: None,
    };
}
fn kind(value: u32) -> Result<Kind> {
    [Kind::Tensor, Kind::KvBlock, Kind::Expert, Kind::Gradient, Kind::Program]
        .get(value as usize).copied().ok_or(Error::Invalid)
}
/// Retained original RAM imports, including any partial admission failure.
/// Leases borrow this owner before consumers form CPU aliases/submit DMA. Scope
/// metadata/header storage must remain charged and pinned through all consumers.
#[must_use = "Retain imported RAM until every reader drained, then retire on the same table"]
pub struct Scope<'image, 'storage> {
    catalogue: BootCatalogue<'image>,
    slots: &'storage mut [Slot],
    imported: usize,
}
impl<'image, 'storage> Scope<'image, 'storage> {
    /// Admit catalogue geometry/kinds and storage BEFORE changing the table.
    /// Each import/pin then uses only the existing ObjectMemory mechanism.
    /// A failure returns the exact partial owner for explicit rollback; it may
    /// not silently drop pins or claim that earlier imports did not happen.
    pub fn import<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>,
        catalogue: BootCatalogue<'image>,
        slots: &'storage mut [Slot],
    ) -> core::result::Result<Self, (Error, Self)> {
        let mut scope = Self {
            catalogue,
            slots,
            imported: 0,
        };
        let result = (|| {
            let count = scope.catalogue.ram_count().map_err(|_| Error::Invalid)?;
            if count == 0 {
                return Err(Error::Invalid);
            }
            for i in 0..count { kind(scope.catalogue.ram(i).map_err(|_| Error::Invalid)?.kind)?; }
            for i in 0..count {
                let descriptor = scope.catalogue.ram(i).map_err(|_| Error::Invalid)?;
                let object = memory.import(kind(descriptor.kind)?, Tier::Ram, descriptor.range)?;
                let slot = &mut scope.slots[i];
                slot.descriptor = Some(descriptor);
                slot.object = Some(object);
                scope.imported += 1;
                slot.lease = Some(memory.pin(object)?);
            }
            Ok(())
        })();
        match result {
            Ok(()) => Ok(scope),
            Err(e) => Err((e, scope)),
        }
    }
    /// Original immutable catalogue; CRC parsing still proves no payload load.
    pub fn catalogue(&self) -> &BootCatalogue<'image> {
        &self.catalogue
    }
    /// Number of successfully imported retained Objects, including a partial
    /// owner returned after failure. External model disks are excluded.
    pub fn len(&self) -> usize {
        self.imported
    }
    /// No import was accepted; this is never a bootstrap completion fallback.
    pub fn is_empty(&self) -> bool {
        self.imported == 0
    }
    /// Original descriptor, without inferring a model or canonical bank.
    pub fn descriptor(&self, index: usize) -> Result<RamDescriptor> {
        self.slots
            .get(index)
            .and_then(|s| s.descriptor)
            .ok_or(Error::Invalid)
    }
    /// Same current Object version and placement, not an address-derived id.
    pub fn object<const O: usize, const R: usize>(
        &self,
        memory: &ObjectMemory<O, R>,
        index: usize,
    ) -> Result<Object> {
        self.descriptor(index)?;
        memory.get(self.slots[index].object.ok_or(Error::Missing)?)
    }
    /// Borrow the SAME non-Copy original pin. A CPU/GPU reader carrying this
    /// borrow prevents moving Scope into retire until the reader is released.
    pub fn lease(&self, index: usize) -> Result<&Lease> {
        self.slots
            .get(index)
            .and_then(|s| s.lease.as_ref())
            .ok_or(Error::Missing)
    }
    /// Return original reservations only after all borrowed readers drained.
    /// The same table also refuses free when another real lease/mapping/Move
    /// still retains a region. Failure returns this exact remaining owner.
    pub fn retire<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> core::result::Result<&'storage mut [Slot], (Error, Self)> {
        while self.imported != 0 {
            let i = self.imported - 1;
            let slot = &mut self.slots[i];
            if let Some(lease) = slot.lease.take() {
                if let Err((e, lease)) = memory.try_unpin(lease) {
                    slot.lease = Some(lease);
                    return Err((e, self));
                }
            }
            if let Some(object) = slot.object {
                if let Err(e) = memory.free(object) {
                    return Err((e, self));
                }
            }
            *slot = Slot::FREE;
            self.imported -= 1;
        }
        Ok(self.slots)
    }
}

mod loads;
/// Retained initialization Move and its exact whole-Step fence observation.
pub use loads::{FencedLoad, Load, Verification, VerifiedPayload};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{image::checksum::Crc32, resources::Range};

    const DISK: u64 = 1 << 20;

    fn put(raw: &mut [u8], at: usize, bytes: &[u8]) {
        raw[at..at + bytes.len()].copy_from_slice(bytes);
    }

    /// A sealed one-sector catalogue with one native model on external device 1
    /// and the given arenas as (address, bytes, kind).
    fn catalogue(arenas: &[(u64, u64, u32)]) -> std::vec::Vec<u8> {
        let mut raw = std::vec![0u8; 512];
        put(&mut raw, 0, b"MOSGPU01");
        put(&mut raw, 8, &5u32.to_le_bytes());
        put(&mut raw, 16, &1u32.to_le_bytes());
        put(&mut raw, 20, &(arenas.len() as u32).to_le_bytes());
        put(&mut raw, 24, &512u32.to_le_bytes());
        put(&mut raw, 28, &40u32.to_le_bytes());
        put(&mut raw, 32, &6u32.to_le_bytes());
        put(&mut raw, 36, &1u32.to_le_bytes());
        put(&mut raw, 48, &4096u64.to_le_bytes());
        for (i, &(address, bytes, kind)) in arenas.iter().enumerate() {
            let at = 72 + i * 24;
            put(&mut raw, at, &address.to_le_bytes());
            put(&mut raw, at + 8, &bytes.to_le_bytes());
            put(&mut raw, at + 16, &kind.to_le_bytes());
        }
        let mut crc = Crc32::new();
        crc.update(&raw[..12]);
        crc.update(&[0; 4]);
        crc.update(&raw[16..]);
        put(&mut raw, 12, &crc.value().to_le_bytes());
        raw
    }

    fn memory(ranges: &[(u64, u64)]) -> ObjectMemory<8, 16> {
        let mut memory = ObjectMemory::new(7);
        for &(address, bytes) in ranges {
            memory.add_range(Tier::Ram, Range { address, bytes }).unwrap();
        }
        memory
    }

    #[test]
    fn imported_arenas_are_pinned_objects_at_their_declared_placement() {
        let raw = catalogue(&[(0x1000, 0x1000, 1), (0x4000, 0x800, 4)]);
        let mut memory = memory(&[(0x1000, 0x1000), (0x4000, 0x1000)]);
        let mut slots = [Slot::FREE, Slot::FREE];
        let catalogue = BootCatalogue::parse(&raw, DISK).unwrap();
        let Ok(scope) = Scope::import(&mut memory, catalogue, &mut slots) else {
            panic!("both arenas are inside the pool");
        };
        assert!(!scope.is_empty());
        assert_eq!(scope.len(), 2);
        let object = scope.object(&memory, 1).unwrap();
        assert_eq!((object.kind, object.bytes), (Kind::Program, 0x800));
        assert_eq!(object.location.tier, Tier::Ram);
        assert_eq!(object.location.address, 0x4000);
        assert_eq!(scope.descriptor(0).unwrap().kind, 1);
        assert_eq!(memory.get(scope.lease(0).unwrap().object()).unwrap().kind, Kind::KvBlock);
        assert_eq!(scope.descriptor(2), Err(Error::Invalid));
        assert!(scope.lease(2).is_err());
    }

    #[test]
    fn retire_frees_every_reservation_and_returns_the_slots() {
        let raw = catalogue(&[(0x1000, 0x1000, 0), (0x2000, 0x1000, 2)]);
        let mut memory = memory(&[(0x1000, 0x2000)]);
        let mut slots = [Slot::FREE, Slot::FREE];
        let catalogue = BootCatalogue::parse(&raw, DISK).unwrap();
        let Ok(scope) = Scope::import(&mut memory, catalogue, &mut slots) else {
            panic!("both arenas are inside the pool");
        };
        let ids: std::vec::Vec<_> = memory.objects().map(|o| o.id).collect();
        assert_eq!(ids.len(), 2);
        let Ok(slots) = scope.retire(&mut memory) else {
            panic!("nothing else retains the arenas");
        };
        assert!(slots.iter().all(|s| s.descriptor.is_none() && s.object.is_none() && s.lease.is_none()));
        assert_eq!(memory.objects().count(), 0);
        // The reservation is gone: the same extents import again.
        let catalogue = BootCatalogue::parse(&raw, DISK).unwrap();
        assert!(Scope::import(&mut memory, catalogue, slots).is_ok());
    }

    #[test]
    fn a_partial_import_returns_the_owner_that_can_roll_it_back() {
        // The second arena is outside the pool, so only the first is imported.
        let raw = catalogue(&[(0x1000, 0x1000, 0), (0x9000, 0x1000, 0)]);
        let mut memory = memory(&[(0x1000, 0x1000)]);
        let mut slots = [Slot::FREE, Slot::FREE];
        let catalogue = BootCatalogue::parse(&raw, DISK).unwrap();
        let (_, scope) = Scope::import(&mut memory, catalogue, &mut slots).err().unwrap();
        assert_eq!(scope.len(), 1);
        assert_eq!(memory.objects().count(), 1);
        let Ok(slots) = scope.retire(&mut memory) else {
            panic!("the one pin is released by retire");
        };
        assert!(slots.iter().all(|s| s.descriptor.is_none() && s.object.is_none() && s.lease.is_none()));
        assert_eq!(memory.objects().count(), 0);
    }

    #[test]
    fn payload_count_excludes_arenas() {
        let raw = catalogue(&[(0x1000, 0x1000, 0), (0x2000, 0x1000, 2)]);
        let mut memory = memory(&[(0x1000, 0x2000)]);
        let mut slots = [Slot::FREE, Slot::FREE];
        let parsed = BootCatalogue::parse(&raw, DISK).unwrap();
        let Ok(scope) = Scope::import(&mut memory, parsed, &mut slots) else {
            panic!("both arenas are inside the pool");
        };
        // Two arenas and no system payload segments.
        assert_eq!(scope.payload_count(), Ok(0));
    }

    /// A sealed one-sector catalogue holding one internal payload segment.
    fn payload_catalogue(physical: u64, bytes: u64, sector: u64) -> std::vec::Vec<u8> {
        let mut raw = std::vec![0u8; 512];
        put(&mut raw, 0, b"MOSGPU01");
        put(&mut raw, 8, &5u32.to_le_bytes());
        put(&mut raw, 16, &1u32.to_le_bytes());
        put(&mut raw, 24, &512u32.to_le_bytes());
        put(&mut raw, 28, &40u32.to_le_bytes());
        put(&mut raw, 32, &1u32.to_le_bytes());
        put(&mut raw, 40, &physical.to_le_bytes());
        put(&mut raw, 48, &bytes.to_le_bytes());
        put(&mut raw, 56, &sector.to_le_bytes());
        put(&mut raw, 64, &0xdead_beefu32.to_le_bytes());
        let mut crc = Crc32::new();
        crc.update(&raw[..12]);
        crc.update(&[0; 4]);
        crc.update(&raw[16..]);
        put(&mut raw, 12, &crc.value().to_le_bytes());
        raw
    }

    #[test]
    fn a_payload_load_copies_its_sector_padded_extent_from_the_disk_to_its_ram_object() {
        let raw = payload_catalogue(0x2000, 600, 8);
        let mut memory = memory(&[(0x2000, 0x1000)]);
        let disk = Range { address: 0x10_0000, bytes: DISK };
        memory.add_range(Tier::Disk, disk).unwrap();
        let disk = memory.import(Kind::Tensor, Tier::Disk, disk).unwrap();
        let source = memory.pin(disk).unwrap();
        let mut slots = [Slot::FREE];
        let catalogue = BootCatalogue::parse(&raw, DISK).unwrap();
        let Ok(scope) = Scope::import(&mut memory, catalogue, &mut slots) else {
            panic!("the payload extent is inside the pool");
        };
        assert_eq!(scope.payload_count(), Ok(1));
        // SAFETY: the test posts nothing; the Move is only inspected.
        let load = unsafe { scope.payload(&memory, &source, 0) }.unwrap();
        assert_eq!(load.segment().sector, 8);
        assert_eq!(load.segment().bytes, 600);
        assert_eq!(load.objects(), (source.object(), scope.lease(0).unwrap().object()));
        let crate::engine::Op::Move { plan } = load.node(3).op else {
            panic!("a load is one Move");
        };
        // The whole padded sector range is read, starting at the segment's sector.
        let from = plan.object();
        assert_eq!((from.location.tier, from.location.address, from.bytes), (Tier::Disk, 0x10_0000 + 8 * 512, 1024));
        assert_eq!((plan.destination().tier, plan.destination().address), (Tier::Ram, 0x2000));
        assert_eq!(load.node(3).device, 3);
        assert_eq!(load.fenced().segment().crc, 0xdead_beef);
        assert_eq!(load.fenced().object(), scope.lease(0).unwrap().object());
        // An index past the last payload names no descriptor.
        assert!(unsafe { scope.payload(&memory, &source, 1) }.is_err());
    }
}
