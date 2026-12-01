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
    fn free(&self) -> bool {
        self.descriptor.is_none() && self.object.is_none() && self.lease.is_none()
    }
}
fn kind(value: u32) -> Result<Kind> {
    match value {
        0 => Ok(Kind::Tensor),
        1 => Ok(Kind::KvBlock),
        2 => Ok(Kind::Expert),
        3 => Ok(Kind::Gradient),
        4 => Ok(Kind::Program),
        _ => Err(Error::Invalid),
    }
}
/// Retained original RAM imports, including any partial admission failure.
/// Leases borrow this owner before consumers form CPU aliases/submit DMA. Scope
/// metadata/header storage must remain charged and pinned through all consumers.
#[must_use = "Retain imported RAM until every reader drained, then retire on the same table"]
pub struct Scope<'image, 'storage> {
    catalogue: BootCatalogue<'image>,
    slots: &'storage mut [Slot],
    imported: usize,
    complete: bool,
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
            complete: false,
        };
        let result = (|| {
            let count = scope.catalogue.ram_count().map_err(|_| Error::Invalid)?;
            if count == 0 || scope.slots.len() != count || scope.slots.iter().any(|s| !s.free()) {
                return Err(Error::Invalid);
            }
            for i in 0..count {
                let a = scope.catalogue.ram(i).map_err(|_| Error::Invalid)?;
                kind(a.kind)?;
                if a.range.bytes == 0 || a.range.address.checked_add(a.range.bytes).is_none() {
                    return Err(Error::Invalid);
                }
                for j in 0..i {
                    if a.range
                        .overlaps(scope.catalogue.ram(j).map_err(|_| Error::Invalid)?.range)
                    {
                        return Err(Error::Invalid);
                    }
                }
            }
            for i in 0..count {
                let descriptor = scope.catalogue.ram(i).map_err(|_| Error::Invalid)?;
                let object = memory.import(kind(descriptor.kind)?, Tier::Ram, descriptor.range)?;
                let slot = &mut scope.slots[i];
                slot.descriptor = Some(descriptor);
                slot.object = Some(object);
                scope.imported += 1;
                slot.lease = Some(memory.pin(object)?);
            }
            scope.complete = true;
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
    /// All declared RAM extents have original table reservations and pins.
    /// This is NOT a CPU mapping, initialized data, DMA/MMU fence or Ready.
    pub fn complete(&self) -> bool {
        self.complete
    }
    /// Original descriptor, without inferring a model or canonical bank.
    pub fn descriptor(&self, index: usize) -> Result<RamDescriptor> {
        if !self.complete {
            return Err(Error::Busy);
        }
        self.slots
            .get(index)
            .and_then(|s| s.descriptor)
            .ok_or(Error::Invalid)
    }
    /// Same current Object generation and placement, not an address-derived id.
    pub fn object<const O: usize, const R: usize>(
        &self,
        memory: &ObjectMemory<O, R>,
        index: usize,
    ) -> Result<Object> {
        let descriptor = self.descriptor(index)?;
        let slot = &self.slots[index];
        let object = memory.get(slot.object.ok_or(Error::Missing)?)?;
        if object.location.tier != Tier::Ram
            || object.location.address != descriptor.range.address
            || object.bytes != descriptor.range.bytes
            || object.kind != kind(descriptor.kind)?
        {
            return Err(Error::Missing);
        }
        Ok(object)
    }
    /// Borrow the SAME non-Copy original pin. A CPU/GPU reader carrying this
    /// borrow prevents moving Scope into retire until the reader is released.
    pub fn lease(&self, index: usize) -> Result<&Lease> {
        if !self.complete {
            return Err(Error::Busy);
        }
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
        self.complete = false;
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
