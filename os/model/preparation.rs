// SPDX-License-Identifier: MIT
//! Borrowed, caller-owned storage for one fixed Program template and its
//! known preparation slots. The Image resource owner retains every backing;
//! these values allocate nothing and grant no activation readiness.
use super::activation::PREPARATION_SLOTS;
use crate::{
    gpu::program::RelocationSlot,
    memory::state::transfer::MappedRange,
    Error, Result,
};
use core::{cell::UnsafeCell, mem::size_of};

/// One typed CPU alias beside its exact retained GPU mapping. `None` is only
/// the representation of a declared zero-byte optional region.
pub struct PreparationAlias<'a, T> {
    range: Option<MappedRange<'a>>,
    cpu: &'a mut [T],
}

impl<'a, T> PreparationAlias<'a, T> {
    /// Bind an actual retained Mapping and its exclusive direct CPU alias.
    ///
    /// # Safety
    /// When `range` is present, `cpu` aliases exactly those bytes in the same
    /// current-generation RAM Object. The C7 owner excludes every other CPU
    /// writer and retains the Object, Mapping and pin until all C3 users drain.
    /// An absent range requires an empty slice.
    pub unsafe fn from_parts(range: Option<MappedRange<'a>>, cpu: &'a mut [T]) -> Result<Self> {
        let bytes = cpu
            .len()
            .checked_mul(size_of::<T>())
            .ok_or(Error::Capacity)?;
        if size_of::<T>() == 0
            || range.map_or(bytes != 0, |range| {
                u64::try_from(bytes).ok() != Some(range.bytes())
            })
        {
            return Err(Error::Invalid);
        }
        Ok(Self { range, cpu })
    }

    /// Return the original owner-backed range and alias without shortening
    /// their lifetime to a borrow of this wrapper.
    pub fn into_parts(self) -> (Option<MappedRange<'a>>, &'a mut [T]) {
        (self.range, self.cpu)
    }

}

/// Independent immutable bytes retained from the first complete recording.
pub struct PreparationTemplate<'a> {
    descriptors: PreparationAlias<'a, u8>,
    push: PreparationAlias<'a, u32>,
    relocations: PreparationAlias<'a, RelocationSlot>,
}

impl<'a> PreparationTemplate<'a> {
    pub fn new(
        descriptors: PreparationAlias<'a, u8>,
        push: PreparationAlias<'a, u32>,
        relocations: PreparationAlias<'a, RelocationSlot>,
    ) -> Self {
        Self {
            descriptors,
            push,
            relocations,
        }
    }

    pub fn into_parts(
        self,
    ) -> (
        PreparationAlias<'a, u8>,
        PreparationAlias<'a, u32>,
        PreparationAlias<'a, RelocationSlot>,
    ) {
        (self.descriptors, self.push, self.relocations)
    }
}

/// Writable storage for one known binding. CPU serializers borrow only their
/// own typed regions; the descriptor destination is device-only.
pub struct PreparationSlot<'a> {
    rows: PreparationAlias<'a, UnsafeCell<u8>>,
    descriptor_source: PreparationAlias<'a, u8>,
    descriptors: Option<MappedRange<'a>>,
    push: PreparationAlias<'a, u32>,
    readback: PreparationAlias<'a, UnsafeCell<i64>>,
    signal: PreparationAlias<'a, UnsafeCell<u32>>,
    relocations: PreparationAlias<'a, RelocationSlot>,
    extra: PreparationAlias<'a, UnsafeCell<u64>>,
}

/// The slot pieces returned without extending any borrow beyond C7's owner.
pub type PreparationSlotParts<'a> = (
    PreparationAlias<'a, UnsafeCell<u8>>,
    PreparationAlias<'a, u8>,
    Option<MappedRange<'a>>,
    PreparationAlias<'a, u32>,
    PreparationAlias<'a, UnsafeCell<i64>>,
    PreparationAlias<'a, UnsafeCell<u32>>,
    PreparationAlias<'a, RelocationSlot>,
    PreparationAlias<'a, UnsafeCell<u64>>,
);

impl<'a> PreparationSlot<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rows: PreparationAlias<'a, UnsafeCell<u8>>,
        descriptor_source: PreparationAlias<'a, u8>,
        descriptors: Option<MappedRange<'a>>,
        push: PreparationAlias<'a, u32>,
        readback: PreparationAlias<'a, UnsafeCell<i64>>,
        signal: PreparationAlias<'a, UnsafeCell<u32>>,
        relocations: PreparationAlias<'a, RelocationSlot>,
        extra: PreparationAlias<'a, UnsafeCell<u64>>,
    ) -> Self {
        Self {
            rows,
            descriptor_source,
            descriptors,
            push,
            readback,
            signal,
            relocations,
            extra,
        }
    }

    pub fn into_parts(self) -> PreparationSlotParts<'a> {
        (
            self.rows,
            self.descriptor_source,
            self.descriptors,
            self.push,
            self.readback,
            self.signal,
            self.relocations,
            self.extra,
        )
    }
}

/// The complete borrow C7 hands to a model adapter after its mappings fence.
pub struct PreparationHandoff<'a> {
    template: PreparationTemplate<'a>,
    slots: [Option<PreparationSlot<'a>>; PREPARATION_SLOTS],
    worker_copy_max: usize,
}

impl<'a> PreparationHandoff<'a> {
    /// # Safety
    /// The template and slots borrow disjoint regions from the packed grant.
    /// The grant includes capacity for the declared worker COPY batch.
    pub unsafe fn new(
        worker_copy_max: usize,
        template: PreparationTemplate<'a>,
        slots: [Option<PreparationSlot<'a>>; PREPARATION_SLOTS],
    ) -> Self {
        Self { template, slots, worker_copy_max }
    }

    pub fn into_parts(
        self,
    ) -> (
        PreparationTemplate<'a>,
        [Option<PreparationSlot<'a>>; PREPARATION_SLOTS],
        usize,
    ) {
        (self.template, self.slots, self.worker_copy_max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_parts_keep_the_owner_borrow() {
        let mut empty = [0u32; 0];
        let alias = unsafe { PreparationAlias::from_parts(None, &mut empty) }.unwrap();
        let (range, cpu) = alias.into_parts();
        assert!(range.is_none());
        assert!(cpu.is_empty());
    }
}
