// SPDX-License-Identifier: MIT
//! Borrowed, caller-owned storage for one fixed Program template and its
//! known preparation slots. The Image resource owner retains every backing;
//! these values allocate nothing and grant no activation readiness.
use super::activation::PREPARATION_SLOTS;
use crate::{gpu::program::RelocationSlot, memory::state::transfer::MappedRange, Error, Result};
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
    /// RAM Object. The C7 owner excludes every other CPU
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

/// Writable storage for one known binding. CPU serializers borrow only their
/// own typed regions; the descriptor destination is device-only.
pub struct PreparationSlot<'a> {
    pub rows: PreparationAlias<'a, UnsafeCell<u8>>,
    pub descriptor_source: PreparationAlias<'a, u8>,
    pub descriptors: Option<MappedRange<'a>>,
    pub push: PreparationAlias<'a, u32>,
    pub readback: PreparationAlias<'a, UnsafeCell<i64>>,
    pub signal: PreparationAlias<'a, UnsafeCell<u32>>,
    pub relocations: PreparationAlias<'a, RelocationSlot>,
    pub extra: PreparationAlias<'a, UnsafeCell<u64>>,
}

/// The complete borrow C7 hands to a model adapter after its mappings fence.
/// These disjoint aliases retain their original owners and lifetimes directly.
pub struct PreparationHandoff<'a> {
    pub template_descriptors: PreparationAlias<'a, u8>,
    pub template_push: PreparationAlias<'a, u32>,
    pub template_relocations: PreparationAlias<'a, RelocationSlot>,
    pub slots: [Option<PreparationSlot<'a>>; PREPARATION_SLOTS],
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
