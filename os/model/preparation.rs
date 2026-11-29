// SPDX-License-Identifier: MIT
//! Borrowed, caller-owned storage for one fixed Program template and its
//! known preparation slots. The Image resource owner retains every backing;
//! these values allocate nothing and grant no activation readiness.
use super::activation::{
    PreparationLayout, PreparationRegion, PreparationSlotLayout, PREPARATION_SLOTS,
};
use super::program::{BindingDomain, BindingGeneration};
use crate::{
    gpu::program::{overlap, RelocationSlot},
    memory::{state::transfer::MappedRange, ObjectId},
    Error, Result,
};
use core::{cell::UnsafeCell, mem::size_of};

const PREPARATION_RANGES: usize = 3 + PREPARATION_SLOTS * 8;

/// Complete owner-issued identities for installing and binding one Program.
///
/// The Image capability forms the template key. The domain invalidates a
/// binding when any live Instance, Space, Context or Channel owner changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramBindingIdentity {
    image: ObjectId,
    domain: BindingDomain,
}

impl ProgramBindingIdentity {
    pub fn new(image: ObjectId, domain: BindingDomain) -> Result<Self> {
        BindingGeneration::from_object(image)?;
        Ok(Self { image, domain })
    }

    pub fn image(self) -> ObjectId {
        self.image
    }

    pub fn domain(self) -> BindingDomain {
        self.domain
    }
}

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

    pub fn range(&self) -> Option<MappedRange<'a>> {
        self.range
    }

    pub fn cpu(&mut self) -> &mut [T] {
        self.cpu
    }

    /// Return the original owner-backed range and alias without shortening
    /// their lifetime to a borrow of this wrapper.
    pub fn into_parts(self) -> (Option<MappedRange<'a>>, &'a mut [T]) {
        (self.range, self.cpu)
    }

    fn matches(&self, declared: PreparationRegion) -> bool {
        range_matches(self.range, declared)
            && if declared.bytes == 0 {
                self.cpu.is_empty()
            } else {
                usize::try_from(declared.alignment)
                    .is_ok_and(|alignment| (self.cpu.as_ptr() as usize) & (alignment - 1) == 0)
            }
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

    fn matches(&self, layout: PreparationLayout) -> bool {
        self.descriptors.matches(layout.template_descriptors)
            && self.push.matches(layout.template_push)
            && self.relocations.matches(layout.template_relocations)
    }

    fn ranges(&self) -> [Option<MappedRange<'a>>; 3] {
        [
            self.descriptors.range(),
            self.push.range(),
            self.relocations.range(),
        ]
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

    fn matches(&self, layout: PreparationSlotLayout) -> bool {
        self.rows.matches(layout.rows)
            && self.descriptor_source.matches(layout.descriptor_source)
            && range_matches(self.descriptors, layout.descriptors)
            && self.push.matches(layout.push)
            && self.readback.matches(layout.readback)
            && self.signal.matches(layout.signal)
            && self.relocations.matches(layout.relocations)
            && self.extra.matches(layout.extra)
    }

    fn ranges(&self) -> [Option<MappedRange<'a>>; 8] {
        [
            self.rows.range(),
            self.descriptor_source.range(),
            self.descriptors,
            self.push.range(),
            self.readback.range(),
            self.signal.range(),
            self.relocations.range(),
            self.extra.range(),
        ]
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

/// The complete borrow C7 hands to a model adapter after its actual mappings
/// fence. Validation is against the same architecture geometry C7 charged.
pub struct PreparationHandoff<'a> {
    template: PreparationTemplate<'a>,
    slots: [Option<PreparationSlot<'a>>; PREPARATION_SLOTS],
}

/// Retained preparation storage paired with the capabilities that own it.
///
/// Keeping these values inseparable prevents a model adapter from installing
/// charged bytes under a guessed Image key or a stale live binding domain.
pub struct PreparationBinding<'a> {
    handoff: PreparationHandoff<'a>,
    identity: ProgramBindingIdentity,
}

impl<'a> PreparationBinding<'a> {
    pub fn new(handoff: PreparationHandoff<'a>, identity: ProgramBindingIdentity) -> Self {
        Self { handoff, identity }
    }

    pub fn into_parts(self) -> (PreparationHandoff<'a>, ProgramBindingIdentity) {
        (self.handoff, self.identity)
    }
}

impl<'a> PreparationHandoff<'a> {
    pub fn new(
        layout: PreparationLayout,
        template: PreparationTemplate<'a>,
        slots: [Option<PreparationSlot<'a>>; PREPARATION_SLOTS],
    ) -> Result<Self> {
        if !template.matches(layout)
            || slots
                .iter()
                .zip(layout.slots)
                .any(|(slot, declared)| match (slot, declared) {
                    (Some(slot), Some(declared)) => !slot.matches(declared),
                    (None, None) => false,
                    _ => true,
                })
        {
            return Err(Error::Invalid);
        }

        let mut ranges = [None; PREPARATION_RANGES];
        ranges[..3].copy_from_slice(&template.ranges());
        for (index, slot) in slots.iter().enumerate() {
            if let Some(slot) = slot {
                let start = 3 + index * 8;
                ranges[start..start + 8].copy_from_slice(&slot.ranges());
            }
        }
        for (index, range) in ranges.iter().copied().enumerate() {
            if let Some(range) = range {
                if ranges[..index]
                    .iter()
                    .flatten()
                    .copied()
                    .any(|prior| overlap(prior, range))
                {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(Self { template, slots })
    }

    pub fn into_parts(
        self,
    ) -> (
        PreparationTemplate<'a>,
        [Option<PreparationSlot<'a>>; PREPARATION_SLOTS],
    ) {
        (self.template, self.slots)
    }
}

fn range_matches(range: Option<MappedRange<'_>>, declared: PreparationRegion) -> bool {
    if declared.bytes == 0 {
        return range.is_none();
    }
    declared.alignment != 0
        && declared.alignment.is_power_of_two()
        && range.is_some_and(|range| {
            range.bytes() == declared.bytes && range.address() & (declared.alignment - 1) == 0
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_alias_is_only_an_empty_optional_region() {
        let mut empty = [0u32; 0];
        let alias = unsafe { PreparationAlias::from_parts(None, &mut empty) }.unwrap();
        assert!(alias.matches(PreparationRegion::default()));

        let mut present = [0u32; 1];
        assert!(unsafe { PreparationAlias::from_parts(None, &mut present) }.is_err());
        assert!(!alias.matches(PreparationRegion {
            bytes: 4,
            alignment: 4,
        }));
    }

    #[test]
    fn alias_parts_keep_the_owner_borrow() {
        let mut empty = [0u32; 0];
        let alias = unsafe { PreparationAlias::from_parts(None, &mut empty) }.unwrap();
        let (range, cpu) = alias.into_parts();
        assert!(range.is_none());
        assert!(cpu.is_empty());
    }

    #[test]
    fn program_identity_keeps_the_complete_image_capability() {
        let image = ObjectId {
            namespace: 7,
            slot: 4,
            generation: 3,
        };
        let owner = BindingGeneration::from_object(ObjectId {
            namespace: 8,
            slot: 5,
            generation: 2,
        })
        .unwrap();
        let domain = BindingDomain::new(11, owner, owner, owner, owner).unwrap();
        let identity = ProgramBindingIdentity::new(image, domain).unwrap();
        assert_eq!(identity.image(), image);
        assert_eq!(identity.domain(), domain);
        assert!(ProgramBindingIdentity::new(
            ObjectId {
                generation: 0,
                ..image
            },
            domain,
        )
        .is_err());
    }
}
