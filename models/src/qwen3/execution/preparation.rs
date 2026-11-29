// SPDX-License-Identifier: MIT
//! Qwen ownership adapter for the activation owner's charged preparation.
//!
//! The CPU aliases point into C7-owned retained RAM. `BindingSlots` keeps the
//! corresponding Mapping values, not references to these wrapper values, so
//! moving this adapter does not create a self-reference.
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::program::RelocationSlot,
    memory::state::transfer::MappedRange,
    model::{
        graph::{Graph, ShapeClassId, TemplateKey},
        program::{
            BindingKey, BindingOperands, BindingSlots, InstalledProgram, ProgramCache,
            ProgramCacheView, SlotExtras, SlotLease, SlotStorage,
        },
        PreparationAlias, PreparationBinding, PreparationHandoff, ProgramBindingIdentity,
        PREPARATION_SLOTS,
    },
    Error, Result,
};

/// Stable owner frame for one charged fixed-Program preparation.
///
/// The activation Context owns this value outside the movable compiler.  A
/// future `ProgramCache`, its `InstalledProgram`, `SlotLease` and
/// `BoundProgram` may therefore borrow these fields without borrowing another
/// field of the compiler that carries them.  This type does not install or
/// submit a Program by itself.
pub struct ProgramPreparation<'a> {
    owner: u64,
    identity: ProgramBindingIdentity,
    template: UnsafeCell<Option<TemplateAliases<'a>>>,
    slots: BindingSlots<'a>,
    aliases: [UnsafeCell<Option<SlotAliases<'a>>>; PREPARATION_SLOTS],
    entries: UnsafeCell<[Option<InstalledProgram<'a>>; 1]>,
}

impl<'a> ProgramPreparation<'a> {
    pub fn new(owner: u64, preparation: PreparationBinding<'a>) -> Result<Self> {
        let (handoff, identity) = preparation.into_parts();
        let (template, slots, aliases) = RetainedPreparation::new(owner, handoff)?.into_parts();
        Ok(Self {
            owner,
            identity,
            template: UnsafeCell::new(Some(template)),
            slots,
            aliases: aliases.map(|alias| UnsafeCell::new(alias)),
            entries: UnsafeCell::new([None]),
        })
    }

    pub fn identity(&self) -> ProgramBindingIdentity {
        self.identity
    }

    /// Name one declared shape from this preparation's canonical Image.
    pub fn template_key(&self, graph: &Graph<'_>, shape: ShapeClassId) -> Option<TemplateKey> {
        graph.template_key(self.identity.image(), shape)
    }

    /// Bind the dense data ports in their recorded order inside this live domain.
    pub fn binding_key(
        &self,
        slot: &SlotLease<'_, 'a>,
        metadata_destination: MappedRange<'a>,
    ) -> Result<BindingKey<'a>> {
        if slot.identity().owner() != self.owner {
            return Err(Error::Stale);
        }
        let storage = slot.storage();
        Ok(BindingKey {
            domain: self.identity.domain(),
            operands: BindingOperands::Inline([
                Some(storage.rows),
                Some(metadata_destination),
                Some(storage.readback),
            ]),
        })
    }

    pub fn slots(&self) -> &BindingSlots<'a> {
        &self.slots
    }

    /// Move the immutable template aliases into the one-time recorder.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner. No recorder or cache operation
    /// currently borrows this frame. A refused recorder must restore the
    /// aliases before another attempt.
    pub unsafe fn take_template_aliases(&self) -> Result<TemplateAliases<'a>> {
        (&mut *self.template.get()).take().ok_or(Error::State)
    }

    /// Return aliases when recording refused before a template retained them.
    ///
    /// # Safety
    /// The aliases came from `take_template_aliases` on this same frame and no
    /// retained template borrows their slices.
    pub unsafe fn restore_template_aliases(&self, aliases: TemplateAliases<'a>) -> Result<()> {
        let target = &mut *self.template.get();
        if target.is_some() {
            return Err(Error::State);
        }
        *target = Some(aliases);
        Ok(())
    }

    /// Borrow one slot's stable CPU aliases while its matching lease is held.
    ///
    /// # Safety
    /// The caller holds `slot`, is the exclusive idle owner for that slot and
    /// keeps the returned aliases inside the lease's lifetime.
    pub unsafe fn slot_aliases<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
    ) -> Result<&'s mut SlotAliases<'a>> {
        let slot = slot.identity();
        if slot.owner() != self.owner {
            return Err(Error::Stale);
        }
        (&mut *self.aliases[slot.index() as usize].get())
            .as_mut()
            .ok_or(Error::State)
    }

    /// Borrow the stable cache metadata without moving this frame.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner and no prior `ProgramCache`
    /// borrow remains live.
    pub unsafe fn cache(&self) -> ProgramCache<'a, '_> {
        ProgramCache::new(&mut *self.entries.get())
    }

    /// Borrow installed Programs without taking mutable ownership of entries.
    ///
    /// A live bound Program borrows the stable entry directly. The owner may
    /// recreate this view on later passes while the Flight remains live, but
    /// must not call `cache` until every such borrow has drained.
    pub fn cache_view(&self) -> ProgramCacheView<'a, '_> {
        unsafe { ProgramCacheView::new(&*self.entries.get()) }
    }

    /// Recover every owner only after all runtime borrows have drained.
    pub fn into_parts(
        self,
    ) -> (
        ProgramBindingIdentity,
        Option<TemplateAliases<'a>>,
        BindingSlots<'a>,
        [Option<SlotAliases<'a>>; PREPARATION_SLOTS],
        [Option<InstalledProgram<'a>>; 1],
    ) {
        (
            self.identity,
            self.template.into_inner(),
            self.slots,
            self.aliases.map(UnsafeCell::into_inner),
            self.entries.into_inner(),
        )
    }
}

/// Immutable CPU sources retained for the first complete dense recording.
pub struct TemplateAliases<'a> {
    descriptors: &'a mut [u8],
    push: &'a mut [u32],
    relocations: &'a mut [RelocationSlot],
}

impl<'a> TemplateAliases<'a> {
    pub fn into_parts(self) -> (&'a mut [u8], &'a mut [u32], &'a mut [RelocationSlot]) {
        (self.descriptors, self.push, self.relocations)
    }
}

/// CPU aliases paired with one writable C3 binding slot.
pub struct SlotAliases<'a> {
    rows: &'a mut [UnsafeCell<u8>],
    descriptor_source: &'a mut [u8],
    push: &'a mut [u32],
    readback: &'a mut [UnsafeCell<i64>],
    signal: &'a mut [UnsafeCell<u32>],
    relocations: &'a mut [RelocationSlot],
    extra: &'a mut [UnsafeCell<u64>],
}

impl<'a> SlotAliases<'a> {
    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> (
        &'a mut [UnsafeCell<u8>],
        &'a mut [u8],
        &'a mut [u32],
        &'a mut [UnsafeCell<i64>],
        &'a mut [UnsafeCell<u32>],
        &'a mut [RelocationSlot],
        &'a mut [UnsafeCell<u64>],
    ) {
        (
            self.rows,
            self.descriptor_source,
            self.push,
            self.readback,
            self.signal,
            self.relocations,
            self.extra,
        )
    }
}

/// Allocation-free C8 view of the charged preparation handoff.
///
/// `owner` is the actual activation owner retained by this binding. It scopes
/// C3 slot leases only; TemplateKey and BindingDomain still require the C7
/// Image and live Instance/Space/Context/Channel identities.
pub struct RetainedPreparation<'a> {
    template: TemplateAliases<'a>,
    slots: BindingSlots<'a>,
    aliases: [Option<SlotAliases<'a>>; PREPARATION_SLOTS],
}

impl<'a> RetainedPreparation<'a> {
    pub fn new(owner: u64, handoff: PreparationHandoff<'a>) -> Result<Self> {
        let (template, slots) = handoff.into_parts();
        let (descriptors, push, relocations) = template.into_parts();
        let (_, descriptors) = required(descriptors)?;
        let (_, push) = required(push)?;
        let (_, relocations) = required(relocations)?;
        let template = TemplateAliases {
            descriptors,
            push,
            relocations,
        };

        let mut storage = [None, None];
        let mut aliases = [None, None];
        for (index, slot) in slots.into_iter().enumerate() {
            let Some(slot) = slot else { continue };
            let (rows, descriptor_source, descriptors, push, readback, signal, relocations, extra) =
                slot.into_parts();
            let (rows_range, rows) = required(rows)?;
            let (descriptor_source_range, descriptor_source) = required(descriptor_source)?;
            let descriptors = descriptors.ok_or(Error::Invalid)?;
            let (push_range, push) = required(push)?;
            let (readback_range, readback) = required(readback)?;
            let (signal_range, signal) = required(signal)?;
            let (_, relocations) = required(relocations)?;
            let (extra_range, extra) = extra.into_parts();
            storage[index] = Some(SlotStorage {
                rows: rows_range,
                descriptor_source: descriptor_source_range,
                descriptors,
                push: push_range,
                readback: readback_range,
                signal: signal_range,
                extra: SlotExtras::Inline(extra_range),
            });
            aliases[index] = Some(SlotAliases {
                rows,
                descriptor_source,
                push,
                readback,
                signal,
                relocations,
                extra,
            });
        }
        let first = storage[0].ok_or(Error::Invalid)?;
        let slots = BindingSlots::new(owner, first, storage[1])?;
        Ok(Self {
            template,
            slots,
            aliases,
        })
    }

    pub fn slots(&self) -> &BindingSlots<'a> {
        &self.slots
    }

    pub fn into_parts(
        self,
    ) -> (
        TemplateAliases<'a>,
        BindingSlots<'a>,
        [Option<SlotAliases<'a>>; PREPARATION_SLOTS],
    ) {
        (self.template, self.slots, self.aliases)
    }
}

fn required<'a, T>(
    alias: PreparationAlias<'a, T>,
) -> Result<(
    modelos_core::memory::state::transfer::MappedRange<'a>,
    &'a mut [T],
)> {
    let (range, cpu) = alias.into_parts();
    range.map(|range| (range, cpu)).ok_or(Error::Invalid)
}
