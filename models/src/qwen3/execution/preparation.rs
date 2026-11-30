// SPDX-License-Identifier: MIT
//! Qwen ownership adapter for the activation owner's charged preparation.
//!
//! The CPU aliases point into C7-owned retained RAM. `BindingSlots` keeps the
//! corresponding Mapping values, not references to these wrapper values, so
//! moving this adapter does not create a self-reference.
use crate::qwen3::{native::model, program::InputUpload, Model};
use core::cell::{Cell, UnsafeCell};
use modelos_core::{
    gpu::{
        self,
        entry::DriverWindows,
        launch::LocalStorage,
        page_tables::Mapping,
        program::{
            CopyOperands, CopySlot, ProgramTemplate, RecordedProgram, RecordedRelocations,
            RelocationSlot, Storage, TemplateStorage, Timing,
        },
    },
    image::modules::Registry,
    memory::state::transfer::MappedRange,
    model::{
        graph::{Graph, ShapeClassId, TemplateKey},
        program::{
            BindingKey, BindingOperands, BindingSlots, BoundProgram, InstalledProgram,
            ProgramCache, ProgramCacheView, ProgramRef, SlotExtras, SlotLease, SlotStorage,
        },
        PreparationAlias, PreparationBinding, PreparationHandoff, ProgramBindingIdentity,
        PREPARATION_SLOTS,
    },
    Error, Result, Work,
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
    pending: UnsafeCell<Option<PendingInstall<'a>>>,
    program: Cell<Option<ProgramRef>>,
}

struct PendingInstall<'a> {
    template: ProgramTemplate<'a>,
    binding: BindingKey<'a>,
    slot: SlotStorage<'a>,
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
            pending: UnsafeCell::new(None),
            program: Cell::new(None),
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

    pub fn program(&self) -> Option<ProgramRef> {
        self.program.get()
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

    /// Borrow the coherent metadata source paired with one charged slot.
    ///
    /// # Safety
    /// The caller holds `slot`, excludes every other CPU/device writer and
    /// keeps the alias inside the lease's lifetime. The returned range remains
    /// owned and mapped by the activation preparation.
    pub unsafe fn slot_rows<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
    ) -> Result<(MappedRange<'a>, &'s mut [UnsafeCell<u8>])> {
        let range = slot.storage().rows;
        let aliases = self.slot_aliases(slot)?;
        if aliases.rows.len() as u64 != range.bytes() {
            return Err(Error::Invalid);
        }
        Ok((range, aliases.rows))
    }

    /// Materialize the original recorder's private storage from one charged
    /// slot.  The relocation trace is returned beside the storage so the same
    /// lease owns every mutable byte used by `Sequence`.
    ///
    /// # Safety
    /// The caller holds `slot`, is the exclusive idle owner and retains the
    /// supplied context windows/local allocation through recording and every
    /// later use of the retained template. No inherited context may use this
    /// recorder; those shapes keep the original initialization path.
    pub unsafe fn slot_recording_storage<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
        windows: DriverWindows,
        local: LocalStorage,
    ) -> Result<(Storage<'s>, &'s mut [RelocationSlot])>
    where
        'a: 's,
    {
        let areas = slot.storage();
        let aliases = self.slot_aliases(slot)?;
        if aliases.descriptor_source.len() as u64 != areas.descriptor_source.bytes()
            || aliases.push.len() as u64 * 4 != areas.push.bytes()
            || aliases.signal.len() != 1
            || aliases.extra.len() != 4
        {
            return Err(Error::Invalid);
        }
        let timing_range = match areas.extra {
            SlotExtras::Inline(Some(range)) => range,
            SlotExtras::Inline(None) | SlotExtras::Borrowed(_) => return Err(Error::Invalid),
        };
        let timing_cpu: &[UnsafeCell<u64>; 4] =
            (&*aliases.extra).try_into().map_err(|_| Error::Invalid)?;
        let timing = Timing::after_mapping(timing_range, timing_cpu).map_err(retention_error)?;
        let signal_cpu = aliases.signal.first().ok_or(Error::Invalid)?;
        let storage = Storage {
            timing: Some(timing),
            descriptors: areas.descriptors,
            descriptor_source: Some(areas.descriptor_source),
            descriptor_bytes: aliases.descriptor_source,
            push: areas.push,
            push_words: aliases.push,
            signal: areas.signal,
            signal_cpu,
            value: 1,
            windows,
            local,
            initialize_context: false,
        };
        storage.validate().map_err(retention_error)?;
        Ok((storage, aliases.relocations))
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

    /// Retain one complete recording and publish it in the stable cache.
    ///
    /// A retain refusal restores all three charged template aliases. An
    /// install refusal keeps the complete retained template in this frame so
    /// the idle owner can retry without recording or copying it again. Only a
    /// successful install publishes an entry.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner. `recorded`, `relocations`, the
    /// optional COPY port, `slot` and `metadata_destination` describe the same
    /// completed recording. No cache entry, pending template or template-alias
    /// borrow from this frame is live.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn retain_and_install(
        &self,
        graph: &Graph<'_>,
        shape: ShapeClassId,
        recorded: &RecordedProgram<'_>,
        relocations: &RecordedRelocations<'_>,
        copy_slot: Option<CopySlot>,
        slot: &SlotLease<'_, 'a>,
        metadata_destination: MappedRange<'a>,
    ) -> Result<ProgramRef> {
        if (&*self.pending.get()).is_some() {
            return Err(Error::State);
        }
        let key = self.template_key(graph, shape).ok_or(Error::Invalid)?;
        let binding = self.binding_key(slot, metadata_destination)?;
        let recorded_slot = slot.storage();
        let aliases = self.take_template_aliases()?;
        let template = match ProgramTemplate::retain_relocatable(
            key,
            recorded,
            relocations,
            copy_slot,
            aliases.into_storage(),
        ) {
            Ok(template) => template,
            Err((error, storage)) => {
                self.restore_template_aliases(TemplateAliases::from_storage(storage))?;
                return Err(retention_error(error));
            }
        };
        match self
            .cache()
            .try_install(key, template, binding, recorded_slot)
        {
            Ok(reference) => {
                self.program.set(Some(reference));
                Ok(reference)
            }
            Err((error, template)) => {
                *self.pending.get() = Some(PendingInstall {
                    template,
                    binding,
                    slot: recorded_slot,
                });
                Err(error)
            }
        }
    }

    /// Retry only the cache publication of a fully retained template.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner and no mutable or read-only
    /// cache borrow remains live. On refusal the complete pending value is
    /// restored before this method returns.
    pub unsafe fn retry_install(&self) -> Result<ProgramRef> {
        let pending = (&mut *self.pending.get()).take().ok_or(Error::State)?;
        let key = pending.template.key();
        match self
            .cache()
            .try_install(key, pending.template, pending.binding, pending.slot)
        {
            Ok(reference) => {
                self.program.set(Some(reference));
                Ok(reference)
            }
            Err((error, template)) => {
                *self.pending.get() = Some(PendingInstall {
                    template,
                    binding: pending.binding,
                    slot: pending.slot,
                });
                Err(error)
            }
        }
    }

    /// Record and retain the complete one-row dense sampled Program from the
    /// original Qwen encoder. The caller still owns the slot lease and no GPU
    /// submission or Step is created here.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner. `model`, `plan`, Registry,
    /// operands, metadata ranges and `slot` are the same live binding; every
    /// backing remains retained through cache removal and all later Flights.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_dense(
        &self,
        model: &Model<'a>,
        graph: &Graph<'_>,
        shape: ShapeClassId,
        plan: &model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'a>,
        slot: &SlotLease<'_, 'a>,
        batch: &[Work],
        operands: &[&Mapping],
        metadata_source: MappedRange<'a>,
        metadata_destination: MappedRange<'a>,
        metadata_bytes: u32,
        windows: DriverWindows,
        local: LocalStorage,
    ) -> Result<ProgramRef> {
        if shape != crate::qwen3::arch::DENSE_DECODE_CLASS
            || plan.config.phase != 1
            || plan.config.rows != 1
            || plan.config.outputs != 1
            || batch.len() != 1
            || last_rows != [0]
        {
            return Err(Error::Invalid);
        }
        let (mut storage, relocations) = self.slot_recording_storage(slot, windows, local)?;
        let upload = InputUpload {
            source: metadata_source,
            destination: metadata_destination,
            bytes: metadata_bytes,
        };
        let (recorded, manifest, copy_slot) = model
            .record_native_relocatable(
                plan,
                last_rows,
                registry,
                &mut storage,
                batch,
                operands,
                upload,
                relocations,
            )
            .map_err(retention_error)?;
        self.retain_and_install(
            graph,
            shape,
            &recorded,
            &manifest,
            Some(copy_slot),
            slot,
            metadata_destination,
        )
    }

    /// Materialize one retained dense Program in the caller's unique slot.
    /// Metadata remains a declared COPY dependency; the returned ticket owns
    /// the slot until its real Step drains or the caller abandons it.
    ///
    /// # Safety
    /// `program` was installed by this frame, the current domain is unchanged,
    /// and every Mapping remains retained through the returned BoundProgram.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_dense<'s>(
        &'s self,
        program: ProgramRef,
        slot: SlotLease<'s, 'a>,
        metadata_destination: MappedRange<'a>,
        metadata_bytes: u32,
        windows: DriverWindows,
        local: LocalStorage,
    ) -> Result<BoundProgram<'s, 'a, 's>>
    where
        'a: 's,
    {
        let binding = self.binding_key(&slot, metadata_destination)?;
        let source = slot.storage().rows;
        let (storage, _) = self.slot_recording_storage(&slot, windows, local)?;
        let copy = CopyOperands {
            source: source.address(),
            destination: metadata_destination.address(),
            bytes: metadata_bytes,
        };
        self.cache_view()
            .bind(program, binding, slot, storage, &[copy])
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
        Option<(ProgramTemplate<'a>, BindingKey<'a>, SlotStorage<'a>)>,
    ) {
        let pending = self
            .pending
            .into_inner()
            .map(|pending| (pending.template, pending.binding, pending.slot));
        (
            self.identity,
            self.template.into_inner(),
            self.slots,
            self.aliases.map(UnsafeCell::into_inner),
            self.entries.into_inner(),
            pending,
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

    fn into_storage(self) -> TemplateStorage<'a> {
        TemplateStorage {
            descriptors: self.descriptors,
            push_words: self.push,
            relocations: self.relocations,
        }
    }

    fn from_storage(storage: TemplateStorage<'a>) -> Self {
        Self {
            descriptors: storage.descriptors,
            push: storage.push_words,
            relocations: storage.relocations,
        }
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

fn retention_error(error: gpu::Error) -> Error {
    match error {
        gpu::Error::Bounds => Error::Capacity,
        gpu::Error::Busy => Error::State,
        gpu::Error::Invalid
        | gpu::Error::Unsupported
        | gpu::Error::Missing
        | gpu::Error::Arguments => Error::Invalid,
    }
}
