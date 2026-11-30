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
            CopyOperands, CopySlot, ProgramTemplate, RecordedProgram, RelocationSlot, Storage,
            TemplateStorage, Timing,
        },
    },
    image::modules::Registry,
    memory::state::transfer::MappedRange,
    model::{
        graph::{Graph, ShapeClassId},
        program::{
            bind, install, BindingKey, BindingSlots, BoundProgram, InstalledProgram, ProgramRef,
            SlotLease, SlotStorage,
        },
        PreparationAlias, PreparationBinding, ProgramBindingIdentity, PREPARATION_SLOTS,
    },
    Error, Result, Work,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Geometry {
    Dense(model::ForwardConfig, bool),
    Hybrid(u32, [u64; 16]),
}

/// Stable owner frame for one charged fixed-Program preparation.
///
/// The activation Context owns this value outside the movable compiler.
/// A bound Program borrows the installed entry and the leased slot here
/// through its device fence.
pub struct ProgramPreparation<'a> {
    owner: u64,
    worker_copy_max: usize,
    identity: ProgramBindingIdentity,
    template: UnsafeCell<Option<TemplateAliases<'a>>>,
    // The original charged CPU arenas. Only the exclusive owner reborrows
    // them after every installed template reader and Step ticket is gone.
    template_memory: (*mut [u8], *mut [u32], *mut [RelocationSlot]),
    slots: BindingSlots<'a>,
    aliases: [UnsafeCell<Option<SlotAliases<'a>>>; PREPARATION_SLOTS],
    entries: UnsafeCell<[Option<InstalledProgram<'a>>; 1]>,
    pending: UnsafeCell<Option<ProgramTemplate<'a>>>,
    program: Cell<Option<ProgramRef>>,
    geometry: Cell<Option<Geometry>>,
}

/// Regions simultaneously owned by a prepared Program and its CPU peers.
pub(crate) struct StepStorage {
    pub flags: usize,
    pub commands: usize,
    pub command_words: usize,
    pub release: usize,
    pub operands: usize,
    pub nodes: usize,
    pub scratch: usize,
    pub scratch_bytes: usize,
    pub bytes: usize,
}
impl StepStorage {
    pub(crate) fn new(nodes: usize, flags: usize, copies: usize) -> Result<Self> {
        fn add(at: &mut usize, bytes: usize, alignment: usize) -> Result<usize> {
            let start = at.checked_add(alignment - 1).ok_or(Error::Capacity)? & !(alignment - 1);
            *at = start.checked_add(bytes).ok_or(Error::Capacity)?;
            Ok(start)
        }
        let mut at = Timing::BYTES as usize;
        let flag_at = add(&mut at, flags.checked_mul(4).ok_or(Error::Capacity)?, 4)?;
        let words = if copies == 0 {
            0
        } else {
            gpu::dma::batch_words(copies).map_err(retention_error)?
        };
        let commands = add(&mut at, words * 4, 8)?;
        let release = add(&mut at, if copies == 0 { 0 } else { 4 }, 4)?;
        let operands = add(
            &mut at,
            copies
                .checked_mul(core::mem::size_of::<CopyOperands>())
                .ok_or(Error::Capacity)?,
            8,
        )?;
        let node_at = add(
            &mut at,
            nodes
                .checked_mul(core::mem::size_of::<modelos_core::step::Node>())
                .ok_or(Error::Capacity)?,
            core::mem::align_of::<modelos_core::step::Node>(),
        )?;
        let scratch_bytes = modelos_core::model::program::step_storage_bytes(nodes)? as usize;
        let scratch = add(&mut at, scratch_bytes, 8)?;
        let bytes = add(&mut at, 0, 8)?;
        Ok(Self {
            flags: flag_at,
            commands,
            command_words: words,
            release,
            operands,
            nodes: node_at,
            scratch,
            scratch_bytes,
            bytes,
        })
    }
}
impl<'a> ProgramPreparation<'a> {
    pub fn new(owner: u64, preparation: PreparationBinding<'a>) -> Result<Self> {
        let (handoff, identity) = preparation.into_parts();
        let (template, supplied_slots, worker_copy_max) = handoff.into_parts();
        let (descriptors, push, relocations) = template.into_parts();
        let (_, descriptors) = required(descriptors)?;
        let (_, push) = required(push)?;
        let (_, relocations) = required(relocations)?;
        let template_memory = (
            core::ptr::slice_from_raw_parts_mut(descriptors.as_mut_ptr(), descriptors.len()),
            core::ptr::slice_from_raw_parts_mut(push.as_mut_ptr(), push.len()),
            core::ptr::slice_from_raw_parts_mut(relocations.as_mut_ptr(), relocations.len()),
        );
        let template = TemplateAliases {
            descriptors,
            push,
            relocations,
        };
        let mut storage = [None, None];
        let mut aliases = [None, None];
        for (index, slot) in supplied_slots.into_iter().enumerate() {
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
                descriptor_source: Some(descriptor_source_range),
                descriptors,
                push: push_range,
                readback: readback_range,
                signal: signal_range,
                extra: extra_range,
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
        let slots = BindingSlots::new(owner, storage[0].ok_or(Error::Invalid)?, storage[1])?;
        Ok(Self {
            owner,
            worker_copy_max,
            identity,
            template: UnsafeCell::new(Some(template)),
            template_memory,
            slots,
            aliases: aliases.map(|alias| UnsafeCell::new(alias)),
            entries: UnsafeCell::new([None]),
            pending: UnsafeCell::new(None),
            program: Cell::new(None),
            geometry: Cell::new(None),
        })
    }

    /// Bind the dense data ports in their recorded order inside this live domain.
    fn binding_key(
        &self,
        slot: &SlotLease<'_, 'a>,
        metadata_destination: MappedRange<'a>,
        sampled: bool,
    ) -> Result<BindingKey<'a>> {
        if slot.identity().owner() != self.owner {
            return Err(Error::Stale);
        }
        let storage = slot.storage();
        Ok(BindingKey {
            domain: self.identity.domain(),
            operands: [
                Some(storage.rows),
                Some(metadata_destination),
                sampled.then_some(storage.readback),
            ],
        })
    }

    pub fn slots(&self) -> &BindingSlots<'a> {
        &self.slots
    }

    pub(super) fn worker_copy_max(&self) -> usize {
        self.worker_copy_max
    }
    pub(super) fn cached(&self, geometry: Geometry) -> Option<ProgramRef> {
        (self.geometry.get() == Some(geometry))
            .then(|| self.program.get())
            .flatten()
    }

    /// # Safety
    /// The owner has retired every ticket and dropped every BoundProgram
    /// borrowing this cache. A current unbound slot lease may remain held.
    /// Device idleness alone does not discharge an accepted reader.
    pub(super) unsafe fn recycle_template(&self) {
        *self.entries.get() = [None];
        *self.pending.get() = None;
        *self.template.get() = None;
        self.program.set(None);
        self.geometry.set(None);
        let (descriptors, push, relocations) = self.template_memory;
        *self.template.get() = Some(TemplateAliases {
            descriptors: &mut *descriptors,
            push: &mut *push,
            relocations: &mut *relocations,
        });
    }

    /// Move the immutable template aliases into the one-time recorder.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner. No recorder or cache operation
    /// currently borrows this frame. A refused recorder must restore the
    /// aliases before another attempt.
    unsafe fn take_template_aliases(&self) -> Result<TemplateAliases<'a>> {
        (&mut *self.template.get()).take().ok_or(Error::State)
    }

    /// Return aliases when recording refused before a template retained them.
    ///
    /// # Safety
    /// The aliases came from `take_template_aliases` on this same frame and no
    /// retained template borrows their slices.
    unsafe fn restore_template_aliases(&self, aliases: TemplateAliases<'a>) -> Result<()> {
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
    unsafe fn slot_aliases<'s>(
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

    /// Borrow the metadata source owned by this exact slot lease.
    ///
    /// # Safety
    /// The caller serializes only while holding `slot`; no other CPU or device
    /// writer may use this slot until the matching prepared Step retires.
    pub(super) unsafe fn slot_rows<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
    ) -> Result<(MappedRange<'a>, &'s [UnsafeCell<u8>])>
    where
        'a: 's,
    {
        let range = slot.storage().rows;
        let aliases = self.slot_aliases(slot)?;
        if aliases.rows.len() as u64 != range.bytes() {
            return Err(Error::Invalid);
        }
        Ok((range, &*aliases.rows))
    }

    /// Borrow the token cells owned by this exact slot lease.
    ///
    /// # Safety
    /// The returned cells are read only after the matching device Step has
    /// completed, and remain retained until that Step ticket is retired.
    pub(super) unsafe fn slot_readback<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
    ) -> Result<(MappedRange<'a>, &'s [UnsafeCell<i64>])>
    where
        'a: 's,
    {
        let range = slot.storage().readback;
        let aliases = self.slot_aliases(slot)?;
        if aliases.readback.is_empty()
            || aliases.readback.len() as u64 * core::mem::size_of::<i64>() as u64 != range.bytes()
        {
            return Err(Error::Invalid);
        }
        Ok((range, &*aliases.readback))
    }

    /// Materialize the original recorder's private storage from one charged
    /// slot.  The relocation trace is returned beside the storage so the same
    /// lease owns every mutable byte used by `Sequence`.
    ///
    /// # Safety
    /// The caller holds `slot`, is the exclusive idle owner and retains the
    /// supplied context windows/local allocation through recording and every
    /// later use of the retained template. `initialize_context` is the real
    /// Channel view requirement, identical at recording and every binding.
    pub(super) unsafe fn slot_recording_storage<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
        windows: DriverWindows,
        local: LocalStorage,
        initialize_context: bool,
    ) -> Result<(Storage<'s>, &'s mut [RelocationSlot])>
    where
        'a: 's,
    {
        let areas = slot.storage();
        let aliases = self.slot_aliases(slot)?;
        let descriptor_source = areas.descriptor_source.ok_or(Error::Invalid)?;
        if aliases.descriptor_source.len() as u64 != descriptor_source.bytes()
            || aliases.push.len() as u64 * 4 != areas.push.bytes()
            || aliases.signal.len() != 1
            || aliases.extra.len() < Timing::BYTES as usize / core::mem::size_of::<u64>()
        {
            return Err(Error::Invalid);
        }
        let timing_range = areas
            .extra
            .ok_or(Error::Invalid)?
            .head(Timing::BYTES)
            .map_err(|_| Error::Invalid)?;
        let timing_cpu: &[UnsafeCell<u64>; 4] =
            aliases.extra[..4].try_into().map_err(|_| Error::Invalid)?;
        let timing = Timing::after_mapping(timing_range, timing_cpu).map_err(retention_error)?;
        let signal_cpu = aliases.signal.first().ok_or(Error::Invalid)?;
        let storage = Storage {
            timing: Some(timing),
            descriptors: areas.descriptors,
            descriptor_source: Some(descriptor_source),
            descriptor_bytes: aliases.descriptor_source,
            push: areas.push,
            push_words: aliases.push,
            signal: areas.signal,
            signal_cpu,
            value: 1,
            windows,
            local,
            initialize_context,
        };
        storage.validate().map_err(retention_error)?;
        Ok((storage, aliases.relocations))
    }

    /// # Safety
    /// Caller holds this slot and excludes every old Program and AP reader.
    /// The resulting node/scratch aliases stay inside that same Step ticket.
    pub(crate) unsafe fn step_storage(
        &self,
        slot: &SlotLease<'_, 'a>,
        layout: &StepStorage,
    ) -> Result<(MappedRange<'a>, *mut u8)> {
        let area = slot.storage().extra.ok_or(Error::State)?;
        let aliases = self.slot_aliases(slot)?;
        if area.bytes() < layout.bytes as u64 || aliases.extra.len() * 8 < layout.bytes {
            return Err(Error::Capacity);
        }
        Ok((area, aliases.extra.as_mut_ptr().cast()))
    }

    /// Retain one complete recording and publish it in the stable cache.
    ///
    /// A retain refusal restores all three charged template aliases. An
    /// install refusal keeps the complete retained template in this frame so
    /// the idle owner can retry without recording or copying it again. Only a
    /// successful install publishes an entry.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner. `recorded`, the
    /// optional COPY port, `slot` and `metadata_destination` describe the same
    /// completed recording. No cache entry, pending template or template-alias
    /// borrow from this frame is live.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn retain_and_install(
        &self,
        graph: &Graph<'_>,
        shape: ShapeClassId,
        recorded: &RecordedProgram<'_>,
        copy_slots: &[CopySlot],
        backing: &'a [MappedRange<'a>],
        slot: &SlotLease<'_, 'a>,
        metadata_destination: MappedRange<'a>,
        geometry: Geometry,
        sampled: bool,
    ) -> Result<ProgramRef> {
        if (&*self.pending.get()).is_some() {
            return Err(Error::State);
        }
        let key = graph
            .template_key(self.identity.image(), shape, None)
            .ok_or(Error::Invalid)?;
        let binding = self.binding_key(slot, metadata_destination, sampled)?;
        let recorded_slot = slot.storage();
        let aliases = self.take_template_aliases()?;
        let template =
            match ProgramTemplate::retain(key, recorded, copy_slots, aliases.into_storage()) {
                Ok(template) => template,
                Err((error, storage)) => {
                    self.restore_template_aliases(TemplateAliases::from_storage(storage))?;
                    return Err(retention_error(error));
                }
            };
        match install(
            &mut *self.entries.get(),
            key,
            template,
            binding,
            recorded_slot,
            backing,
        ) {
            Ok(reference) => {
                self.geometry.set(Some(geometry));
                self.program.set(Some(reference));
                Ok(reference)
            }
            Err((error, template)) => {
                *self.pending.get() = Some(template);
                Err(error)
            }
        }
    }

    /// Record and retain one fixed-geometry dense sampled Program from the
    /// original Qwen encoder. The caller still owns the slot lease and no GPU
    /// submission or Step is created here.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner. `model`, `plan`, Registry,
    /// operands, metadata ranges and `slot` are the same live binding; every
    /// backing remains retained through cache removal and all later Flights.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn record_dense(
        &self,
        model: &Model<'a>,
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
        initialize_context: bool,
        sampled: bool,
    ) -> Result<ProgramRef> {
        let mut rows = 0u32;
        for (index, work) in batch.iter().enumerate() {
            rows = rows.checked_add(work.count).ok_or(Error::Capacity)?;
            if last_rows.get(index).copied() != Some(rows - 1) {
                return Err(Error::Invalid);
            }
        }
        if plan.config.phase > 1
            || plan.config.rows == 0
            || plan.config.rows != rows
            || plan.config.outputs as usize != batch.len()
            || last_rows.len() != batch.len()
            || (plan.config.phase == 1 && batch.iter().any(|work| work.count != 1))
        {
            return Err(Error::Invalid);
        }
        let mut config = plan.config;
        config.tokens = 0; // The explicit readback relocation is a binding, not geometry.
        let geometry = Geometry::Dense(config, sampled);
        // Decode and single-output rows are canonical; hidden passes do not
        // gather. Multi-output prefill embeds its exact last-row Copy walk,
        // so record that layout anew without imposing a cache-size limit.
        if config.phase == 1 || config.outputs == 1 || !sampled {
            if let Some(program) = self.cached(geometry) {
                return Ok(program);
            }
        }
        let mut architecture = [0; crate::qwen3::arch::GRAPH_BYTES];
        let used =
            crate::qwen3::arch::forward(&plan.config, plan.config.outputs, &mut architecture)?;
        let passes = [modelos_core::model::graph::PassShape {
            id: 0,
            rows,
            segments: if sampled { 0b11 } else { 0b01 },
        }];
        let shapes = [modelos_core::model::graph::ShapeClass {
            id: crate::qwen3::arch::DENSE_SAMPLE_CLASS,
            passes: &passes,
        }];
        let graph = Graph::parse(&architecture[..used])?.with_shape_classes(
            &shapes,
            crate::qwen3::arch::DENSE_GRAPH_VERSION,
            crate::qwen3::arch::DENSE_VOCABULARY_ABI,
        )?;
        // prepare_program_step retains the preceding cache until its actual
        // ticket retires. Only this now-idle owner can reuse its CPU arenas.
        if self.program.get().is_some() || (&*self.pending.get()).is_some() {
            self.recycle_template();
        }
        let (mut storage, relocations) =
            self.slot_recording_storage(slot, windows, local, initialize_context)?;
        let upload = InputUpload {
            source: metadata_source,
            destination: metadata_destination,
            bytes: metadata_bytes,
        };
        let (recorded, copy_slot) = model
            .record_native_relocatable(
                plan,
                last_rows,
                registry,
                &mut storage,
                batch,
                operands,
                upload,
                (relocations, slot.storage().readback),
                sampled,
            )
            .map_err(retention_error)?;
        self.retain_and_install(
            &graph,
            crate::qwen3::arch::DENSE_SAMPLE_CLASS,
            &recorded,
            &[copy_slot],
            &[],
            slot,
            metadata_destination,
            geometry,
            sampled,
        )
    }

    /// Materialize the retained Program in the caller's unique slot.
    /// Metadata remains a declared COPY dependency; the returned ticket owns
    /// the slot until its real Step drains or the caller abandons it.
    ///
    /// # Safety
    /// `program` was installed by this frame, the current domain is unchanged,
    /// and every Mapping remains retained through the returned BoundProgram.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn bind_program<'s>(
        &'s self,
        program: ProgramRef,
        slot: SlotLease<'s, 'a>,
        metadata_destination: MappedRange<'a>,
        copies: &[CopyOperands],
        windows: DriverWindows,
        local: LocalStorage,
        initialize_context: bool,
        workers: &'s [&'s gpu::program::CoherentFlag<'a>],
        sampled: bool,
    ) -> Result<BoundProgram<'s, 'a, 's>>
    where
        'a: 's,
    {
        let binding = self.binding_key(&slot, metadata_destination, sampled)?;
        let (storage, _) =
            self.slot_recording_storage(&slot, windows, local, initialize_context)?;
        bind(
            &*self.entries.get(),
            program,
            binding,
            slot,
            storage,
            copies,
            workers,
        )
    }
}

/// Immutable CPU sources retained for the first complete dense recording.
struct TemplateAliases<'a> {
    descriptors: &'a mut [u8],
    push: &'a mut [u32],
    relocations: &'a mut [RelocationSlot],
}

impl<'a> TemplateAliases<'a> {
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
struct SlotAliases<'a> {
    // Retained to keep the charged CPU aliases exclusive while device ranges
    // borrow the corresponding Mapping values.
    rows: &'a mut [UnsafeCell<u8>],
    descriptor_source: &'a mut [u8],
    push: &'a mut [u32],
    readback: &'a mut [UnsafeCell<i64>],
    signal: &'a mut [UnsafeCell<u32>],
    relocations: &'a mut [RelocationSlot],
    extra: &'a mut [UnsafeCell<u64>],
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
