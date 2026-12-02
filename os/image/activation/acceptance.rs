// SPDX-License-Identifier: MIT
//! NativeAcceptance returns the original fenced compiler binding to its caller.
//! The resource Step initializes model state; coherent command Objects need
//! their own real MMU fences. No new GPU packet, Step or owner loop is invented.
use super::resources::Resources;
use super::{region, retirement::Allocation};
use crate::memory::state::transfer::MappedRange;
use crate::{
    gpu::device::{channels::Taken, slots::SlotStep, space::Space},
    resources::SlotBatch,
    gpu::{
        execution::Flight,
        page_tables::Mapping,
        program::Storage,
    },
    memory::{Kind, Tier},
    model::activation::{BindFailure, ExecutionLayout},
    model::runtime::Binding,
    memory::{CoherentRam, MemoryRegion},
    Error, Result,
};
use core::{
    alloc::Layout,
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};

// Format roles: descriptor source, push/signal, model scratch, VRAM
// descriptors, and the existing model argument frame's coherent RAM alias.
use crate::model::activation::ACCEPTANCE_MAPS as MAPS;

struct MetadataLayout {
    allocation: Layout,
    slots: usize,
    refs: usize,
    flights: usize,
    arguments: usize,
}

#[cfg(test)]
#[path = "acceptance_tests.rs"]
mod tests;

fn pages(bytes: usize) -> Result<usize> {
    bytes
        .checked_add(4095)
        .map(|n| n & !4095)
        .ok_or(Error::Capacity)
}
// Match physical and virtual alignment so the original PageTables can use
// large leaves for a descriptor body's full granules and small leaves only
// for its tail. A large Image's descriptors must not consume a small-leaf
// table Object for every 2 MiB in each of its source/destination mappings.
fn descriptor_alignment(bytes: usize) -> usize {
    let granule = crate::gpu::page_tables::backing_geometry().granule as usize;
    if bytes >= granule {
        granule
    } else {
        4096
    }
}
/// Retains every command Object, mapping and refused Binding through recovery.
/// A successful bind transfers the original Channel and compiler to Core only.
#[must_use = "Keep command and Mapping owners through the last accepted reader or actual reset"]
pub(crate) struct Acceptance {
    metadata: Option<MemoryRegion<CoherentRam>>,
    arguments: usize,
    arenas: [Option<MemoryRegion<CoherentRam>>; MAPS],
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    flights: *mut Flight,
    depth: usize,
    compute_units: u32,
    mapped: usize,
    map: SlotStep,
    prepare_mappings: usize,
    preparation_initialized: bool,
    upstream: &'static [&'static Mapping],
    pub(crate) execution: ExecutionLayout,
    binding: Option<Binding<'static>>,
    refused_channel: Option<Taken<'static>>,
    failed: Option<Error>,
    instance: u64,
    image_key: u64,
    image_object: crate::memory::ObjectId,
    done: bool,
    started: u64,
    weights_done: bool,
    weights_waited: bool,
}
impl Acceptance {
    fn metadata_layout(
        execution: ExecutionLayout,
        upstream: usize,
        prepare_mappings: usize,
        depth: usize,
    ) -> Result<MetadataLayout> {
        let (slots, end) = region(0, MAPS, size_of::<Allocation>(), align_of::<Allocation>())?;
        let (refs, end) = region(
            end,
            upstream
                .checked_add(MAPS)
                .and_then(|count| count.checked_add(prepare_mappings))
                .ok_or(Error::Capacity)?,
            size_of::<&Mapping>(),
            align_of::<&Mapping>(),
        )?;
        let (flights, end) = region(end, depth, size_of::<Flight>(), align_of::<Flight>())?;
        let (arguments, end) = region(end, 1, execution.frame.size(), execution.frame.align())?;
        let bytes = pages(end)?;
        let alignment = descriptor_alignment(bytes)
            .max(align_of::<Allocation>())
            .max(align_of::<Flight>())
            .max(execution.frame.align());
        Ok(MetadataLayout {
            allocation: Layout::from_size_align(bytes, alignment).map_err(|_| Error::Capacity)?,
            slots,
            refs,
            flights,
            arguments,
        })
    }
    /// The SAME workspace and descriptor requests prepare makes, before any
    /// command storage, mapping or model channel is consumed.
    pub(crate) fn device_bytes(execution: ExecutionLayout) -> Result<[Option<(u64, u64)>; 2]> {
        let workspace = super::large(execution.workspace_bytes)?;
        Ok([
            Some((workspace, 2 << 20)),
            execution.staging.map(|staging| -> Result<_> {
                let bytes = pages(staging.descriptors)?;
                Ok((bytes as u64, descriptor_alignment(bytes) as u64))
            }).transpose()?,
        ])
    }
    fn execution(resources: &Resources<'static>) -> Result<ExecutionLayout> {
        let bank = resources.registry()?.largest_constant_bank().ok_or(Error::Invalid)?;
        resources.model().execution_layout(bank, resources.compute_units()?)
    }
    pub(crate) fn room_requests(
        resources: &Resources<'static>,
    ) -> Result<impl Iterator<Item = (Tier, crate::memory::Ask)> + Clone> {
        Ok(Self::device_bytes(Self::execution(resources)?)?
            .into_iter()
            .flatten()
            .map(|a| (Tier::Vram, crate::memory::Ask::from(a))))
    }
    /// # Safety
    /// Called by the serialized original entry after Resources' complete Step.
    /// Resources, Space, Code and all upstream Objects remain pinned; this owner
    /// alone may write its coherent command arenas until the accepted Step ends.
    pub unsafe fn new(
        resources: &Resources<'static>,
        space: &mut Space<'_>,
        image_object: crate::memory::ObjectId,
        now: u64,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let upstream = resources.mappings().map_err(|e| (e, None))?;
        let execution = Self::execution(resources).map_err(|e| (e, None))?;
        let depth = resources.channel_depth();
        let compute_units = resources.compute_units().map_err(|e| (e, None))?;
        let prepare_mappings = resources.preparation_mapping_count();
        let mut this = Self {
            metadata: None,
            arguments: 0,
            arenas: [const { None }; MAPS],
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            flights: ptr::null_mut(),
            depth,
            compute_units,
            mapped: 0,
            map: SlotStep::default(),
            prepare_mappings,
            preparation_initialized: false,
            upstream,
            execution,
            binding: None,
            refused_channel: None,
            failed: None,
            instance: resources.instance(),
            image_key: resources.model().facts().key,
            image_object,
            done: false,
            started: now,
            weights_done: false,
            weights_waited: false,
        };
        match this.prepare(resources, space) {
            Ok(()) => Ok(this),
            Err(e) => {
                this.failed = Some(e);
                Err((e, Some(this)))
            }
        }
    }
    unsafe fn prepare(
        &mut self,
        resources: &Resources<'static>,
        space: &mut Space<'_>,
    ) -> Result<()> {
        let backing = Self::metadata_layout(
            self.execution,
            self.upstream.len(),
            self.prepare_mappings,
            self.depth,
        )?;
        self.metadata = Some(
            MemoryRegion::allocate(
                4,
                backing.allocation.size() as u64,
                backing.allocation.align() as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        self.arguments = backing.arguments;
        let cpu = self.metadata.as_ref().unwrap().pointer();
        self.slots = cpu.add(backing.slots).cast();
        self.refs = cpu.add(backing.refs).cast();
        self.flights = cpu.add(backing.flights).cast();
        // A zero-sized frame is a model with no argument block of its own
        // (Flash: its views are the Live port's arrays), so nothing to fill.
        if self.execution.frame.size() != 0 {
            resources.model().initialize_arguments(
                resources.registry()?,
                core::slice::from_raw_parts_mut(
                    cpu.add(backing.arguments),
                    self.execution.frame.size(),
                ),
                resources.kv_range()?,
                resources.kv_stride(),
            )?;
        }
        for i in 0..MAPS {
            self.slots.add(i).write(Allocation::new());
        }
        if let Some(layout) = self.execution.staging {
            let push = layout
                .push_words
                .checked_mul(4)
                .and_then(|n| n.checked_add(4 + 32 + 15))
                .ok_or(Error::Capacity)?;
            for (i, bytes) in [layout.descriptors, push].into_iter().enumerate() {
                let bytes = pages(bytes)?;
                let alignment = if i == 0 {
                    descriptor_alignment(bytes) as u64
                } else {
                    4096
                };
                let ram =
                    MemoryRegion::allocate(4, bytes as u64, alignment).map_err(|_| Error::Capacity)?;
                self.arenas[i] = Some(ram);
                (*self.slots.add(i)).id = Some(self.arenas[i].as_ref().unwrap().object());
                ptr::write_bytes(self.arenas[i].as_ref().unwrap().pointer(), 0, bytes);
                // Store the charged Object before any fallible VA/MMU operation.
                (*self.slots.add(i)).reservation = Some(
                    space
                        .reserve_object(self.arenas[i].as_ref().unwrap().object(), alignment)
                        .map_err(|_| Error::Capacity)?,
                );
            }
        }
        let [workspace, descriptors] =
            Self::device_bytes(self.execution)?;
        let (bytes, workspace_alignment) = workspace.unwrap();
        (*self.slots.add(2)).id = Some(
            space
                .allocate(Kind::Tensor, Tier::Vram, bytes, workspace_alignment)
                .map_err(|_| Error::Capacity)?,
        );
        (*self.slots.add(2)).reservation = Some(
            space
                .reserve_object((*self.slots.add(2)).id.unwrap(), workspace_alignment)
                .map_err(|_| Error::Capacity)?,
        );
        if let Some((bytes, alignment)) = descriptors {
            (*self.slots.add(3)).id = Some(
                space
                    .allocate(Kind::Program, Tier::Vram, bytes, alignment)
                    .map_err(|_| Error::Capacity)?,
            );
            (*self.slots.add(3)).reservation = Some(
                space
                    .reserve_object((*self.slots.add(3)).id.unwrap(), alignment)
                    .map_err(|_| Error::Capacity)?,
            );
        }
        if self.execution.frame.size() != 0 {
            let metadata = self.metadata.as_ref().unwrap();
            (*self.slots.add(4)).id = Some(metadata.object());
            (*self.slots.add(4)).reservation = Some(
                space
                    .reserve_object(metadata.object(), backing.allocation.align() as u64)
                    .map_err(|_| Error::Capacity)?,
            );
        }
        Ok(())
    }
    unsafe fn mapping(&self, i: usize) -> Result<&'static Mapping> {
        (*self.slots.add(i))
            .mapped
            .as_ref()
            .map(|m| m.mapping())
            .ok_or(Error::State)
    }
    /// Progress the original MMU tickets, then prepare the original model binding.
    /// Failure retains the exact pending mappings, Channel or returned Binding.
    /// # Safety
    /// Same serialized pin/exclusion contract as new, through accepted drainage.
    pub unsafe fn poll(
        &mut self,
        resources: &mut Resources<'static>,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        let result = (|| {
            if !self.prepare_weights(now, || resources.model().poll_weights())? {
                return Ok(false);
            }
            self.advance(resources, space)
        })();
        if let Err(e) = result {
            self.failed = Some(e);
        }
        result
    }
    fn prepare_weights(&mut self, now: u64, poll: impl FnOnce() -> Result<bool>) -> Result<bool> {
        if self.weights_done {
            return Ok(true);
        }
        if !poll()? {
            self.weights_waited = true;
            return Ok(false);
        }
        self.weights_done = true;
        if self.weights_waited {
            // No Acceptance map was posted while preparation waited. Start
            // its original device watchdog once, at the first MMU phase;
            // immediate-ready models keep their original deadline unchanged.
            self.started = now;
        }
        Ok(true)
    }
    unsafe fn advance(
        &mut self,
        resources: &mut Resources<'static>,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        resources.realize_experts()?;
        let count = MAPS;
        if self.mapped != count {
            if !self.map.map(SlotBatch::new(self.slots, 0, count), space)? {
                return Ok(false);
            }
            self.mapped = count;
        }
        for (i, m) in self.upstream.iter().enumerate() {
            self.refs.add(i).write(*m);
        }
        let mut map_count = self.upstream.len();
        for i in 0..MAPS {
            if let Some(mapping) = (*self.slots.add(i)).mapped.as_ref() {
                self.refs.add(map_count).write(mapping.mapping());
                map_count += 1;
            }
        }
        let preparation_mappings = resources.preparation_mappings()?;
        for mapping in preparation_mappings.into_iter().flatten() {
            self.refs.add(map_count).write(mapping);
            map_count += 1;
        }
        let maps = core::slice::from_raw_parts(self.refs, map_count);
        if self.execution.frame.size() != 0 {
            resources.model().bind_argument_mapping(
                MappedRange::new(
                    self.mapping(4)?,
                    self.arguments as u64,
                    self.execution.frame.size() as u64,
                ),
            )?;
        }
        let storage = self.execution.staging.map(|layout| -> Result<_> {
            let desc = self.arenas[0].as_ref().unwrap();
            let push = self.arenas[1].as_ref().unwrap();
            let signal_offset = push.physical().bytes - 4;
            let timing_offset = (signal_offset - 32) & !15;
            let timing = crate::gpu::program::Timing::after_mapping(
                MappedRange::new(self.mapping(1)?, timing_offset, 32),
                &*push
                    .pointer()
                    .add(timing_offset as usize)
                    .cast::<[UnsafeCell<u64>; 4]>(),
            )
            .map_err(|_| Error::Invalid)?;
            Ok(Storage {
                timing: Some(timing),
                descriptors: MappedRange::new(self.mapping(3)?, 0, layout.descriptors as u64),
                descriptor_source: Some(
                    MappedRange::new(self.mapping(0)?, 0, layout.descriptors as u64),
                ),
                descriptor_bytes: core::slice::from_raw_parts_mut(
                    desc.pointer(),
                    layout.descriptors,
                ),
                push: MappedRange::new(self.mapping(1)?, 0, layout.push_words as u64 * 4),
                push_words: core::slice::from_raw_parts_mut(
                    push.pointer().cast(),
                    layout.push_words,
                ),
                signal: MappedRange::new(self.mapping(1)?, signal_offset, 4),
                signal_cpu: &*push
                    .pointer()
                    .add(signal_offset as usize)
                    .cast::<UnsafeCell<u32>>(),
                value: 1,
                windows: resources.windows()?,
                local: resources.local()?,
                initialize_context: true,
            })
        }).transpose()?;
        // CPU writes to the exact source/command aliases precede GPPut. The
        // same Program uploads descriptors to the retained VRAM Mapping and
        // acquires its real CE release before the first compute root.
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        let scratch = MappedRange::new(self.mapping(2)?, 0, self.execution.workspace_bytes);
        self.bind_prepared(resources, storage, maps, scratch)
    }
    /// Finish the original prepared handoff after all command/MMU mappings.
    unsafe fn bind_prepared(
        &mut self,
        resources: &mut Resources<'static>,
        storage: Option<Storage<'static>>,
        maps: &'static [&'static Mapping],
        scratch: MappedRange<'static>,
    ) -> Result<bool> {
        let registry = resources.registry()?;
        let model = resources.model();
        let (windows, local) = match storage.as_ref() {
            Some(storage) => (storage.windows, storage.local),
            None => (resources.windows()?, resources.local()?),
        };
        let kv_slots = resources.kv_slots();
        let preparation = if self.preparation_initialized {
            None
        } else {
            resources.preparation_handoff()?
        };
        let Taken { id, channel, .. } = resources.take_channel()?;
        let activation = match resources.completed_step() {
            Ok(activation) => activation,
            Err(error) => {
                self.refused_channel = Some(resources.original_channel(channel));
                return Err(error);
            }
        };
        if let Some(handoff) = preparation {
            if let Err(error) =
                model.initialize_program_preparation(activation, self.image_object, handoff)
            {
                self.refused_channel = Some(resources.original_channel(channel));
                return Err(error);
            }
            self.preparation_initialized = true;
        }
        match model.bind_execution(
            channel,
            id,
            core::slice::from_raw_parts_mut(self.flights, self.depth),
            registry,
            windows,
            local,
            storage,
            maps,
            scratch,
            kv_slots,
            self.compute_units,
        ) {
            Ok(binding) => {
                self.binding = Some(binding);
                self.done = true;
                Ok(true)
            }
            Err(BindFailure::Channel(e, channel)) => {
                self.refused_channel = Some(resources.original_channel(channel));
                Err(e)
            }
            Err(BindFailure::Binding(e, binding)) => {
                self.binding = Some(binding);
                Err(e)
            }
        }
    }
    /// Return the original model binding after every resource/MMU fence.
    /// The caller owns registry publication and must retain a refused binding.
    pub fn take_binding(&mut self) -> Result<Binding<'static>> {
        self.binding.take().ok_or(Error::State)
    }
    /// Retain the same failed publication, including its channel/operand views.
    pub(crate) fn refuse_binding(&mut self, error: Error, binding: Binding<'static>) {
        self.binding = Some(binding);
        self.failed = Some(error);
    }
    /// A refused binding never enters Engine. Poll its own detach and retain
    /// the original Binding and backing until the Runtime returns the Channel.
    pub(crate) fn detach_refused_binding(&mut self) -> Option<crate::Channel<'static>> {
        self.failed?;
        let channel = self.binding.as_mut()?.detach().ok()?;
        self.binding = None;
        Some(channel)
    }
    /// This resource owner prepared the binding; only Engine may publish Ready.
    pub fn is_prepared(&self) -> bool {
        self.done && self.failed.is_none()
    }
    /// Whether this stage still holds the binding it prepared. A completed
    /// stage whose binding a previous activation took is prepared but cannot
    /// hand one out again.
    pub fn has_binding(&self) -> bool {
        self.binding.is_some()
    }
    /// The actual Image identity bound to this same registered Instance.
    pub fn image_key(&self) -> u64 {
        self.image_key
    }
    /// Logical scratch extent covered by this activation's actual Mapping.
    /// Actual live GSP compute count used by the original library recipes.
    pub fn compute_units(&self) -> u32 {
        self.compute_units
    }
    pub fn workspace_bytes(&self) -> u64 {
        self.execution.workspace_bytes
    }
    pub fn instance(&self) -> u64 {
        self.instance
    }
    /// Retire original allocation/mapping owners after the model detached.
    /// # Safety
    /// All old compiler/CPU views and accepted work have drained; retain this
    /// original frame and every refused owner through uncertainty or reset.
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        self.done = false;
        if !self.map.unmap(SlotBatch::new(self.slots, 0, self.mapped), space)? {
            return Ok(false);
        }
        self.mapped = 0;
        for owner in &mut self.arenas {
            super::retirement::buffer(owner)?;
        }
        super::retirement::buffer(&mut self.metadata)?;
        Ok(true)
    }
}

