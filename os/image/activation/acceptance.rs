// SPDX-License-Identifier: MIT
//! NativeAcceptance returns the original fenced compiler binding to its caller.
//! The resource Step initializes model state; coherent command Objects need
//! their own real MMU fences. No new GPU packet, Step or owner loop is invented.
use super::resources::Resources;
use super::retirement::Allocation;
use crate::memory::state::transfer::MappedRange;
use crate::{
    gpu::device::{channels::Taken, space::Space},
    gpu::{
        execution::Flight,
        page_tables::Mapping,
        program::{StagingLayout, Storage},
    },
    memory::{Kind, Tier},
    model::activation::{BindFailure, ExecutionLayout},
    model::runtime::Binding,
    platform::objects::RamBuffer,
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

fn place(at: usize, count: usize, bytes: usize, alignment: usize) -> Result<(usize, usize)> {
    let start = at
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
        .ok_or(Error::Capacity)?;
    let end = count
        .checked_mul(bytes)
        .and_then(|n| start.checked_add(n))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(Error::Capacity)?;
    Ok((start, end))
}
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
    metadata: Option<RamBuffer>,
    arguments: usize,
    arenas: [Option<RamBuffer>; MAPS],
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    flights: *mut Flight,
    depth: usize,
    compute_units: u32,
    mapped: usize,
    prepare_mappings: usize,
    preparation_initialized: bool,
    upstream: &'static [&'static Mapping],
    layout: StagingLayout,
    execution: ExecutionLayout,
    binding: Option<Binding<'static>>,
    refused_channel: Option<Taken<'static>>,
    failed: Option<Error>,
    bind_step: &'static core::ffi::CStr,
    mmu_error: Option<crate::memory::Error>,
    instance: u64,
    image_key: u64,
    image_object: crate::memory::ObjectId,
    instance_object: crate::memory::ObjectId,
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
        let (slots, end) = place(0, MAPS, size_of::<Allocation>(), align_of::<Allocation>())?;
        let (refs, end) = place(
            end,
            upstream
                .checked_add(MAPS)
                .and_then(|count| count.checked_add(prepare_mappings))
                .ok_or(Error::Capacity)?,
            size_of::<&Mapping>(),
            align_of::<&Mapping>(),
        )?;
        let (flights, end) = place(end, depth, size_of::<Flight>(), align_of::<Flight>())?;
        let (arguments, end) = place(end, 1, execution.frame.size(), execution.frame.align())?;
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
    pub(crate) fn device_bytes(execution: ExecutionLayout) -> Result<[(u64, u64); 2]> {
        let workspace = execution
            .workspace_bytes
            .checked_add((2 << 20) - 1)
            .map(|bytes| bytes & !((2 << 20) - 1))
            .ok_or(Error::Capacity)?;
        let descriptors = pages(execution.staging.descriptors)?;
        Ok([
            (workspace, 2 << 20),
            (descriptors as u64, descriptor_alignment(descriptors) as u64),
        ])
    }
    fn needs_room_in<const O: usize, const R: usize>(
        execution: ExecutionLayout,
        memory: &crate::memory::ObjectMemory<O, R>,
    ) -> Result<bool> {
        let device_room = memory
            .needs_room_for_asks(
                Tier::Vram,
                Self::device_bytes(execution)?
                    .into_iter()
                    .map(|request| Ok(request.into())),
            )
            .map_err(|_| Error::Capacity)?;
        // prepare also retains metadata, descriptor source and push/signal RAM.
        Ok(device_room || memory.occupancy().1 < 5)
    }
    pub(crate) fn room_requests(resources: &Resources<'static>) -> Result<[(u64, u64); 2]> {
        let execution = resources
            .model()
            .execution_layout_for_device(resources.registry()?, resources.compute_units()?)?;
        Self::device_bytes(execution)
    }
    pub(crate) fn needs_room(resources: &Resources<'static>) -> Result<bool> {
        let execution = resources
            .model()
            .execution_layout_for_device(resources.registry()?, resources.compute_units()?)?;
        unsafe {
            crate::platform::objects::with_memory(|memory| Self::needs_room_in(execution, memory))
        }
    }
    /// # Safety
    /// Called by the serialized original entry after Resources' complete Step.
    /// Resources, Space, Code and all upstream Objects remain pinned; this owner
    /// alone may write its coherent command arenas until the accepted Step ends.
    pub unsafe fn new(
        resources: &Resources<'static>,
        space: &mut Space<'_>,
        image_object: crate::memory::ObjectId,
        instance_object: crate::memory::ObjectId,
        now: u64,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let upstream = resources.mappings().map_err(|e| (e, None))?;
        let registry = resources.registry().map_err(|e| (e, None))?;
        let execution = resources
            .model()
            .execution_layout_for_device(
                registry,
                resources.compute_units().map_err(|e| (e, None))?,
            )
            .map_err(|e| (e, None))?;
        let layout = execution.staging;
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
            prepare_mappings,
            preparation_initialized: false,
            upstream,
            layout,
            execution,
            binding: None,
            refused_channel: None,
            failed: None,
            bind_step: c"prepare",
            mmu_error: None,
            instance: resources.instance(),
            image_key: resources.model().facts().key,
            image_object,
            instance_object,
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
            RamBuffer::allocate(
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
        for i in 0..self.depth {
            self.flights.add(i).write(Flight::FREE);
        }
        let push = self
            .layout
            .push_words
            .checked_mul(4)
            .and_then(|n| n.checked_add(4 + 32 + 15))
            .ok_or(Error::Capacity)?;
        for (i, bytes) in [self.layout.descriptors, push].into_iter().enumerate() {
            let bytes = pages(bytes)?;
            let alignment = if i == 0 {
                descriptor_alignment(bytes) as u64
            } else {
                4096
            };
            let ram =
                RamBuffer::allocate(4, bytes as u64, alignment).map_err(|_| Error::Capacity)?;
            self.arenas[i] = Some(ram);
            (*self.slots.add(i)).id = Some(self.arenas[i].as_ref().unwrap().object());
            ptr::write_bytes(self.arenas[i].as_ref().unwrap().pointer(), 0, bytes);
            // Store the charged Object before any fallible VA/MMU operation.
            (*self.slots.add(i)).reservation = Some(
                space
                    .reserve_object(self.arenas[i].as_ref().unwrap().object(), alignment)
                    .map_err(|e| {
                        self.mmu_error = Some(e);
                        Error::Capacity
                    })?,
            );
        }
        let [(bytes, workspace_alignment), (descriptor_bytes, descriptor_alignment)] =
            Self::device_bytes(self.execution)?;
        (*self.slots.add(2)).id = Some(
            space
                .allocate(Kind::Tensor, Tier::Vram, bytes, workspace_alignment)
                .map_err(|e| {
                    self.mmu_error = Some(e);
                    Error::Capacity
                })?,
        );
        (*self.slots.add(2)).reservation = Some(
            space
                .reserve_object((*self.slots.add(2)).id.unwrap(), workspace_alignment)
                .map_err(|e| {
                    self.mmu_error = Some(e);
                    Error::Capacity
                })?,
        );
        let bytes = descriptor_bytes;
        let alignment = descriptor_alignment;
        (*self.slots.add(3)).id = Some(
            space
                .allocate(Kind::Program, Tier::Vram, bytes, alignment)
                .map_err(|e| {
                    self.mmu_error = Some(e);
                    Error::Capacity
                })?,
        );
        (*self.slots.add(3)).reservation = Some(
            space
                .reserve_object((*self.slots.add(3)).id.unwrap(), alignment)
                .map_err(|e| {
                    self.mmu_error = Some(e);
                    Error::Capacity
                })?,
        );
        if self.execution.frame.size() != 0 {
            let metadata = self.metadata.as_ref().unwrap();
            (*self.slots.add(4)).id = Some(metadata.object());
            (*self.slots.add(4)).reservation = Some(
                space
                    .reserve_object(metadata.object(), backing.allocation.align() as u64)
                    .map_err(|e| {
                        self.mmu_error = Some(e);
                        Error::Capacity
                    })?,
            );
        }
        Ok(())
    }
    fn map_count(&self) -> usize {
        if self.execution.frame.size() == 0 {
            MAPS - 1
        } else {
            MAPS
        }
    }
    fn validate_preparation_mapping_count<const N: usize>(
        mappings: &[Option<&Mapping>; N],
        expected: usize,
    ) -> Result<()> {
        if mappings.iter().flatten().count() == expected {
            Ok(())
        } else {
            Err(Error::State)
        }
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
            self.bind_step = c"instance";
            if resources.instance() != self.instance {
                return Err(Error::Stale);
            }
            if !self.prepare_weights(now, || resources.model().poll_weights())? {
                return Ok(false);
            }
            self.advance(resources, space, now)
        })();
        if let Err(e) = result {
            self.failed = Some(e);
        }
        result
    }
    fn prepare_weights(&mut self, now: u64, poll: impl FnOnce() -> Result<bool>) -> Result<bool> {
        self.bind_step = c"weights";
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
        now: u64,
    ) -> Result<bool> {
        self.bind_step = c"watchdog";
        if now.saturating_sub(self.started) > 120_000_000_000 {
            return Err(Error::Quarantined);
        }
        self.bind_step = c"expert_pins";
        resources.realize_experts()?;
        self.bind_step = c"maps";
        while self.mapped < self.map_count() {
            let slot = &mut *self.slots.add(self.mapped);
            match slot.map_step(space) {
                Ok(true) => self.mapped += 1,
                Ok(false) => return Ok(false),
                Err((e, _)) => {
                    self.mmu_error = Some(e);
                    return Err(Error::Engine);
                }
            }
        }
        self.bind_step = c"mapping_views";
        for (i, m) in self.upstream.iter().enumerate() {
            self.refs.add(i).write(*m);
        }
        for i in 0..self.map_count() {
            self.refs
                .add(self.upstream.len() + i)
                .write(self.mapping(i)?);
        }
        let mut map_count = self.upstream.len() + self.map_count();
        let preparation_mappings = resources.preparation_mappings()?;
        Self::validate_preparation_mapping_count(&preparation_mappings, self.prepare_mappings)?;
        for mapping in preparation_mappings.into_iter().flatten() {
            self.refs.add(map_count).write(mapping);
            map_count += 1;
        }
        let maps = core::slice::from_raw_parts(self.refs, map_count);
        self.bind_step = c"argument_mapping";
        if self.execution.frame.size() != 0 {
            resources.model().bind_argument_mapping(
                MappedRange::new(
                    self.mapping(4)?,
                    self.arguments as u64,
                    self.execution.frame.size() as u64,
                )
                .map_err(|_| Error::Invalid)?,
            )?;
        }
        self.bind_step = c"command_storage";
        let desc = self.arenas[0].as_ref().unwrap();
        let push = self.arenas[1].as_ref().unwrap();
        let signal_offset = push.physical().bytes - 4;
        let timing_offset = (signal_offset - 32) & !15;
        let timing = crate::gpu::program::Timing::after_mapping(
            MappedRange::new(self.mapping(1)?, timing_offset, 32).map_err(|_| Error::Invalid)?,
            &*push
                .pointer()
                .add(timing_offset as usize)
                .cast::<[UnsafeCell<u64>; 4]>(),
        )
        .map_err(|_| Error::Invalid)?;
        let storage = Storage {
            timing: Some(timing),
            descriptors: MappedRange::new(self.mapping(3)?, 0, self.layout.descriptors as u64)
                .map_err(|_| Error::Invalid)?,
            descriptor_source: Some(
                MappedRange::new(self.mapping(0)?, 0, self.layout.descriptors as u64)
                    .map_err(|_| Error::Invalid)?,
            ),
            descriptor_bytes: core::slice::from_raw_parts_mut(
                desc.pointer(),
                self.layout.descriptors,
            ),
            push: MappedRange::new(self.mapping(1)?, 0, self.layout.push_words as u64 * 4)
                .map_err(|_| Error::Invalid)?,
            push_words: core::slice::from_raw_parts_mut(
                push.pointer().cast(),
                self.layout.push_words,
            ),
            signal: MappedRange::new(self.mapping(1)?, signal_offset, 4)
                .map_err(|_| Error::Invalid)?,
            signal_cpu: &*push
                .pointer()
                .add(signal_offset as usize)
                .cast::<UnsafeCell<u32>>(),
            value: 1,
            windows: resources.windows()?,
            local: resources.local()?,
            initialize_context: true,
        };
        self.bind_step = c"storage_validate";
        storage.validate().map_err(|_| Error::Invalid)?;
        // CPU writes to the exact source/command aliases precede GPPut. The
        // same Program uploads descriptors to the retained VRAM Mapping and
        // acquires its real CE release before the first compute root.
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        self.bind_step = c"workspace";
        let scratch = MappedRange::new(self.mapping(2)?, 0, self.execution.workspace_bytes)
            .map_err(|_| Error::Invalid)?;
        self.bind_prepared(resources, space.metadata_object(), storage, maps, scratch)
    }
    /// Finish the original prepared handoff after all command/MMU mappings.
    unsafe fn bind_prepared(
        &mut self,
        resources: &mut Resources<'static>,
        space_object: crate::memory::ObjectId,
        storage: Storage<'static>,
        maps: &'static [&'static Mapping],
        scratch: MappedRange<'static>,
    ) -> Result<bool> {
        self.bind_step = c"registry";
        let registry = resources.registry()?;
        let model = resources.model();
        let kv_slots = resources.kv_slots();
        self.bind_step = c"preparation_handoff";
        let preparation = if self.preparation_initialized {
            None
        } else {
            resources.preparation_handoff()?
        };
        self.bind_step = c"resource_fence";
        resources.completed_step()?;
        self.bind_step = c"take_channel";
        let Taken { id, channel, .. } = resources.take_channel()?;
        self.bind_step = c"resource_fence";
        let activation = match resources.completed_step() {
            Ok(activation) => activation,
            Err(error) => {
                self.refused_channel = Some(resources.original_channel(channel));
                return Err(error);
            }
        };
        let activation_id = crate::ActivationStep::activation_id(activation);
        if let Some(handoff) = preparation {
            let prepared = (|| {
                let (context_object, channel_object) =
                    channel.binding_objects().ok_or(Error::State)?;
                let identity = self.program_binding_identity(
                    activation_id,
                    space_object,
                    context_object,
                    channel_object,
                )?;
                model.initialize_program_preparation(
                    activation_id,
                    crate::model::PreparationBinding::new(handoff, identity),
                )
            })();
            if let Err(error) = prepared {
                self.refused_channel = Some(resources.original_channel(channel));
                return Err(error);
            }
            self.preparation_initialized = true;
        }
        self.bind_step = c"model_bind";
        match model.bind_execution(
            activation,
            channel,
            id,
            core::slice::from_raw_parts_mut(self.flights, self.depth),
            registry,
            storage,
            maps,
            scratch,
            kv_slots,
            self.compute_units,
        ) {
            Ok(binding) => {
                self.binding = Some(binding);
                self.done = true;
                self.bind_step = c"prepared";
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
        if !self.is_prepared() {
            return Err(Error::State);
        }
        self.bind_step = c"take_binding";
        self.binding.take().ok_or(Error::State)
    }
    /// Retain the same failed publication, including its channel/operand views.
    pub(crate) fn refuse_binding(&mut self, error: Error, binding: Binding<'static>) {
        self.binding = Some(binding);
        self.failed = Some(error);
        self.bind_step = c"publication";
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
    /// Assemble the complete Program identity only from capabilities issued
    /// by the owners that remain live through this Acceptance. The caller
    /// obtains the Space/Context/Channel objects from those GPU owners; this
    /// stage supplies the Image and Instance objects it retained at creation.
    pub fn program_binding_identity(
        &self,
        slot_owner: u64,
        space_object: crate::memory::ObjectId,
        context_object: crate::memory::ObjectId,
        channel_object: crate::memory::ObjectId,
    ) -> Result<crate::model::ProgramBindingIdentity> {
        use crate::model::program::BindingDomain;

        let domain = BindingDomain::new(
            slot_owner,
            self.instance_object,
            space_object,
            context_object,
            channel_object,
        )?;
        crate::model::ProgramBindingIdentity::new(self.image_object, domain)
    }
    /// Exact charged command extent, not an executed model Program.
    pub fn layout(&self) -> StagingLayout {
        self.layout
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
    /// Last real Acceptance operation, retained on failure on the existing
    /// bind_error line. Map completion alone does not qualify a model bind.
    pub(crate) fn bind_step(&self) -> &'static core::ffi::CStr {
        self.bind_step
    }
    pub fn errors(&self) -> (usize, Option<crate::memory::Error>) {
        (self.mapped, self.mmu_error)
    }
    /// Retire original allocation/mapping owners after the model detached.
    /// # Safety
    /// All old compiler/CPU views and accepted work have drained; retain this
    /// original frame and every refused owner through uncertainty or reset.
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<super::retirement::Retirement>,
    ) -> Result<bool> {
        if self.binding.is_some() || self.refused_channel.is_some() {
            return Err(Error::State);
        }
        self.done = false;
        if !super::retirement::allocations(self.slots, &mut self.mapped, space, next, last)? {
            return Ok(false);
        }
        for owner in &mut self.arenas {
            super::retirement::buffer(owner)?;
        }
        super::retirement::buffer(&mut self.metadata)?;
        Ok(true)
    }
}

#[cfg(test)]
impl Acceptance {
    pub(crate) unsafe fn joined_fixture(
        resources: &mut Resources<'static>,
        storage: Storage<'static>,
        maps: &'static [&'static Mapping],
        scratch: MappedRange<'static>,
    ) -> Self {
        let mut stage = tests::preparation_fixture(0);
        stage.instance = resources.instance();
        stage.depth = resources.channel_depth();
        stage.flights =
            alloc::boxed::Box::leak(alloc::boxed::Box::new([Flight::FREE; 7])).as_mut_ptr();
        assert!(stage.depth <= 7);
        stage.image_object = maps[0].object();
        stage.instance_object = maps[0].object();
        assert_eq!(
            stage.bind_prepared(resources, maps[0].object(), storage, maps, scratch),
            Ok(true)
        );
        stage
    }
}
