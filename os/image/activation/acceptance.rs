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
        page_tables::Mapping,
    },
    memory::{Kind, Tier},
    model::activation::{BindFailure, ExecutionLayout},
    model::runtime::Runtime,
    memory::{CoherentRam, MemoryRegion},
    Error, Result,
};
use core::{
    alloc::Layout,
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
// large leaves for the argument frame's full granules and small leaves for
// its tail. The command and template spans live in this same frame.
fn metadata_alignment(bytes: usize) -> usize {
    let granule = crate::gpu::page_tables::BACKING_ALIGNMENT as usize;
    if bytes >= granule {
        granule
    } else {
        4096
    }
}
/// Retains every command Object, mapping and refused runtime through recovery.
/// A successful bind transfers the original Channel and compiler to Core only.
#[must_use = "Keep command and Mapping owners through the last accepted reader or actual reset"]
pub(crate) struct Acceptance {
    metadata: Option<MemoryRegion<CoherentRam>>,
    arguments: usize,
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    compute_units: u32,
    mapped: usize,
    map: SlotStep,
    prepare_mappings: usize,
    preparation_initialized: bool,
    upstream: &'static [&'static Mapping],
    pub(crate) execution: ExecutionLayout,
    binding: Option<&'static mut dyn Runtime<'static>>,
    refused_channel: Option<Taken<'static>>,
    failed: Option<Error>,
    instance: u64,
    image_key: u64,
    image_object: crate::memory::ObjectId,
    done: bool,
    started: u64,
    weights_done: bool,
    weights_waited: bool,
    input: Option<crate::gpu::page_tables::demand::Input>,
    input_va: Option<crate::gpu::device::space::Reservation>,
}
impl Acceptance {
    fn metadata_layout(
        execution: ExecutionLayout,
        upstream: usize,
        prepare_mappings: usize,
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
        let (arguments, end) = region(end, 1, execution.frame.size(), execution.frame.align())?;
        let bytes = pages(end)?;
        let alignment = metadata_alignment(bytes)
            .max(align_of::<Allocation>())
            .max(execution.frame.align());
        Ok(MetadataLayout {
            allocation: Layout::from_size_align(bytes, alignment).map_err(|_| Error::Capacity)?,
            slots,
            refs,
            arguments,
        })
    }
    /// The workspace request used by both room admission and allocation.
    pub(crate) fn device_bytes(execution: ExecutionLayout) -> Result<[(u64, u64); 1]> {
        Ok([(super::large(execution.workspace_bytes)?, 2 << 20)])
    }
    /// # Safety
    /// Called by the serialized original entry after Resources' complete Step.
    /// Resources, Space, Code and all upstream Objects remain pinned; this owner
    /// alone may write its coherent command arenas until the accepted Step ends.
    pub unsafe fn new(
        resources: &Resources<'static>,
        execution: Result<ExecutionLayout>,
        space: &mut Space<'_>,
        image_object: crate::memory::ObjectId,
        now: u64,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let upstream = resources.mappings().map_err(|e| (e, None))?;
        let execution = execution.map_err(|e| (e, None))?;
        let compute_units = resources.compute_units().map_err(|e| (e, None))?;
        let prepare_mappings = resources.preparation_mapping_count();
        let mut this = Self {
            metadata: None,
            arguments: 0,
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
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
            input: None,
            input_va: None,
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
        )?;
        self.metadata = Some(
            MemoryRegion::allocate(
                crate::memory::Kind::Program,
                backing.allocation.size() as u64,
                backing.allocation.align() as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        self.arguments = backing.arguments;
        let cpu = self.metadata.as_ref().unwrap().pointer();
        self.slots = cpu.add(backing.slots).cast();
        self.refs = cpu.add(backing.refs).cast();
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
        let [(bytes, workspace_alignment)] = Self::device_bytes(self.execution)?;
        (*self.slots.add(0)).id = Some(
            space
                .allocate(Kind::Tensor, Tier::Vram, bytes, workspace_alignment)
                .map_err(|_| Error::Capacity)?,
        );
        (*self.slots.add(0)).reservation = Some(
            space
                .reserve_object((*self.slots.add(0)).id.unwrap(), workspace_alignment)
                .map_err(|_| Error::Capacity)?,
        );
        if self.execution.frame.size() != 0 {
            let metadata = self.metadata.as_ref().unwrap();
            (*self.slots.add(1)).id = Some(metadata.object());
            (*self.slots.add(1)).reservation = Some(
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
    /// Failure retains the exact pending mappings, Channel or returned runtime.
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
            let arguments = MappedRange::new(
                    self.mapping(1)?,
                    self.arguments as u64,
                    self.execution.frame.size() as u64,
                );
            resources.model().bind_argument_mapping(arguments)?;
            if !cfg!(feature = "no-demand-paging") && self.input.is_none() {
                if let Some(range) = resources.model().argument_demand() {
                    let source = arguments.sub(range.address, range.bytes);
                    let reserved = space.reserve(range.bytes, 4096)?;
                    crate::log::note(b"ROLE_GPU_FAULT input_range instance=", &[(b"", self.instance),
                        (b" address=", reserved.range().address), (b" bytes=", range.bytes)]);
                    resources.model().bind_argument_demand(source.alias(reserved.range().address));
                    self.input = Some(crate::gpu::page_tables::demand::Input::new(source, reserved.range().address));
                    self.input_va = Some(reserved);
                }
            }
        }
        // Publish the initialized argument frame before the model can record.
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        let scratch = MappedRange::new(self.mapping(0)?, 0, self.execution.workspace_bytes);
        let windows = resources.windows()?;
        let local = resources.local()?;
        self.bind_prepared(resources, windows, local, maps, scratch)
    }
    /// Finish the original prepared handoff after all command/MMU mappings.
    unsafe fn bind_prepared(
        &mut self,
        resources: &mut Resources<'static>,
        windows: crate::gpu::entry::DriverWindows,
        local: crate::gpu::launch::LocalStorage,
        maps: &'static [&'static Mapping],
        scratch: MappedRange<'static>,
    ) -> Result<bool> {
        let registry = resources.registry()?;
        let model = resources.model();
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
            registry,
            windows,
            local,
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
            Err(BindFailure::Runtime(e, binding)) => {
                self.binding = Some(binding);
                Err(e)
            }
        }
    }
    /// Return the original model binding after every resource/MMU fence.
    /// The caller owns registry publication and must retain a refused binding.
    pub fn take_binding(&mut self) -> Result<&'static mut dyn Runtime<'static>> {
        self.binding.take().ok_or(Error::State)
    }
    /// Retain the same failed publication, including its channel/operand views.
    pub(crate) fn refuse_binding(&mut self, error: Error, binding: &'static mut dyn Runtime<'static>) {
        self.binding = Some(binding);
        self.failed = Some(error);
    }
    /// A refused binding never enters Engine. Poll its own detach and retain
    /// the original runtime and backing until the Runtime returns the Channel.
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
    pub(crate) unsafe fn serve_fault(&mut self, space: &mut Space<'_>, fault: crate::gpu::fault::Fault)
        -> crate::memory::Result<crate::gpu::page_tables::demand::Served> {
        match self.input.as_mut() {
            Some(input) => space.place_input(input, fault),
            None => Ok(crate::gpu::page_tables::demand::Served::Outside),
        }
    }
    pub(crate) unsafe fn replay_faults(&mut self, space: &mut Space<'_>) -> crate::memory::Result<usize> {
        match self.input.as_mut() { Some(input) => space.replay_input(input), None => Ok(0) }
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
        if let Some(input) = self.input.as_mut() {
            if !space.release_input(input)? { return Ok(false); }
            self.input = None;
        }
        if let Some(reserved) = self.input_va.take() {
            if let Err((error, reserved)) = space.release(reserved) {
                self.input_va = Some(reserved);
                return Err(error.into());
            }
        }
        if !self.map.unmap(SlotBatch::new(self.slots, 0, self.mapped), space)? {
            return Ok(false);
        }
        self.mapped = 0;
        super::retirement::buffer(&mut self.metadata)?;
        Ok(true)
    }
}

