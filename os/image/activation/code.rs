// SPDX-License-Identifier: MIT
//! Bind the actual tensor mappings, relocate the Image's original full modules
//! with the one loader, then upload through the SAME GpuDevice and whole Step.
use super::retirement::Allocation;
use super::{body::Placed, upload::Upload};
use crate::memory::state::transfer::MappedRange;
use crate::{
    engine::{Device, Status, Step},
    gpu::device::{channels::Taken, space::Space},
    gpu::{
        self,
        execution::{Flight, GpuDevice, Key},
    },
    image::{
        modules::upload::{Layout, Modules, Prepared, UploadStorage, Uploaded},
        MappedPart, NativeBinding, NativeDirectory, ProgramPayload,
    },
    memory::{self, Kind, Tier},
    model::activation::{Factory, Model},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};

use crate::model::activation::CODE_STAGING_MAPS as STAGING_MAPS;

fn region(at: usize, count: usize, bytes: usize, alignment: usize) -> Result<(usize, usize)> {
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
fn large(bytes: u64) -> Result<u64> {
    bytes
        .checked_add((2 << 20) - 1)
        .map(|n| n & !((2 << 20) - 1))
        .ok_or(Error::Capacity)
}
/// The graph owner's one charged binding/Program/demand table. Its size follows
/// the immutable model declaration, including callable imports, not a shape cap.
pub(crate) struct GraphProgramLayout {
    pub layout: core::alloc::Layout,
    pub programs: usize,
    pub requests: usize,
    pub request_count: usize,
}
impl GraphProgramLayout {
    pub fn new(count: usize) -> Result<Self> {
        use core::alloc::Layout;
        let bindings =
            Layout::array::<crate::image::KernelBinding<'_>>(count).map_err(|_| Error::Capacity)?;
        let (layout, programs) = bindings
            .extend(Layout::array::<crate::image::Program<'_>>(count).map_err(|_| Error::Capacity)?)
            .map_err(|_| Error::Capacity)?;
        // Resources::device_requests supplies the same three state/local
        // allocations after at most one code allocation per declared Program,
        // then Acceptance its workspace and descriptors.
        let request_count = count.checked_add(5).ok_or(Error::Capacity)?;
        let (layout, requests) = layout
            .extend(Layout::array::<memory::Ask>(request_count).map_err(|_| Error::Capacity)?)
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            layout: layout.pad_to_align(),
            programs,
            requests,
            request_count,
        })
    }
}
/// Retains charged model/module metadata, original relocated source, code
/// Objects, MMU tickets, channel and accepted work. No Drop frees or resets.
#[must_use = "Keep original code and every accepted reader through actual drainage or reset"]
pub struct Code<'c> {
    metadata: Option<RamBuffer>,
    source: Option<RamBuffer>,
    command: Option<RamBuffer>,
    model: Option<&'static dyn Model<'static>>,
    factory: &'static dyn Factory,
    /// The programs this Code uploads, and the native directory when the
    /// Image is native (its model is bound here from it).
    programs: crate::image::Programs<'static>,
    native: Option<NativeDirectory<'static>>,
    slots: *mut Allocation,
    refs: *mut &'static gpu::page_tables::Mapping,
    prepared: *mut Option<Prepared<'static, 'static, 'static>>,
    uploaded: *mut Option<Uploaded<'static, 'static>>,
    flights: *mut Flight,
    payload: ProgramPayload<'static>,
    /// A native Image's two uploaded parts, which its model binds.
    parts: Option<[MappedPart<'static>; 2]>,
    /// The model's tensor mappings: a native Image's two parts, or a graph
    /// Image's banks at their alias VAs.
    operands: &'static [&'static gpu::page_tables::Mapping],
    layout: Layout,
    mapped: usize,
    depth: usize,
    id: u64,
    queue: u32,
    instance: u64,
    rm_handle: u32,
    compute: Option<crate::gpu::bootstrap::topology::Compute>,
    taken: Option<Taken<'c>>,
    device: Option<GpuDevice<'static, 'c>>,
    step: Option<Step<'static, 1, 0>>,
    storage: Option<UploadStorage<'static>>,
    failed: Option<Error>,
    mmu_error: Option<memory::Error>,
    module_error: Option<gpu::Error>,
    started: u64,
    done: bool,
    parked: bool,
    tensors_step: u64,
    /// A native Code whose module upload is the last node of the body's
    /// Step (the loads and the piece copies before it).
    joined: bool,
    /// That node, and whether it was appended.
    node: u16,
    appended: bool,
    /// The fence the next stage continues after.
    fence: Option<u64>,
}
/// The exact three RAM owners allocated before any Code binding or mapping.
struct RamLayout {
    count: usize,
    slots: usize,
    refs: usize,
    prepared: usize,
    uploaded: usize,
    flights: usize,
    asks: [(u64, u64); 3],
}
impl RamLayout {
    fn new(layout: Layout, model_layout: core::alloc::Layout, depth: usize) -> Result<Self> {
        let count = layout
            .modules
            .checked_add(STAGING_MAPS)
            .ok_or(Error::Capacity)?;
        let (_, end) = region(0, 1, model_layout.size(), model_layout.align())?;
        let (_, end) = region(end, 2, size_of::<MappedPart>(), align_of::<MappedPart>())?;
        let (_, end) = region(
            end,
            super::upload::MAX_TARGETS,
            size_of::<&gpu::page_tables::Mapping>(),
            align_of::<&gpu::page_tables::Mapping>(),
        )?;
        let (slots, end) = region(
            end,
            count,
            size_of::<Allocation>(),
            align_of::<Allocation>(),
        )?;
        let (refs, end) = region(
            end,
            count,
            size_of::<&gpu::page_tables::Mapping>(),
            align_of::<&gpu::page_tables::Mapping>(),
        )?;
        let (prepared, end) = region(
            end,
            1,
            size_of::<Option<Prepared>>(),
            align_of::<Option<Prepared>>(),
        )?;
        let (uploaded, end) = region(
            end,
            1,
            size_of::<Option<Uploaded>>(),
            align_of::<Option<Uploaded>>(),
        )?;
        let (flights, end) = region(end, depth, size_of::<Flight>(), align_of::<Flight>())?;
        let align = align_of::<Allocation>()
            .max(model_layout.align())
            .max(align_of::<Prepared>())
            .max(align_of::<Uploaded>())
            .max(align_of::<Flight>());
        let command = layout
            .push_words
            .checked_mul(4)
            .and_then(|n| n.checked_add(4 + 4095))
            .map(|n| n & !4095)
            .ok_or(Error::Capacity)?;
        Ok(Self {
            count,
            slots,
            refs,
            prepared,
            uploaded,
            flights,
            asks: [
                (end as u64, align as u64),
                (large(layout.staging_bytes as u64)?, 2 << 20),
                (command as u64, 4096),
            ],
        })
    }
}
/// Atomic reservation of unposted owners. A refusal returns every earlier
/// grant; no Code view, Mapping or accepted Code Step has been created.
fn reserve_ram<T>(
    held: &mut [Option<T>; 3],
    asks: [(u64, u64); 3],
    mut allocate: impl FnMut(u64, u64) -> memory::Result<T>,
    mut release: impl FnMut(&mut Option<T>) -> Result<()>,
) -> Result<bool> {
    for (index, (bytes, alignment)) in asks.into_iter().enumerate() {
        if held[index].is_some() {
            return Err(Error::State);
        }
        match allocate(bytes, alignment) {
            Ok(owner) => held[index] = Some(owner),
            Err(error) => {
                // Keep every refused release in the caller's original field,
                // including earlier pieces when a later rollback is Busy.
                for owner in held.iter_mut() {
                    release(owner)?;
                }
                return match error {
                    memory::Error::Capacity | memory::Error::NoSpace => Ok(false),
                    _ => Err(Error::Engine),
                };
            }
        }
    }
    Ok(true)
}

impl<'c> Code<'c> {
    #[cfg(test)]
    fn needs_room_in<const O: usize, const R: usize>(
        programs: crate::image::Programs<'_>,
        payload: ProgramPayload<'_>,
        ram: &RamLayout,
        memory: &memory::ObjectMemory<O, R>,
    ) -> Result<bool> {
        let requests = programs.iter().enumerate().map(|(index, source)| {
            let source = source.map_err(|_| memory::Error::Invalid)?;
            if crate::image::modules::upload::owner(&programs, index)
                .map_err(|_| memory::Error::Invalid)?
                != index
            {
                return Ok((Tier::Vram, memory::Ask::from((0, 2 << 20))));
            }
            let cubin =
                gpu::Cubin::parse(payload.module(source).map_err(|_| memory::Error::Invalid)?)
                    .map_err(|_| memory::Error::Invalid)?;
            let bytes = large(cubin.image_bytes().map_err(|_| memory::Error::Invalid)? as u64)
                .map_err(|_| memory::Error::Capacity)?;
            Ok((Tier::Vram, memory::Ask::from((bytes, 2 << 20))))
        });
        memory
            .needs_room_for_tiered_asks(
                0,
                ram.asks
                    .into_iter()
                    .map(|ask| Ok((Tier::Ram, memory::Ask::from(ask))))
                    .chain(requests),
            )
            .map_err(|_| Error::Capacity)
    }
    /// Exact future allocations, not captured source-bank sizes. The same
    /// owner(module) identity and Cubin image extent drive prepare below.
    /// The largest constant bank 0 among the Image's dispatchable entries,
    /// read from the unchanged cubins before any upload: the number Code's
    /// registry later reports as `Entry::resources().constant0_bytes`.
    pub(crate) fn largest_constant_bank(
        programs: crate::image::Programs<'_>,
        payload: ProgramPayload<'_>,
    ) -> Result<usize> {
        let layout = Layout::for_image(&programs, payload).map_err(|_| Error::Invalid)?;
        let mut largest = 0usize;
        for i in 0..layout.modules {
            let source = programs.program(i as u32).map_err(|_| Error::Invalid)?;
            if source.function_only {
                continue;
            }
            let cubin = gpu::Cubin::parse(payload.module(source).map_err(|_| Error::Invalid)?)
                .map_err(|_| Error::Invalid)?;
            let name = core::str::from_utf8(source.entry).map_err(|_| Error::Invalid)?;
            let kernel = cubin.kernel(name).map_err(|_| Error::Invalid)?;
            let bank = gpu::entry::constant0_bytes(&kernel).map_err(|_| Error::Invalid)?;
            largest = largest.max(bank);
        }
        if largest == 0 {
            return Err(Error::Invalid);
        }
        Ok(largest)
    }
    pub(crate) fn device_requests(
        programs: crate::image::Programs<'_>,
        payload: ProgramPayload<'_>,
        out: &mut [memory::Ask],
    ) -> Result<(usize, u32)> {
        let layout = Layout::for_image(&programs, payload).map_err(|_| Error::Invalid)?;
        let mut count = 0;
        for i in 0..layout.modules {
            if crate::image::modules::upload::owner(&programs, i).map_err(|_| Error::Invalid)? != i
            {
                continue;
            }
            let source = programs.program(i as u32).map_err(|_| Error::Invalid)?;
            let cubin = gpu::Cubin::parse(payload.module(source).map_err(|_| Error::Invalid)?)
                .map_err(|_| Error::Invalid)?;
            let bytes = large(cubin.image_bytes().map_err(|_| Error::Invalid)? as u64)?;
            *out.get_mut(count).ok_or(Error::Capacity)? = memory::Ask::from((bytes, 2 << 20));
            count += 1;
        }
        Ok((count, layout.local_bytes))
    }
    pub(crate) fn room_asks(
        body: &Placed,
        tensors: &Upload<'_>,
        factory: &'static dyn Factory,
    ) -> Result<alloc::vec::Vec<(Tier, memory::Ask)>> {
        let directory = body.native_directory()?;
        let programs = crate::image::Programs::Native(directory);
        let payload = body.program_payload()?;
        let layout = Layout::for_image(&programs, payload).map_err(|_| Error::Invalid)?;
        let ram = RamLayout::new(
            layout,
            factory.native_layout(&directory)?,
            tensors.channel_facts().3,
        )?;
        let mut asks = alloc::vec::Vec::new();
        asks.try_reserve_exact(layout.modules + 3)
            .map_err(|_| Error::Capacity)?;
        asks.extend(
            ram.asks
                .into_iter()
                .map(|ask| (Tier::Ram, memory::Ask::from(ask))),
        );
        for (index, source) in programs.iter().enumerate() {
            if crate::image::modules::upload::owner(&programs, index).map_err(|_| Error::Invalid)?
                != index
            {
                continue;
            }
            let source = source.map_err(|_| Error::Invalid)?;
            let cubin = gpu::Cubin::parse(payload.module(source).map_err(|_| Error::Invalid)?)
                .map_err(|_| Error::Invalid)?;
            let bytes = large(cubin.image_bytes().map_err(|_| Error::Invalid)? as u64)?;
            asks.push((Tier::Vram, memory::Ask::from((bytes, 2 << 20))));
        }
        Ok(asks)
    }
    pub(crate) fn room(
        body: &Placed,
        tensors: &Upload<'_>,
        factory: &'static dyn Factory,
    ) -> Result<Option<Tier>> {
        let asks = Self::room_asks(body, tensors, factory)?;
        unsafe {
            objects::with_memory(|memory| {
                if memory
                    .needs_room_for_tiered_asks(
                        0,
                        asks.iter()
                            .copied()
                            .filter(|(tier, _)| *tier == Tier::Ram)
                            .map(Ok),
                    )
                    .map_err(|_| Error::Capacity)?
                {
                    return Ok(Some(Tier::Ram));
                }
                Ok(memory
                    .needs_room_for_tiered_asks(0, asks.into_iter().map(Ok))
                    .map_err(|_| Error::Capacity)?
                    .then_some(Tier::Vram))
            })
        }
    }
    /// Consume the exact tensor-initialized owner's channel only after its whole
    /// Step, using the same retained Image bytes and tensor Mapping identities.
    /// # Safety
    /// Fresh private code/argument extents; no accepted model work or concurrent CPU
    /// writer. Retain Body, tensor owner, Space and this owner through all users.
    pub unsafe fn new(
        body: &Placed,
        tensors: &mut Upload<'c>,
        space: &mut Space<'_>,
        now: u64,
        factory: &'static dyn Factory,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let parts = tensors.tensor_parts().map_err(|e| (e, None))?;
        let directory = body.native_directory().map_err(|e| (e, None))?;
        let payload = body.program_payload().map_err(|e| (e, None))?;
        let layout = Layout::for_image(&crate::image::Programs::Native(directory), payload)
            .map_err(|_| (Error::Invalid, None))?;
        // A native Upload left the channel's copy engine in the body's Step:
        // the module upload joins it as its last node (the key names that
        // Step) and Code takes the device back after it.
        let joined = body.gpu_attached();
        let after = tensors.completed_step().map_err(|e| (e, None))?;
        let (id, taken, depth, queue, rm_handle, compute) = if joined {
            let (queue, rm_handle, compute, depth) = tensors.channel_facts();
            (
                body.step_id().ok_or((Error::State, None))?,
                None,
                depth,
                queue,
                rm_handle,
                compute,
            )
        } else {
            let id = after
                .checked_add(1)
                .filter(|n| *n < u64::MAX)
                .ok_or((Error::Capacity, None))?;
            let taken = tensors.take_channel().map_err(|e| (e, None))?;
            let (depth, queue, rm_handle, compute) = (
                taken.channel.depth(),
                taken.id,
                taken.rm_handle,
                taken.compute,
            );
            (id, Some(taken), depth, queue, rm_handle, compute)
        };
        let mut code = Self {
            metadata: None,
            source: None,
            command: None,
            model: None,
            factory,
            programs: crate::image::Programs::Native(directory),
            native: Some(directory),
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            prepared: ptr::null_mut(),
            uploaded: ptr::null_mut(),
            flights: ptr::null_mut(),
            payload,
            parts: Some(parts),
            operands: &[],
            layout,
            mapped: 0,
            depth,
            id,
            queue,
            instance: body.instance(),
            rm_handle,
            compute,
            taken,
            device: None,
            step: None,
            storage: None,
            failed: None,
            mmu_error: None,
            module_error: None,
            started: now,
            done: false,
            parked: false,
            tensors_step: after,
            joined,
            node: 0,
            appended: false,
            fence: None,
        };
        match code.prepare(space) {
            Ok(()) => Ok(code),
            Err(e) => {
                code.failed = Some(e);
                Err((e, Some(code)))
            }
        }
    }
    /// A graph Image's modules through the same loader, registry and Step.
    /// `programs` is the list its model binds (`Model::kernel_bindings`),
    /// `payload` the admitted Image bytes those programs index, `model` the
    /// model its body bound, and `operands` its banks mapped for the GPU in
    /// place at their alias VAs (`Residency`). `channel` is a compute channel from the same pool
    /// a native Upload takes from, or the body's activation Step its upload
    /// joins (then `id` is that Step's); `id` continues after the body's Steps.
    /// # Safety
    /// As `new`. The graph body, its arenas and their mappings are retained
    /// through every user of this Code.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new_graph(
        programs: crate::image::Programs<'static>,
        payload: ProgramPayload<'static>,
        model: &'static dyn Model<'static>,
        operands: &'static [&'static gpu::page_tables::Mapping],
        channel: CodeChannel<'c>,
        id: u64,
        instance: u64,
        space: &mut Space<'_>,
        now: u64,
        factory: &'static dyn Factory,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let layout = Layout::for_image(&programs, payload).map_err(|_| (Error::Invalid, None))?;
        if id == 0 || id == u64::MAX {
            return Err((Error::Invalid, None));
        }
        let (taken, depth, queue, rm_handle, compute) = match channel {
            CodeChannel::Own(taken) => {
                let (depth, queue, rm_handle, compute) = (
                    taken.channel.depth(),
                    taken.id,
                    taken.rm_handle,
                    taken.compute,
                );
                (Some(taken), depth, queue, rm_handle, compute)
            }
            CodeChannel::Joined {
                queue,
                rm_handle,
                compute,
                depth,
            } => (None, depth, queue, rm_handle, compute),
        };
        let joined = taken.is_none();
        let mut code = Self {
            metadata: None,
            source: None,
            command: None,
            model: Some(model),
            factory,
            programs,
            native: None,
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            prepared: ptr::null_mut(),
            uploaded: ptr::null_mut(),
            flights: ptr::null_mut(),
            payload,
            parts: None,
            operands,
            layout,
            mapped: 0,
            depth,
            id,
            queue,
            instance,
            rm_handle,
            compute,
            taken,
            device: None,
            step: None,
            storage: None,
            failed: None,
            mmu_error: None,
            module_error: None,
            started: now,
            done: false,
            parked: false,
            tensors_step: 0,
            joined,
            node: 0,
            appended: false,
            fence: None,
        };
        match code.prepare(space) {
            Ok(()) => Ok(code),
            Err(e) => {
                code.failed = Some(e);
                Err((e, Some(code)))
            }
        }
    }
    unsafe fn prepare(&mut self, space: &mut Space<'_>) -> Result<()> {
        let model_layout = match self.native {
            Some(directory) => self.factory.native_layout(&directory)?,
            None => core::alloc::Layout::new::<u8>(),
        };
        let ram = RamLayout::new(self.layout, model_layout, self.depth)?;
        let mut held = [
            self.metadata.take(),
            self.source.take(),
            self.command.take(),
        ];
        let admitted = reserve_ram(
            &mut held,
            ram.asks,
            |bytes, alignment| RamBuffer::allocate(4, bytes, alignment),
            |owner| super::retirement::buffer(owner),
        );
        [self.metadata, self.source, self.command] = held;
        if !admitted? {
            return Err(Error::Capacity);
        }
        let count = ram.count;
        let RamLayout {
            slots,
            refs,
            prepared,
            uploaded,
            flights,
            ..
        } = ram;
        let base = self.metadata.as_ref().unwrap().pointer();
        self.slots = base.add(slots).cast();
        self.refs = base.add(refs).cast();
        self.prepared = base.add(prepared).cast();
        self.uploaded = base.add(uploaded).cast();
        self.flights = base.add(flights).cast();
        self.prepared.write(None);
        self.uploaded.write(None);
        for i in 0..count {
            self.slots.add(i).write(Allocation::new());
        }
        for i in 0..self.depth {
            self.flights.add(i).write(Flight::FREE);
        }
        // Binding the model is separate from uploading immutable modules.
        // A native wake reuses this frame with its NEW fenced tensor mappings.
        if let Some(parts) = self.parts.take() {
            self.bind_native_parts(parts)?;
        }
        let actual = Layout::for_image(&self.programs, self.payload).map_err(|e| {
            self.module_error = Some(e);
            Error::Invalid
        })?;
        if actual != self.layout {
            return Err(Error::Stale);
        }
        let programs = self.programs;
        for i in 0..count {
            if i < self.layout.modules
                && crate::image::modules::upload::owner(&programs, i).map_err(|_| Error::Invalid)?
                    != i
            {
                continue;
            }
            let (id, _bytes, alignment) = if i < self.layout.modules {
                let source = self
                    .programs
                    .program(i as u32)
                    .map_err(|_| Error::Invalid)?;
                let cubin =
                    gpu::Cubin::parse(self.payload.module(source).map_err(|_| Error::Invalid)?)
                        .map_err(|e| {
                            self.module_error = Some(e);
                            Error::Invalid
                        })?;
                let bytes = large(cubin.image_bytes().map_err(|e| {
                    self.module_error = Some(e);
                    Error::Invalid
                })? as u64)?;
                let id = space
                    .allocate(Kind::Program, Tier::Vram, bytes, 2 << 20)
                    .map_err(|e| {
                        self.mmu_error = Some(e);
                        Error::Capacity
                    })?;
                (id, bytes, 2 << 20)
            } else {
                let ram = if i == self.layout.modules {
                    self.source.as_ref().unwrap()
                } else {
                    self.command.as_ref().unwrap()
                };
                (
                    ram.object(),
                    ram.physical().bytes,
                    if i == self.layout.modules {
                        2 << 20
                    } else {
                        4096
                    },
                )
            };
            let slot = &mut *self.slots.add(i);
            slot.id = Some(id);
            slot.reservation = Some(space.reserve_object(id, alignment).map_err(|e| {
                self.mmu_error = Some(e);
                Error::Capacity
            })?);
        }
        Ok(())
    }
    /// Reconstruct only the private model view. Uploaded holds module mappings,
    /// never these tensor references; its original upload proof stays untouched.
    unsafe fn bind_native_parts(&mut self, parts: [MappedPart<'static>; 2]) -> Result<()> {
        if self.model.is_some() {
            return Err(Error::State);
        }
        let directory = self.native.ok_or(Error::State)?;
        let layout = self.factory.native_layout(&directory)?;
        let (model, end) = region(0, 1, layout.size(), layout.align())?;
        let (bound, end) = region(end, 2, size_of::<MappedPart>(), align_of::<MappedPart>())?;
        let (refs, _) = region(
            end,
            super::upload::MAX_TARGETS,
            size_of::<&gpu::page_tables::Mapping>(),
            align_of::<&gpu::page_tables::Mapping>(),
        )?;
        let base = self.metadata.as_ref().ok_or(Error::State)?.pointer();
        let bound = base.add(bound).cast::<MappedPart>();
        let refs = base.add(refs).cast::<&'static gpu::page_tables::Mapping>();
        let mut count = 0;
        for (i, p) in parts.iter().enumerate() {
            bound.add(i).write(MappedPart {
                source: p.source,
                mapping: p.mapping,
                more: p.more,
            });
            for mapping in core::iter::once(p.mapping).chain(p.more.iter().copied()) {
                if count == super::upload::MAX_TARGETS {
                    return Err(Error::Capacity);
                }
                refs.add(count).write(mapping);
                count += 1;
            }
        }
        let binding = NativeBinding::new(directory, core::slice::from_raw_parts(bound, 2))
            .map_err(|_| Error::Invalid)?;
        self.model = Some(self.factory.bind_native(
            binding,
            core::slice::from_raw_parts_mut(base.add(model), layout.size()),
        )?);
        self.operands = core::slice::from_raw_parts(refs, count);
        self.parts = Some(parts);
        Ok(())
    }
    /// Keep immutable uploaded modules at their original VA while parking an
    /// Instance of either Image kind. Caller has drained/retired Acceptance
    /// and Resources, and called Model::retire before releasing any tensor
    /// mapping.
    pub(crate) fn park(&mut self) -> Result<()> {
        if !self.done
            || self.failed.is_some()
            || self.device.is_some()
            || self.taken.is_some()
            || self.completed_step().is_err()
        {
            return Err(Error::State);
        }
        self.model = None;
        self.operands = &[];
        self.parts = None;
        self.parked = true;
        Ok(())
    }
    pub(crate) fn parked(&self) -> bool {
        self.parked
    }
    /// Actual charged module objects kept in VRAM; shared module slots are
    /// empty and counted once. Staging/control RAM is not included here.
    pub(crate) unsafe fn resident_modules(&self) -> Result<(usize, u64)> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        let mut count = 0;
        let mut bytes = 0u64;
        for i in 0..self.layout.modules {
            if let Some(id) = (*self.slots.add(i)).id {
                let object = crate::platform::objects::with_memory(|m| m.get(id))
                    .map_err(|_| Error::Stale)?;
                if object.location.tier != Tier::Vram {
                    return Err(Error::State);
                }
                count += 1;
                bytes = bytes.checked_add(object.bytes).ok_or(Error::Capacity)?;
            }
        }
        Ok((count, bytes))
    }
    /// New state initialization follows both the retained modules' original
    /// upload and the current tensor upload. Reuse creates no synthetic fence.
    pub(crate) fn next_step_id(&self) -> Result<u64> {
        self.completed_step()?
            .max(self.tensors_step)
            .checked_add(1)
            .filter(|n| *n < u64::MAX)
            .ok_or(Error::Capacity)
    }
    /// Whether this Code's upload is a node of the body's activation Step,
    /// whose copy engine still holds the channel.
    pub(crate) fn joined(&self) -> bool {
        self.joined && self.device.is_none() && self.taken.is_none()
    }
    /// The channel's queue, handle, compute and depth, for a stage joining
    /// the activation Step instead of taking the channel.
    pub(crate) fn channel_facts(
        &self,
    ) -> (
        u32,
        u32,
        Option<crate::gpu::bootstrap::topology::Compute>,
        usize,
    ) {
        (self.queue, self.rm_handle, self.compute, self.depth)
    }
    pub(crate) fn channel_metadata(
        &self,
    ) -> (u32, u32, Option<crate::gpu::bootstrap::topology::Compute>) {
        (self.queue, self.rm_handle, self.compute)
    }
    /// The program list this Code was built over, for a rebuild after park.
    pub(crate) fn programs(&self) -> crate::image::Programs<'static> {
        self.programs
    }
    /// Exact source model over tensor mappings qualified by their prior CE Step.
    /// The immutable Model lives in the original retained charged metadata frame.
    pub fn model(&self) -> Result<&'static dyn Model<'static>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        self.model.ok_or(Error::State)
    }
    /// Only the original Prepared::finish can issue this upload capability.
    pub fn uploaded(&self) -> Result<&'static Uploaded<'static, 'static>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        unsafe { (&*self.uploaded).as_ref().ok_or(Error::State) }
    }
    /// Same logical Instance created by the selected Image's metadata owner.
    /// Completion/readiness still requires the later exact resource binding.
    pub fn instance(&self) -> u64 {
        self.instance
    }
    /// Metadata requirements, never a completion receipt.
    pub fn layout(&self) -> Layout {
        self.layout
    }
    /// Original exact upload Step, required to compose final activation binding.
    /// The fence the next stage continues after: the module upload's Step,
    /// or a joined native Code's own id once the body's Step drained.
    pub fn completed_step(&self) -> Result<u64> {
        // A Code with a Step of its own counts only once that Step fenced.
        if !self.done
            || self
                .step
                .as_ref()
                .is_some_and(|step| step.status() != Status::Complete)
        {
            return Err(Error::State);
        }
        self.fence.ok_or(Error::State)
    }
    /// Source of a retained map or module-admission refusal.
    pub fn errors(&self) -> (Option<memory::Error>, Option<gpu::Error>) {
        (self.mmu_error, self.module_error)
    }
    /// Current exact map index for serial failure diagnostics.
    pub fn map_index(&self) -> usize {
        self.mapped
    }
    /// Exact retained code/staging/control mappings after the original upload.
    pub fn mappings(&self) -> Result<&'static [&'static gpu::page_tables::Mapping]> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        unsafe {
            Ok(core::slice::from_raw_parts(
                self.refs,
                self.layout.modules + STAGING_MAPS,
            ))
        }
    }
    /// Exact original initialized tensor Mapping references, not new aliases:
    /// a native Image's two parts, or a graph Image's banks at their alias VAs.
    pub fn tensors(&self) -> &'static [&'static gpu::page_tables::Mapping] {
        self.operands
    }
    /// Same inherited queue, returned only after all upload work has drained.
    pub fn take_channel(&mut self) -> Result<Taken<'c>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        if self.parked {
            return Err(Error::State);
        }
        if let Some(taken) = self.taken.take() {
            return Ok(taken);
        }
        let device = self.device.take().ok_or(Error::State)?;
        match device.into_channel() {
            Ok(channel) => Ok(Taken {
                id: self.queue,
                rm_handle: self.rm_handle,
                compute: self.compute,
                channel,
            }),
            Err(d) => {
                self.device = Some(d);
                Err(Error::State)
            }
        }
    }
    pub(crate) fn unposted_capacity(&self) -> bool {
        self.failed == Some(Error::Capacity)
            && !self.appended
            && self.step.is_none()
            && self.module_error.is_none()
            && self.mmu_error.is_none_or(|error| {
                matches!(error, memory::Error::NoSpace | memory::Error::Capacity)
            })
    }
    pub(crate) fn retry_next_step_id(&self) -> Result<u64> {
        if !self.unposted_capacity() {
            return Err(Error::State);
        }
        self.id
            .max(self.tensors_step)
            .checked_add(1)
            .filter(|next| *next < u64::MAX)
            .ok_or(Error::Capacity)
    }
    /// Close only the already accepted Body/Upload Step, then recover its
    /// actual channel. Constructor refusal accepted no Code work.
    pub(crate) unsafe fn drain_refused(&mut self, body: &mut Placed) -> Result<Option<Taken<'c>>> {
        if !self.unposted_capacity() {
            return Err(Error::State);
        }
        if let Some(channel) = self.taken.take() {
            return Ok(Some(channel));
        }
        if body.gpu_attached() {
            body.seal_gpu()?;
            body.step_pass()?;
            let Some((device, step)) = body.take_gpu_step()? else {
                return Ok(None);
            };
            self.tensors_step = step.id();
            self.device = Some(device);
            // The original Step is Complete; no replacement completion is made.
        }
        let device = self.device.take().ok_or(Error::State)?;
        match device.into_channel() {
            Ok(channel) => Ok(Some(Taken {
                id: self.queue,
                rm_handle: self.rm_handle,
                compute: self.compute,
                channel,
            })),
            Err(device) => {
                self.device = Some(device);
                Ok(None)
            }
        }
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
        if self.device.is_some() || self.taken.is_some() {
            return Err(Error::State);
        }
        if self
            .step
            .as_ref()
            .is_some_and(|s| s.status() != Status::Complete)
        {
            return Err(Error::State);
        }
        self.done = false;
        self.model = None;
        // End uploaded/prepared views before moving any original Mapping.
        if !self.uploaded.is_null() {
            self.uploaded.write(None);
        }
        if !self.prepared.is_null() {
            self.prepared.write(None);
        }
        self.storage = None;
        if self.failed.is_some() && !self.slots.is_null() && !self.appended && self.step.is_none() {
            // prepare may have allocated later slots before the first poll.
            // Retire unposted reservations too, once, using their real owners.
            for index in 0..self.layout.modules + STAGING_MAPS {
                if !(*self.slots.add(index)).retire(space, next, last)? {
                    return Ok(false);
                }
            }
            self.mapped = 0;
        }
        if !super::retirement::allocations(self.slots, &mut self.mapped, space, next, last)? {
            return Ok(false);
        }
        self.step = None;
        super::retirement::buffer(&mut self.source)?;
        super::retirement::buffer(&mut self.command)?;
        super::retirement::buffer(&mut self.metadata)?;
        Ok(true)
    }
}

impl Code<'static> {
    /// Reuse the same Uploaded/module/relocation owners after a NEW tensor
    /// upload. No parsing, relocation, map or module DMA is repeated here.
    /// # Safety
    /// Original Code maps/source/metadata stayed retained; no old Model,
    /// Resources or Acceptance reader remains. Body is the same Image owner.
    pub(crate) unsafe fn resume_native(
        &mut self,
        body: &mut Placed,
        tensors: &mut Upload<'static>,
    ) -> Result<()> {
        if !self.parked
            || self.instance != body.instance()
            || self.queue != tensors.queue_id()
            || self.native.ok_or(Error::State)?.metadata().key
                != body.native_directory()?.metadata().key
            || self.device.is_some()
            || self.taken.is_some()
        {
            return Err(Error::State);
        }
        let after = tensors.completed_step()?;
        let parts = tensors.tensor_parts()?;
        self.bind_native_parts(parts)?;
        // A wake's piece copies run in the body's Step and the retained
        // modules need no upload: Code stays joined to that Step, where
        // Resources' copy follows the pieces.
        if body.gpu_attached() {
            self.joined = true;
        } else {
            self.joined = false;
            self.taken = Some(tensors.take_channel()?);
        }
        self.tensors_step = after;
        self.parked = false;
        Ok(())
    }
    /// A parked graph Code over its Image's model and the residency's
    /// mappings again; the retained modules need no upload, so Code stays
    /// joined to the body's Step, where Resources' copy follows.
    /// # Safety
    /// As `resume_native`: the same Image owner, no old reader left.
    pub(crate) unsafe fn resume_graph(
        &mut self,
        body: &Placed,
        operands: &'static [&'static gpu::page_tables::Mapping],
    ) -> Result<()> {
        if !self.parked
            || self.native.is_some()
            || self.instance != body.instance()
            || !body.gpu_attached()
            || self.device.is_some()
            || self.taken.is_some()
        {
            return Err(Error::State);
        }
        self.model = Some(body.model());
        self.operands = operands;
        self.joined = true;
        self.parked = false;
        Ok(())
    }
    /// One original map/fence or GPU Step action on the existing owner pass.
    /// A timer only quarantines; it cannot complete or retire code/DMA ownership.
    pub fn poll(
        &mut self,
        body: Option<&mut Placed>,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
            if let Some(step) = self.step.as_mut() {
                step.quarantine();
            }
            return Err(Error::Quarantined);
        }
        let result = unsafe { self.advance(body, space) };
        if let Err(e) = result {
            self.failed = Some(e);
            if let Some(s) = self.step.as_mut() {
                if !s.is_drained() {
                    s.quarantine();
                }
            }
        }
        result
    }
    unsafe fn advance(
        &mut self,
        mut body: Option<&mut Placed>,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        let count = self.layout.modules + STAGING_MAPS;
        while self.mapped < count {
            let slot = &mut *self.slots.add(self.mapped);
            // A shared module's slot holds nothing: it maps through its first
            // program's slot, which is already fenced.
            if slot.id.is_none()
                && slot.reservation.is_none()
                && slot.pending.is_none()
                && slot.mapped.is_none()
            {
                self.mapped += 1;
                continue;
            }
            match slot.map_step(space) {
                Ok(true) => self.mapped += 1,
                Ok(false) => return Ok(false),
                Err((e, _)) => {
                    self.mmu_error = Some(e);
                    return Err(Error::Engine);
                }
            }
        }
        if self.joined {
            let body = body.as_deref_mut().ok_or(Error::State)?;
            if !self.appended {
                self.prepare_step(Some(&mut *body))?;
            }
            body.step_pass()?;
            if !body.gpu_node_done(self.node) {
                return Ok(false);
            }
            let step = body.activation_step().ok_or(Error::State)?;
            let prepared = (&mut *self.prepared).take().ok_or(Error::State)?;
            match prepared.finish(step, self.node, body.gpu_device()) {
                Ok((uploaded, storage)) => {
                    self.uploaded.write(Some(uploaded));
                    self.storage = Some(storage);
                }
                Err((e, p)) => {
                    self.prepared.write(Some(p));
                    return Err(e);
                }
            }
            // The copy engine stays in the body's Step: Resources' initial
            // copy follows this node there.
            self.fence = Some(self.id);
            self.done = true;
            return Ok(true);
        }
        if self.step.is_none() {
            self.prepare_step(None)?;
        }
        let device = self.device.as_mut().ok_or(Error::State)?;
        let step = self.step.as_mut().unwrap();
        if let Some(c) = device.poll()? {
            step.complete(0, c)?;
        }
        if step.status() != Status::Complete {
            step.post_ready(&mut [device])?;
            return Ok(false);
        }
        // Remove the actual submission borrow before moving Prepared or reclaiming
        // its CPU storage. Only this exact whole Step can produce Uploaded.
        device.clear_prepared()?;
        let prepared = (&mut *self.prepared).take().ok_or(Error::State)?;
        match prepared.finish(step, 0, 0) {
            Ok((uploaded, storage)) => {
                self.uploaded.write(Some(uploaded));
                self.storage = Some(storage);
                self.fence = Some(step.id());
                self.done = true;
                Ok(true)
            }
            Err((e, p)) => {
                self.prepared.write(Some(p));
                Err(e)
            }
        }
    }
    unsafe fn prepare_step(&mut self, body: Option<&mut Placed>) -> Result<()> {
        let count = self.layout.modules + STAGING_MAPS;
        let programs = self.programs;
        for i in 0..count {
            let first = if i < self.layout.modules {
                crate::image::modules::upload::owner(&programs, i).map_err(|_| Error::Invalid)?
            } else {
                i
            };
            let m: &'static gpu::page_tables::Mapping = (*self.slots.add(first))
                .mapped
                .as_ref()
                .ok_or(Error::State)?
                .mapping();
            self.refs.add(i).write(m);
        }
        let maps: &'static [&'static gpu::page_tables::Mapping] =
            core::slice::from_raw_parts(self.refs, count);
        let code = core::slice::from_raw_parts(self.refs, self.layout.modules);
        let modules = Modules::new(self.programs, self.payload, code).map_err(|e| {
            self.module_error = Some(e);
            Error::Invalid
        })?;
        let source = self.source.as_ref().unwrap();
        let command = self.command.as_ref().unwrap();
        let signal_offset = command.physical().bytes - 4;
        let signal = &*command
            .pointer()
            .add(signal_offset as usize)
            .cast::<UnsafeCell<u32>>();
        ptr::write_volatile(signal.get(), 0);
        let storage = UploadStorage {
            source: MappedRange::new(
                maps[self.layout.modules],
                0,
                self.layout.staging_bytes as u64,
            )
            .map_err(|_| Error::Invalid)?,
            source_bytes: core::slice::from_raw_parts_mut(
                source.pointer(),
                self.layout.staging_bytes,
            ),
            push: MappedRange::new(
                maps[self.layout.modules + 1],
                0,
                self.layout.push_words as u64 * 4,
            )
            .map_err(|_| Error::Invalid)?,
            push_words: core::slice::from_raw_parts_mut(
                command.pointer().cast::<u32>(),
                self.layout.push_words,
            ),
            signal: MappedRange::new(maps[self.layout.modules + 1], signal_offset, 4)
                .map_err(|_| Error::Invalid)?,
            signal_cpu: signal,
            value: 1,
        };
        let key = Key {
            program: self.programs.key(),
            segment: 0,
            bindings: self.id,
        };
        let prepared = modules.prepare(storage, maps, key).map_err(|e| {
            self.module_error = Some(e);
            Error::Invalid
        })?;
        self.prepared.write(Some(prepared));
        let prepared: &'static Prepared = (&*self.prepared).as_ref().unwrap();
        let submission = prepared.submission()?;
        if self.joined {
            let body = body.ok_or(Error::State)?;
            body.prepare_gpu(submission)?;
            self.node = body.append_gpu_op(prepared.node(body.gpu_device(), &[]))?;
            self.appended = true;
            return Ok(());
        }
        let Taken {
            id,
            rm_handle,
            compute,
            channel,
        } = self.taken.take().ok_or(Error::State)?;
        let device = match GpuDevice::new(
            channel,
            &[],
            core::slice::from_raw_parts_mut(self.flights, self.depth),
        ) {
            Ok(d) => d,
            Err((e, channel)) => {
                self.taken = Some(Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                });
                return Err(e);
            }
        };
        self.device = Some(device);
        self.device.as_mut().unwrap().prepare(submission)?;
        self.step = Some(Step::new(self.id, &[prepared.node(0, &[])], &[])?);
        Ok(())
    }
}

/// Where a graph Code's module upload runs.
pub enum CodeChannel<'c> {
    /// Its own Step on a channel it takes.
    Own(Taken<'c>),
    /// A node of the body's activation Step, whose copy engine holds the
    /// channel: the channel's queue, handle, compute and depth.
    Joined {
        queue: u32,
        rm_handle: u32,
        compute: Option<crate::gpu::bootstrap::topology::Compute>,
        depth: usize,
    },
}

#[cfg(test)]
#[path = "code_tests.rs"]
mod tests;
