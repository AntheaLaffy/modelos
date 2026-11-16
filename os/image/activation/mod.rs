// SPDX-License-Identifier: MIT
//! One selected Native Image, read by the original virtio BlockQueue through
//! the existing DiskDevice/Move/Step. Header-derived directory storage and all
//! source/target pins remain owned through failure; metadata is not model Ready.
use crate::{
    disk::virtio_blk::ModelDisk,
    disk::{DiskDevice, ExtentQueue},
    engine::{Device, Node, Op, Status, Step},
    image::{FileRange, ModelSource, NativeDirectory, NativeHeader},
    memory::{Kind, Lease, Move, ObjectId, Range, Tier},
    platform::{
        objects::{self, RamBuffer},
    },
    resources::SourceExtent,
    Error, Result,
};
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr,
};
type Source = DiskDevice<ExtentQueue<'static, ModelDisk>>;
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Header,
    Directory,
    Done,
    Taken,
}
struct Read {
    buffer: RamBuffer,
    plan: MaybeUninit<Move>,
    leading: usize,
    logical: usize,
    step: u64,
}
struct State {
    disk: Option<Source>,
    unbound: Option<ModelDisk>,
    source_id: Option<ObjectId>,
    source_pin: Option<Lease>,
    header_buffer: Option<RamBuffer>,
    directory_buffer: Option<RamBuffer>,
    header: Option<NativeHeader>,
    directory: Option<NativeDirectory<'static>>,
    /// A graph Image's root, when this activation opened one. Native and
    /// graph Images are told apart by which of the two is set, and every
    /// reader below asks that rather than re-parsing the header.
    graph: Option<crate::image::Directory<'static>>,
    /// The part's extent on its disk, for a graph Image: its directory is
    /// located relative to the part, not to the disk.
    part: Option<crate::image::FileRange>,
    /// The catalogue's placement of this source, kept for the body's plan.
    segment: Option<ModelSource>,
    phase: Phase,
    next: u64,
    instance: Option<u64>,
    read_live: bool,
    failed: Option<Error>,
    started: u64,
}
/// Retained original reader, exact source namespace and pinned header/directory.
/// No allocator/cache/transport or synchronous payload loop is duplicated here.
#[must_use = "Retain selected Image and every accepted DMA owner through recovery"]
pub struct Activation {
    metadata: RamBuffer,
    factory: &'static dyn crate::model::activation::Factory,
    state: *mut State,
    extent: *mut SourceExtent,
    read: *mut Read,
    step: Option<Step<'static, 1, 0>>,
}
/// The SAME namespace/reader after metadata admission, handed off exactly once
/// to the actual weights/program activation. These pins and views remain in
/// the original retained Image frame, without automatic retirement on drop.
pub struct Parts {
    pub disk: Source,
    pub source: &'static Lease,
    pub header: NativeHeader,
    pub directory: NativeDirectory<'static>,
    pub next_step: u64,
    /// Same logical registry owner; metadata alone grants no admission.
    pub instance: u64,
}
/// A graph Image's admitted handoff: the source pin and reader the
/// activation already owns, the parsed directory, and the registered
/// Instance. A graph Image's parts are named by its own directory rather
/// than by a native header, so this is not a `Parts`.
pub struct GraphParts {
    pub disk: Source,
    pub source: &'static Lease,
    /// The catalogue's own placement, which the body's plan re-checks.
    pub segment: ModelSource,
    /// The admitted metadata disk object, whose length bounds the plan.
    pub disk_object: ObjectId,
    pub directory: crate::image::Directory<'static>,
    pub next_step: u64,
    pub instance: u64,
}
fn align(n: usize, a: usize) -> Result<usize> {
    n.checked_add(a - 1)
        .map(|n| n & !(a - 1))
        .ok_or(Error::Capacity)
}
impl Activation {
    /// Open only the selected catalogue source; its device ordinal names the
    /// existing frozen attachment. The first selected Native source is the
    /// current 0.6B bring-up, never a path/name/compiled model table.
    /// # Safety
    /// Serialized activation owner after actual Memory/direct-map setup. This
    /// is the sole opener/reader of the selected PCI function. Keep all source,
    /// frame and target objects live through actual DMA or reset. Step IDs are
    /// this owner's unique non-reused activation IDs. Failure never grants drain.
    pub unsafe fn open(
        source: ModelSource,
        first_step: u64,
        now: u64,
        factory: &'static dyn crate::model::activation::Factory,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let extent_at =
            align(size_of::<State>(), align_of::<SourceExtent>()).map_err(|e| (e, None))?;
        let read_at = align(extent_at + size_of::<SourceExtent>(), align_of::<Read>())
            .map_err(|e| (e, None))?;
        let bytes = read_at
            .checked_add(size_of::<Read>())
            .ok_or((Error::Capacity, None))?;
        let metadata = RamBuffer::allocate(
            4,
            bytes as u64,
            align_of::<State>().max(align_of::<Read>()) as u64,
        )
        .map_err(|_| (Error::Capacity, None))?;
        let base = metadata.pointer();
        let state = base.cast::<State>();
        state.write(State {
            disk: None,
            unbound: None,
            source_id: None,
            source_pin: None,
            header_buffer: None,
            directory_buffer: None,
            header: None,
            directory: None,
            graph: None,
            part: None,
            segment: None,
            phase: Phase::Header,
            next: first_step,
            instance: None,
            read_live: false,
            failed: None,
            started: now,
        });
        let mut owner = Self {
            metadata,
            factory,
            state,
            extent: base.add(extent_at).cast(),
            read: base.add(read_at).cast(),
            step: None,
        };
        match owner.prepare(source) {
            Ok(()) => Ok(owner),
            Err(e) => {
                (*state).failed = Some(e);
                Err((e, Some(owner)))
            }
        }
    }
    unsafe fn prepare(&mut self, source: ModelSource) -> Result<()> {
        if (*self.state).next == 0 || (*self.state).next.checked_add(2).is_none() {
            return Err(Error::Invalid);
        }
        // A graph Image sits on one disk exactly as a native one does: the
        // catalogue names the device for whichever variant it produced, and
        // everything below opens that disk and reads its header. Which parts
        // the Image has is the Image's own question, asked after the header.
        // A graph Image's directory sits at the start of its initializer part,
        // not at the start of the disk: the part is one span of a metadata
        // disk the build published, and the descriptor names that span. A
        // native Image owns the whole disk, so its part starts at zero.
        let (device, bytes, part_sector, graph) = match source {
            ModelSource::Native { image } => (image.device, image.bytes, 0, false),
            ModelSource::Graph { initializer, .. } => {
                (initializer.device, initializer.bytes, initializer.sector, true)
            }
        };
        let ordinal = device.checked_sub(1).ok_or(Error::Invalid)?;
        let index = u16::try_from(ordinal).map_err(|_| Error::Capacity)?;
        let disk = ModelDisk::bring_up(index, 4).map_err(|_| Error::Engine)?;
        let capacity = disk.bytes();
        (*self.state).unbound = Some(disk);
        // Read-only domains start at3: System0 and writable cache2 are never
        // reused as model sources. ExtentQueue projects this original device.
        let domain = ordinal
            .checked_add(3)
            .filter(|n| *n <= u16::MAX as u32)
            .ok_or(Error::Invalid)?;
        let logical = (domain as u64) << 48;
        if capacity == 0 || capacity > 1 << 48 || bytes == 0 {
            return Err(Error::Invalid);
        }
        let part_base = part_sector.checked_mul(512).ok_or(Error::Invalid)?;
        if part_base.checked_add(bytes).filter(|end| *end <= capacity).is_none() {
            return Err(Error::Invalid);
        }
        let range = Range {
            address: logical,
            bytes: capacity,
        };
        let id = objects::with_memory(|m| {
            m.add_range(Tier::Disk, range)?;
            m.import(Kind::Program, Tier::Disk, range)
        })
        .map_err(|_| Error::Capacity)?;
        (*self.state).source_id = Some(id);
        (*self.state).source_pin =
            Some(objects::with_memory(|m| m.pin(id)).map_err(|_| Error::State)?);
        self.extent.write(SourceExtent {
            logical,
            physical: 0,
            bytes: capacity,
        });
        // Immutable extent and current Move live OUTSIDE State, so advancing
        // State never creates a mutable alias over a borrowed Step/extent.
        let extents: &'static [SourceExtent] = core::slice::from_raw_parts(self.extent, 1);
        let disk = (*self.state).unbound.take().unwrap();
        let queue = match ExtentQueue::try_new(disk, extents, capacity) {
            Ok(queue) => queue,
            Err((error, disk)) => {
                (*self.state).unbound = Some(disk);
                return Err(error);
            }
        };
        // Nonzero u32::MAX satisfies this constructor's sole precondition.
        // No I/O was posted and no returned source may disappear on admission.
        (*self.state).disk =
            Some(DiskDevice::new(queue, u32::MAX).expect("nonzero transfer bound"));
        // A native Image's header is one page at the part's start and names
        // its directory. A graph Image is a `MOSFLS01` container whose
        // directory is located from the END of the part, so the whole part is
        // what its parser admits; the part extent is kept for that phase.
        if graph {
            (*self.state).part = Some(FileRange { offset: part_base, bytes });
        }
        (*self.state).segment = Some(source);
        self.start_read(FileRange {
            offset: part_base,
            bytes: if graph { bytes } else { 4096 },
        })
    }
    unsafe fn start_read(&mut self, source: FileRange) -> Result<()> {
        let state = &mut *self.state;
        if state.read_live || self.step.is_some() || source.bytes == 0 {
            return Err(Error::State);
        }
        let first = source.offset & !511;
        let leading = (source.offset - first) as usize;
        let total = source
            .bytes
            .checked_add(leading as u64)
            .and_then(|n| n.checked_add(511))
            .map(|n| n & !511)
            .filter(|n| *n <= isize::MAX as u64)
            .ok_or(Error::Capacity)?;
        let logical = usize::try_from(source.bytes).map_err(|_| Error::Capacity)?;
        let buffer = RamBuffer::allocate(4, total, 4096).map_err(|_| Error::Capacity)?;
        let id = state.next;
        state.next = state.next.checked_add(1).ok_or(Error::Capacity)?;
        self.read.write(Read {
            buffer,
            plan: MaybeUninit::uninit(),
            leading,
            logical,
            step: id,
        });
        state.read_live = true;
        let current = &mut *self.read;
        let plan = objects::with_memory(|m| {
            m.copy_range(
                state.source_pin.as_ref().unwrap(),
                current.buffer.lease()?,
                first,
                0,
                total,
            )
        })
        .map_err(|_| Error::Invalid)?;
        current.plan.write(plan);
        let plan: &'static Move = &*current.plan.as_ptr();
        self.step = Some(Step::new(
            id,
            &[Node {
                device: 0,
                op: Op::Move { plan },
                after: &[],
            }],
            &[],
        )?);
        Ok(())
    }
    /// One bounded original disk/Step action per existing owner pass. Only the
    /// exact complete nonempty Step grants CPU parsing; timeout retains every
    /// accepted DMA owner and is never a reset, placement commit or Ready proof.
    pub fn poll(&mut self, now: u64) -> Result<bool> {
        let state = unsafe { &mut *self.state };
        if let Some(e) = state.failed {
            return Err(e);
        }
        if state.phase == Phase::Done || state.phase == Phase::Taken {
            return Ok(true);
        }
        if now.saturating_sub(state.started) > 10_000_000_000 {
            state.failed = Some(Error::Quarantined);
            if let Some(s) = self.step.as_mut() {
                s.quarantine();
            }
            return Err(Error::Quarantined);
        }
        let result = unsafe { self.advance() };
        if let Err(e) = result {
            unsafe { (*self.state).failed = Some(e) };
            if let Some(s) = self.step.as_mut() {
                if !s.is_drained() {
                    s.quarantine();
                }
            }
        }
        result
    }
    unsafe fn advance(&mut self) -> Result<bool> {
        let state = &mut *self.state;
        let step = self.step.as_mut().ok_or(Error::State)?;
        let disk = state.disk.as_mut().ok_or(Error::State)?;
        if let Some(completion) = disk.poll()? {
            step.complete(0, completion)?;
        }
        if step.status() != Status::Complete {
            step.post_ready(&mut [disk])?;
            return Ok(false);
        }
        let current = &*self.read;
        let plan = current.plan.assume_init_ref();
        let node = step.drained_node(0)?;
        if step.id() != current.step
            || !step.batch().is_empty()
            || node.device != 0
            || !matches!(node.op,Op::Move{plan:p}if ptr::eq(p,plan))
        {
            return Err(Error::Stale);
        }
        objects::with_memory(|m| {
            let o = m.get(current.buffer.object())?;
            if o.location.tier != Tier::Ram
                || o.location.address != plan.destination().address
                || o.bytes < plan.object().bytes
            {
                return Err(crate::memory::Error::Stale);
            }
            Ok(())
        })
        .map_err(|_| Error::Stale)?;
        let bytes: &'static [u8] = core::slice::from_raw_parts(
            current.buffer.pointer().add(current.leading),
            current.logical,
        );
        self.step = None; // release the exact Move borrow before moving its backing holder.
        let read = ptr::read(self.read);
        state.read_live = false;
        match state.phase {
            Phase::Header => {
                let capacity = objects::with_memory(|m| m.get(state.source_id.unwrap()))
                    .map_err(|_| Error::Stale)?
                    .bytes;
                state.header_buffer = Some(read.buffer);
                if let Some(part) = state.part {
                    if read.logical != part.bytes as usize {
                        return Err(Error::Invalid);
                    }
                    let directory = crate::image::Directory::parse(bytes)
                        .map_err(|_| Error::Invalid)?;
                    self.factory.graph_layout(&directory)?;
                    state.graph = Some(directory);
                    state.phase = Phase::Done;
                    return Ok(true);
                }
                let header = NativeHeader::parse(bytes, capacity).map_err(|_| Error::Invalid)?;
                let directory = header.directory();
                state.header = Some(header);
                state.phase = Phase::Directory;
                self.start_read(directory)?;
                Ok(false)
            }
            Phase::Directory => {
                state.directory_buffer = Some(read.buffer);
                let directory = state
                    .header
                    .unwrap()
                    .bind(bytes)
                    .map_err(|_| Error::Invalid)?;
                self.factory.native_layout(&directory)?;
                state.directory = Some(directory);
                state.phase = Phase::Done;
                Ok(true)
            }
            _ => Err(Error::State),
        }
    }
    /// Metadata only after both original read Steps. No Instance/Ready flag,
    /// weight/code bytes, mapped tensors or device completion is manufactured.
    pub fn directory(&self) -> Result<NativeDirectory<'static>> {
        let state = unsafe { &*self.state };
        if state.failed.is_some() || !matches!(state.phase, Phase::Done | Phase::Taken) {
            return Err(Error::State);
        }
        state.directory.ok_or(Error::State)
    }

    /// Return the original fenced Body reader for a later activation. Retain the
    /// exact header/source pin and logical Instance; never reopen the device.
    pub(crate) fn return_parts(&mut self,parts:Parts)->core::result::Result<(),(Error,Parts)>{
        let state=unsafe{&mut*self.state};
        if state.phase!=Phase::Taken||state.disk.is_some()||state.instance!=Some(parts.instance)
            ||state.directory.is_none_or(|d|d.metadata().key!=parts.directory.metadata().key){return Err((Error::State,parts))}
        state.disk=Some(parts.disk);state.next=parts.next_step;state.phase=Phase::Done;Ok(())
    }
    /// Current metadata action for a failure diagnostic, not a readiness flag.
    pub fn phase(&self) -> &'static str {
        match unsafe { (*self.state).phase } {
            Phase::Header => "header",
            Phase::Directory => "directory",
            Phase::Done => "admitted",
            Phase::Taken => "body_handoff",
        }
    }
    /// Same admitted header, retained for exact source ranges and footprints.
    pub fn header(&self) -> Result<NativeHeader> {
        self.directory()?;
        unsafe { (*self.state).header.ok_or(Error::State) }
    }
    /// The graph Image this activation admitted, when it admitted one.
    ///
    /// `None` is a native Image, which is the whole discriminator: the two
    /// containers have different directories and a boot asks which it has
    /// rather than re-parsing a header.
    pub fn graph(&self) -> Option<&crate::image::Directory<'static>> {
        let state = unsafe { &*self.state };
        if state.failed.is_some() || !matches!(state.phase, Phase::Done | Phase::Taken) {
            return None;
        }
        state.graph.as_ref()
    }
    /// Pass the original reader/namespace on to body activation exactly once.
    /// Its original pinned frame survives even on drop/refusal; no new open,
    /// namespace alias, source copy, decoder or queue is constructed.
    /// A graph Image's handoff, parallel to `take_parts`: its directory is
    /// the parse, its identity is the model's own facts, and its parts are
    /// the directory's own names. The tokenizer is the Image's text part.
    pub fn take_graph(&mut self, tokenizer: &[u8]) -> Result<GraphParts> {
        let state = unsafe { &mut *self.state };
        let directory = state.graph.take().ok_or(Error::State)?;
        if state.phase != Phase::Done || self.step.is_some() {
            return Err(Error::State);
        }
        let instance = match state.instance {
            Some(id) => id,
            None => {
                let layout = self.factory.graph_layout(&directory)?;
                let storage = unsafe {
                    RamBuffer::allocate(4, layout.size() as u64, layout.align() as u64)
                }
                .map_err(|_| Error::Capacity)?;
                let base = storage.pointer();
                let model = unsafe {
                    self.factory.bind_graph(
                        &directory,
                        core::slice::from_raw_parts_mut(base, layout.size()),
                    )?
                };
                // The model's own parse is the identity's source: a graph
                // Image declares its geometry in its directory, and only the
                // model that parsed it knows its facts.
                let facts = model.facts();
                let description = directory.description();
                let binding = usize::try_from(description.key).map_err(|_| Error::Invalid)?;
                let weights = unsafe { &*self.state }.part.map_or(0, |p| p.bytes);
                crate::server::text_binding::reserve_heap(tokenizer.len())?;
                crate::server::text_binding::init(
                    tokenizer,
                    crate::server::stage::MIN_CONNECTIONS,
                    binding,
                    description.name,
                )?;
                unsafe {
                    crate::log::write_str(c"ROLE_FLASH_TEXT ready binding=".as_ptr().cast());
                    crate::log::role_hex(binding as u64);
                    crate::log::write_str(c" bytes=".as_ptr().cast());
                    crate::log::role_hex(tokenizer.len() as u64);
                    crate::log::write_str(c"; model_execution_pending\n".as_ptr().cast());
                }
                // Keep the bound context and its storage live for the
                // Instance: the storage is a RAM object, and the model
                // borrows it for `'static`.
                let id = unsafe {
                    crate::engine::owner::create_graph_from_image(
                        &facts,
                        description.name,
                        weights,
                        crate::Policy::RoundRobin,
                    )
                }?;
                let _ = model;
                core::mem::forget(storage);
                state.instance = Some(id);
                id
            }
        };
        let disk = state.disk.take().ok_or(Error::State)?;
        state.phase = Phase::Taken;
        let next_step = state.next;
        let source: &'static Lease = unsafe { (&*self.state).source_pin.as_ref().unwrap() };
        Ok(GraphParts {
            disk,
            source,
            segment: state.segment.ok_or(Error::State)?,
            disk_object: state.source_id.ok_or(Error::State)?,
            directory,
            next_step,
            instance,
        })
    }
    pub fn take_parts(&mut self, tokenizer: &[u8]) -> Result<Parts> {
        self.directory()?;
        let state = unsafe { &mut *self.state };
        if state.phase != Phase::Done || self.step.is_some() {
            return Err(Error::State);
        }
        // Registration precedes reader transfer and happens exactly once.
        // Core keeps native=None in Activating until real resource binding.
        let instance = match state.instance {
            Some(id) => id,
            None => {
                let directory = state.directory.ok_or(Error::State)?;
                let envelope = directory.envelope().map_err(|_| Error::Invalid)?;
                let name = directory.name().map_err(|_| Error::Invalid)?;
                let weights = state.header.ok_or(Error::State)?.weights().bytes;
                // The canonical builder compares each selected Native codec
                // literally against the shared System kind1 payload. After its
                // real disk fence/CRC, bind that admitted codec to THIS Image
                // key. Equal vocabularies or names are not that proof.
                let binding = usize::try_from(directory.metadata().key)
                    .map_err(|_| Error::Invalid)?;
                crate::server::text_binding::reserve_heap(tokenizer.len())?;
                crate::server::text_binding::init(tokenizer,
                    crate::server::stage::MIN_CONNECTIONS, binding, name)?;
                // Safety: serialized boot owner; all strings are static.
                unsafe {
                    crate::log::write_str(c"ROLE_NATIVE_TEXT ready binding=".as_ptr().cast());
                    crate::log::role_hex(binding as u64);
                    crate::log::write_str(c" bytes=".as_ptr().cast());
                    crate::log::role_hex(tokenizer.len() as u64);
                    let (retained,free)=crate::server::text_binding::memory_stats();
                    crate::log::write_str(c" retained_object_bytes=".as_ptr().cast());
                    crate::log::role_hex(retained as u64);
                    crate::log::write_str(c" free_payload_bytes=".as_ptr().cast());
                    crate::log::role_hex(free as u64);
                    crate::log::write_str(c"; model_execution_pending\n".as_ptr().cast());
                }
                // A single first request uses the original round-robin policy.
                // Frozen benchmark settings are independent and unchanged.
                let id = unsafe {
                    crate::engine::owner::create_from_image(
                        &envelope,
                        name,
                        weights,
                        crate::Policy::RoundRobin,
                    )
                }?;
                state.instance = Some(id);
                id
            }
        };
        let disk = state.disk.take().ok_or(Error::State)?;
        state.phase = Phase::Taken;
        let header = state.header.unwrap();
        let directory = state.directory.unwrap();
        let next_step = state.next;
        let source: &'static Lease = unsafe { (&*self.state).source_pin.as_ref().unwrap() };
        Ok(Parts {
            disk,
            source,
            header,
            directory,
            next_step,
            instance,
        })
    }

    /// The executable-supplied model factory retained with this Image.
    pub(crate) fn factory(&self) -> &'static dyn crate::model::Factory { self.factory }

    /// Canonical charged metadata identity, for accounting only.
    pub fn metadata_object(&self) -> ObjectId {
        self.metadata.object()
    }
}

/// Original logical parts loaded through this SAME retained reader and Step.
pub mod body;

/// A graph Image's own banks, through that SAME reader and Step.
pub mod graph_body;

/// Real mapped tensor upload on the original GPU transport.
pub mod upload;

/// Original module relocation and actual code-upload fence.
pub mod code;

/// Actual entry templates and initialized shader-local backing.
pub mod resources;

/// Fenced coherent command storage and same-Instance native binding.
pub mod acceptance;

mod retirement;
