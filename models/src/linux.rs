// SPDX-License-Identifier: MIT
//! Linux vendor-driver execution of the Image's original graph/recipes.
//! The driver owns storage and submits original kernels. Model operands,
//! metadata, state initialization and Commit use the serving implementation.
extern crate std;
use crate::{qwen, qwen3::execution::{Binding, Inputs, InputsLayout, Source}, qwen3_5 as hybrid};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{self, page_tables::Mapping, program::Stream},
    image::{FileRange, MappedPart, NativeBinding, Directory, ProgramPayload},
    memory::{
        self,
        state::transfer::MappedRange,
        Kind, ObjectMemory, Range, Tier,
    },
    model::{program::SlotStorage, PreparationHandoff, PreparationSlot},
    resources::{Completion, Device, Op, Posted, Ticket},
    engine::{objects::{Admission, InstanceWorkspace, InstanceWorkspaceLayout}, policy::loaded},
    platform::objects,
    Envelope, Image, Instance, Policy,
    Error, Result, Work,
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    rc::Rc,
    boxed::Box,
    vec,
    vec::Vec,
};

/// Synchronous host callbacks; kernel/COPY callbacks record the retained graph.
/// `sync` returns success only after that stream's actual completion. The caller
/// retains every allocation and loaded module until run returns, including on
/// failure; before freeing it must synchronize or destroy the driver context.
#[repr(C)]
pub struct Driver {
    /// Managed storage: the returned GPU address is also a live CPU alias.
    pub allocate: unsafe extern "C" fn(u64) -> u64,
    pub upload: unsafe extern "C" fn(u64, *const u8, usize) -> i32,
    pub load: unsafe extern "C" fn(u32, *const u8, usize, *const u8, usize) -> i32,
    pub kernel: unsafe extern "C" fn(u32, *const u8, usize, *const u32, *const u32, u32, *const u32) -> i32,
    pub copy: unsafe extern "C" fn(u64, u64, u32) -> i32,
    pub sync: unsafe extern "C" fn() -> i32,
    /// 0: replay cached decode (1 means absent), 1: begin recording,
    /// 2: finish recording and launch, 3: discard failed recording,
    /// 4: query whether a recorded key exists (1 means absent).
    /// Keys identify the serving preparation cache's exact TemplateKey.
    pub program: unsafe extern "C" fn(u32, u64) -> i32,
    /// 0: request start, 1: committed output, 2: request end.
    pub event: unsafe extern "C" fn(u32, u32, u32, u32) -> i32,
    pub compute_units: u32,
    pub max_threads_per_sm: u32,
    pub patch: unsafe extern "C" fn(u64, u32, u64, u64, u32) -> i32,
    /// Zero queries available RAM minus the process reserve; nonzero allocates
    /// retained pinned, CPU/GPU coherent UVA storage (zero means failure).
    pub coherent: unsafe extern "C" fn(u64) -> u64,
    /// 0: record wait, 1: record publish, 2: rebind a cached wait.
    pub flag: unsafe extern "C" fn(u64, u64, u32, u32) -> i32,
    pub query: unsafe extern "C" fn() -> i32,
    /// 0: COPY enqueue, 1: record fence, 2: query fence (1 means pending).
    pub movement: unsafe extern "C" fn(u32, u64, u64, u32) -> i32,
    pub workers: u32,
    pub source_read: unsafe extern "C" fn(u64, *mut u8, usize) -> i32,
    pub source_bytes: u64,
    pub available: unsafe extern "C" fn() -> u64,
}
#[repr(C)]
pub struct Request {
    pub tokens: *const u32,
    pub count: u32,
    pub outputs: u32,
}
fn status(code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Engine)
    }
}
fn read(file: &mut File, span: FileRange) -> Result<Vec<u8>> {
    let mut bytes = vec![0; usize::try_from(span.bytes)?];
    file.seek(SeekFrom::Start(span.offset))
        .map_err(|_| Error::Invalid)?;
    file.read_exact(&mut bytes).map_err(|_| Error::Invalid)?;
    Ok(bytes)
}
// The vendor allocation's GPU address is also its ledger location; no synthetic
// page tables, physical addresses or emulated MMU completion are involved.
type Memory = ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>;
fn mapping(driver: &Driver, memory: &mut Memory, bytes: u64) -> Result<Mapping> {
    let bytes = bytes.max(4096).next_multiple_of(4096);
    let address = unsafe { (driver.allocate)(bytes) };
    if address == 0 {
        return Err(Error::Capacity);
    }
    memory.add_range(Tier::Vram, Range { address, bytes })?;
    let id = memory.allocate(Kind::Tensor, Tier::Vram, bytes, 256)?;
    Ok(unsafe { Mapping::after_vendor_mapping(memory, id, address)? })
}
fn range(map: &Mapping) -> MappedRange<'_> {
    MappedRange::new(map, 0, map.bytes())
}
fn bank(
    driver: &Driver,
    memory: &mut Memory,
    file: &mut File,
    span: FileRange,
) -> Result<Mapping> {
    let map = mapping(driver, memory, span.bytes)?;
    let mut offset = 0;
    // Read and upload bounded chunks of the original Image, without exporting a
    // checkpoint or keeping a second model representation on disk.
    while offset < span.bytes {
        let bytes = read(
            file,
            FileRange {
                offset: span.offset + offset,
                bytes: (span.bytes - offset).min(16 << 20),
            },
        )?;
        status(unsafe {
            (driver.upload)(map.virtual_address() + offset, bytes.as_ptr(), bytes.len())
        })?;
        offset += bytes.len() as u64;
    }
    Ok(map)
}
/// CUDA storage/submission seam for the serving Binding's prepared Program.
/// The vendor owns its executable graph; no second command list or Step loop.
pub(crate) struct Vendor<'a> {
    driver: &'a Driver,
    key: u64,
    capturing: bool,
    pending: Option<(Ticket, Result<()>)>,
    asynchronous: bool,
}
impl<'a> Vendor<'a> {
    pub(crate) fn new(driver: &'a Driver, asynchronous: bool) -> Self {
        Self { driver, key: 0, capturing: false, pending: None, asynchronous }
    }
    pub(crate) fn clear(&mut self) -> Result<()> {
        if self.capturing {
            self.capturing = false;
            status(unsafe { (self.driver.program)(3, self.key) })?;
        }
        Ok(())
    }
}
impl Stream for Vendor<'_> {
    fn select(&mut self, key: u64, wait: Option<&gpu::program::CoherentFlag<'_>>, ports: &[gpu::program::CopySlot], copies: &[gpu::program::CopyOperands]) -> Result<bool> {
        self.key = key;
        let recorded = match unsafe { (self.driver.program)(4, key) } {
            0 => true, 1 => false, code => { status(code)?; unreachable!() },
        };
        if recorded {
            if let Some(flag) = wait { status(unsafe { (self.driver.flag)(key, flag.range().address(), flag.value(), 2) })?; }
            for (port, copy) in ports.iter().zip(copies) { status(unsafe { (self.driver.patch)(self.key, port.stream_index() as u32, copy.source, copy.destination, copy.bytes) })?; }
        } else {
            status(unsafe { (self.driver.program)(1, key) })?;
            self.capturing = true;
        }
        Ok(recorded)
    }

    fn kernel(&mut self, entry: u32, parameters: &[u8], grid: [u32; 3], block: [u32; 3],
        shared: u32, cluster: Option<gpu::launch::Cluster>) -> gpu::Result<()> {
        let cluster = cluster.map_or([0; 3], |cluster| cluster.dimensions);
        status(unsafe { (self.driver.kernel)(entry, parameters.as_ptr(), parameters.len(),
            grid.as_ptr(), block.as_ptr(), shared, cluster.as_ptr()) }).map_err(gpu::Error::from)
    }
    fn copy(&mut self, source: u64, destination: u64, bytes: u32) -> gpu::Result<()> {
        status(unsafe { (self.driver.copy)(source, destination, bytes) }).map_err(gpu::Error::from)
    }
    fn flag(&mut self, address: u64, value: u32, publish: bool) -> gpu::Result<()> {
        status(unsafe { (self.driver.flag)(self.key, address, value, u32::from(publish)) }).map_err(gpu::Error::from)
    }
}
/// The existing Step's Move list on an independent vendor copy stream.
pub(crate) struct VendorCopy<'a> { driver: &'a Driver, pending: Option<Ticket>, failed: bool }
impl<'a> VendorCopy<'a> {
    pub(crate) fn new(driver: &'a Driver) -> Self { Self { driver, pending: None, failed: false } }
}
impl Device for VendorCopy<'_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.pending.is_some() { return Ok(Posted::Busy); }
        let Op::Move { plan } = op else { return Err(Error::Invalid) };
        let (list, count) = plan.list();
        self.pending = Some(ticket);
        self.failed = false;
        for copy in unsafe { core::slice::from_raw_parts(list as *const gpu::program::CopyOperands, count as usize) } {
            if unsafe { (self.driver.movement)(0, copy.source, copy.destination, copy.bytes) } != 0 { self.failed = true; break; }
        }
        self.failed |= unsafe { (self.driver.movement)(1, 0, 0, 0) } != 0;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        let Some(ticket) = self.pending else { return Ok(None) };
        let code = unsafe { (self.driver.movement)(2, 0, 0, 0) };
        if code == 1 { return Ok(None); }
        status(code)?;
        self.pending = None;
        Ok(Some(Completion { ticket, result: if self.failed { Err(Error::Engine) } else { Ok(()) }, busy_ns: 0 }))
    }
}
impl Device for Vendor<'_> {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        // API failure after launch still needs the stream fence before retirement.
        let result = status(unsafe { (self.driver.program)(if self.capturing { 2 } else { 0 }, self.key) });
        self.pending = Some((ticket, result));
        self.capturing = false;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        let Some((ticket, result)) = self.pending else { return Ok(None); };
        if self.asynchronous {
            let code = unsafe { (self.driver.query)() };
            if code == 1 { return Ok(None); }
            status(code)?;
        } else { status(unsafe { (self.driver.sync)() })?; }
        self.pending = None;
        Ok(Some(Completion { ticket, result, busy_ns: 0 }))
    }
}
/// Execute serial requests through the serving target/draft/acceptance Program.
/// Hybrid and Flash Images share this owner/request/Step/Commit lifecycle.
/// # Safety
/// Requests and token spans are valid for this call. Driver implements the
/// ownership/fence contract above and events consume their values synchronously.
pub unsafe fn run(
    path: &str,
    image_bytes: u64,
    requests: &[Request],
    driver: &Driver,
) -> Result<()> {
    let mut file = File::open(path).map_err(|_| Error::Invalid)?;
    let header_bytes = read(
        &mut file,
        FileRange {
            offset: 0,
            bytes: 4096,
        },
    )?;
    if &header_bytes[..8] == b"MOSFLC01" {
        return flash::run(file, image_bytes, requests, driver, &header_bytes);
    }
    let tail = read(&mut file, FileRange { offset: image_bytes.checked_sub(512).ok_or(Error::Invalid)?, bytes: 512 })?;
    let suffix = read(&mut file, Directory::directory_range(&tail, image_bytes)?)?;
    let retained = Directory::from_suffix(&suffix, image_bytes)?.retained_range()?;
    let metadata = read(&mut file, retained)?;
    let outer = Directory::from_suffix(&metadata, image_bytes)?;
    let directory = outer.native.ok_or(Error::Invalid)?;
    let weights_range = outer.tensors.extent(0)?;
    let rotary_range = outer.tensors.extent(1)?;
    let schema = directory
        .tensor_inline_named(b"modelos.qwen3_5")?
        .ok_or(Error::Invalid)?;
    let mut memory = Memory::new(93);
    let weights = bank(driver, &mut memory, &mut file, weights_range)?;
    let rotary = bank(driver, &mut memory, &mut file, rotary_range)?;
    let parts = [
        MappedPart {
            source: weights_range,
            mapping: &weights,
            more: &[],
        },
        MappedPart {
            source: rotary_range,
            mapping: &rotary,
            more: &[],
        },
    ];
    let model = qwen::binding::Model::bind_hybrid(NativeBinding::new(directory, &parts), schema)?;
    let facts = model.schema().facts();
    let capacity = requests.iter().try_fold(None, |largest, r| {
        r.count.checked_add(r.outputs).map(|n| Some(largest.unwrap_or(0).max(n))).ok_or(Error::Capacity)
    })?.ok_or(Error::Invalid)?;
    // This is request admission against the Image's compiled envelope.
    if capacity > facts.sequence || requests.iter().any(|r| r.count == 0 || r.outputs == 0) {
        return Err(Error::Capacity);
    }
    let payload = outer.program_payload();
    let mut modules = directory.programs().enumerate().map(|(index, source)|
        modelos_core::image::modules::upload::ModuleInfo::new(source, index))
        .collect::<Vec<_>>();
    let module_layout = modelos_core::image::modules::upload::Layout::for_image(&mut modules, payload)?;
    let entries = load_modules(driver, &modules, payload)?;
    let registry = modelos_core::image::modules::Registry { entries: &entries };
    let geometry = hybrid::state::Layout::for_tokens(model.schema(), capacity);
    let kv_bytes = geometry.bytes().next_multiple_of(4096);
    let kv_address = (driver.allocate)(kv_bytes);
    if kv_address == 0 {
        return Err(Error::Capacity);
    }
    memory.add_range(
        Tier::Vram,
        Range {
            address: kv_address,
            bytes: kv_bytes,
        },
    )?;
    let backing = memory::KvBacking::reserve(&mut memory, Tier::Vram, kv_bytes, 256, capacity, 1)?;
    let kv_map = Mapping::after_vendor_mapping(&mut memory, backing.object(), kv_address)?;
    let mut pool = memory::KvPool::<{ objects::RANGES }>::from_backing(backing).map_err(|(e, _)| e)?;
    let metadata_layout = hybrid::metadata::Layout::for_model(model.schema(), capacity)?;
    let metadata_map = mapping(driver, &mut memory, metadata_layout.bytes())?;
    let workspace_layout = hybrid::workspace::Layout::maximum(model.schema(), &model.architecture())?;
    let workspace = mapping(driver, &mut memory, workspace_layout.bytes())?;
    let zeros = mapping(driver, &mut memory, 2 << 20)?;
    // cuMemAlloc does not initialize memory; the immutable zero bank is actual
    // uploaded bytes, and state initialization uses the original COPY recipes.
    let zero_bytes = vec![0u8; zeros.bytes() as usize];
    status((driver.upload)(
        zeros.virtual_address(),
        zero_bytes.as_ptr(),
        zero_bytes.len(),
    ))?;
    let state_layout = model.state_layout(capacity)?;
    let shape = model.architecture().shape_class(qwen::arch::HYBRID_DECODE_CLASS)
        .or_else(|| model.architecture().shape_classes().next()).ok_or(Error::Invalid)?;
    let preparation_layout = model.preparation_layout(shape, state_layout, module_layout.largest_constant)?;
    let slot_layout = &preparation_layout.slots.0;
    let output = mapping(driver, &mut memory, slot_layout.readback.size() as u64)?;
    let extra_map = mapping(driver, &mut memory, slot_layout.extra.size() as u64)?;
    let layers = model.layers().collect::<Vec<_>>();
    let metadata = hybrid::metadata::Port::new(
        metadata_layout,
        range(&metadata_map),
        range(&kv_map),
        range(&zeros),
    );
    let rounds = hybrid::rounds::Rounds::after_mapping(
        &model,
        &layers,
        range(&workspace),
        range(&kv_map),
        &metadata,
        geometry.kv_tokens() + 1,
        hybrid::sampling::Device {
            compute_units: driver.compute_units,
            max_threads_per_sm: driver.max_threads_per_sm,
        },
    );
    let input_map = mapping(driver, &mut memory, InputsLayout::new(facts.sequence, 1, 4)?.bytes as u64)?;
    core::ptr::write_bytes(input_map.virtual_address() as *mut u8, 0, input_map.bytes() as usize);
    let input_cpu = core::slice::from_raw_parts_mut(input_map.virtual_address() as *mut u64, input_map.bytes() as usize / 8);
    let inputs = Inputs::after_mapping(range(&input_map), input_cpu, InputsLayout::new(facts.sequence, 1, 4)?, &mut pool, &mut memory);
    let row_map = mapping(driver, &mut memory, metadata_layout.bytes())?;
    core::ptr::write_bytes(row_map.virtual_address() as *mut u8, 0, metadata_layout.bytes() as usize);
    let rows = core::slice::from_raw_parts_mut(row_map.virtual_address() as *mut UnsafeCell<u8>, metadata_layout.bytes() as usize);
    let readback = core::slice::from_raw_parts_mut(output.virtual_address() as *mut UnsafeCell<i64>, slot_layout.readback.size() / 8);
    let extra = core::slice::from_raw_parts_mut(extra_map.virtual_address() as *mut UnsafeCell<u64>, slot_layout.extra.size() / 8);
    let unused = MappedRange::new(&output, 0, 0);
    let preparation = PreparationHandoff {
        template: Rc::new(modelos_core::image::activation::resources::TemplateSources::new(
            gpu::program::TemplateStorage { descriptors: &mut [], push_words: &mut [], relocations: &mut [] })),
        slots: modelos_core::model::program::BindingSlots::new(PreparationSlot {
            storage: SlotStorage { rows: range(&row_map), descriptor_source: None, descriptors: unused,
                push: unused, readback: range(&output), signal: unused, extra: Some(range(&extra_map)) },
            rows,
            descriptor_source: &mut [], push: &mut [], readback, signal: &mut [],
            relocations: &mut [], extra,
        }, None),
    };
    status((driver.sync)())?;
    let mut binding = Binding::after_vendor_activation(Source::Hybrid(rounds), inputs, &preparation, registry,
        Vendor::new(driver, false));
    let bounds = Envelope::declared(&directory.envelope(), weights_range.bytes)?;
    serve(&mut binding, driver, requests, facts.key, bounds)
}
unsafe fn serve<'a>(binding: &'a mut dyn modelos_core::model::Runtime<'a>, driver: &Driver,
    requests: &[Request], key: u64, mut bounds: Envelope) -> Result<()> {
    bounds.max_batch = 1;
    bounds.host = bounds.weights_host + bounds.request_host;
    let image = Image::candidate(key, bounds);
    let layout = InstanceWorkspaceLayout::for_image(&image)?;
    let mut owner_storage = vec![0u64; layout.bytes.div_ceil(8)];
    let workspace = InstanceWorkspace::bind(layout, owner_storage.as_mut_ptr().cast());
    let mut instance = Box::<Instance>::new_uninit();
    Instance::loaded_into(instance.as_mut_ptr(), 93, image, modelos_core::engine::Gpu::new(), Policy::RoundRobin,
        Box::new(loaded::Policy::new(loaded::DEFAULT)?), workspace);
    let mut instance = instance.assume_init();
    instance.bind_model_activation(binding).map_err(|(error, _)| error)?;
    let mut events = [None];
    for (index, request) in requests.iter().enumerate() {
        let prompt = core::slice::from_raw_parts(request.tokens, request.count as usize);
        let admission = Admission { session: 1, sharing_scope: 0, request: index as u32 + 1,
            output: request.outputs, first_deadline: 0, token_interval: 0, sampling: Default::default() };
        instance.admit(admission, prompt)?;
        status((driver.event)(0, index as u32, 0, 0))?;
        while instance.accounting().live != 0 {
            modelos_core::engine::owner_loop::post(&mut instance, 0)?;
            let count = modelos_core::engine::owner_loop::poll(&mut instance, &mut events, 0).map_err(|(error, _)| error)?;
            for event in events[..count].iter().flatten() {
                status((driver.event)(1, index as u32, event.token, event.sequence))?;
                if event.terminal { instance.acknowledge(event.session, event.handle, 0)?; }
            }
        }
        status((driver.event)(2, index as u32, 0, 0))?;
    }
    Ok(())
}

mod flash;

unsafe fn load_modules<'a>(driver: &Driver, modules: &[modelos_core::image::modules::upload::ModuleInfo<'a>],
    payload: ProgramPayload<'a>) -> Result<Vec<modelos_core::image::modules::Entry<'a>>> {
    let mut entries = Vec::new();
    for (index, info) in modules.iter().enumerate() {
        let source = info.source;
        if source.function_only { continue; }
        let module = payload.module(source);
        status((driver.load)(index as u32, module.as_ptr(), module.len(), source.entry.as_ptr(), source.entry.len()))?;
        entries.push(modelos_core::image::modules::Entry::after_vendor_load(info, index as u32));
    }
    Ok(entries)
}
