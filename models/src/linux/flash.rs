// SPDX-License-Identifier: MIT
//! File and vendor allocation bindings for the original Flash activation.
use super::*;
use crate::activation::{FlashContext, FACTORY};
use modelos_core::{
    disk::{BlockQueue, ExtentQueue, weights::SourceDisk},
    image::{BootSegment, Directory, ImageLoads, LoadBank, LoadSource, ModelSource, TensorBinding},
    memory::{Location, MemoryRegion, CoherentRam},
    model::{Factory, Model},
};
use std::{os::unix::fs::FileExt, sync::{Arc, atomic::{AtomicBool, Ordering}}, thread};

/// The file is the transport; logical extents, Moves, and completion ownership
/// remain in ExtentQueue, DiskDevice, and WeightReader.
struct FileQueue { read: unsafe extern "C" fn(u64, *mut u8, usize) -> i32, completed: Option<Result<()>> }
impl BlockQueue for FileQueue {
    fn post(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        if self.completed.is_some() { return Ok(Posted::Busy); }
        self.completed = Some(status(unsafe { (self.read)(source, destination.address as *mut u8, bytes as usize) }));
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> { Ok(self.completed.take()) }
}
unsafe fn allocate(driver: &Driver, bytes: u64, coherent: bool) -> Result<Mapping> {
    let bytes = bytes.max(4096).next_multiple_of(4096);
    let address = if coherent { (driver.coherent)(bytes) } else { (driver.allocate)(bytes) };
    if address == 0 { return Err(Error::Capacity); }
    objects::with_memory(|m| {
        m.add_range(Tier::Ram, Range { address, bytes })?;
        let id = m.allocate(Kind::Tensor, Tier::Ram, bytes, 256)?;
        Mapping::after_vendor_mapping(m, id, address).map_err(Error::from)
    })
}
unsafe fn bytes<'a>(mapping: &'a Mapping) -> &'a mut [u8] {
    core::slice::from_raw_parts_mut(mapping.virtual_address() as *mut u8, mapping.bytes() as usize)
}

struct Workers {
    running: Arc<AtomicBool>,
    threads: Vec<thread::JoinHandle<()>>,
    previous: u32,
}
impl Drop for Workers {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        for worker in self.threads.drain(..) { let _ = worker.join(); }
        modelos_core::platform::processor::CPUS.store(self.previous, Ordering::Release);
    }
}

pub(super) unsafe fn run(mut file: File, capacity: u64, requests: &[Request], driver: &Driver, header: &[u8]) -> Result<()> {
    let word = |at| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    if u32::from_le_bytes(header[8..12].try_into().unwrap()) != 2 || word(16) != capacity {
        return Err(Error::Invalid);
    }
    let metadata = FileRange { offset: word(48), bytes: word(56) };
    if metadata.offset > capacity || metadata.bytes > capacity - metadata.offset { return Err(Error::Invalid); }
    let input = read(&mut file, metadata)?;
    let directory = Directory::parse(&input)?;
    let _pool = objects::HostPool::new(0);
    if directory.native()?.is_some() { return Err(Error::Invalid); }
    let mut storage = Box::<FlashContext<'_>>::new_uninit();
    let pointer = storage.as_mut_ptr();
    let model = FACTORY.bind_graph(&directory, core::slice::from_raw_parts_mut(
        pointer.cast(), core::mem::size_of::<FlashContext<'_>>()))?;
    let context = storage.assume_init();
    let facts = model.facts();
    if requests.is_empty() || requests.iter().any(|r| r.count == 0 || r.outputs == 0
        || u64::from(r.count) + u64::from(r.outputs) > directory.description().context) { return Err(Error::Capacity); }
    let original = &context.model;
    let sources = original.sources();
    let extents = (0..sources.extent_count()).map(|i| sources.extent(i))
        .collect::<core::result::Result<Vec<_>, _>>()?;
    let segment = |kind, offset, bytes| BootSegment { kind, device: 17, physical: 0,
        bytes, sector: offset / 512, crc: 0, source_device: 1 };
    let loads = ImageLoads::new(ModelSource::Graph {
        programs: segment(7, word(32), word(40)), initializer: segment(8, metadata.offset, metadata.bytes), source_device: 1,
    }, &directory, capacity)?;
    let mut source_queue = ExtentQueue::try_new(FileQueue { read: driver.source_read, completed: None },
        &extents, sources.capacity()).map_err(|(e, _)| e)?;
    let mut banks = Vec::new();
    let mut aliases = Vec::new();
    for tensors in [directory.tensors, *directory.controls()] {
        let mut group = Vec::new();
        for bank in 0..tensors.banks() { group.push(allocate(driver, tensors.bank(bank)?.bytes, false)?); }
        for alias in 0..tensors.maps() { aliases.push((banks.len() + tensors.alias(alias)?.bank as usize, tensors.alias(alias)?.va)); }
        banks.extend(group);
    }
    let mut staging = vec![0u8; (16 << 20) + 1024];
    for load in loads.iter() {
        let load = load?;
        let index = match load.bank {
            LoadBank::Tensor(i) => i as usize,
            LoadBank::Control(i) => directory.tensors.banks() as usize + i as usize,
            LoadBank::Program(_) => continue, // Vendor loads original CUBINs below.
        };
        let destination = banks[index].virtual_address() + load.destination_offset - modelos_core::image::BANK_ALIGN;
        for at in (0..load.bytes).step_by(16 << 20) {
            let size = (load.bytes - at).min(16 << 20) as u32;
            match load.source {
                LoadSource::Zero => staging[512..512 + size as usize].fill(0),
                LoadSource::Disk { range, .. } => {
                    file.read_exact_at(&mut staging[512..512 + size as usize], range.offset + at)
                        .map_err(|_| Error::Engine)?;
                }
                LoadSource::LogicalDisk { range, .. } => {
                    source_queue.post(range.offset + at, Location { tier: Tier::Ram, address: staging.as_mut_ptr().add(512) as u64 }, size)?;
                    loop { if let Some(result) = source_queue.poll()? { result?; break; } }
                }
            }
            status((driver.upload)(destination + at, staging.as_ptr().add(512), size as usize))?;
        }
    }
    drop(source_queue);
    let weight_maps = aliases.iter().map(|&(index, _)| &banks[index]).collect::<Vec<_>>();
    model.bind_tensors(TensorBinding::after_residency(directory.tensors, &weight_maps[..directory.tensors.maps() as usize]))?;
    let state = model.state_layout()?;
    let state_source = allocate(driver, state.metadata_source_bytes, true)?;
    let state_destination = allocate(driver, state.metadata_bytes, false)?;
    let kv_bytes = state.kv_bytes.max(4096).next_multiple_of(4096);
    let address = (driver.allocate)(kv_bytes);
    if address == 0 { return Err(Error::Capacity); }
    let mut pool = objects::with_memory(|memory| {
        memory.add_range(Tier::Ram, Range { address, bytes: kv_bytes })?;
        let backing = memory::KvBacking::reserve(memory, Tier::Ram, kv_bytes, 256,
            state.kv_tokens, state.page_tokens)?;
        memory::KvPool::<{ objects::RANGES }>::from_backing(backing).map_err(|(error, _)| error)
    })?;
    let kv = objects::with_memory(|memory| Mapping::after_vendor_mapping(memory, pool.object(), address))?;
    bytes(&state_source).fill(0);
    model.initialize_metadata(Some((range(&state_source), core::slice::from_raw_parts(
        state_source.virtual_address() as *const UnsafeCell<u8>, state.metadata_source_bytes as usize))), range(&state_destination), range(&kv))?;
    let execution = model.execution_layout(0, driver.compute_units)?;
    let arguments = allocate(driver, execution.frame.size() as u64, true)?;
    let workspace = allocate(driver, execution.workspace_bytes, false)?;
    let extra = model.preparation_layout(model.eager_preparation_shape().unwrap(), state, 0)?.unwrap().slots[0].unwrap().extra.size();
    let slot = allocate(driver, (16 + extra) as u64, true)?;
    bytes(&slot).fill(0);
    let unused = MappedRange::new(&slot, 0, 0);
    model.initialize_program_preparation(0, slot.object(), PreparationHandoff {
        template: Rc::new(modelos_core::image::activation::resources::TemplateSources::new(
            gpu::program::TemplateStorage { descriptors: &mut [], push_words: &mut [], relocations: &mut [] })),
        slots: [Some(PreparationSlot {
            storage: SlotStorage { rows: unused, descriptor_source: None, descriptors: unused,
                push: unused, readback: unused, signal: range(&slot).sub(0, 4), extra: Some(range(&slot).sub(16, extra as u64)) },
            rows: &mut [], descriptor_source: &mut [], push: &mut [], readback: &mut [],
            signal: core::slice::from_raw_parts_mut(slot.virtual_address() as *mut UnsafeCell<u32>, 1), relocations: &mut [],
            extra: core::slice::from_raw_parts_mut((slot.virtual_address() + 16) as *mut UnsafeCell<u64>, extra / 8),
        }), None],
    })?;
    let mut programs = vec![modelos_core::image::Program { role: &[], entry: &[], offset: 0, bytes: 0,
        max_sequences: 0, dynamic_shared: 0, function_only: false, origin: None }; model.kernel_bindings(None)?];
    model.kernel_bindings(Some(&mut programs))?;
    let payload = original.payload();
    let mut modules = programs.iter().enumerate().map(|(i, &p)| modelos_core::image::modules::upload::ModuleInfo::new(p, i)).collect::<Vec<_>>();
    modelos_core::image::modules::upload::Layout::for_image(&mut modules, payload)?;
    let entries = load_modules(driver, &modules, payload)?;
    let registry = modelos_core::image::modules::Registry { entries: &entries };
    bytes(&arguments).fill(0);
    model.initialize_arguments(registry, bytes(&arguments), range(&workspace), 0)?;
    model.bind_argument_mapping(range(&arguments))?;
    // The original RAM tier takes its own chunks and reserve from the guest's
    // currently available RAM; the driver pins this backing once, with UVA.
    let room = (driver.coherent)(0);
    if room == 0 { return Err(Error::Capacity); }
    let host = (driver.coherent)(room);
    if host == 0 { return Err(Error::Capacity); }
    objects::with_memory(|memory| memory.add_range(modelos_core::memory::Tier::Ram, Range { address: host, bytes: room }))?;
    let extent_bytes = MemoryRegion::<CoherentRam>::allocate(Kind::Tensor, extents.len() as u64 * core::mem::size_of::<modelos_core::resources::SourceExtent>() as u64, 8)?;
    let table = core::slice::from_raw_parts_mut(extent_bytes.pointer().cast(), extents.len());
    table.copy_from_slice(&extents);
    let disk = SourceDisk::from_queue(FileQueue { read: driver.source_read, completed: None }, extent_bytes, extents.len(), driver.source_bytes)?;
    let mut reader = modelos_core::WeightReader::new(disk, 1, 1);
    // The same resident tier lays out, admits and fills the original profile
    // prefix; only allocation and the completed upload use vendor callbacks.
    let mut resident = modelos_core::memory::tier::resident::Resident::new();
    for index in 0..modelos_core::model::MAX_CACHE_CHUNKS {
        let Some(chunk) = model.cache_chunk(index)? else { break };
        resident.push(chunk);
    }
    let mut cache_maps = Vec::new();
    let mut available = (driver.available)();
    let mut cache_ids = [None; modelos_core::model::MAX_CACHE_CHUNKS];
    let (placed, _) = resident.place(&mut cache_ids, |bytes| {
        if bytes > available { return None; }
        let map = allocate(driver, bytes, false).ok()?;
        available -= bytes;
        let id = map.object();
        cache_maps.push(map);
        Some(id)
    })?;
    resident.prepare_with_ram(placed, modelos_core::memory::tier::POOL_RESERVE, false)?;
    for index in 0..placed {
        let (mut cursor, mut landed) = (0, 0);
        while !resident.fill(index, &mut cursor, &mut landed, &mut reader,
            |slot, parts| model.cache_parts(slot, parts), |slot| model.cache_slot_offset(slot))? {}
        let bytes = resident.target(index).unwrap().0;
        let source = objects::ram_cpu_address(resident.staging().unwrap(), bytes);
        status((driver.upload)(cache_maps[index].virtual_address(), source, bytes as usize))?;
    }
    let cache_refs = cache_maps.iter().collect::<Vec<_>>();
    if let Some(base) = resident.bind_mappings(&cache_ids, &cache_refs) {
        model.bind_cache(base, resident.layout())?;
    }
    model.cache_filled(resident.slots());
    while resident.retire_next()? {}
    let room = objects::with_memory(|m| m.cache_room(1, modelos_core::memory::tier::POOL_RESERVE, 0));
    let grant = model.expert_requirements(room)?.ok_or(Error::Invalid)?;
    let mut granted = (0..modelos_core::model::experts::POOL_BACKINGS).map(|_| None).collect::<Vec<_>>();
    for (held, backing) in granted.iter_mut().zip(grant.backings()) {
        *held = Some(MemoryRegion::allocate(Kind::Expert, backing.bytes, backing.alignment)?);
    }
    if model.adopt_weights(reader, Policy::RoundRobin.placement(), &grant, &mut granted).is_some() { return Err(Error::Capacity); }
    while !model.poll_weights()? {}
    let mut pool_maps = Vec::new();
    for index in 0..modelos_core::memory::tier::POOL_CHUNKS {
        let Some((id, _)) = model.ram_tier().unwrap().chunk(index) else { break };
        let mapping = objects::with_memory(|m| {
            let address = m.get(id)?.location.address;
            Mapping::after_vendor_mapping(m, id, address)
        })?;
        model.ram_tier().unwrap().set_gpu(index, mapping.virtual_address());
        pool_maps.push(mapping);
    }
    let pool_refs = pool_maps.iter().collect::<Vec<_>>();
    model.set_ram_tier_mappings(&pool_refs);
    let mut mappings = weight_maps.clone();
    mappings.extend(cache_refs);
    mappings.extend([&state_source, &state_destination, &kv, &arguments, &workspace, &slot]);
    model.initial_content(&mappings)?;
    status((driver.sync)())?;
    model.initialize_inputs(range(&kv), &mut [], &mut pool, objects::with_memory(|memory| memory as *mut _))?;
    let count = driver.workers.min(crate::flash::walk::MAX_HELPERS as u32 + 1);
    let mut workers = Workers { running: Arc::new(AtomicBool::new(true)), threads: Vec::new(),
        previous: modelos_core::platform::processor::CPUS.swap(count + 1, Ordering::AcqRel) };
    for core in 1..=count {
        let running = workers.running.clone();
        workers.threads.push(thread::Builder::new().stack_size(2 << 20).spawn(move || {
            while running.load(Ordering::Acquire) {
                modelos_core::engine::cpu::dispatch::poll(core);
                thread::yield_now();
            }
        }).map_err(|_| Error::Capacity)?);
    }
    let bounds = Envelope::declared(&facts.envelope(), driver.source_bytes)?;
    let result = match context.bind_vendor(registry, &mappings, range(&workspace), driver) {
        Ok(binding) => serve(binding, driver, requests, facts.key, bounds),
        Err(error) => Err(error),
    };
    // Workers retain their exact registration until the shared stop acknowledges.
    while context.stop_walks().is_err() { thread::yield_now(); }
    drop(workers);
    result
}
