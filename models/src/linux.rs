// SPDX-License-Identifier: MIT
//! Linux vendor-driver execution of the Image's original hybrid graph/recipes.
//! The driver owns storage and submits original kernels. Model operands,
//! metadata, state initialization and Commit use the serving implementation.
extern crate std;
use crate::{qwen, qwen3::native::metadata::KvAssignment, qwen3_5 as hybrid};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{self, page_tables::Mapping, program::Step as Command},
    image::{FileRange, MappedPart, NativeBinding, NativeHeader, ProgramPayload},
    memory::{
        self,
        state::{commit_batch, transfer::MappedRange},
        Kind, ObjectMemory, Range, Tier,
    },
    model::{graph::compose, program::StepTicket},
    resources::{Completion, Device, Op, Posted, Ticket},
    step::{Node, Step},
    Error, Handle, Result, Work,
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    rc::Rc,
    vec,
    vec::Vec,
};

/// Synchronous host callbacks; kernel/COPY callbacks enqueue on one CUDA stream.
/// `sync` returns success only after that stream's actual completion. The caller
/// retains every allocation and loaded module until run returns, including on
/// failure; before freeing it must synchronize or destroy the driver context.
#[repr(C)]
pub struct Driver {
    pub allocate: unsafe extern "C" fn(u64) -> u64,
    pub upload: unsafe extern "C" fn(u64, *const u8, usize) -> i32,
    pub load: unsafe extern "C" fn(u32, *const u8, usize, *const u8, usize) -> i32,
    pub kernel: unsafe extern "C" fn(u32, *const u8, usize, *const u32, *const u32, u32) -> i32,
    pub copy: unsafe extern "C" fn(u64, u64, u32) -> i32,
    pub read: unsafe extern "C" fn(*mut u8, u64, usize) -> i32,
    pub sync: unsafe extern "C" fn() -> i32,
    /// 0: replay cached decode (1 means absent), 1: begin recording,
    /// 2: finish recording and launch, 3: discard failed recording.
    /// Key 1 is replaced for each prompt;
    /// key 2 retains the fixed decode shape across Requests.
    pub program: unsafe extern "C" fn(u32, u64) -> i32,
    /// 0: request start, 1: committed output, 2: request end.
    pub event: unsafe extern "C" fn(u32, u32, u32, u32) -> i32,
    pub compute_units: u32,
    pub max_threads_per_sm: u32,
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
fn mapping(driver: &Driver, memory: &mut ObjectMemory<128, 256>, bytes: u64) -> Result<Mapping> {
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
    memory: &mut ObjectMemory<128, 256>,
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
enum Recorded {
    Kernel(u32, Vec<u8>, [u32; 3], [u32; 3], u32),
    Copy(u64, u64, u32),
}
struct Program<'a> {
    driver: &'a Driver,
    commands: Rc<[Recorded]>,
    key: u64,
    pending: Option<Ticket>,
    failed: bool,
}
impl Device for Program<'_> {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        self.pending = Some(ticket);
        if self.key == 2 {
            match unsafe { (self.driver.program)(0, self.key) } {
                0 => return Ok(Posted::Accepted),
                1 => {}
                _ => {
                    self.failed = true;
                    return Ok(Posted::Accepted);
                }
            }
        }
        if unsafe { (self.driver.program)(1, self.key) } != 0 {
            self.failed = true;
            return Ok(Posted::Accepted);
        }
        // Post remains accepted on an API error: collect the stream's fence
        // before returning a failed completion and releasing any operands.
        for command in self.commands.iter() {
            let code = unsafe {
                match command {
                    Recorded::Kernel(program, parameters, grid, block, shared) => {
                        (self.driver.kernel)(
                            *program,
                            parameters.as_ptr(),
                            parameters.len(),
                            grid.as_ptr(),
                            block.as_ptr(),
                            *shared,
                        )
                    }
                    Recorded::Copy(source, destination, bytes) => {
                        (self.driver.copy)(*source, *destination, *bytes)
                    }
                }
            };
            if code != 0 {
                self.failed = true;
                break;
            }
        }
        if self.failed {
            // End/discard the capture; a partial graph must never be launched.
            let _ = unsafe { (self.driver.program)(3, self.key) };
        } else if unsafe { (self.driver.program)(2, self.key) } != 0 {
            self.failed = true;
        }
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        let Some(ticket) = self.pending else {
            return Ok(None);
        };
        status(unsafe { (self.driver.sync)() })?;
        self.pending = None;
        Ok(Some(Completion {
            ticket,
            result: if self.failed {
                Err(Error::Engine)
            } else {
                Ok(())
            },
            busy_ns: 0,
        }))
    }
}

/// Execute serial requests using the Image's target prefill and decode Programs.
/// This backend currently admits native hybrid Images; Flash's graph Image
/// requires its source worker/Join binding and is not reported as executed here.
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
    let header = NativeHeader::parse(&header_bytes, image_bytes)?;
    let directory_bytes = read(&mut file, header.directory())?;
    let directory = header.bind(&directory_bytes)?;
    let schema = directory
        .tensor_inline_named(b"modelos.qwen3_5")?
        .ok_or(Error::Invalid)?;
    let mut memory = ObjectMemory::<128, 256>::new(93);
    let weights = bank(driver, &mut memory, &mut file, header.weights())?;
    let rotary = bank(driver, &mut memory, &mut file, header.rotary())?;
    let parts = [
        MappedPart {
            source: header.weights(),
            mapping: &weights,
            more: &[],
        },
        MappedPart {
            source: header.rotary(),
            mapping: &rotary,
            more: &[],
        },
    ];
    let model = qwen::binding::Model::bind_hybrid(NativeBinding::new(directory, &parts), schema)?;
    let facts = model.schema().facts();
    let capacity = requests
        .iter()
        .map(|r| r.count.checked_add(r.outputs).ok_or(Error::Capacity))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .max()
        .ok_or(Error::Invalid)?;
    // This is request admission against the Image's compiled envelope.
    if capacity > facts.sequence || requests.iter().any(|r| r.count == 0 || r.outputs == 0) {
        return Err(Error::Capacity);
    }
    let payload_bytes = read(&mut file, header.programs())?;
    let payload = ProgramPayload::new(header.programs(), &payload_bytes)?;
    for (index, source) in directory.programs().enumerate() {
        let source = source?;
        if source.function_only {
            continue;
        }
        let module = payload.module(source)?;
        status((driver.load)(
            index as u32,
            module.as_ptr(),
            module.len(),
            source.entry.as_ptr(),
            source.entry.len(),
        ))?;
    }
    let geometry = hybrid::state::Layout::for_tokens(model.schema(), capacity)?;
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
    let mut pool = memory::KvPool::<256>::from_backing(backing).map_err(|(e, _)| e)?;
    let metadata_layout = hybrid::metadata::Layout::for_model(model.schema(), capacity)?;
    let metadata_map = mapping(driver, &mut memory, metadata_layout.bytes())?;
    let workspace_layout = hybrid::workspace::Layout::maximum(model.schema())?;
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
    let output = mapping(driver, &mut memory, 4096)?;
    let layers = model.layers().collect::<gpu::Result<Vec<_>>>()?;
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
    )?;
    // u64 storage gives the production serializer its required aligned CPU view.
    let cpu: Vec<_> = (0..metadata_layout.bytes().div_ceil(8))
        .map(|_| UnsafeCell::new(0u64))
        .collect();
    let cpu = core::slice::from_raw_parts(
        cpu.as_ptr().cast::<UnsafeCell<u8>>(),
        metadata_layout.bytes() as usize,
    );
    status((driver.sync)())?;
    let mut serial = 0;
    let mut decode_program: Option<Rc<[Recorded]>> = None;
    for (index, request) in requests.iter().enumerate() {
        let prompt = core::slice::from_raw_parts(request.tokens, request.count as usize);
        if prompt.iter().any(|&token| token >= facts.vocab) {
            return Err(Error::Invalid);
        }
        let mut work = Work {
            handle: Handle { slot: 0 },
            request: index as u32 + 1,
            position: 0,
            token: 0,
            count: request.count,
        };
        let reservation = pool.reserve(
            &mut memory,
            work.handle,
            memory::state::KvDemand::new(work.request, request.count, request.outputs)?,
        )?;
        reservation.initialize_after_fence();
        let mut slots = vec![0; reservation.capacity() as usize];
        reservation.write_slots(&mut slots)?;
        let assignments = [KvAssignment::from_memory(
            &reservation,
            &slots,
            range(&kv_map),
        )];
        status((driver.event)(0, index as u32, 0, 0))?;
        let mut produced = 0;
        while produced < request.outputs {
            // Preserve prompt chunking and decode phase in the production
            // serializer; a final one-token prompt chunk remains a prompt.
            work.count = if work.position < request.count {
                (request.count - work.position)
                    .min(facts.rows.min(hybrid::workspace::PROMPT_WAVE_ROWS))
            } else {
                1
            };
            let prefill = work.position < request.count;
            let sampled = !prefill || work.position + work.count == request.count;
            let (wave, written) = rounds.prepare(
                &[work],
                prompt,
                &assignments,
                u32::from(!prefill),
                range(&output),
                None,
                None,
                cpu,
                |rows, prompt| hybrid::workspace::Layout::for_shape(model.schema(), rows, prompt),
            )?;
            let layout = wave.scratch.layout();
            let graph_facts = qwen::arch::hybrid_facts(&layout);
            let graph = model.architecture().with_facts(&graph_facts);
            let mut copies = vec![
                core::mem::MaybeUninit::uninit();
                crate::qwen3::execution::mtp::Flight::copy_ports(&geometry, 1)
            ];
            let mut ports = wave.copy_ports(sampled, &mut copies)?;
            let mut commands = Vec::new();
            // Publish precisely the production serializer's upload ranges.
            for copy in written.uploads(
                &metadata_layout,
                cpu.as_ptr() as u64,
                metadata_map.virtual_address(),
            ) {
                status((driver.upload)(
                    copy.destination,
                    copy.source as *const u8,
                    copy.bytes as usize,
                ))?;
            }
            if prefill || decode_program.is_none() {
                compose(
                    &graph,
                    &wave,
                    0..facts.layers,
                    qwen::arch::mask(layout.is_prompt(), false, sampled),
                    layout.rows(),
                    wave.scratch.arena(),
                    gpu::Error::from,
                    |op, layer, _, operands| {
                        wave.lower(op, layer, operands, &mut ports, &mut |command, _| {
                            commands.push(match command {
                                Command::Kernel {
                                    role: (program, _),
                                    parameters,
                                    grid,
                                    block,
                                    shared,
                                } => Recorded::Kernel(
                                    program,
                                    parameters.to_vec(),
                                    grid,
                                    block,
                                    shared,
                                ),
                                Command::Copy {
                                    source,
                                    destination,
                                    bytes,
                                } => Recorded::Copy(source, destination, bytes),
                            });
                            Ok(())
                        })
                    },
                )?;
            }
            let commands = if prefill {
                Rc::from(commands)
            } else {
                decode_program
                    .get_or_insert_with(|| Rc::from(commands))
                    .clone()
            };
            let mut program = Program {
                driver,
                commands,
                key: if prefill { 1 } else { 2 },
                pending: None,
                failed: false,
            };
            serial += 1;
            reservation.begin_write(serial, work.position, work.count);
            let batch = [work];
            let step = Step::new(
                serial,
                &[Node {
                    device: 0,
                    op: Op::Gpu,
                    after: 0,
                }],
                &batch,
            )?;
            let mut ticket = StepTicket::new(step, (), None);
            ticket.poll(&mut [&mut program])?;
            let done = ticket.retirement().ok_or(Error::State)?;
            if !done.succeeded() {
                return Err(Error::Engine);
            }
            let mut token = -1i64;
            if sampled {
                status((driver.read)(
                    (&mut token as *mut i64).cast(),
                    output.virtual_address(),
                    8,
                ))?;
                if token < 0 || token >= facts.vocab as i64 {
                    return Err(Error::Engine);
                }
            }
            let consumed: Vec<i32> = if prefill {
                prompt[work.position as usize..(work.position + work.count) as usize]
                    .iter()
                    .map(|&t| t as i32)
                    .collect()
            } else {
                vec![work.token as i32]
            };
            let commit = reservation.commit_item(&done, &consumed, work.count);
            commit_batch(&commit, 1);
            reservation.release_writer_after_fence();
            work.position += work.count;
            if sampled {
                produced += 1;
                work.token = token as u32;
                status((driver.event)(1, index as u32, token as u32, produced))?;
            }
        }
        status((driver.event)(2, index as u32, 0, 0))?;
        pool.release(&mut memory, reservation).map_err(|(e, _)| e)?;
    }
    Ok(())
}
