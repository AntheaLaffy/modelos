// SPDX-License-Identifier: MIT
//! Actual immutable Flash Image/original modules -> route/Rows Program/Step.
//! Full CPU relocation/command construction. GPU uploads/releases are emulated.
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        channel::{Aliases, Channel, Pending},
        entry::DriverWindows,
        execution::{Flight, GpuDevice, Key},
        launch::LocalStorage,
        page_tables::Mapping,
        program::Storage,
    },
    memory::{self, Tier},
    step::{Device, Status},
    Handle, Work,
};
use modelos_models::flash::{
    self,
    decision::{self, ChoiceInput, RowsInput},
    program::{Entry, Function, Registry},
};
use std::{
    cell::UnsafeCell,
    fs::File,
    io::{Read, Seek, SeekFrom},
};
#[path = "support/paths.rs"]
mod paths;
#[path = "support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "support/flash_registry.rs"]
mod flash_registry;
/// The Workspace's own Flash parts disk, or the one `MODELOS_FLASH_PARTS`
/// names. A capture that carries a template kind this disk lacks (the prefill
/// Program) is a different Image, and the recorder is the same code.
/// The Flash parts disk to read. `MODELOS_FLASH_PARTS` selects another one;
/// the default is where this Workspace's build writes it.
fn parts_path() -> String {
    paths::flash_parts().to_string_lossy().into_owned()
}

fn current() -> Vec<u8> {
    let mut f = File::open(parts_path()).unwrap();
    let mut h = [0; 512];
    f.read_exact(&mut h).unwrap();
    // The Workspace's parts disk is the MOSFLC01 container, whose header points
    // at the Image's directory bytes.
    assert_eq!(
        &h[..8],
        b"MOSFLC01",
        "the Workspace's Flash parts container"
    );
    let u = |i| u64::from_le_bytes(h[i..i + 8].try_into().unwrap());
    let mut data = vec![0; u(56) as usize];
    f.seek(SeekFrom::Start(u(48))).unwrap();
    f.read_exact(&mut data).unwrap();
    data
}
// Map the Image's actual state backing. A solo schema declares no
// relocation rows, so its canonical Tensor views supply those mappings.
fn state_banks(model: &flash::Model<'_>, slot: u32, owner: &mut Owner) -> Vec<Mapping> {
    let schema = model.slot_schema(slot).unwrap();
    if schema.ranges() != 0 {
        return (0..schema.ranges())
            .map(|i| {
                let r = schema.range(i).unwrap();
                owner.map(r.selected, r.bytes)
            })
            .collect();
    }
    let raw = model
        .image()
        .part(modelos_core::image::Part::State)
        .unwrap()
        .unwrap();
    let mut regions = Vec::new();
    flash::state::visit_access_regions(raw, |_, r| {
        regions.push(r);
        Ok(())
    })
    .unwrap();
    let tensors = &model.image().tensors;
    (0..tensors.maps())
        .filter_map(|i| {
            let alias = tensors.alias(i).unwrap();
            let bank = tensors.bank(alias.bank).unwrap();
            regions
                .iter()
                .any(|r| alias.va <= r.address && r.address < alias.va + bank.bytes)
                .then(|| owner.map(alias.va, bank.bytes))
        })
        .collect()
}

fn staging<'a>(
    m: &'a Mapping,
    stage: &'a mut [u8],
    push: &'a mut [u32],
    signal: &'a UnsafeCell<u32>,
    local: LocalStorage,
) -> Storage<'a> {
    let descriptors = stage.len() as u64;
    let push_bytes = (push.len() as u64 * 4).next_multiple_of(4096);
    staging_layout(m, stage, push, signal, local, descriptors, push_bytes)
}

/// The same storage over a descriptor bank of `descriptors` bytes, for a
/// template wider than the round's default MiB (`prefill` rows 512 is 165,528
/// QMDs). `m` must cover `descriptors + 4096 + 4`.
fn staging_wide<'a>(
    m: &'a Mapping,
    stage: &'a mut [u8],
    push: &'a mut [u32],
    signal: &'a UnsafeCell<u32>,
    local: LocalStorage,
    descriptors: u64,
) -> Storage<'a> {
    staging_layout(m, stage, push, signal, local, descriptors, 4096)
}
fn staging_layout<'a>(
    m: &'a Mapping,
    stage: &'a mut [u8],
    push: &'a mut [u32],
    signal: &'a UnsafeCell<u32>,
    local: LocalStorage,
    descriptors: u64,
    push_bytes: u64,
) -> Storage<'a> {
    Storage {
        descriptors: MappedRange::new(m, 0, descriptors).unwrap(),
        descriptor_source: None,
        descriptor_bytes: stage,
        push: MappedRange::new(m, descriptors, push_bytes).unwrap(),
        push_words: push,
        signal: MappedRange::new(m, descriptors + push_bytes, 4).unwrap(),
        signal_cpu: signal,
        value: 91,
        windows: DriverWindows {
            shared: 0x5000000000,
            local: 0x5800000000,
        },
        local,
        timing: None,
        initialize_context: true,
    }
}
// Inspect what the actual QMD chain consumes, not stale alignment holes
// in a private staging object reused after a previous Program drained.
fn active_qmds(compiled: &flash::program::Program<'_, '_>, frame: &Mapping) -> Vec<Vec<u32>> {
    let bytes = compiled.descriptor_bytes();
    let final_on_ce = compiled
        .push_words()
        .ends_with(&gpu::dma::semaphore(compiled.release(), 91, false).unwrap());
    let mut roots = Vec::new();
    let mut cursor = 0;
    while cursor < compiled.push_words().len() {
        let header = compiled.push_words()[cursor];
        let count = (header >> 16 & 0x1fff) as usize;
        assert_eq!(header >> 29, 1);
        assert_ne!(count, 0);
        if header == 0x200120ad {
            roots.push(u64::from(compiled.push_words()[cursor + 1]) << 8);
        }
        cursor += count + 1;
    }
    assert_eq!(cursor, compiled.push_words().len());
    assert_eq!(roots.len(), compiled.recording().roots as usize);
    assert_eq!(roots[0], compiled.recording().first_root);
    let mut result = Vec::new();
    for (index, mut address) in roots.iter().copied().enumerate() {
        loop {
            let off = (address - frame.virtual_address()) as usize;
            let words: Vec<u32> = bytes[off..off + 384]
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            result.push(words);
            let words = result.last().unwrap();
            if words[10] & (1 << 16) == 0 {
                assert_eq!(words[9] & 1, 1);
                if index + 1 == roots.len() && !final_on_ce {
                    assert_eq!(
                        words[17], 91,
                        "only the true tail releases the native ticket"
                    );
                } else {
                    assert_ne!(
                        words[17], 91,
                        "an earlier root tail is not the Step release"
                    );
                }
                break;
            }
            assert_eq!(
                words[9] & 1,
                0,
                "an intermediate QMD must not release the ticket"
            );
            address = u64::from(words[12]) << 8;
            assert!(result.len() < compiled.recording().kernels as usize);
        }
    }
    assert_eq!(result.len(), compiled.recording().kernels as usize);
    result
}
fn active_arguments<'a>(
    model: &flash::Model<'_>,
    compiled: &'a flash::program::Program<'_, '_>,
    frame: &Mapping,
    entries: &[Entry<'_>],
) -> Vec<(u32, &'a [u8])> {
    // The prompt kernel an entry binds: the one whose binding record is its
    // source.
    let kernel_index = |entry: &Entry<'_>| {
        (0..model.prompt().kernels())
            .find(|&i| {
                model.kernel_binding(i).unwrap().map(|b| b.program()) == Some(entry.source())
            })
            .unwrap()
    };
    let bytes = compiled.descriptor_bytes();
    active_qmds(compiled, frame)
        .into_iter()
        .map(|words| {
            let program = (u64::from(words[32]) << 4) | (u64::from(words[33] & 0x1fffff) << 36);
            let entry = entries
                .iter()
                .find(|e| e.resources().program == program)
                .unwrap();
            let bank = (u64::from(words[42]) << 6) | (u64::from(words[43] & 0x7ffff) << 38);
            let start = (bank - frame.virtual_address()) as usize
                + entry.resources().parameter_base as usize;
            let end = start + entry.resources().parameter_bytes as usize;
            let header = (bank - frame.virtual_address()) as usize;
            assert_eq!(
                u64::from_le_bytes(bytes[header + 0x348..header + 0x350].try_into().unwrap()),
                frame.virtual_address() + start as u64
            );
            (kernel_index(entry), &bytes[start..end])
        })
        .collect()
}
fn drain_program(
    compiled: &flash::program::Program<'_, '_>,
    mappings: &[&Mapping],
    signal: &UnsafeCell<u32>,
) {
    let submissions = [unsafe { compiled.submission(mappings) }.unwrap()];
    if compiled.recording().packets != 0 {
        assert!(
            submissions[0].requires_compute(),
            "captured launch packets must stay on a compute context"
        );
    }
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut bell = [0u32; 37];
    let mut pending = [Pending::FREE; 3];
    let mut flights = [Flight::FREE; 3];
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 9,
            },
            memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut step = compiled.step(1024, 0).unwrap();
    assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
    assert_eq!(userd[35], 1);
    step.cancel();
    assert_eq!(step.status(), Status::Draining);
    assert_eq!(gpu.poll(), Ok(None));
    unsafe { std::ptr::write_volatile(signal.get(), 91) };
    step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Cancelled);
    assert!(gpu.into_channel().is_ok());
}
const EXCHANGE_VALUE: u32 = 1;

// Actual CpuQueue + GpuDevice and ONE two-Op Step. CPU math, H production
// and GPU release are emulated. The actual worker gate and release ports run;
// this is not original CPU Expert mathematics or physical GPU execution.
fn drain_exchange(
    compiled: &flash::program::Program<'_, '_>,
    mappings: &[&Mapping],
    signal: &UnsafeCell<u32>,
    h: &gpu::program::CoherentFlag<'_>,
    h_cpu: &std::sync::atomic::AtomicU32,
    x: &gpu::program::CoherentFlag<'_>,
    x_cpu: &std::sync::atomic::AtomicU32,
    work: &[Work],
    fail: bool,
    cancel: bool,
) {
    use modelos_core::engine::{CpuKernels, CpuQueue, Node, Op, Rows, Step};
    use std::sync::atomic::{AtomicU32, Ordering};
    struct Producer<'a> {
        h_cpu: &'a AtomicU32,
        fail: bool,
        rows: u32,
        calls: u32,
    }
    impl CpuKernels for Producer<'_> {
        fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> modelos_core::Result<()> {
            assert_eq!(
                (kernel, args, rows.first, rows.count),
                (71, 19, 0, self.rows)
            );
            assert_eq!(self.h_cpu.load(Ordering::Acquire), EXCHANGE_VALUE);
            self.calls += 1;
            if self.fail {
                Err(modelos_core::Error::Engine)
            } else {
                Ok(())
            }
        }
    }
    let submissions = [unsafe { compiled.submission(mappings) }.unwrap()];
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut bell = [0u32; 37];
    let mut pending = [Pending::FREE; 3];
    let mut flights = [Flight::FREE; 3];
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 9,
            },
            memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut queue = CpuQueue::<2>::new();
    let (mut cpu, mut worker) = queue.split().unwrap();
    let nodes = [
        Node {
            device: 1,
            op: Op::Cpu {
                producer: unsafe { h.cpu_producer() }.unwrap(),
                release: unsafe { x.cpu_release() }.unwrap(),
                kernel: 71,
                args: 19,
                rows: Rows {
                    first: 0,
                    count: work[0].count,
                },
            },
            after: &[],
        },
        Node {
            device: 0,
            op: compiled.op(),
            after: &[],
        },
    ];
    let mut step = Step::<2>::new(2049, &nodes, work).unwrap();
    assert_eq!(step.post_ready(&mut [&mut gpu, &mut cpu]), Ok(2));
    assert_eq!(gpu.poll(), Ok(None));
    assert_eq!(cpu.poll(), Ok(None));
    assert_eq!(h_cpu.load(Ordering::Acquire), 0);
    assert_eq!(x_cpu.load(Ordering::Acquire), 0);
    if cancel {
        step.cancel();
        assert_eq!(step.status(), Status::Draining);
    }
    let mut producer = Producer {
        h_cpu,
        fail,
        rows: work[0].count,
        calls: 0,
    };
    assert!(!worker.run_one(&mut producer));
    assert_eq!(producer.calls, 0);
    assert_eq!(cpu.poll(), Ok(None));
    assert_eq!(x_cpu.load(Ordering::Acquire), 0);
    h_cpu.store(EXCHANGE_VALUE, Ordering::Release);
    assert!(worker.run_one(&mut producer));
    assert_eq!(producer.calls, 1);
    assert_eq!(x_cpu.load(Ordering::Acquire), EXCHANGE_VALUE);
    step.complete(1, cpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(gpu.poll(), Ok(None)); // X does not retire the GPU ticket.
    assert_eq!(
        step.status(),
        if fail || cancel {
            Status::Draining
        } else {
            Status::Running
        }
    );
    unsafe { std::ptr::write_volatile(signal.get(), 91) };
    step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(
        step.status(),
        if fail {
            Status::Failed(modelos_core::Error::Engine)
        } else if cancel {
            Status::Cancelled
        } else {
            Status::Complete
        }
    );
    assert_eq!(userd[35], 1);
    assert!(gpu.into_channel().is_ok());
}
// The activation callback retains a real CPU allocation mapped through the
// same ObjectMemory/PageTables fixture. No GPU computation is performed.
fn composition_binding(
    model: &flash::Model<'_>,
    data: &[u8],
    registry: Registry<'_>,
    owner: &mut Owner,
    local: LocalStorage,
    local_map: &Mapping,
) -> impl Drop {
    use flash::runtime::{
        CompositionLayout, DeviceBuffer as D, HostBuffer as H, NativeExecutionArguments,
        NativeExecutionLayout,
    };
    use modelos_core::{
        image::Directory,
        memory::{Kind, Range},
        model::{
            graph::{Graph, MAX_BUFFERS},
            Factory,
        },
    };
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    let directory = Directory::parse(data).unwrap();
    let context_layout =
        Factory::graph_layout(&modelos_models::activation::FACTORY, &directory).unwrap();
    let context_pointer = unsafe { alloc_zeroed(context_layout) };
    assert!(!context_pointer.is_null());
    let context_bytes =
        unsafe { std::slice::from_raw_parts_mut(context_pointer, context_layout.size()) };
    let port = unsafe {
        Factory::bind_graph(
            &modelos_models::activation::FACTORY,
            &directory,
            context_bytes,
        )
    }
    .unwrap();
    let small = port.execution_layout_for_device(registry, 1).unwrap();
    let execution = port.execution_layout_for_device(registry, 170).unwrap();
    assert!(
        execution.workspace_bytes >= small.workspace_bytes,
        "actual compute units size the fixup"
    );
    assert_eq!(
        execution.frame, small.frame,
        "coherent row tables do not depend on compute units"
    );
    let mut bytes = vec![0; flash::arch::GRAPH_BYTES];
    let used = flash::arch::prompt_pass(model, &mut bytes).unwrap();
    let graph = Graph::parse(&bytes[..used]).unwrap();
    let bank = registry
        .entries
        .iter()
        .map(|e| e.resources().constant0_bytes)
        .max()
        .unwrap();
    let layout = CompositionLayout::new(model, &graph, 170, bank).unwrap();
    let native_layout = NativeExecutionLayout::new(model, layout).unwrap();
    assert_eq!(execution.frame, native_layout.frame);
    assert_eq!(
        execution.workspace_bytes,
        native_layout.workspace.size() as u64
    );
    assert!(execution.staging.descriptors >= layout.staging.descriptors);
    assert!(execution.staging.push_words >= layout.staging.push_words);
    // Let the shared MMU fixture map the full automatic chunk with large
    // pages, as activation does, rather than exhaust its small PTE tables.
    let allocation_layout =
        Layout::from_size_align((native_layout.frame.size() + 4095) & !4095, 2 << 20).unwrap();
    let cpu = unsafe { alloc_zeroed(allocation_layout) };
    assert!(!cpu.is_null());
    let physical = Range {
        address: cpu as u64,
        bytes: allocation_layout.size() as u64,
    };
    owner.memory.add_range(Tier::Ram, physical).unwrap();
    let object = owner
        .memory
        .import(Kind::Program, Tier::Ram, physical)
        .unwrap();
    let host = owner.map_object(object, 0xa400000000);
    let arena = owner.map(0xa800000000, native_layout.workspace.size() as u64);
    let frame_range = MappedRange::new(&host, 0, native_layout.frame.size() as u64).unwrap();
    let arena_range = MappedRange::new(&arena, 0, native_layout.workspace.size() as u64).unwrap();
    unsafe {
        port.initialize_arguments(
            registry,
            std::slice::from_raw_parts_mut(cpu, native_layout.frame.size()),
            arena_range,
            1,
        )
        .unwrap();
        port.bind_argument_mapping(frame_range).unwrap();
        // No execution binding or worker was started. Retire releases the
        // initialized model views before the same frame is used directly.
        port.retire();
    }
    let mut frame = unsafe {
        NativeExecutionArguments::initialize(
            native_layout,
            std::slice::from_raw_parts_mut(cpu, native_layout.frame.size()),
        )
    }
    .unwrap();
    unsafe { frame.bind_mapping(frame_range) }.unwrap();
    let (mut composition, native) = frame.finish(graph, arena_range).unwrap();
    assert_eq!(native.layout().window.capacity, 8);
    assert_eq!(unsafe { native.version_record(0).unwrap().read().valid }, 0);
    let filler = flash::walk::Filler::new();
    let before = filler.state().requested;
    let source = unsafe { filler.prepare_prompt_source(model, 0, &[], 512) }.unwrap();
    let nodes = [modelos_core::step::Node {
        device: 0,
        op: source.op(),
        after: &[],
    }];
    let mut cancelled = modelos_core::step::Step::<1>::new(762, &nodes, &[]).unwrap();
    cancelled.cancel();
    assert!(cancelled.is_drained());
    assert_eq!(
        filler.state().requested,
        before,
        "staging a source descriptor starts no I/O"
    );
    unsafe { filler.abandon_prompt_source(source) }.unwrap();

    use modelos_core::model::graph::Places;
    for layer in [0, model.prompt().weights().geometry().unwrap().layers - 1] {
        let readback = composition.host(H::RouteIds).unwrap();
        assert_eq!(
            composition
                .live(layer, flash::vocabulary::ROUTE_READBACK)
                .unwrap(),
            (readback.address(), readback.bytes())
        );
        assert!(composition
            .live(layer, flash::vocabulary::MTP_INPUT)
            .is_err());
        use modelos_core::model::join::{self, Strategy, Target};
        let g = model.prompt().weights().geometry().unwrap();
        let rows = 2;
        let keys: Vec<_> = (0..rows * g.top_k).map(|i| (i % 3) as i32).collect();
        let (strategy, table) = composition.join_ranges(layer).unwrap();
        // Explicit emulated policy publication into the SAME charged coherent
        // frame. No route arithmetic, weight ownership or GPU initialization.
        unsafe {
            core::ptr::copy_nonoverlapping(
                keys.as_ptr(),
                composition.host_pointer(H::RouteIds).cast::<i32>(),
                keys.len(),
            )
        };
        let mut split = vec![Target::Cpu as u32; g.experts as usize];
        for mode in [Strategy::Resident, Strategy::Probe, Strategy::Scan] {
            split[..3].copy_from_slice(&[
                Target::Resident as u32,
                Target::Probe as u32,
                Target::Cpu as u32,
            ]);
            let policy = unsafe {
                composition.publish_join(layer, rows, 73, |published_keys, output| {
                    assert_eq!(published_keys, keys);
                    output.copy_from_slice(&split);
                    Ok(mode)
                })
            }
            .unwrap();
            split.fill(Target::Cpu as u32);
            assert_eq!((policy.table.strategy, policy.table.version), (mode, 73));
            let mut observed = 0;
            assert_eq!(
                join::resolve(
                    &graph,
                    &composition,
                    layer..layer + 1,
                    flash::arch::segment::JOIN,
                    rows,
                    |decl| {
                        observed += 1;
                        assert_eq!(
                            (decl.group, decl.layer, decl.rows, decl.top_k, decl.entries),
                            (flash::arch::EXPERT_GROUP, layer, rows, g.top_k, g.experts)
                        );
                        assert_eq!(
                            (decl.keys.value, decl.strategy.value, decl.table.value),
                            (readback.address(), strategy.address(), table.address())
                        );
                        let mut mask = vec![false; g.experts as usize];
                        policy.table.cpu_mask(&keys, &mut mask)?;
                        assert_eq!(&mask[..3], &[false, false, true]);
                        assert!(!mask[3..].iter().any(|&cpu| cpu));
                        Ok(())
                    }
                ),
                Ok(1)
            );
            assert_eq!(observed, 1);
        }
    }
    {
        use modelos_core::model::join::{Strategy, Target};
        let role = model.live().roles.ids;
        let base = role.va & !4095;
        let key_layout = Layout::from_size_align(
            ((role.va - base + role.bytes + 4095) & !4095) as usize,
            4096,
        )
        .unwrap();
        let key_cpu = unsafe { alloc_zeroed(key_layout) };
        assert!(!key_cpu.is_null());
        let physical = Range {
            address: key_cpu as u64,
            bytes: key_layout.size() as u64,
        };
        owner.memory.add_range(Tier::Ram, physical).unwrap();
        let object = owner
            .memory
            .import(Kind::Program, Tier::Ram, physical)
            .unwrap();
        let keys = owner.map_object(object, base);
        let pointer = unsafe { key_cpu.add((role.va - base) as usize).cast::<i32>() };
        let mut window =
            unsafe { composition.window_join(model, &[&keys, &host], pointer) }.unwrap();
        let declaration = window.declaration();
        assert_eq!(
            (declaration.keys.value, declaration.keys.bytes),
            (role.va, u64::from(model.live().plan.cap) * 4)
        );
        assert_ne!(
            declaration.keys.value,
            composition.host(H::RouteIds).unwrap().address()
        );
        assert_eq!(
            declaration.strategy.value,
            composition.host(H::JoinStrategy).unwrap().address()
        );
        assert_eq!(
            declaration.table.value,
            composition.host(H::JoinTable).unwrap().address()
        );
        let top_k = declaration.top_k;
        for layer in [0, model.live().residency.layers - 1] {
            for rows in [1, declaration.rows] {
                let expected: Vec<_> = (0..rows * top_k).map(|i| (i % 3) as i32).collect();
                unsafe {
                    core::ptr::copy_nonoverlapping(expected.as_ptr(), pointer, expected.len());
                }
                unsafe {
                    window.publish(81, layer, rows, |actual, out| {
                        assert_eq!(actual, expected);
                        out.fill(Target::Cpu as u32);
                        out[..3].copy_from_slice(&[
                            Target::Resident as u32,
                            Target::Probe as u32,
                            Target::Cpu as u32,
                        ]);
                        Ok(Strategy::Probe)
                    })
                }
                .unwrap();
                assert_eq!(window.version(), 81);
                for e in 0..3 {
                    assert_eq!(
                        unsafe { window.target(e) },
                        Ok([Target::Resident, Target::Probe, Target::Cpu][e as usize])
                    );
                }
                // Both readers see the same charged output; only their routed
                // key ports differ. No nominal capture pointer is substituted.
                let strategy = unsafe {
                    composition
                        .host_pointer(H::JoinStrategy)
                        .cast::<u32>()
                        .add(layer as usize)
                        .read_volatile()
                };
                assert_eq!(strategy, Strategy::Probe as u32);
                unsafe {
                    window.publish(82, layer, rows, |_, out| {
                        out.fill(Target::Cpu as u32);
                        Ok(Strategy::Probe)
                    })
                }
                .unwrap();
                assert_eq!(unsafe { window.target(0) }, Ok(Target::Cpu));
            }
        }
        // Publish dictionaries before any Step. Neither consumer calls its
        // route-time compatibility writer while this bank is selected.
        unsafe {
            composition.publish_join_policy(123, |layer, out| {
                out.fill(Target::Cpu as u32);
                out[(layer % 3) as usize] = Target::Resident as u32;
                Ok(Strategy::Probe)
            })
        }
        .unwrap();
        for layer in [0, model.live().residency.layers - 1] {
            let policy = unsafe {
                composition.publish_join(layer, 1, 999, |_, _| panic!("late prompt writer"))
            }
            .unwrap();
            assert_eq!(policy.table.version, 123);
            unsafe { window.publish(999, layer, 1, |_, _| panic!("late captured writer")) }
                .unwrap();
            assert_eq!(window.version(), 123);
            for e in 0..3 {
                let expected = if e == layer % 3 {
                    Target::Resident
                } else {
                    Target::Cpu
                };
                assert_eq!(policy.table.target(e), Ok(expected));
                assert_eq!(unsafe { window.target(e) }, Ok(expected));
            }
        }
        unsafe {
            composition.clear_join_policy();
        }
        assert!(unsafe { composition.window_join(model, &[&host], pointer) }.is_err());
        owner.retire(keys);
        unsafe {
            dealloc(key_cpu, key_layout);
        }
    }
    let mut offsets = [0; MAX_BUFFERS];
    let end = graph.layout(layout.rows, &mut offsets).unwrap();
    assert!(layout.device(D::GateUpWeights).offset >= end);
    let mut last = end;
    for id in [
        D::GateUpWeights,
        D::DownWeights,
        D::QuantizedInput,
        D::GateUp,
        D::Hidden,
        D::QuantizedHidden,
        D::Fixup,
        D::StreamRing,
        D::JoinWorkspace,
        D::JoinCounts,
        D::JoinSlots,
        D::JoinSource,
        D::JoinBounds,
    ] {
        let span = layout.device(id);
        let range = composition.device(id).unwrap();
        assert_eq!(span.offset % 256, 0);
        assert!(span.offset >= last);
        assert_eq!(
            (range.address(), range.bytes()),
            (arena.virtual_address() + span.offset, span.bytes)
        );
        last = span.offset + span.bytes;
    }
    assert!(last <= layout.arena_bytes);
    last = 0;
    for id in [
        H::RouteIds,
        H::RouteWeights,
        H::Slots,
        H::Bounds,
        H::Identity,
        H::Input,
        H::Routed,
        H::Positions,
        H::MtpRecords,
        H::Ple,
        H::Source,
        H::Counts,
        H::Offsets,
        H::Order,
        H::PleRows,
        H::OperandMappings,
        H::JoinStrategy,
        H::JoinTable,
        H::JoinSeed,
        H::JoinPolicyVersion,
        H::StateCounts,
        H::Tokens,
    ] {
        let span = layout.host(id);
        let range = composition.host(id).unwrap();
        assert_eq!(span.offset % 256, 0);
        assert!(span.offset >= last);
        assert_eq!(range.mapping().object(), object);
        assert_eq!(
            (range.address(), range.bytes()),
            (host.virtual_address() + span.offset, span.bytes)
        );
        let pointer = unsafe { composition.host_pointer(id) };
        assert_eq!(
            pointer as u64,
            physical.address + span.offset,
            "exact coherent CPU/GPU backing"
        );
        let original = unsafe { pointer.read_volatile() };
        unsafe {
            pointer.write_volatile(123);
        }
        assert_eq!(
            unsafe { cpu.add(span.offset as usize).read_volatile() },
            123
        );
        unsafe {
            pointer.write_volatile(original);
        }
        last = span.offset + span.bytes;
    }
    assert!(last <= layout.frame.size() as u64);
    // Stage the same request metadata at its actual coherent aliases. No
    // PLE payload is read here and no embedding/Expert result is synthesized.
    for rows in [1, 64, 65, 127, 128, 512] {
        for position in [0, 3, 17] {
            let mut sequence: Vec<_> = (0..position + rows + 1).map(|i| 100 + i).collect();
            if position >= 3 {
                sequence[position as usize - 2] = flash::ple::EOS as u32;
            }
            let ple = unsafe { composition.host_pointer(H::Ple).cast::<u32>() };
            unsafe {
                ple.write_volatile(0x12345678);
            }
            let inputs =
                unsafe { composition.prompt_inputs(model, &sequence, position, rows) }.unwrap();
            assert_eq!(
                inputs.tokens,
                &sequence[position as usize..(position + rows) as usize]
            );
            assert_eq!(inputs.tokens.as_ptr(), unsafe {
                composition.host_pointer(H::Tokens).cast::<u32>()
            });
            assert_eq!(inputs.ple_rows.len(), rows as usize * flash::ple::HEADS);
            let source =
                unsafe { filler.prepare_prompt_inputs(model, inputs.ple_rows, inputs.ple_output) }
                    .unwrap();
            assert!(unsafe { filler.finish_prompt_inputs(source) }.is_err());
            // An unposted/cancelled input request starts no read and leaves
            // its destination unchanged before its metadata is reused.
            unsafe { filler.abandon_prompt_source(source) }.unwrap();
            assert_eq!(inputs.ple_rows.as_ptr(), unsafe {
                composition.host_pointer(H::PleRows).cast::<u32>()
            });
            assert_eq!(inputs.ple_output.cast::<u32>(), ple);
            assert_eq!(
                unsafe { ple.read_volatile() },
                0x12345678,
                "PLE destination still belongs to its reader"
            );
            for (t, hashes) in inputs.ple_rows.chunks_exact(flash::ple::HEADS).enumerate() {
                let at = position as usize + t;
                let prev = |d: usize| at.checked_sub(d).map_or(-1, |i| sequence[i] as i32);
                let mut original = [0; flash::ple::HEADS];
                flash::ple::rows(sequence[at] as i32, [prev(2), prev(1)], &mut original);
                assert_eq!(hashes, original);
            }
            let actual = unsafe {
                std::slice::from_raw_parts(
                    composition.host_pointer(H::Positions).cast::<i32>(),
                    rows as usize * 4,
                )
            };
            let g = model.prompt().weights().geometry().unwrap();
            let block = model.live().shape[6] as u32;
            for (i, record) in actual.chunks_exact(4).enumerate() {
                let at = position + i as u32;
                assert_eq!(
                    record,
                    [
                        at as i32,
                        (at + 1) as i32,
                        ((at + 1) / block) as i32,
                        (at + 1).min(g.idx_top_k + block - 1) as i32
                    ]
                );
            }
            let heads = model.live().draft.heads as usize;
            let actual = unsafe {
                std::slice::from_raw_parts(
                    composition.host_pointer(H::MtpRecords).cast::<i32>(),
                    rows as usize * (heads + 5),
                )
            };
            for i in 0..rows as usize {
                let at = position as usize + i;
                assert_eq!(
                    actual[i],
                    sequence[at + 1] as i32,
                    "known next token, not current token"
                );
                let steps = &actual[rows as usize + i * 4..][..4];
                assert_eq!(
                    steps,
                    [
                        at as i32,
                        (at + 1) as i32,
                        ((at + 1) / 4) as i32,
                        (at + 1) as i32
                    ]
                );
                let positions = &actual[rows as usize * 5 + i * heads..][..heads];
                assert!(positions.iter().all(|&p| p == at as i32));
            }
            assert_eq!(
                filler.state().requested,
                before,
                "metadata preparation starts no source I/O"
            );
        }
    }
    assert!(
        unsafe { composition.prompt_inputs(model, &[7, 8], 0, 2) }.is_err(),
        "last cell has no known next token"
    );
    assert!(unsafe { composition.prompt_inputs(model, &[7, 8], 0, 0) }.is_err());
    assert!(unsafe { composition.prompt_inputs(model, &[7, u32::MAX], 0, 1) }.is_err());

    let g = model.prompt().weights().geometry().unwrap();
    let cpu_experts: Vec<_> = (0..g.experts).map(|e| e % 3 == 1).collect();
    let command_frame = owner.map_in(Tier::Ram, 0xf400000000, (1 << 20) + 8192);
    let mut command_bytes = vec![0; 1 << 20];
    let mut push = [0; 1024];
    let signal = UnsafeCell::new(0);
    let mut operands = vec![&command_frame, &arena, &host, local_map];
    operands.extend(registry.entries.iter().map(|e| e.code()));
    operands.extend(registry.functions.iter().map(|f| f.code()));
    let key = Key {
        program: 31,
        segment: 0,
        bindings: 1,
    };
    {
        let bank =
            modelos_core::image::BankBinding::new(modelos_core::memory::Bank::identity(), &[])
                .unwrap();
        let (roles, place_role) = model.prompt().routing_roles().unwrap();
        let entries = layout.rows * g.top_k;
        let route_layout = decision::rows_layout(g.experts, entries).unwrap();
        let seed = unsafe {
            std::slice::from_raw_parts(
                composition.host_pointer(H::JoinSeed).cast::<u32>(),
                route_layout.host_bytes as usize / 4,
            )
        };
        let mut expected_seed = vec![0; seed.len()];
        decision::seed_choice(g.experts, entries, layout.rows, &mut expected_seed).unwrap();
        decision::seed_rows(g.experts, entries, &mut expected_seed).unwrap();
        assert_eq!(
            seed, expected_seed,
            "original seed in charged coherent frame"
        );
        for rows in [1, 64, 65, 127, 128, 512] {
            let work = [Work {
                handle: Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 1,
                position: 7,
                token: 7,
                count: rows,
            }];
            let input = ChoiceInput {
                experts: g.experts,
                entries,
                cpu_patches: 0,
                gpu_patches: 0,
                host: composition.host(H::JoinSeed).unwrap().address(),
                device: composition.device(D::JoinWorkspace).unwrap().address(),
                counts: composition.device(D::JoinCounts).unwrap().address(),
                roles,
            };
            let route = RowsInput {
                ids: composition
                    .buffer(flash::arch::buffer::ROUTE_IDS, rows)
                    .unwrap()
                    .address(),
                slot: composition.device(D::JoinSlots).unwrap().address(),
                src: composition.device(D::JoinSource).unwrap().address(),
                bounds: composition.device(D::JoinBounds).unwrap().address(),
                rows,
                top_k: g.top_k,
                place_role,
                choice: 0,
            };
            let reference = model
                .compile_join_rows(
                    &input,
                    &route,
                    registry,
                    staging(
                        &command_frame,
                        &mut command_bytes,
                        &mut push,
                        &signal,
                        local,
                    ),
                    key,
                    &work,
                    &operands,
                )
                .unwrap();
            let expected: Vec<_> =
                active_arguments(model, &reference, &command_frame, registry.entries)
                    .into_iter()
                    .map(|(role, args)| (role, args.to_vec()))
                    .collect();
            let geometry: Vec<_> = active_qmds(&reference, &command_frame)
                .into_iter()
                .map(|q| (q[32..34].to_vec(), q[39..42].to_vec(), q[7]))
                .collect();
            drop(reference);
            let program = model
                .compile_graph(
                    &graph,
                    0..1,
                    1 << flash::arch::segment::JOIN_ROWS,
                    rows,
                    arena.virtual_address(),
                    &composition,
                    &[],
                    &[],
                    &bank,
                    None,
                    registry,
                    staging(
                        &command_frame,
                        &mut command_bytes,
                        &mut push,
                        &signal,
                        local,
                    ),
                    key,
                    &work,
                    &operands,
                )
                .unwrap();
            assert_eq!(
                active_arguments(model, &program, &command_frame, registry.entries)
                    .into_iter()
                    .map(|(role, args)| (role, args.to_vec()))
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(
                active_qmds(&program, &command_frame)
                    .into_iter()
                    .map(|q| (q[32..34].to_vec(), q[39..42].to_vec(), q[7]))
                    .collect::<Vec<_>>(),
                geometry
            );
            assert_eq!(
                program.recording().copies,
                6,
                "policy tier publication + five integer readbacks"
            );
            assert!(program
                .push_words()
                .ends_with(&gpu::dma::semaphore(program.release(), 91, false).unwrap()));
            drain_program(&program, &operands, &signal);
            println!("composed Flash Join rows{rows}: original count/order/place arguments and geometry; policy copy + five fenced readbacks; CPU only");
        }
    }
    {
        use flash::{
            expert::{ExpertBlob, ScanBatch},
            vocabulary::{ExpertOp, GroupPlan},
        };
        let f = model.experts().format(0).unwrap();
        let source = owner.map_in(Tier::Ram, 0xf700000000, f.bytes * 16);
        let mut retained = operands.clone();
        retained.push(&source);
        let bank =
            modelos_core::image::BankBinding::new(modelos_core::memory::Bank::identity(), &[])
                .unwrap();
        let work = [Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 7,
            token: 7,
            count: 2,
        }];
        let policy = unsafe {
            composition.publish_join(0, 2, 74, |_, out| {
                out.fill(modelos_core::model::join::Target::Probe as u32);
                Ok(modelos_core::model::join::Strategy::Scan)
            })
        }
        .unwrap();
        let mut scanned = 0;
        for first in (0..g.experts).step_by(16) {
            let count = (g.experts - first).min(16) as usize;
            // Transfer data and cache assignments are emulated, just as the
            // standalone group fixtures; these are actual retained mappings.
            let sources: Vec<_> = (0..count)
                .map(|i| unsafe {
                    ExpertBlob::after_transfer(
                        model,
                        0,
                        first + i as u32,
                        MappedRange::new(&source, i as u64 * f.bytes, f.bytes).unwrap(),
                    )
                    .unwrap()
                })
                .collect();
            let ring = composition.device(D::StreamRing).unwrap();
            let batch = ScanBatch {
                layer: 0,
                first,
                sources: &sources,
                ring,
            };
            let reference = model
                .compile_scan_stage(
                    &batch,
                    registry,
                    staging(
                        &command_frame,
                        &mut command_bytes,
                        &mut push,
                        &signal,
                        local,
                    ),
                    key,
                    &work,
                    &retained,
                )
                .unwrap();
            let expected = reference.push_words().to_vec();
            assert_eq!(reference.recording().kernels, 0);
            assert_eq!(reference.recording().copies, count as u32);
            assert!(
                !unsafe { reference.submission(&retained) }
                    .unwrap()
                    .requires_compute(),
                "original scan staging contains only copy/acquire commands"
            );
            drop(reference);
            let program = {
                let ops = [ExpertOp::ScanStage(batch)];
                let plans = [GroupPlan {
                    layer: 0,
                    table: composition.host(H::Bounds).unwrap(),
                    routed: composition.host(H::Routed).unwrap(),
                    slots: composition.host(H::Slots).unwrap(),
                    ops: &ops,
                    exchange: None,
                    join: Some(policy),
                }];
                model
                    .compile_graph(
                        &graph,
                        0..1,
                        1 << flash::arch::segment::GROUPS,
                        2,
                        arena.virtual_address(),
                        &composition,
                        &plans,
                        &[],
                        &bank,
                        None,
                        registry,
                        staging(
                            &command_frame,
                            &mut command_bytes,
                            &mut push,
                            &signal,
                            local,
                        ),
                        key,
                        &work,
                        &retained,
                    )
                    .unwrap()
            };
            drop(sources); // Source proof arrays are only recording scratch.
            assert_eq!(program.push_words(), expected);
            for i in 0..count {
                let words = program.push_words();
                // Every original DMA packet has its own release/acquire;
                // decode only its fixed published fields to get the generation.
                let found = words.windows(23).any(|w| {
                    let release = (u64::from(w[12]) << 32) | u64::from(w[13]);
                    let copy = gpu::dma::DmaCopy {
                        source: source.virtual_address() + i as u64 * f.bytes,
                        destination: ring.address() + i as u64 * f.bytes,
                        bytes: f.bytes as u32,
                        release,
                        value: w[14],
                    }
                    .build();
                    copy.is_ok_and(|c| {
                        w[..17] == c
                            && gpu::launch::acquire_pushbuffer(release, w[14])
                                .is_ok_and(|a| w[17..] == a)
                    })
                });
                assert!(
                    found,
                    "full Expert {first}+{i} blob, independent of routing"
                );
            }
            drain_program(&program, &retained, &signal);
            scanned += count;
        }
        assert_eq!(
            scanned, g.experts as usize,
            "entire layer, including unrouted Experts"
        );
        drop(retained);
        owner.retire(source);
    }
    {
        // The CPU mirror is its own graph segment and needs no arithmetic
        // launch. Its final GPU completion must follow the real CE acquire.
        let pool_a = owner.map_in(Tier::Ram, 0xf500000000, 8192);
        let pool_b = owner.map_in(Tier::Ram, 0xf600000000, 8192);
        {
            let initial = [&pool_a, &pool_a];
            let next = [&pool_b];
            let published = std::cell::Cell::new(&initial[..]);
            let bank =
                modelos_core::image::BankBinding::new(modelos_core::memory::Bank::identity(), &[])
                    .unwrap();
            for rows in [1, 64, 65, 127, 128, 512] {
                let work = [Work {
                    handle: Handle {
                        slot: 0,
                        generation: 1,
                    },
                    request: 1,
                    position: 7,
                    token: 7,
                    count: rows,
                }];
                // Input slices are recording scratch; only their actual Mapping
                // references remain in the charged snapshot through drainage.
                published.set(&initial);
                let retained =
                    unsafe { composition.retain_mappings(&operands, published.get()) }.unwrap();
                assert_eq!(
                    retained
                        .iter()
                        .filter(|&&m| std::ptr::eq(m, &pool_a))
                        .count(),
                    1
                );
                let program = {
                    // The owner-planned reset record is temporary scratch;
                    // its retained mappings survive until the Step drains.
                    let copies = [(
                        pool_a.virtual_address(),
                        pool_a.virtual_address() + 4096,
                        16,
                    )];
                    model
                        .compile_graph_with_copies(
                            &graph,
                            0..1,
                            1 << flash::arch::segment::INPUT,
                            rows,
                            arena.virtual_address(),
                            &composition,
                            &[],
                            &[],
                            &bank,
                            None,
                            registry,
                            staging(
                                &command_frame,
                                &mut command_bytes,
                                &mut push,
                                &signal,
                                local,
                            ),
                            key,
                            &work,
                            retained,
                            &copies,
                            flash::vocabulary::MtpRows::all(rows),
                        )
                        .unwrap()
                };
                assert_eq!(program.recording().kernels, 0);
                assert_eq!(program.recording().copies, 2);
                let words = program.push_words();
                let at = words.len() - 8 - 23;
                let release = (u64::from(words[at + 12]) << 32) | u64::from(words[at + 13]);
                let value = words[at + 14];
                let expected = gpu::dma::DmaCopy {
                    source: composition
                        .buffer(flash::arch::buffer::MIXED, rows)
                        .unwrap()
                        .address(),
                    destination: composition.host(H::Input).unwrap().address(),
                    bytes: rows * g.n * 4,
                    release,
                    value,
                }
                .build()
                .unwrap();
                assert_eq!(&words[at..at + 17], &expected);
                assert_eq!(
                    &words[at + 17..at + 23],
                    &gpu::launch::acquire_pushbuffer(release, value).unwrap()
                );
                // The reset precedes the graph's first reader and has its
                // own release/acquire before the graph's input readback.
                let reset_at = at - 23;
                let reset_release =
                    (u64::from(words[reset_at + 12]) << 32) | u64::from(words[reset_at + 13]);
                let reset_value = words[reset_at + 14];
                assert_eq!(
                    &words[reset_at..reset_at + 17],
                    &gpu::dma::DmaCopy {
                        source: pool_a.virtual_address(),
                        destination: pool_a.virtual_address() + 4096,
                        bytes: 16,
                        release: reset_release,
                        value: reset_value,
                    }
                    .build()
                    .unwrap()
                );
                assert_eq!(
                    &words[reset_at + 17..reset_at + 23],
                    &gpu::launch::acquire_pushbuffer(reset_release, reset_value).unwrap()
                );
                published.set(&next);
                assert!(retained.iter().any(|&m| std::ptr::eq(m, &pool_a)));
                assert!(
                    !retained.iter().any(|&m| std::ptr::eq(m, &pool_b)),
                    "late publication does not change this Step's snapshot"
                );
                drain_program(&program, retained, &signal);
                drop(program);
                let refreshed =
                    unsafe { composition.retain_mappings(&operands, published.get()) }.unwrap();
                assert!(!refreshed.iter().any(|&m| std::ptr::eq(m, &pool_a)));
                assert!(refreshed.iter().any(|&m| std::ptr::eq(m, &pool_b)));
            }
        }
        owner.retire(pool_a);
        owner.retire(pool_b);
    }
    {
        use flash::expert::{Gather, Group};
        use flash::runtime::ResidentSources;
        let f = model.experts().format(0).unwrap();
        let offsets = [128, ((f.bytes + 4095) & !4095) + 256];
        let cache_map = owner.map(model.live().plan.cache_base, offsets[1] + f.bytes);
        let mut cache_operands = operands.clone();
        cache_operands.push(&cache_map);
        let count = g.layers as usize * g.experts as usize;
        assert!(count as u64 * 4 <= layout.host(H::Input).bytes);
        // The real coherent frame backs these emulated current assignments.
        // Source weights/uploads remain emulated, as for other host checks.
        let table = unsafe {
            std::slice::from_raw_parts(
                composition.host_pointer(H::Input).cast::<UnsafeCell<i32>>(),
                count,
            )
        };
        for cell in table {
            unsafe {
                cell.get().write_volatile(-1);
            }
        }
        unsafe {
            table[17].get().write_volatile(0);
            table[5].get().write_volatile(1);
            table[18].get().write_volatile(2); // allocated VA is not a filled slot
        }
        let cache = unsafe {
            ResidentSources::after_activation(model, table, &offsets, 2, &cache_operands)
        }
        .unwrap();
        assert_eq!(cache.slot(0, 17), Ok(Some(0)));
        assert_eq!(cache.slot(0, 5), Ok(Some(1)));
        assert_eq!(cache.slot(0, 18), Ok(None));
        assert!(unsafe { cache.blob(0, 18) }.unwrap().is_none());
        assert!(cache.slot(g.layers, 0).is_err());
        assert!(cache.slot(0, g.experts).is_err());
        let sources = [unsafe { cache.blob(0, 17) }.unwrap().unwrap()];
        assert_eq!(
            sources[0].data().address(),
            cache_map.virtual_address() + offsets[0]
        );
        assert_eq!(
            unsafe { cache.blob(0, 5) }
                .unwrap()
                .unwrap()
                .data()
                .address(),
            cache_map.virtual_address() + offsets[1]
        );
        let p = composition
            .expert_group(
                model,
                0,
                1,
                flash::walk::prompt::GroupRows {
                    first: 0,
                    experts: 1,
                    row: 0,
                    rows: 1,
                    max_rows: 1,
                    gate_up_bounds: 0,
                    down_bounds: 2,
                },
            )
            .unwrap();
        let group = Group {
            gather: Gather {
                layer: 0,
                phase: flash::mmq::Phase::GateUp,
                blobs: &sources,
                gate_up: p.gate_up.buffers.weights,
                down: p.down.buffers.weights,
            },
            product: p.gate_up,
        };
        let work = [Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 7,
            count: 1,
        }];
        let compiled = model
            .compile_expert_group(
                &group,
                registry,
                staging(
                    &command_frame,
                    &mut command_bytes,
                    &mut push,
                    &signal,
                    local,
                ),
                key,
                &work,
                &cache_operands,
            )
            .unwrap();
        let args = active_arguments(model, &compiled, &command_frame, registry.entries);
        assert_eq!(
            u64::from_le_bytes(args[0].1[..8].try_into().unwrap()),
            cache_map.virtual_address() + offsets[0]
        );
        drain_program(&compiled, &cache_operands, &signal);
        drop(compiled);
        drop(group);
        drop(sources);
        // A replacement/table publication is allowed after the accepted
        // reader drained; subsequent lookup follows the new assignment.
        unsafe {
            table[17].get().write_volatile(-1);
            table[42].get().write_volatile(1);
        }
        assert!(unsafe { cache.blob(0, 17) }.unwrap().is_none());
        assert_eq!(
            unsafe { cache.blob(0, 42) }
                .unwrap()
                .unwrap()
                .data()
                .address(),
            cache_map.virtual_address() + offsets[1]
        );
        let short = unsafe {
            ResidentSources::after_activation(model, table, &offsets, 1, &cache_operands)
        }
        .unwrap();
        assert!(unsafe { short.blob(0, 42) }.unwrap().is_none());
        let invalid_offsets = [offsets[0], offsets[1] + f.bytes * 10];
        let invalid = unsafe {
            ResidentSources::after_activation(model, table, &invalid_offsets, 2, &cache_operands)
        }
        .unwrap();
        assert!(unsafe { invalid.blob(0, 42) }.is_err());
        drop(cache_operands);
        owner.retire(cache_map);
    }

    for rows in [1, 64, 65, 127, 128, 512] {
        let ids: Vec<_> = (0..rows * g.top_k)
            .map(|p| ((p % g.top_k * 7 + p / g.top_k) % g.experts) as i32)
            .collect();
        unsafe {
            std::ptr::copy_nonoverlapping(
                ids.as_ptr(),
                composition.host_pointer(H::RouteIds).cast(),
                ids.len(),
            );
        }
        let (readback, mut tables) =
            unsafe { composition.routing(rows, g.top_k, g.experts) }.unwrap();
        assert_eq!(readback, ids);
        let summary = tables.build(readback, g.top_k, &cpu_experts).unwrap();
        // Independent row lists in the original GPU/CPU Expert-id order.
        let mut original_pairs = Vec::new();
        for cpu in [false, true] {
            for e in 0..g.experts {
                if cpu_experts[e as usize] == cpu {
                    original_pairs.extend(
                        ids.iter()
                            .enumerate()
                            .filter_map(|(p, &id)| (id == e as i32).then_some(p)),
                    );
                }
            }
        }
        for (row, &pair) in original_pairs.iter().enumerate() {
            assert_eq!(tables.slots[pair], row as i32);
            assert_eq!(tables.source[row], pair as i32 / g.top_k as i32);
            assert_eq!(tables.identity[row], row as i32);
        }
        assert_eq!(summary.gpu_rows + summary.cpu_rows, rows * g.top_k);
        let groups: Vec<_> = (0..summary.groups())
            .map(|i| summary.group(&tables, i).unwrap())
            .collect();
        for group in &groups {
            let absolute = &tables.bounds[group.gate_up_bounds..][..group.experts + 1];
            let relative = &tables.bounds[group.down_bounds..][..group.experts + 1];
            assert_eq!(absolute[0] as u32, group.row);
            assert_eq!(relative[0], 0);
            assert_eq!(relative[group.experts] as u32, group.rows);
            for (&a, &r) in absolute.iter().zip(relative) {
                assert_eq!(a as u32, group.row + r as u32);
            }
        }
        drop(tables);
        let work = [Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 7,
            count: rows,
        }];
        let input = composition.expert_input(0, rows).unwrap();
        let compiled = model
            .compile_expert_quantize(
                &input,
                registry,
                staging(
                    &command_frame,
                    &mut command_bytes,
                    &mut push,
                    &signal,
                    local,
                ),
                key,
                &work,
                &operands,
            )
            .unwrap();
        let args = active_arguments(model, &compiled, &command_frame, registry.entries);
        assert_eq!(
            u64::from_le_bytes(args[0].1[8..16].try_into().unwrap()),
            composition.host(H::Slots).unwrap().address()
        );
        assert_eq!(
            u32::from_le_bytes(args[0].1[64..68].try_into().unwrap()),
            rows * g.top_k
        );
        drain_program(&compiled, &operands, &signal);
        drop(compiled);
        for group in groups {
            let p = composition.expert_group(model, 0, rows, group).unwrap();
            assert_eq!(p.gate_up.total_rows, rows * g.top_k);
            assert_eq!(p.down.total_rows, group.rows);
            assert_eq!(p.hidden.active_rows, group.rows);
            let compiled = model
                .compile_expert_hidden(
                    &p.hidden,
                    registry,
                    staging(
                        &command_frame,
                        &mut command_bytes,
                        &mut push,
                        &signal,
                        local,
                    ),
                    key,
                    &work,
                    &operands,
                )
                .unwrap();
            let args = active_arguments(model, &compiled, &command_frame, registry.entries);
            assert_eq!(
                u32::from_le_bytes(args.last().unwrap().1[64..68].try_into().unwrap()),
                group.rows
            );
            drain_program(&compiled, &operands, &signal);
            drop(compiled);
            for product in [p.gate_up, p.down] {
                let compiled = model
                    .compile_expert_product(
                        &product,
                        registry,
                        staging(
                            &command_frame,
                            &mut command_bytes,
                            &mut push,
                            &signal,
                            local,
                        ),
                        key,
                        &work,
                        &operands,
                    )
                    .unwrap();
                let args = active_arguments(model, &compiled, &command_frame, registry.entries);
                let (_, args) = &args[0];
                assert_eq!(
                    u32::from_le_bytes(args[72..76].try_into().unwrap()),
                    product.total_rows
                );
                assert_eq!(
                    u64::from_le_bytes(args[24..32].try_into().unwrap()),
                    host.virtual_address()
                        + layout.host(H::Bounds).offset
                        + if product.phase == flash::mmq::Phase::GateUp {
                            group.gate_up_bounds as u64 * 4
                        } else {
                            group.down_bounds as u64 * 4
                        }
                );
                if product.phase == flash::mmq::Phase::Down {
                    let expected = host.virtual_address()
                        + layout.host(H::Routed).offset
                        + u64::from(group.row) * u64::from(g.n) * 4;
                    assert_eq!(
                        u64::from_le_bytes(args[32..40].try_into().unwrap()),
                        expected
                    );
                    assert_eq!(product.buffers.output.mapping().object(), object);
                    assert_eq!(
                        product.buffers.output.bytes(),
                        u64::from(group.rows) * u64::from(g.n) * 4
                    );
                }
                drain_program(&compiled, &operands, &signal);
            }
        }
    }
    drop(operands);
    owner.retire(command_frame);

    let g = model.prompt().weights().geometry().unwrap();
    for layer in 0..g.layers {
        for phase in [flash::mmq::Phase::GateUp, flash::mmq::Phase::Down] {
            for experts in [1, 16] {
                let selected = model
                    .select_mmq(layer, phase, experts, layout.rows, layout.units)
                    .unwrap();
                assert!(layout.device(D::Fixup).bytes >= selected.fixup_bytes);
                let weights = if phase == flash::mmq::Phase::GateUp {
                    D::GateUpWeights
                } else {
                    D::DownWeights
                };
                assert!(
                    layout.device(weights).bytes
                        >= u64::from(experts) * selected.expert_bytes + 4096
                );
            }
        }
    }
    assert_eq!(composition.mappings()[0].object(), arena.object());
    assert_eq!(composition.mappings()[1].object(), host.object());
    drop(native);
    drop(composition);
    owner.retire(host);
    owner.retire(arena);
    unsafe {
        dealloc(context_pointer, context_layout);
    }
    println!("Flash composition activation: device-shaped arena, coherent mapped frame, original MMQ capacities and retained CPU/GPU aliases; CPU only");
    // The allocator may reuse the imported range after its Object retired.
    // Retain its backing until the entire fixture Owner is gone.
    struct Backing(*mut u8, Layout);
    impl Drop for Backing {
        fn drop(&mut self) {
            unsafe {
                dealloc(self.0, self.1);
            }
        }
    }
    Backing(cpu, allocation_layout)
}
fn actual() {
    let _composition_backing;
    let data = current();
    let model = flash::Model::parse(&data).unwrap();
    {
        let raw = model
            .image()
            .part(modelos_core::image::Part::Live)
            .unwrap()
            .unwrap();
        let original = flash::Live::parse(raw).unwrap();
        let mut legacy = raw.to_vec();
        let slot_end = original.slots.rows as usize
            + original.slots.ranges as usize * (original.slots.count as usize + 1) * 8;
        legacy.truncate(slot_end);
        legacy[8..12].copy_from_slice(&4u32.to_le_bytes());
        let length = legacy.len() as u64;
        legacy[16..24].copy_from_slice(&length.to_le_bytes());
        assert!(flash::Live::parse(&legacy)
            .unwrap()
            .draft_input(&legacy)
            .unwrap()
            .is_none());
        let mut extended = legacy;
        extended[8..12].copy_from_slice(&5u32.to_le_bytes());
        let d = original.draft;
        let input = 0xed00000000u64; // emulated binding; no upload or GPU run
        let bytes = u64::from(d.max_rows) * u64::from(d.hc) * u64::from(d.embedding) * 4;
        extended.extend_from_slice(&input.to_le_bytes());
        extended.extend_from_slice(&bytes.to_le_bytes());
        let length = extended.len() as u64;
        extended[16..24].copy_from_slice(&length.to_le_bytes());
        let parsed = flash::Live::parse(&extended).unwrap();
        let role = parsed.draft_input(&extended).unwrap().unwrap();
        assert_eq!((role.va, role.bytes), (input, bytes));
        assert_ne!(role.va, parsed.draft.window);
        // The v5 extension does not move any existing role/slot row.
        assert_eq!(parsed.slots.rows, original.slots.rows);
        assert_eq!(parsed.slots.ranges, original.slots.ranges);
        let mut sites = extended.clone();
        sites[8..12].copy_from_slice(&6u32.to_le_bytes());
        sites.extend_from_slice(&1u32.to_le_bytes());
        sites.extend_from_slice(&0u32.to_le_bytes());
        for value in [2u32, 17, 0x380, 1024] {
            sites.extend_from_slice(&value.to_le_bytes());
        }
        sites.extend_from_slice(&[0x5a; 1024]);
        let length = sites.len() as u64;
        sites[16..24].copy_from_slice(&length.to_le_bytes());
        let declared = flash::Live::parse(&sites).unwrap();
        let append = declared
            .draft_appends(&sites)
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        assert_eq!(
            (append.template, append.qmd, append.parameters),
            (2, 17, 0x380)
        );
        assert_eq!(append.constants, &[0x5a; 1024]);
        assert_eq!(declared.draft_input(&sites).unwrap().unwrap().va, input);
        // Truncated CB0 and a pointer field beyond its end are refused.
        let last = sites.pop().unwrap();
        assert!(flash::Live::parse(&sites).is_err());
        sites.push(last);
        sites[slot_end + 16 + 8 + 8..slot_end + 16 + 8 + 12]
            .copy_from_slice(&1024u32.to_le_bytes());
        assert!(flash::Live::parse(&sites).is_err());
        let end = extended.len();
        extended[end - 8..].copy_from_slice(&(bytes - 4).to_le_bytes());
        assert!(flash::Live::parse(&extended).is_err());
    }
    {
        let raw = model
            .image()
            .part(modelos_core::image::Part::State)
            .unwrap()
            .unwrap();
        let pool = flash::state::draft_pool(raw).unwrap();
        let pointers = [
            pool.key,
            pool.value,
            pool.key_scale,
            pool.value_scale,
            pool.page_table_va,
        ];
        let bytes = u64::from(pool.physical_slots)
            * u64::from(pool.page_size)
            * u64::from(pool.kv_heads)
            * u64::from(pool.head_dim);
        let extents = [
            bytes,
            bytes,
            bytes / 32,
            bytes / 32,
            u64::from(pool.logical_pages) * 4,
        ];
        for site in model.draft_appends().unwrap() {
            let site = site.unwrap();
            for (i, (&pointer, &bytes)) in pointers.iter().zip(&extents).enumerate() {
                let at = site.parameters as usize + i * 8;
                assert_eq!(
                    u64::from_le_bytes(site.constants[at..at + 8].try_into().unwrap()),
                    pointer
                );
                for bank in 0..model.live().slots.count {
                    // Only declared complete ranges establish the projection.
                    let schema = model.slot_schema(bank).unwrap();
                    if schema.ranges() == 0 {
                        assert_eq!(schema.address(pointer, bytes).unwrap(), pointer);
                        continue;
                    }
                    let (range, offset) = schema.locate(pointer, bytes).unwrap();
                    assert_eq!(
                        schema.address(pointer, bytes).unwrap(),
                        schema.range(range).unwrap().selected + offset
                    );
                }
            }
        }
    }
    // Packaging may reorder catalogue rows. Resolve the operator from the
    // Image's original symbol, retaining rejection of a wrong-role call below.
    let directory = modelos_core::image::Directory::parse(&data).unwrap();
    let raw = directory
        .part(modelos_core::image::Part::Prompt)
        .unwrap()
        .unwrap();
    let prompt = flash::Prompt::parse(raw).unwrap();
    let (original, place) = prompt.routing_roles().unwrap();
    let mut reordered = raw.to_vec();
    let word = |at| u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()) as usize;
    let table = word(44);
    let mut name_at = word(56);
    for index in 0..prompt.kernels() {
        let source = if index == original[0] {
            place
        } else if index == place {
            original[0]
        } else {
            index
        };
        if let Some(entry) = prompt.kernel(source).unwrap() {
            let at = table + index as usize * 8;
            reordered[at..at + 4].copy_from_slice(&entry.module.to_le_bytes());
            reordered[at + 4..at + 8].copy_from_slice(&(name_at as u32).to_le_bytes());
            let name = entry.name.as_bytes();
            reordered[name_at..name_at + name.len()].copy_from_slice(name);
            reordered[name_at + name.len()] = 0;
            name_at += name.len() + 1;
        }
    }
    let changed = flash::Prompt::parse(&reordered)
        .unwrap()
        .routing_roles()
        .unwrap();
    assert_eq!(changed.0[0], place);
    assert_eq!(changed.1, original[0]);
    assert_eq!(&changed.0[1..], &original[1..]);
    drop(reordered);
    // Actual cold-parts descriptors with synthetic CPU fixture device IDs.
    // The common Image planner consumes Graph, not a family-specific build.
    use modelos_core::image::{
        BootSegment, LoadBank as GraphBank, LoadSource as GraphSource, ModelSource,
    };
    let mut parts = File::open(parts_path()).unwrap();
    let mut head = [0u8; 512];
    parts.read_exact(&mut head).unwrap();
    let u = |at| u64::from_le_bytes(head[at..at + 8].try_into().unwrap());
    let total = u(16);
    let source_bytes = u(24);
    assert_eq!(total, parts.metadata().unwrap().len());
    let programs = BootSegment {
        kind: 7,
        device: 17,
        physical: 0,
        bytes: u(40),
        sector: u(32) / 512,
        crc: u32::from_le_bytes(head[64..68].try_into().unwrap()),
        source_device: 0,
    };
    let initializer = BootSegment {
        kind: 8,
        device: 17,
        physical: 0,
        bytes: u(56),
        sector: u(48) / 512,
        crc: u32::from_le_bytes(head[68..72].try_into().unwrap()),
        source_device: 11,
    };
    let source = ModelSource::Graph {
        programs,
        initializer,
        source_device: 11,
    };
    let plan =
        modelos_core::image::ImageLoads::new(source, model.image(), total, source_bytes).unwrap();
    assert_eq!(plan.source(), source);
    assert!(std::ptr::eq(plan.directory(), model.image()));
    assert_eq!(
        plan.load_count(),
        model.image().program_banks()
            + model.image().tensors.spans()
            + model.image().controls().spans()
    );
    assert_eq!(plan.sources().capacity(), source_bytes);
    assert_ne!(source_bytes, plan.sources().logical_bytes());
    let mut extents = vec![
        modelos_core::resources::SourceExtent {
            logical: 0,
            physical: 0,
            bytes: 0
        };
        plan.sources().extent_count() as usize
    ];
    plan.sources().copy_extents(&mut extents).unwrap();
    assert!(extents.iter().any(|e| e.logical != e.physical));
    for i in 0..model.sources().object_count() {
        let object = model.sources().object(i).unwrap();
        assert_eq!(model.sources().find(&object.key).unwrap(), Some(object));
    }
    let mut expert_cases = 0;
    for layer in 0..model.experts().layers() {
        let f = model.experts().format(layer).unwrap();
        for expert in [0, model.experts().experts() - 1] {
            let parts = model.expert_parts(layer, expert).unwrap();
            assert_eq!(parts.iter().map(|p| p.bytes).sum::<u64>(), f.bytes);
            assert_eq!(
                [
                    parts[0].destination,
                    parts[1].destination,
                    parts[2].destination
                ],
                [0, f.up, f.down]
            );
            for (part, key) in parts.iter().zip(model.experts().keys(layer).unwrap()) {
                let object = model.sources().find(&key).unwrap().unwrap();
                assert_eq!(
                    part.logical,
                    object.logical + u64::from(expert) * part.bytes
                );
                assert!(part.logical + part.bytes <= object.logical + object.bytes);
            }
            expert_cases += 1;
        }
        assert!(model
            .expert_parts(layer, model.experts().experts())
            .is_err());
    }
    assert!(model.expert_parts(model.experts().layers(), 0).is_err());
    let ple = model.ple_object().unwrap();
    assert_eq!(ple.key, model.experts().ple_key());
    println!("actual Flash typed source recipes: {expert_cases} first/last Expert cases, PLE object{}B; metadata only, no reads/blob-ready claim",ple.bytes);
    let mut kinds = [0u32; 3];
    let mut disk = [0u64; 2];
    let mut zero = 0u64;
    for index in 0..plan.load_count() {
        let load = plan.load(index).unwrap();
        let bytes = match load.bank {
            GraphBank::Program(i) => {
                kinds[0] += 1;
                let b = model.image().bank(i).unwrap();
                let base = modelos_core::image::program_base(model.image(), i).unwrap();
                assert_eq!(load.destination_offset, base);
                assert_eq!(
                    load.source,
                    GraphSource::Disk {
                        device: 17,
                        range: modelos_core::image::FileRange {
                            offset: programs.sector * 512 + b.source,
                            bytes: b.bytes
                        }
                    }
                );
                // A program bank sits at its own base in its class arena.
                base + b.bytes
            }
            // A tensor or control bank sits at its own base in its class
            // arena, so its loads land between that base and its end.
            GraphBank::Tensor(i) => {
                kinds[1] += 1;
                let t = &model.image().tensors;
                let base = modelos_core::image::bank_base(t, i).unwrap();
                assert!(load.destination_offset >= base);
                base + t.bank(i).unwrap().bytes
            }
            GraphBank::Control(i) => {
                kinds[2] += 1;
                let t = model.image().controls();
                let base = modelos_core::image::bank_base(t, i).unwrap();
                assert!(load.destination_offset >= base);
                base + t.bank(i).unwrap().bytes
            }
        };
        assert!(load.destination_offset <= bytes && load.bytes <= bytes - load.destination_offset);
        match load.source {
            GraphSource::Zero => zero += load.bytes,
            GraphSource::LogicalDisk { device, range } => {
                assert_eq!(device, 11);
                assert_eq!(load.bytes, range.bytes);
                assert!(
                    range.offset <= source_bytes
                        && range.bytes <= plan.sources().logical_bytes() - range.offset
                );
                disk[1] += range.bytes;
            }
            GraphSource::Disk { device, range } => {
                assert_eq!(load.bytes, range.bytes);
                assert_eq!(device, 17);
                let (slot, capacity) = (0, total);
                assert!(range.offset <= capacity && range.bytes <= capacity - range.offset);
                disk[slot] += range.bytes;
            }
        }
    }
    assert!(plan.load(plan.load_count()).is_err());
    assert!(kinds.iter().all(|&n| n > 0));
    assert!(zero > 0 && disk[0] > 0 && disk[1] > 0);
    println!("actual Flash Graph activation metadata: loads{:?}/zero{zero}B/parts{}B/source{}B; one source/initializer plan, NO allocation/transfer/Ready",kinds,disk[0],disk[1]);
    let graph = |programs, initializer, source_device| ModelSource::Graph {
        programs,
        initializer,
        source_device,
    };
    for bad in [
        ModelSource::Native { image: initializer },
        graph(
            BootSegment {
                bytes: programs.bytes + 512,
                ..programs
            },
            initializer,
            11,
        ),
        graph(
            programs,
            BootSegment {
                bytes: initializer.bytes - 512,
                ..initializer
            },
            11,
        ),
        graph(
            BootSegment {
                physical: 4096,
                ..programs
            },
            initializer,
            11,
        ),
        graph(
            programs,
            BootSegment {
                device: 18,
                ..initializer
            },
            11,
        ),
        graph(programs, initializer, 17),
        graph(programs, initializer, 0),
        graph(
            programs,
            BootSegment {
                sector: programs.sector,
                ..initializer
            },
            11,
        ),
        graph(
            BootSegment {
                sector: u64::MAX,
                ..programs
            },
            initializer,
            11,
        ),
    ] {
        assert!(
            modelos_core::image::ImageLoads::new(bad, model.image(), total, source_bytes).is_err()
        );
    }
    assert!(
        modelos_core::image::ImageLoads::new(source, model.image(), total - 512, source_bytes)
            .is_err()
    );
    assert!(
        modelos_core::image::ImageLoads::new(source, model.image(), total, source_bytes - 512)
            .is_err()
    );
    drop(plan);
    let prompt = model.prompt();
    let g = prompt.weights().geometry().unwrap();
    let mut owner = Owner::new();
    let (roles, place_role) = prompt.routing_roles().unwrap();
    let flash_registry::Modules {
        modules,
        code,
        indices,
        mut templates,
        max_local,
    } = flash_registry::modules(&model, &mut owner);
    let mut graph_bytes = vec![0; flash::arch::GRAPH_BYTES];
    let used = flash::arch::prompt_pass(&model, &mut graph_bytes).unwrap();
    let graph = modelos_core::model::graph::Graph::parse(&graph_bytes[..used]).unwrap();
    let commands = flash::runtime::CompositionLayout::new(
        &model,
        &graph,
        170,
        templates.iter().map(Vec::len).max().unwrap(),
    )
    .unwrap()
    .staging;
    let descriptors = commands.descriptors.next_multiple_of(4096);
    let push_words = commands.push_words.next_multiple_of(1024);
    let frame = owner.map_in(
        Tier::Ram,
        0x4000000000,
        (descriptors + push_words * 4 + 4096) as u64,
    );
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let (entries, functions) = flash_registry::register(
        &model,
        &indices,
        &modules,
        &code,
        &mut templates,
        frame.virtual_address(),
        &windows,
    );
    let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local_map = owner.map(0x6000000000, local_bytes);
    let local = LocalStorage {
        address: local_map.virtual_address(),
        bytes: local_map.bytes(),
        bytes_per_thread: max_local,
        tpc_slots: 512,
    };
    _composition_backing = composition_binding(
        &model,
        &data,
        Registry {
            entries: &entries,
            functions: &functions,
        },
        &mut owner,
        local,
        &local_map,
    );
    let n = 8u32;
    let total = n * g.top_k;
    let layout = decision::rows_layout(g.experts, total).unwrap();
    let host = owner.map_in(Tier::Ram, 0x7000000000, layout.host_bytes);
    let device = owner.map(0x8000000000, layout.device_bytes);
    let io = owner.map(0x9000000000, 16384 + u64::from(total) * 12);
    let mut seed = vec![0; layout.host_bytes as usize / 4];
    decision::seed_choice(g.experts, total, n, &mut seed).unwrap();
    decision::seed_rows(g.experts, total, &mut seed).unwrap();
    let input = ChoiceInput {
        experts: g.experts,
        entries: total,
        cpu_patches: 0,
        gpu_patches: 0,
        host: host.virtual_address(),
        device: device.virtual_address(),
        counts: io.virtual_address(),
        roles,
    };
    let mut rows = RowsInput {
        ids: io.virtual_address() + 4096,
        slot: io.virtual_address() + 4096 + u64::from(total) * 4,
        src: io.virtual_address() + 4096 + u64::from(total) * 8,
        bounds: io.virtual_address() + 8192 + u64::from(total) * 12,
        rows: n,
        top_k: g.top_k,
        place_role,
        choice: 1,
    };
    let work = [
        Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 2,
            token: 7,
            count: 3,
        },
        Work {
            handle: Handle {
                slot: 1,
                generation: 1,
            },
            request: 2,
            position: 0,
            token: 8,
            count: 5,
        },
    ];
    // Each resident (layer, Expert) appears once, read from this Image's
    // initializer rather than a count pinned to a previous parts build.
    let mut slots = vec![u32::MAX; 16384];
    let named = model.cache_slots(&mut slots).unwrap();
    assert!(named > 0);
    let mut seen = std::collections::BTreeSet::new();
    for &entry in &slots[..named as usize] {
        assert!(
            entry < g.layers * g.experts && seen.insert(entry),
            "slot entry {entry}"
        );
    }
    let mut stage = vec![0; descriptors];
    let mut push = vec![0u32; push_words];
    let signal = UnsafeCell::new(0);
    // Select by the Image's template kind, independent of directory order.
    let pick = |kind: u32| -> Option<u32> {
        let graphs = model.image().graphs;
        (0..graphs.count()).find(|&i| graphs.get(i).unwrap().kind() == kind)
    };
    let draft_prompt = pick(modelos_core::image::TEMPLATE_DRAFT_PROMPT).unwrap();
    let fourth = model.image().graphs.get(draft_prompt).unwrap();
    eprintln!(
        "draft prompt: kind={} rows={} qmds={}",
        fourth.kind(),
        fourth.rows(),
        fourth.qmds()
    );
    // Descriptors: one 384-byte QMD each, 256-aligned, plus the 64-byte
    // progress cell the recorder keeps at the staging's end. Sized from the
    // template so a wide capture's kind is reachable too.
    let fourth_bound = (fourth.qmds() as usize).saturating_mul(384 + 256) + 64;
    if fourth_bound <= stage.len() {
        {
            let operands = [&host, &device, &io];
            let program = model
                .compile_template(
                    draft_prompt,
                    Registry {
                        entries: &entries,
                        functions: &functions,
                    },
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    Key {
                        program: 40,
                        segment: 0,
                        bindings: 7,
                    },
                    &work,
                    &operands,
                    &[],
                    None,
                    None,
                    None,
                    None,
                    0,
                    false,
                )
                .unwrap();
            // One recording kernel per QMD that has a nonzero grid; the template's
            // own count is the Image's and this checks the recorder against it.
            assert_eq!(
                program.recording().kernels as u32,
                (0..fourth.qmds())
                    .filter(|&q| {
                        let w = fourth.qmd(q).unwrap().words;
                        w[39] != 0 && w[40] & 65535 != 0 && w[41] & 65535 != 0
                    })
                    .count() as u32,
                "draft prompt kind {} qmds {}",
                fourth.kind(),
                fourth.qmds()
            );
        }
    }
    // A captured prompt runs through its publications. Compile one real
    // publication from the widest template; replaying its QMDs separately
    // would launch work twice and does not exercise the serving path.
    if let Some(prefill) = (0..model.image().graphs.count())
        .filter(|&i| model.image().graphs.get(i).unwrap().kind() == 4)
        .max_by_key(|&i| model.image().graphs.get(i).unwrap().rows())
    {
        let wide = model.image().graphs.get(prefill).unwrap();
        let bound = 1 << 20;
        let bank = owner.map_in(Tier::Ram, 0x3000000000, bound + 8192);
        let rows_map = owner.map_in(Tier::Ram, 0x3200000000, u64::from(wide.rows()) * 4 + 4);
        let mut stage = vec![0; bound as usize];
        let mut push = [0u32; 1024];
        let signal = UnsafeCell::new(0);
        let operands = [&host, &device, &io, &rows_map];
        let program = model
            .compile_template(
                prefill,
                Registry {
                    entries: &entries,
                    functions: &functions,
                },
                staging_wide(&bank, &mut stage, &mut push, &signal, local, bound),
                Key {
                    program: 40,
                    segment: 0,
                    bindings: 7,
                },
                &work,
                &operands,
                &[],
                None,
                None,
                Some(flash::program::Rows {
                    at: rows_map.virtual_address(),
                    count: wide.rows(),
                    wait_at: rows_map.virtual_address() + u64::from(wide.rows()) * 4,
                }),
                Some((0, 1)),
                0,
                false,
            )
            .unwrap();
        assert_eq!(program.recording().packets, 1);
        assert_eq!(
            program.recording().kernels,
            1,
            "the one packet's inline launch is recorded once"
        );
        assert_eq!(program.recording().roots, 1);
        assert!(program.recording().bytes <= bound as usize);
        drop(program);
        owner.retire(rows_map);
        owner.retire(bank);
    }
    if let Some(window) = pick(0) {
        let operands = [&host, &device, &io];
        let program = model
            .compile_template(
                window,
                Registry {
                    entries: &entries,
                    functions: &functions,
                },
                staging(&frame, &mut stage, &mut push, &signal, local),
                Key {
                    program: 41,
                    segment: 0,
                    bindings: 7,
                },
                &work,
                &operands,
                &[],
                None,
                None,
                None,
                None,
                0,
                false,
            )
            .unwrap();
        // Every QMD with a nonzero grid is one launched kernel: 1,948 QMDs
        // of `window` rows 1 with 15 zero grids leave 1,933 on the
        // Workspace's disk. A capture's own window rows 1 has whatever it
        // recorded, so the count is derived from that template.
        let w = model.image().graphs.get(window).unwrap();
        let live = (0..w.qmds())
            .filter(|&q| {
                let words = w.qmd(q).unwrap().words;
                words[39] != 0 && words[40] & 0xffff != 0 && words[41] & 0xffff != 0
            })
            .count();
        assert_eq!(
            program.recording().kernels as usize,
            live,
            "window template {window}"
        );
        if live == 1933 {
            // The Workspace's own disk, where this count has a name.
            assert_eq!(w.qmds(), 1948);
        }
    }
    for (sharing, join) in [(false, false), (true, false), (false, true)] {
        rows.choice = u32::from(sharing);
        let operands = [&host, &device, &io];
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 19,
            segment: 0,
            bindings: 7,
        };
        assert!(model
            .compile_route(
                &input,
                &rows,
                Registry {
                    entries: &[],
                    functions: &functions
                },
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        assert!(model
            .compile_route(
                &input,
                &rows,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &[]
            )
            .is_err());
        // Preflight prints the original entry on ABI mismatch, rather than hiding it
        // behind the command compiler's generic error.
        let mut count = 0;
        let mut sink = |op: &decision::ChoiceOp| {
            let source = model.kernel_binding(op.role).unwrap().unwrap().program();
            let e = entries.iter().find(|e| e.source() == source).unwrap();
            assert_eq!(
                op.used,
                e.resources().parameter_bytes,
                "actual Flash entry{} argument extent",
                op.role
            );
            count += 1;
            Ok(())
        };
        if sharing {
            decision::compose_choice(&input, &mut sink).unwrap();
        }
        if join {
            decision::compose_join_rows(&input, &rows, &mut sink).unwrap();
        } else {
            decision::compose_rows(&input, &rows, &mut sink).unwrap();
        }
        let mut wrong_roles = input.roles;
        wrong_roles.swap(2, 3);
        let wrong = ChoiceInput {
            roles: wrong_roles,
            ..input
        };
        assert!(model
            .compile_route(
                &wrong,
                &rows,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        assert!(model
            .compile_route(
                &input,
                &rows,
                Registry {
                    entries: &entries,
                    functions: &functions[..2]
                },
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        let compile = if join {
            flash::Model::compile_join_rows
        } else {
            flash::Model::compile_route
        };
        let route = compile(
            &model,
            &input,
            &rows,
            registry,
            staging(&frame, &mut stage, &mut push, &signal, local),
            key,
            &work,
            &operands,
        )
        .unwrap();
        let record = route.recording();
        assert_eq!(record.kernels, count);
        assert_eq!((record.roots, record.copies, record.words), (1, 0, 23));
        let mut resources = vec![&frame, &local_map, &host, &device, &io];
        resources.extend(code.iter());
        assert!(unsafe { route.submission(&[&frame]) }.is_err());
        let submissions = [unsafe { route.submission(&resources) }.unwrap()];
        let mut fifo = [0u64; 4];
        let mut userd = [0u32; 36];
        let mut bell = [0u32; 37];
        let mut pending = [Pending::FREE; 3];
        let channel = unsafe {
            Channel::inherit_fenced(
                Aliases {
                    fifo: fifo.as_mut_ptr(),
                    entries: 4,
                    userd: userd.as_mut_ptr(),
                    userd_bytes: 144,
                    doorbell: bell.as_mut_ptr(),
                    doorbell_bytes: 148,
                    token: 9,
                },
                memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
            )
        }
        .unwrap();
        let mut flights = [Flight::FREE; 3];
        let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
            .ok()
            .unwrap();
        let mut step = route.step(if sharing { 25 } else { 26 }, 0).unwrap();
        assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
        assert_eq!(userd[35], 1);
        assert_eq!(gpu.poll(), Ok(None));
        step.cancel();
        assert_eq!(step.status(), Status::Draining);
        assert_eq!(owner.memory.free(host.object()), Err(memory::Error::Busy));
        unsafe { std::ptr::write_volatile(signal.get(), 91) };
        step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), Status::Cancelled);
        assert!(gpu.into_channel().is_ok());
        println!("actual Flash sharing={sharing} {}Experts/topk{}: {count} original kernels/{} modules/one root/Step/post; Join count={join}; route only, CPU only",g.experts,g.top_k,modules.len());
        drop(submissions);
        drop(route);
        let alias = owner.alias(&io, 0xa000000000);
        let bad_rows = RowsInput {
            bounds: alias.virtual_address() + (rows.ids - io.virtual_address()),
            ..rows
        };
        let aliased = [&host, &device, &io, &alias];
        assert!(model
            .compile_route(
                &input,
                &bad_rows,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &aliased
            )
            .is_err());
        owner.unmap(alias);
    }

    // Qualified source tensor views, with emulated owner allocation/upload.
    // No tensor payload is read or matrix arithmetic run in this CPU fixture.
    use flash::linear::{Input, Projection, WeightId};
    for (role, quantized) in [(1u32, false), (8u32, true)] {
        let w = prompt.weights().tensor(0, role).unwrap();
        let n = w.ne1.max(1);
        let block = (0..prompt.weights().blocks())
            .map(|i| prompt.weights().block(i).unwrap())
            .find(|b| b.kind == w.kind);
        let source = if quantized { w.native } else { w.data };
        let source_bytes = if quantized {
            let b = block.unwrap();
            assert_eq!(w.ne0 % b.elements, 0);
            u64::from(w.ne0 / b.elements) * u64::from(b.bytes) * u64::from(n)
        } else {
            u64::from(w.ne0) * u64::from(n) * 2
        };
        let base = source & !4095;
        let weight = owner.map(base, source - base + source_bytes);
        let matrix_elements = u64::from(w.ne0) * u64::from(n);
        let data_map = owner.map(0xb000000000, 64 << 20);
        let scratch = owner.map(0xc000000000, matrix_elements * 2);
        let m = 8u32;
        let input_bytes = u64::from(m) * u64::from(w.ne0) * 2;
        let output_bytes = u64::from(m) * u64::from(n) * 4;
        let high = MappedRange::new(&data_map, 0, input_bytes).unwrap();
        let low = MappedRange::new(&data_map, (input_bytes + 255) & !255, input_bytes).unwrap();
        let output_offset = ((input_bytes + 255) & !255) * 2;
        let output = MappedRange::new(&data_map, output_offset, output_bytes).unwrap();
        let input = if quantized {
            Input::QuantizedF16 {
                input: high,
                scratch: MappedRange::new(&scratch, 0, matrix_elements * 2).unwrap(),
            }
        } else {
            Input::Bf16 {
                high,
                low: Some(low),
            }
        };
        let projection = Projection {
            weight: WeightId::Layer { layer: 0, role },
            rows: m,
            input_stride: w.ne0,
            output_stride: n,
            input,
            output,
        };
        let operands = [&weight, &data_map, &scratch];
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 20,
            segment: 0,
            bindings: 7,
        };
        let compiled = model
            .compile_projection(
                &projection,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap_or_else(|e| panic!("actual Flash weightrole{role}/kind{}: {e:?}", w.kind));
        let record = compiled.recording();
        assert_eq!(
            (record.kernels, record.roots, record.copies, record.words),
            (2, 1, 0, 23)
        );
        let mut retained = vec![&weight, &data_map, &scratch, &frame, &local_map];
        retained.extend(code.iter());
        let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
        let mut fifo = [0u64; 4];
        let mut userd = [0u32; 36];
        let mut bell = [0u32; 37];
        let mut pending = [Pending::FREE; 3];
        let mut flights = [Flight::FREE; 3];
        let channel = unsafe {
            Channel::inherit_fenced(
                Aliases {
                    fifo: fifo.as_mut_ptr(),
                    entries: 4,
                    userd: userd.as_mut_ptr(),
                    userd_bytes: 144,
                    doorbell: bell.as_mut_ptr(),
                    doorbell_bytes: 148,
                    token: 9,
                },
                memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
            )
        }
        .unwrap();
        let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
            .ok()
            .unwrap();
        let mut step = compiled.step(27 + u64::from(role), 0).unwrap();
        assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
        assert_eq!(userd[35], 1);
        assert_eq!(gpu.poll(), Ok(None));
        unsafe { std::ptr::write_volatile(signal.get(), 91) };
        step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), Status::Complete);
        assert!(gpu.into_channel().is_ok());
        println!("actual Flash projection role{role} kind{} {m}x{}x{n}: {} original kernels/one root/Step/post; CPU only",w.kind,w.ne0,record.kernels);
        drop(submissions);
        drop(compiled);
        let bad = Projection {
            output: high,
            ..projection
        };
        assert!(model
            .compile_projection(
                &bad,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        for mapped in [weight, data_map, scratch] {
            owner.retire(mapped);
        }
    }

    use flash::hc::{Buffers as HcBuffers, Half, Read as HcRead};
    for (half, m, normalized) in [
        (Half::Attention, 8u32, false),
        (Half::Ffn, 64, false),
        (Half::Attention, 64, true),
    ] {
        let role = match half {
            Half::Attention => 0,
            Half::Ffn => 4,
        };
        let mut views = Vec::new();
        for i in 0..4 {
            let w = prompt.weights().tensor(0, role + i).unwrap();
            let bytes = u64::from(w.ne0) * u64::from(w.ne1.max(1)) * if i == 0 { 4 } else { 2 };
            let tensors = &model.image().tensors;
            assert!((0..tensors.maps()).any(|j| {
                let a = tensors.alias(j).unwrap();
                let b = tensors.bank(a.bank).unwrap();
                w.data >= a.va && w.data - a.va < b.bytes && bytes <= b.bytes - (w.data - a.va)
            }));
            views.push((w.data & !4095, (w.data + bytes + 4095) & !4095));
        }
        let (next_layer, next_half, next_role) = match half {
            Half::Attention => (0, Half::Ffn, 4),
            Half::Ffn => (1, Half::Attention, 0),
        };
        let next_norm = prompt.weights().tensor(next_layer, next_role).unwrap();
        let next_bytes = u64::from(next_norm.ne0) * u64::from(next_norm.ne1.max(1)) * 4;
        views.push((
            next_norm.data & !4095,
            (next_norm.data + next_bytes + 4095) & !4095,
        ));
        // Exact retained tensor-view union, not a mapping of the potentially
        // enormous surrounding captured bank. Adjacent tensor views can share
        // a PTE page and cannot be installed as independent overlapping maps.
        views.sort();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (base, end) in views {
            if let Some(last) = spans.last_mut() {
                if base <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            spans.push((base, end));
        }
        let weights: Vec<_> = spans
            .iter()
            .map(|&(base, end)| owner.map(base, end - base))
            .collect();
        println!(
            "HC actual tensor views {}B/{} unions, not whole captured bank",
            spans.iter().map(|(b, e)| e - b).sum::<u64>(),
            spans.len()
        );
        let arena = owner.map(0xd000000000, 64 << 20);
        let mut at = 0u64;
        let mut take = |bytes| {
            let start = (at + 255) & !255;
            at = start + bytes;
            MappedRange::new(&arena, start, bytes).unwrap()
        };
        let row = u64::from(m);
        let d = u64::from(g.n) * u64::from(g.hc);
        let p = HcRead {
            layer: 0,
            half,
            rows: m,
            normalized,
            buffers: HcBuffers {
                residual: take(row * d * 4),
                scales: take(row * u64::from(g.hc) * 4),
                normalized: take(row * d * 2),
                low_rank: take(row * u64::from(g.lr) * 4),
                low_rank_bf16: take(row * u64::from(g.lr) * 2),
                gated: if m < 33 {
                    Some(take(row * d * 4))
                } else {
                    None
                },
                mixed: take(row * u64::from(g.n) * 4),
                mixed_bf16: take(row * u64::from(g.n) * 2),
                mixed_f16: take(row * u64::from(g.n) * 2),
                mixed_low: take(row * u64::from(g.n) * 2),
                injection: take(row * 8 * 4),
            },
        };
        let work = [Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 7,
            count: m,
        }];
        let mut operands = vec![&arena];
        operands.extend(weights.iter());
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 21,
            segment: 0,
            bindings: 7,
        };
        let compiled = model
            .compile_hc_read(
                &p,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap();
        let record = compiled.recording();
        assert_eq!(
            record.kernels,
            if m < 33 { 6 } else { 5 } - u32::from(normalized)
        );
        assert_eq!((record.roots, record.copies, record.words), (1, 0, 23));
        let mut retained = operands.clone();
        retained.extend([&frame, &local_map]);
        retained.extend(code.iter());
        let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
        let mut fifo = [0u64; 4];
        let mut userd = [0u32; 36];
        let mut bell = [0u32; 37];
        let mut pending = [Pending::FREE; 3];
        let mut flights = [Flight::FREE; 3];
        let channel = unsafe {
            Channel::inherit_fenced(
                Aliases {
                    fifo: fifo.as_mut_ptr(),
                    entries: 4,
                    userd: userd.as_mut_ptr(),
                    userd_bytes: 144,
                    doorbell: bell.as_mut_ptr(),
                    doorbell_bytes: 148,
                    token: 9,
                },
                memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
            )
        }
        .unwrap();
        let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
            .ok()
            .unwrap();
        let mut step = compiled
            .step(50 + u64::from(m) + u64::from(normalized), 0)
            .unwrap();
        assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
        assert_eq!(userd[35], 1);
        assert_eq!(gpu.poll(), Ok(None));
        unsafe { std::ptr::write_volatile(signal.get(), 91) };
        step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), Status::Complete);
        assert!(gpu.into_channel().is_ok());
        println!("actual Flash HC ingress rows{m}/normalized{normalized}: {} original kernels/one root/Step/post; CPU only",record.kernels);
        drop(submissions);
        drop(compiled);
        for fused in [false, true] {
            let next = if fused {
                Some(flash::hc::Next {
                    layer: next_layer,
                    half: next_half,
                    scales: p.buffers.scales,
                    normalized: p.buffers.normalized,
                })
            } else {
                None
            };
            let write = flash::hc::Write {
                layer: 0,
                half,
                rows: m,
                residual: p.buffers.residual,
                value: p.buffers.mixed,
                injection: p.buffers.injection,
                next,
            };
            let compiled = model
                .compile_hc_write(
                    &write,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap();
            let record = compiled.recording();
            assert_eq!(
                (record.kernels, record.roots, record.copies, record.words),
                (1, 1, 0, 23)
            );
            let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
            let mut fifo = [0u64; 4];
            let mut userd = [0u32; 36];
            let mut bell = [0u32; 37];
            let mut pending = [Pending::FREE; 3];
            let mut flights = [Flight::FREE; 3];
            let channel = unsafe {
                Channel::inherit_fenced(
                    Aliases {
                        fifo: fifo.as_mut_ptr(),
                        entries: 4,
                        userd: userd.as_mut_ptr(),
                        userd_bytes: 144,
                        doorbell: bell.as_mut_ptr(),
                        doorbell_bytes: 148,
                        token: 9,
                    },
                    memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
                )
            }
            .unwrap();
            let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
                .ok()
                .unwrap();
            let mut step = compiled.step(200 + u64::from(fused), 0).unwrap();
            assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
            assert_eq!(userd[35], 1);
            assert_eq!(gpu.poll(), Ok(None));
            unsafe { std::ptr::write_volatile(signal.get(), 91) };
            step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
            assert_eq!(step.status(), Status::Complete);
            assert!(gpu.into_channel().is_ok());
            println!("actual Flash HC write rows{m}/fused{fused}: original kernel/one root/Step/post; CPU only");
            drop(submissions);
            drop(compiled);
            let aliased = flash::hc::Write {
                value: write.residual,
                ..write
            };
            assert!(model
                .compile_hc_write(
                    &aliased,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                )
                .is_err());
        }

        for weight in weights {
            owner.retire(weight);
        }
        owner.retire(arena);
    }

    // A real selected bank binding, with the original complete GDN recipe.
    // Owner uploads, state values and completion MMIO are CPU emulation only.
    use flash::gdn::{Buffers as GdnBuffers, Gdn};
    use modelos_core::image::BankObject;
    let mut selected_slots = vec![0, model.live().slots.count - 1];
    selected_slots.sort();
    selected_slots.dedup();
    for slot in selected_slots {
        let schema = model.slot_schema(slot).unwrap();
        let banks = state_banks(&model, slot, &mut owner);
        let leases: Vec<_> = banks
            .iter()
            .map(|m| owner.memory.pin(m.object()).unwrap())
            .collect();
        let objects: Vec<_> = banks
            .iter()
            .take(schema.ranges() as usize)
            .enumerate()
            .map(|(i, m)| BankObject {
                range: i as u32,
                owner: &leases[i],
                mapping: m,
            })
            .collect();
        let assigned = model.bind_slot(slot, &objects).unwrap();
        let state_mappings: Vec<_> = banks.iter().collect();
        let binding =
            unsafe { modelos_core::image::BankBinding::after_activation(schema, &state_mappings) }
                .unwrap();
        for i in 0..schema.ranges() {
            let r = schema.range(i).unwrap();
            let expected = assigned.range(r.canonical, r.bytes).unwrap();
            let current = binding.range(r.canonical, r.bytes).unwrap();
            assert_eq!(
                (current.object(), current.address(), current.bytes()),
                (expected.object(), expected.address(), expected.bytes())
            );
        }
        let mut views = Vec::new();
        for (layer, role) in [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 27, 28, 29, 30, 31,
        ]
        .into_iter()
        .map(|role| (0, role))
        .chain((0..17).map(|role| (1, role)))
        .chain((32..37).map(|role| (1, role)))
        {
            let w = prompt.weights().tensor(layer, role).unwrap();
            let n = u64::from(w.ne1.max(1));
            let k = u64::from(w.ne0);
            let (address, bytes) = if w.kind == 30 {
                (w.data, k * n * 2)
            } else if w.kind == 0 {
                (w.data, k * n * 4)
            } else {
                let b = (0..prompt.weights().blocks())
                    .map(|i| prompt.weights().block(i).unwrap())
                    .find(|b| b.kind == w.kind)
                    .unwrap();
                (w.native, k / u64::from(b.elements) * u64::from(b.bytes) * n)
            };
            let ts = &model.image().tensors;
            assert!((0..ts.maps()).any(|i| {
                let a = ts.alias(i).unwrap();
                let b = ts.bank(a.bank).unwrap();
                address >= a.va && address - a.va < b.bytes && bytes <= b.bytes - (address - a.va)
            }));
            views.push((address & !4095, (address + bytes + 4095) & !4095));
        }
        for role in 1..=3 {
            let w = prompt.weights().global(role).unwrap();
            let bytes =
                u64::from(w.ne0) * u64::from(w.ne1.max(1)) * if w.kind == 0 { 4 } else { 2 };
            views.push((w.data & !4095, (w.data + bytes + 4095) & !4095));
        }
        let embedding = prompt.weights().global(0).unwrap();
        let block = (0..prompt.weights().blocks())
            .map(|i| prompt.weights().block(i).unwrap())
            .find(|b| b.kind == embedding.kind)
            .unwrap();
        let bytes = u64::from(embedding.ne0 / block.elements)
            * u64::from(block.bytes)
            * u64::from(embedding.ne1);
        views.push((
            embedding.native & !4095,
            (embedding.native + bytes + 4095) & !4095,
        ));
        let conv = prompt.weights().state().unwrap().ple_conv;
        views.push((
            conv & !4095,
            (conv + u64::from(g.n) * u64::from(g.hc) * 8 + 4095) & !4095,
        ));
        views.retain(|&(base, end)| {
            !banks.iter().any(|bank| {
                bank.virtual_address() <= base && end <= bank.virtual_address() + bank.bytes()
            })
        });
        views.sort();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (base, end) in views {
            if let Some(last) = spans.last_mut() {
                if base <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            spans.push((base, end));
        }
        let weights: Vec<_> = spans
            .iter()
            .map(|&(base, end)| owner.map(base, end - base))
            .collect();
        let mut counts = vec![
            1u32,
            64,
            65,
            127,
            128,
            prompt.chunk(),
            model.mtp_group_rows(),
        ];
        counts.sort();
        counts.dedup();
        let mut graph_bytes = vec![0; flash::arch::GRAPH_BYTES];
        let used = flash::arch::prompt_pass(&model, &mut graph_bytes).unwrap();
        let graph = modelos_core::model::graph::Graph::parse(&graph_bytes[..used]).unwrap();
        let layout = flash::runtime::CompositionLayout::new(
            &model,
            &graph,
            170,
            entries
                .iter()
                .map(|e| e.resources().constant0_bytes)
                .max()
                .unwrap(),
        )
        .unwrap();
        for m in counts {
            assert!(m <= prompt.chunk());
            let arena = owner.map(0xe000000000, layout.arena_bytes);
            let scratch = owner.map(0xf000000000, 64 << 20);
            let mut at = 0u64;
            let mut take = |bytes| {
                let start = (at + 255) & !255;
                at = start + bytes;
                MappedRange::new(&arena, start, bytes).unwrap()
            };
            let row = u64::from(m);
            let c = g.zv + 2 * g.hk * g.s;
            let nb = m.min(2048).div_ceil(32);
            let p = Gdn {
                layer: 0,
                rows: m,
                bank: &binding,
                buffers: GdnBuffers {
                    mixed_bf16: take(row * u64::from(g.n) * 2),
                    mixed_low: Some(take(row * u64::from(g.n) * 2)),
                    mixed_f16: take(row * u64::from(g.n) * 2),
                    qkv: take(row * u64::from(c) * 4),
                    z: take(row * u64::from(g.zv) * 4),
                    ab: take(row * u64::from(2 * g.hv) * 4),
                    gate: take(row * u64::from(g.hv) * 4),
                    beta: take(row * u64::from(g.hv) * 4),
                    convolved: take(row * u64::from(c) * 4),
                    value: take(row * u64::from(g.zv) * 4),
                    value_f16: take(row * u64::from(g.zv) * 2),
                    output: take(row * u64::from(g.n) * 4),
                    scratch: MappedRange::new(&scratch, 0, scratch.bytes()).unwrap(),
                    chunks: if m >= 128 {
                        Some(take(
                            u64::from(nb) * u64::from(g.hv) * (2 * 32 * 32 + 32) * 4,
                        ))
                    } else {
                        None
                    },
                },
            };
            let work = [Work {
                handle: Handle {
                    slot,
                    generation: 1,
                },
                request: slot + 1,
                position: 7,
                token: 7,
                count: m,
            }];
            let mut operands = vec![&arena, &scratch];
            operands.extend(weights.iter());
            operands.extend(banks.iter());
            let registry = Registry {
                entries: &entries,
                functions: &functions,
            };
            let key = Key {
                program: 30,
                segment: 0,
                bindings: u64::from(slot) + 1,
            };
            let compiled = model
                .compile_gdn(
                    &p,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| panic!("actual GDN slot{slot} rows{m}: {e:?}"));
            let record = compiled.recording();
            let count = if m <= 64 {
                15
            } else if m < 128 {
                16
            } else {
                15 + 2 * m.div_ceil(2048)
            };
            assert_eq!(
                (record.kernels, record.roots, record.copies, record.words),
                (count, 1, 0, 23)
            );
            let raw = model
                .image()
                .part(modelos_core::image::Part::State)
                .unwrap()
                .unwrap();
            let (canonical, bytes) = modelos_models::flash::state::gdn_layer(raw, 0).unwrap();
            assert_eq!(
                modelos_models::flash::state::gdn_layer(
                    raw,
                    g.layers - g.layers / g.attention_interval
                ),
                Err(modelos_core::Error::Invalid)
            );
            let state = binding.range(canonical, bytes).unwrap();
            assert!(compiled
                .descriptor_bytes()
                .windows(8)
                .any(|v| v == state.address().to_le_bytes()));
            if slot != 0 {
                assert_ne!(state.address(), canonical);
                assert!(!compiled
                    .descriptor_bytes()
                    .windows(8)
                    .any(|v| v == canonical.to_le_bytes()));
            }
            assert_eq!(owner.memory.free(state.object()), Err(memory::Error::Busy));
            let mut retained = operands.clone();
            retained.extend(code.iter());
            retained.extend([&frame, &local_map]);
            let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
            let mut fifo = [0u64; 4];
            let mut userd = [0u32; 36];
            let mut bell = [0u32; 37];
            let mut pending = [Pending::FREE; 3];
            let mut flights = [Flight::FREE; 3];
            let channel = unsafe {
                Channel::inherit_fenced(
                    Aliases {
                        fifo: fifo.as_mut_ptr(),
                        entries: 4,
                        userd: userd.as_mut_ptr(),
                        userd_bytes: 144,
                        doorbell: bell.as_mut_ptr(),
                        doorbell_bytes: 148,
                        token: 9,
                    },
                    memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
                )
            }
            .unwrap();
            let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
                .ok()
                .unwrap();
            let mut step = compiled
                .step(400 + u64::from(m) + u64::from(slot), 0)
                .unwrap();
            assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
            assert_eq!(userd[35], 1);
            step.cancel();
            assert_eq!(step.status(), Status::Draining);
            assert_eq!(gpu.poll(), Ok(None));
            unsafe { std::ptr::write_volatile(signal.get(), 91) };
            step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
            assert_eq!(step.status(), Status::Cancelled);
            assert!(gpu.into_channel().is_ok());
            println!("actual Flash GDN slot{slot} rows{m}: {} original kernels/one root/21PBwords/Step/post; selected state/drain CPU only",record.kernels);
            drop(submissions);
            drop(compiled);
            // Complete original GDN attention half, no intermediate Program,
            // separate ticket or host post. Views must match actual producers.
            let d = u64::from(g.n) * u64::from(g.hc);
            let residual = take(row * d * 4);
            let scales = take(row * u64::from(g.hc) * 4);
            let normalized = take(row * d * 2);
            let injection = take(row * 8 * 4);
            let read = HcRead {
                layer: 0,
                half: Half::Attention,
                rows: m,
                normalized: false,
                buffers: HcBuffers {
                    residual,
                    scales,
                    normalized,
                    low_rank: take(row * u64::from(g.lr) * 4),
                    low_rank_bf16: take(row * u64::from(g.lr) * 2),
                    gated: if m < 33 {
                        Some(take(row * d * 4))
                    } else {
                        None
                    },
                    mixed: take(row * u64::from(g.n) * 4),
                    mixed_bf16: p.buffers.mixed_bf16,
                    mixed_f16: p.buffers.mixed_f16,
                    mixed_low: p.buffers.mixed_low.unwrap(),
                    injection,
                },
            };
            let write = flash::hc::Write {
                layer: 0,
                half: Half::Attention,
                rows: m,
                residual,
                value: p.buffers.output,
                injection,
                next: Some(flash::hc::Next {
                    layer: 0,
                    half: Half::Ffn,
                    scales,
                    normalized,
                }),
            };
            let mut half = flash::gdn::GdnHalf {
                read,
                gdn: p,
                write,
            };
            let compiled = model
                .compile_gdn_half(
                    &half,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| panic!("actual GDN half slot{slot} rows{m}: {e:?}"));
            let total = count + if m < 33 { 6 } else { 5 } + 1;
            assert_eq!(
                (
                    compiled.recording().kernels,
                    compiled.recording().roots,
                    compiled.recording().words
                ),
                (total, 1, 23)
            );
            drain_program(&compiled, &retained, &signal);
            println!("actual Flash complete GDN half slot{slot} rows{m}: {total} original kernels/one root/Step/post; CPU only");
            drop(compiled);
            // The same half through the OS's one composer, from Flash's
            // architecture graph (docs/todo.md item 4).
            {
                use modelos_core::model::graph::{Graph, Places, MAX_BUFFERS};
                struct Nowhere;
                impl Places for Nowhere {
                    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                        Err(modelos_core::Error::Invalid)
                    }
                    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                        Err(modelos_core::Error::Invalid)
                    }
                    fn live(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                        Err(modelos_core::Error::Invalid)
                    }
                }
                let mut bytes = vec![0u8; flash::arch::GRAPH_BYTES];
                let used = flash::arch::prompt_pass(&model, &mut bytes).unwrap();
                let graph = Graph::parse(&bytes[..used]).unwrap();
                let mut offsets = [0u64; MAX_BUFFERS];
                let need = graph.layout(m, &mut offsets).unwrap();
                // Reusing this VA at successively wider shapes must not
                // leave a small tail table inside the next large-page body.
                let composed_arena = owner.map(0xe800000000, need.next_multiple_of(2 << 20));
                // Routed output has CPU and GPU writers. Slots are prepared
                // by the owner after the route fence. Both are explicit LIVE
                // operands in coherent RAM, outside the graph's VRAM arena.
                let pairs = u64::from(m) * u64::from(g.top_k);
                let readback_map = owner.map_in(Tier::Ram, 0xf300000000, pairs * 4);
                struct RoutePlaces<'a>(MappedRange<'a>);
                impl Places for RoutePlaces<'_> {
                    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                        Err(modelos_core::Error::Invalid)
                    }
                    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                        Err(modelos_core::Error::Invalid)
                    }
                    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                        if role == flash::vocabulary::ROUTE_READBACK {
                            Ok((self.0.address(), self.0.bytes()))
                        } else {
                            Err(modelos_core::Error::Invalid)
                        }
                    }
                }
                let route_places =
                    RoutePlaces(MappedRange::new(&readback_map, 0, pairs * 4).unwrap());

                let routed_map = owner.map_in(Tier::Ram, 0xf200000000, pairs * u64::from(g.n) * 4);
                let slots_map = owner.map_in(Tier::Ram, 0xf100000000, pairs * 4);
                let coherent_routed =
                    MappedRange::new(&routed_map, 0, pairs * u64::from(g.n) * 4).unwrap();
                let coherent_slots = MappedRange::new(&slots_map, 0, pairs * 4).unwrap();
                {
                    let mut composed_operands = operands.clone();
                    composed_operands.extend([
                        &composed_arena,
                        &routed_map,
                        &slots_map,
                        &readback_map,
                    ]);
                    {
                        use flash::arch::buffer as B;
                        use flash::prelude::{Embedding, Ple, PleBuffers};
                        struct PreludePlaces<'a>(MappedRange<'a>);
                        impl Places for PreludePlaces<'_> {
                            fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                                Err(modelos_core::Error::Invalid)
                            }
                            fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                                Err(modelos_core::Error::Invalid)
                            }
                            fn live(
                                &self,
                                layer: u32,
                                role: u32,
                            ) -> modelos_core::Result<(u64, u64)> {
                                if layer == 1 && role == flash::vocabulary::PLE_INPUT {
                                    Ok((self.0.address(), self.0.bytes()))
                                } else {
                                    Err(modelos_core::Error::Invalid)
                                }
                            }
                        }
                        let at = |i: u32| {
                            MappedRange::new(
                                &composed_arena,
                                offsets[i as usize],
                                graph.buffer_bytes(i, m).unwrap(),
                            )
                            .unwrap()
                        };
                        let input = owner.map(0xeb00000000, row * u64::from(g.n) * 4);
                        let places = PreludePlaces(
                            MappedRange::new(&input, 0, row * u64::from(g.n) * 4).unwrap(),
                        );
                        let tokens: Vec<_> = (0..m)
                            .map(|i| (work[0].token + i) % model.image().description().vocab)
                            .collect();
                        let embedding = Embedding {
                            tokens: &tokens,
                            embeddings: at(B::EMBEDDINGS),
                            residual: at(B::RESIDUAL),
                        };
                        let ple = Ple {
                            rows: m,
                            bank: &binding,
                            input: places.0,
                            residual: at(B::RESIDUAL),
                            buffers: PleBuffers {
                                bf16: at(B::MIXED_BF16),
                                low: Some(at(B::MIXED_LOW)),
                                key: at(B::PLE_KEY),
                                query: at(B::PLE_QUERY),
                                value: at(B::MIXED),
                                gate: at(B::SCALES),
                                gated: at(B::GATED),
                            },
                        };
                        let mut prelude_operands = composed_operands.clone();
                        prelude_operands.push(&input);
                        let p = model
                            .compile_embedding(
                                &embedding,
                                registry,
                                staging(&frame, &mut stage, &mut push, &signal, local),
                                key,
                                &work,
                                &prelude_operands,
                            )
                            .unwrap_or_else(|e| panic!("embedding slot{slot} rows{m}: {e:?}"));
                        let expected: Vec<_> = active_arguments(&model, &p, &frame, &entries)
                            .into_iter()
                            .map(|(kernel, args)| (kernel, args.to_vec()))
                            .collect();
                        assert_eq!(p.recording().kernels, m + 1);
                        drop(p);
                        let p = model
                            .compile_ple(
                                &ple,
                                registry,
                                staging(&frame, &mut stage, &mut push, &signal, local),
                                key,
                                &work,
                                &prelude_operands,
                            )
                            .unwrap_or_else(|e| panic!("PLE slot{slot} rows{m}: {e:?}"));
                        let ple_expected: Vec<_> = active_arguments(&model, &p, &frame, &entries)
                            .into_iter()
                            .map(|(kernel, args)| (kernel, args.to_vec()))
                            .collect();
                        drop(p);
                        let p = model
                            .compile_graph(
                                &graph,
                                0..1,
                                1 << flash::arch::segment::PRELUDE,
                                m,
                                composed_arena.virtual_address(),
                                &places,
                                &[],
                                &tokens,
                                &binding,
                                None,
                                registry,
                                staging(&frame, &mut stage, &mut push, &signal, local),
                                key,
                                &work,
                                &prelude_operands,
                            )
                            .unwrap_or_else(|e| {
                                panic!("composed prelude slot{slot} rows{m}: {e:?}")
                            });
                        let actual: Vec<_> = active_arguments(&model, &p, &frame, &entries)
                            .into_iter()
                            .map(|(kernel, args)| (kernel, args.to_vec()))
                            .collect();
                        assert_eq!(actual, expected, "only embedding precedes layer 0");
                        assert_eq!(p.recording().roots, 1);
                        let mut retained = prelude_operands.clone();
                        retained.extend(code.iter());
                        retained.extend([&frame, &local_map]);
                        drain_program(&p, &retained, &signal);
                        println!("composed Flash prelude slot{slot} rows{m}: embedding precedes layer 0; CPU only");
                        drop(p);
                        // The original embedding builder refuses an omitted row;
                        // the graph must forward the exact same token slice.
                        assert!(model
                            .compile_graph(
                                &graph,
                                0..1,
                                1 << flash::arch::segment::PRELUDE,
                                m,
                                composed_arena.virtual_address(),
                                &places,
                                &[],
                                &tokens[..tokens.len() - 1],
                                &binding,
                                None,
                                registry,
                                staging(&frame, &mut stage, &mut push, &signal, local),
                                key,
                                &work,
                                &prelude_operands
                            )
                            .is_err());
                        // Prefill::run_impl applies PLE after layer 0's
                        // write and before layer 1's fresh attention norm.
                        let p = model
                            .compile_graph(
                                &graph,
                                1..2,
                                1 << flash::arch::segment::ATTENTION,
                                m,
                                composed_arena.virtual_address(),
                                &places,
                                &[],
                                &[],
                                &binding,
                                None,
                                registry,
                                staging(&frame, &mut stage, &mut push, &signal, local),
                                key,
                                &work,
                                &prelude_operands,
                            )
                            .unwrap();
                        let actual = active_arguments(&model, &p, &frame, &entries);
                        let prefix: Vec<_> = actual[..ple_expected.len()]
                            .iter()
                            .map(|(kernel, args)| (*kernel, args.to_vec()))
                            .collect();
                        assert_eq!(
                            prefix, ple_expected,
                            "PLE starts layer 1's attention segment"
                        );
                        let (index, args) = &actual[ple_expected.len()];
                        assert_eq!(*index, 1, "normalize after PLE changes the residual");
                        assert_eq!(
                            u64::from_le_bytes(args[8..16].try_into().unwrap()),
                            prompt.weights().tensor(1, 0).unwrap().data
                        );
                        drain_program(&p, &retained, &signal);
                        drop(p);
                        owner.retire(input);
                    }
                    let composed = model
                        .compile_graph(
                            &graph,
                            0..1,
                            1 << flash::arch::segment::ATTENTION,
                            m,
                            composed_arena.virtual_address(),
                            &Nowhere,
                            &[],
                            &[],
                            &binding,
                            None,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| panic!("composed GDN half slot{slot} rows{m}: {e:?}"));
                    assert_eq!(
                        (
                            composed.recording().kernels,
                            composed.recording().roots,
                            composed.recording().words
                        ),
                        (total, 1, 23),
                        "the graph composes the same launches as the GDN half"
                    );
                    if slot == 0 && m == 2949 {
                        compare_original_prompt_attention(
                            &model, &composed, &frame, &entries, "gdn",
                        );
                    }
                    println!("composed Flash GDN half slot{slot} rows{m}: {total} kernels from the architecture graph");
                    // The feed-forward read and the router: the segment whose
                    // result the host reads before the Experts' segment.
                    let routed = model
                        .compile_graph(
                            &graph,
                            0..1,
                            1 << flash::arch::segment::ROUTE,
                            m,
                            composed_arena.virtual_address(),
                            &route_places,
                            &[],
                            &[],
                            &binding,
                            None,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| panic!("composed route slot{slot} rows{m}: {e:?}"));
                    if slot == 0 && m == 2949 {
                        compare_original_prompt_attention(&model, &routed, &frame, &entries, "ffn");
                    }
                    let routed_kernels = routed.recording().kernels;
                    assert_eq!(
                        active_arguments(&model, &routed, &frame, &entries).len(),
                        routed_kernels as usize
                    );
                    assert_eq!(routed.recording().copies, 1);
                    let words = routed.push_words();
                    let at = words.len() - 8 - 23;
                    let release = (u64::from(words[at + 12]) << 32) | u64::from(words[at + 13]);
                    let value = words[at + 14];
                    let copy = gpu::dma::DmaCopy {
                        source: composed_arena.virtual_address()
                            + offsets[flash::arch::buffer::ROUTE_IDS as usize],
                        destination: route_places.0.address(),
                        bytes: (pairs * 4) as u32,
                        release,
                        value,
                    }
                    .build()
                    .unwrap();
                    assert_eq!(&words[at..at + 17], &copy);
                    assert_eq!(
                        &words[at + 17..at + 23],
                        &gpu::launch::acquire_pushbuffer(release, value).unwrap()
                    );
                    assert_eq!(
                        &words[at + 23..],
                        &gpu::dma::semaphore(routed.release(), 91, false).unwrap()
                    );
                    let mut route_retained = retained.clone();
                    route_retained.extend([
                        &composed_arena,
                        &readback_map,
                        &routed_map,
                        &slots_map,
                    ]);
                    drain_program(&routed, &route_retained, &signal);
                    drop(routed);
                    let at = |i: u32| {
                        MappedRange::new(
                            &composed_arena,
                            offsets[i as usize],
                            graph.buffer_bytes(i, m).unwrap(),
                        )
                        .unwrap()
                    };
                    use flash::arch::buffer as B;
                    let read = HcRead {
                        layer: 0,
                        half: Half::Ffn,
                        rows: m,
                        normalized: true,
                        buffers: HcBuffers {
                            residual: at(B::RESIDUAL),
                            scales: at(B::SCALES),
                            normalized: at(B::NORMALIZED),
                            low_rank: at(B::LOW_RANK),
                            low_rank_bf16: at(B::LOW_RANK_BF16),
                            gated: Some(at(B::GATED)),
                            mixed: at(B::MIXED),
                            mixed_bf16: at(B::MIXED_BF16),
                            mixed_f16: at(B::MIXED_F16),
                            mixed_low: at(B::MIXED_LOW),
                            injection: at(B::INJECTION),
                        },
                    };
                    let read_kernels = model
                        .compile_hc_read(
                            &read,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| panic!("FFN read slot{slot} rows{m}: {e:?}"))
                        .recording()
                        .kernels;
                    let projection = flash::linear::Projection {
                        weight: flash::linear::WeightId::Layer { layer: 0, role: 27 },
                        rows: m,
                        input_stride: g.n,
                        output_stride: g.experts,
                        input: flash::linear::Input::Bf16 {
                            high: at(B::MIXED_BF16),
                            low: Some(at(B::MIXED_LOW)),
                        },
                        output: at(B::LOGITS),
                    };
                    let projection_kernels = model
                        .compile_projection(
                            &projection,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| panic!("router projection slot{slot} rows{m}: {e:?}"))
                        .recording()
                        .kernels;
                    assert_eq!(
                        routed_kernels,
                        read_kernels + projection_kernels + 1,
                        "the graph composes the feed-forward read, the router's projection and its top-k"
                    );
                    println!("composed Flash route slot{slot} rows{m}: {routed_kernels} kernels = FFN read {read_kernels} + projection {projection_kernels} + top-k");
                    // Strata's output mixer belongs to the decode head. It is
                    // a separately selected graph segment; the prompt/MTP's
                    // raw multi-stream residual is never replaced by MIXED.
                    {
                        let output = flash::hc::Output {
                            rows: m,
                            buffers: read.buffers,
                        };
                        let p = model
                            .compile_hc_output(
                                &output,
                                registry,
                                staging(&frame, &mut stage, &mut push, &signal, local),
                                key,
                                &work,
                                &composed_operands,
                            )
                            .unwrap_or_else(|e| panic!("output HC slot{slot} rows{m}: {e:?}"));
                        let expected: Vec<_> = active_arguments(&model, &p, &frame, &entries)
                            .into_iter()
                            .map(|(kernel, args)| (kernel, args.to_vec()))
                            .collect();
                        assert_eq!(
                            expected.len(),
                            if m < 33 { 5 } else { 4 },
                            "no injection projection"
                        );
                        assert_eq!(expected[0].0, 1, "unfused output norm");
                        assert_eq!(
                            u64::from_le_bytes(expected[0].1[8..16].try_into().unwrap()),
                            prompt.weights().global(1).unwrap().data,
                            "global output norm, not a layer norm"
                        );
                        drop(p);
                        let last = g.layers - 1;
                        let p = model
                            .compile_graph(
                                &graph,
                                last..last + 1,
                                1 << flash::arch::segment::HEAD,
                                m,
                                composed_arena.virtual_address(),
                                &Nowhere,
                                &[],
                                &[],
                                &binding,
                                None,
                                registry,
                                staging(&frame, &mut stage, &mut push, &signal, local),
                                key,
                                &work,
                                &composed_operands,
                            )
                            .unwrap_or_else(|e| {
                                panic!("composed output HC slot{slot} rows{m}: {e:?}")
                            });
                        let actual: Vec<_> = active_arguments(&model, &p, &frame, &entries)
                            .into_iter()
                            .map(|(kernel, args)| (kernel, args.to_vec()))
                            .collect();
                        assert_eq!(actual, expected, "output HC kernels and arguments");
                        let mut retained = composed_operands.clone();
                        retained.extend(code.iter());
                        retained.extend([&frame, &local_map]);
                        drain_program(&p, &retained, &signal);
                        println!("composed Flash output HC slot{slot} rows{m}: identical global mixer, no injection, separate HEAD segment; CPU only");
                    }
                    // Draft prompt: the recorded production kernels over
                    // declared Rin_ and prepared next-token records. Current
                    // v5/v6 Images supply the original protocol16 view; legacy
                    // v4 fixtures use an explicit emulated view.
                    if (slot == 0 || model.draft_appends().unwrap().next().is_some())
                        && model.mtp_group_rows() != 0
                        && m % model.mtp_group_rows() == 0
                    {
                        use flash::vocabulary::{MtpPrompt, MTP_INPUT, MTP_RECORDS};
                        struct DraftPlaces<'a> {
                            input: MappedRange<'a>,
                            records: MappedRange<'a>,
                        }
                        impl Places for DraftPlaces<'_> {
                            fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                                Err(modelos_core::Error::Invalid)
                            }
                            fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                                Err(modelos_core::Error::Invalid)
                            }
                            fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                                let r = match role {
                                    MTP_INPUT => self.input,
                                    MTP_RECORDS => self.records,
                                    _ => return Err(modelos_core::Error::Invalid),
                                };
                                Ok((r.address(), r.bytes()))
                            }
                        }
                        let d = model.live().draft;
                        let graphs = model.image().graphs;
                        let one = (0..graphs.count())
                            .find(|&i| {
                                let t = graphs.get(i).unwrap();
                                t.kind() == modelos_core::image::TEMPLATE_DRAFT_PROMPT
                                    && t.rows() == model.mtp_group_rows()
                            })
                            .expect("the fixture's declared draft group");
                        let template = graphs.get(one).unwrap();
                        let mut source = Vec::new();
                        let mut sites = Vec::new();
                        let mut groups = 0;
                        // List captured widths largest first and cover the
                        // rows without padding. Exercise the shapes this
                        // reference Image actually records.
                        let mut shapes: Vec<_> = (0..graphs.count())
                            .map(|i| (i, graphs.get(i).unwrap()))
                            .filter(|(_, t)| {
                                t.kind() == modelos_core::image::TEMPLATE_DRAFT_PROMPT
                                    && t.rows() <= d.max_rows
                            })
                            .collect();
                        shapes.sort_by_key(|(_, t)| std::cmp::Reverse(t.rows()));
                        let mut remaining = m;
                        for (index, t) in shapes {
                            while remaining >= t.rows() {
                                for rank in 0..t.qmds() {
                                    let q = (0..t.qmds())
                                        .find(|&q| t.rank(q).unwrap() == rank)
                                        .unwrap();
                                    let w = t.qmd(q).unwrap().words;
                                    if w[39] != 0 && w[40] & 0xffff != 0 && w[41] & 0xffff != 0 {
                                        source.push(w);
                                        sites.push(
                                            model
                                                .draft_appends()
                                                .unwrap()
                                                .map(Result::unwrap)
                                                .find(|s| s.template == index && s.qmd == q),
                                        );
                                    }
                                }
                                remaining -= t.rows();
                                groups += 1;
                            }
                        }
                        assert_eq!(remaining, 0);
                        let residual_bytes = row * u64::from(g.n) * u64::from(g.hc) * 4;
                        let record_words = m as usize * (d.heads as usize + 5);
                        let records_map =
                            owner.map_in(Tier::Ram, 0xec00000000, record_words as u64 * 4);
                        let input = model.draft_input().unwrap().unwrap_or(flash::Role {
                            va: 0xed00000000,
                            bytes: u64::from(d.max_rows) * u64::from(g.n) * u64::from(g.hc) * 4,
                        });
                        let input_base = input.va & !4095;
                        // Captured front scratch/Rin_ remain canonical. Only
                        // the independent persistent draft cache is projected.
                        let canonical = model.slot_schema(0).unwrap();
                        let canonical_maps: Vec<_> = if slot == 0 {
                            Vec::new()
                        } else {
                            (0..canonical.ranges())
                                .map(|i| {
                                    let r = canonical.range(i).unwrap();
                                    owner.map(r.selected, r.bytes)
                                })
                                .collect()
                        };
                        let mut draft_operands = composed_operands.clone();
                        draft_operands.extend(canonical_maps.iter());
                        let retained_input = draft_operands.iter().find_map(|&mapping| {
                            let offset = input.va.checked_sub(mapping.virtual_address())?;
                            MappedRange::new(mapping, offset, input.bytes).ok()
                        });
                        let input_map = if retained_input.is_some() {
                            None
                        } else {
                            Some(owner.map(input_base, input.va - input_base + input.bytes))
                        };
                        let port_start = d.ports[..3].iter().map(|p| p.va).min().unwrap() & !4095;
                        let port_end = d.ports[..3].iter().map(|p| p.va + p.bytes).max().unwrap();
                        let ports = owner.map_in(Tier::Ram, port_start, port_end - port_start);
                        let bound =
                            (u64::from(m) * u64::from(template.qmds()) * 640 + 4095) & !4095;
                        let push_bytes = ((u64::from(m) * 128 + 128) * 4 + 4095) & !4095;
                        let frame_mtp =
                            owner.map_in(Tier::Ram, 0x4200000000, bound + push_bytes + 4096);
                        let mut stage_mtp = vec![0; bound as usize];
                        let mut push_mtp = vec![0; m as usize * 128 + 128];
                        let tokens: Vec<_> = (0..m).map(|i| 17 + i).collect();
                        let mut words = vec![0i32; record_words];
                        flash::vocabulary::write_mtp_records(
                            &mut words,
                            &tokens,
                            work[0].position,
                            d.heads,
                        )
                        .unwrap();
                        assert_eq!(
                            &words[..m as usize],
                            tokens.iter().map(|&t| t as i32).collect::<Vec<_>>()
                        );
                        for i in 0..m as usize {
                            let cell = work[0].position as i32 + i as i32;
                            assert_eq!(
                                &words[m as usize + i * 4..m as usize + (i + 1) * 4],
                                &[cell, cell + 1, (cell + 1) / 4, cell + 1]
                            );
                            assert!(words[m as usize * 5 + i * d.heads as usize
                                ..m as usize * 5 + (i + 1) * d.heads as usize]
                                .iter()
                                .all(|&p| p == cell));
                        }
                        // Upload and payload values are emulated, as elsewhere
                        // in this fixture. Actual kernel execution is not run.
                        let places = DraftPlaces {
                            input: retained_input.unwrap_or_else(|| {
                                MappedRange::new(
                                    input_map.as_ref().unwrap(),
                                    input.va - input_base,
                                    input.bytes,
                                )
                                .unwrap()
                            }),
                            records: MappedRange::new(&records_map, 0, record_words as u64 * 4)
                                .unwrap(),
                        };
                        let p = MtpPrompt {
                            rows: m,
                            bank: &binding,
                            residual: at(B::RESIDUAL),
                            input: places.input,
                            records: places.records,
                            first: 0,
                            end: m,
                            first_needed: 0,
                        };
                        assert_eq!(p.residual.bytes(), residual_bytes);
                        let mut operands = draft_operands;
                        operands.extend([&records_map, &ports]);
                        operands.extend(input_map.iter());
                        // Retain the original captured code and CB0 mappings
                        // as well as the newly relocated prompt-module entries.
                        // Upload contents remain CPU emulation in this fixture.
                        let mut views = Vec::new();
                        for i in 0..model.image().program_aliases() {
                            let alias = model.image().alias(i).unwrap();
                            let bank = model.image().bank(alias.bank).unwrap();
                            views.push((alias.va, alias.va + bank.bytes));
                        }
                        for w in &source {
                            let cb0 = (u64::from(w[42]) | (u64::from(w[43] & 0x7ffff) << 32)) << 6;
                            let bytes = u64::from(w[43] >> 19) << 4;
                            views.push((cb0 & !4095, (cb0 + bytes + 4095) & !4095));
                        }
                        views.sort();
                        let mut spans: Vec<(u64, u64)> = Vec::new();
                        for (base, end) in views {
                            if operands.iter().any(|m| {
                                base >= m.virtual_address()
                                    && end <= m.virtual_address() + m.bytes()
                            }) {
                                continue;
                            }
                            if let Some(last) = spans.last_mut() {
                                if base <= last.1 {
                                    last.1 = last.1.max(end);
                                    continue;
                                }
                            }
                            spans.push((base, end));
                        }
                        let captured_maps: Vec<_> = spans
                            .iter()
                            .map(|&(base, end)| owner.map(base, end - base))
                            .collect();
                        operands.extend(captured_maps.iter());
                        for w in &source {
                            let pc = (u64::from(w[32]) << 4) | (u64::from(w[33] & 0x1fffff) << 36);
                            assert!(
                                operands.iter().any(|m| pc >= m.virtual_address()
                                    && pc < m.virtual_address() + m.bytes()),
                                "captured program {pc:#x} is retained"
                            );
                        }
                        // For a one-row group, the exact reference is the
                        // existing captured-template recorder with four copies.
                        let reference = if m == 1 && slot == 0 {
                            let copies = [
                                (p.records.address(), d.ports[0].va, 4),
                                (p.records.address() + 4, d.ports[1].va, 16),
                                (
                                    p.records.address() + 20,
                                    d.ports[2].va,
                                    u64::from(d.heads) * 4,
                                ),
                                (p.residual.address(), p.input.address(), residual_bytes),
                            ];
                            let t = model
                                .compile_template(
                                    one,
                                    registry,
                                    staging_layout(
                                        &frame_mtp,
                                        &mut stage_mtp,
                                        &mut push_mtp,
                                        &signal,
                                        local,
                                        bound,
                                        push_bytes,
                                    ),
                                    key,
                                    &work,
                                    &operands,
                                    &copies,
                                    None,
                                    None,
                                    None,
                                    None,
                                    0,
                                    false,
                                )
                                .unwrap();
                            Some((
                                t.push_words().to_vec(),
                                t.descriptor_bytes().to_vec(),
                                t.recording(),
                            ))
                        } else {
                            None
                        };
                        let t = model
                            .compile_mtp_prompt(
                                &p,
                                registry,
                                staging_layout(
                                    &frame_mtp,
                                    &mut stage_mtp,
                                    &mut push_mtp,
                                    &signal,
                                    local,
                                    bound,
                                    push_bytes,
                                ),
                                key,
                                &work,
                                &operands,
                            )
                            .unwrap_or_else(|e| panic!("MTP prompt rows{m}: {e:?}"));
                        let expected = (
                            t.push_words().to_vec(),
                            t.descriptor_bytes().to_vec(),
                            t.recording(),
                        );
                        if let Some(reference) = reference {
                            assert_eq!(
                                expected, reference,
                                "one-row draft prompt matches compile_template"
                            );
                        }
                        drop(t);
                        let last = g.layers - 1;
                        let t = model
                            .compile_graph(
                                &graph,
                                last..last + 1,
                                1 << flash::arch::segment::MTP,
                                m,
                                composed_arena.virtual_address(),
                                &places,
                                &[],
                                &[],
                                &binding,
                                None,
                                registry,
                                staging_layout(
                                    &frame_mtp,
                                    &mut stage_mtp,
                                    &mut push_mtp,
                                    &signal,
                                    local,
                                    bound,
                                    push_bytes,
                                ),
                                key,
                                &work,
                                &operands,
                            )
                            .unwrap_or_else(|e| panic!("composed MTP prompt rows{m}: {e:?}"));
                        assert_eq!(
                            (t.push_words(), t.descriptor_bytes(), t.recording()),
                            (&expected.0[..], &expected.1[..], expected.2),
                            "MTP graph and builder match exactly"
                        );
                        assert_eq!(
                            (
                                t.recording().kernels,
                                t.recording().roots,
                                t.recording().copies
                            ),
                            (source.len() as u32, groups, groups * 4)
                        );
                        let active = active_qmds(&t, &frame_mtp);
                        for (i, ((w, site), qmd)) in
                            source.iter().zip(&sites).zip(active).enumerate()
                        {
                            for word in (32..42).chain(44..62) {
                                assert_eq!(qmd[word], w[word], "captured launch {i} field {word}");
                            }
                            if let Some(site) = site.as_ref().filter(|_| slot != 0) {
                                let address = (u64::from(qmd[42])
                                    | (u64::from(qmd[43] & 0x7ffff) << 32))
                                    << 6;
                                let at = (address - frame_mtp.virtual_address()) as usize;
                                let bytes = &t.descriptor_bytes()[at..at + site.constants.len()];
                                let mut expected = site.constants.to_vec();
                                let raw = model
                                    .image()
                                    .part(modelos_core::image::Part::State)
                                    .unwrap()
                                    .unwrap();
                                let pool = flash::state::draft_pool(raw).unwrap();
                                for (j, canonical) in [
                                    pool.key,
                                    pool.value,
                                    pool.key_scale,
                                    pool.value_scale,
                                    pool.page_table_va,
                                ]
                                .into_iter()
                                .enumerate()
                                {
                                    let value = schema.address(canonical, 1).unwrap();
                                    assert_ne!(value, canonical, "selected persistent cache moves");
                                    let offset = site.parameters as usize + j * 8;
                                    expected[offset..offset + 8]
                                        .copy_from_slice(&value.to_le_bytes());
                                }
                                assert_eq!(
                                    bytes, expected,
                                    "only five declared pointer fields change"
                                );
                                assert_eq!(qmd[43] >> 19, w[43] >> 19);
                            } else {
                                assert_eq!(
                                    (qmd[42], qmd[43]),
                                    (w[42], w[43]),
                                    "other CB0 remains captured"
                                );
                            }
                        }
                        let mut retained = operands.clone();
                        retained.extend(code.iter());
                        retained.extend([&frame_mtp, &local_map]);
                        drain_program(&t, &retained, &signal);
                        println!("composed Flash MTP slot{slot} rows{m}: original captured kernels, five declared cache pointers projected, raw residual/records, same Program/Step; canonical Rin/front scratch retained; GPU values emulated");
                        drop(t);
                        drop(retained);
                        drop(operands);
                        for mapping in captured_maps
                            .into_iter()
                            .chain(input_map)
                            .chain(canonical_maps)
                            .chain([records_map, ports, frame_mtp])
                        {
                            owner.retire(mapping);
                        }
                    }
                    // The independent shared Expert and fixed EXPERTS tail,
                    // with exactly the same buffers as the individual builders.
                    let shared = flash::expert::Shared {
                        layer: 0,
                        rows: m,
                        input: at(B::MIXED),
                        input_f16: at(B::MIXED_F16),
                        gate: at(B::SHARED_GATE),
                        up: at(B::SHARED_UP),
                        hidden_f16: at(B::SHARED_HIDDEN),
                        output: at(B::SHARED_OUTPUT),
                        scalar: at(B::SHARED_SCALAR),
                        scratch: at(B::SCRATCH),
                    };
                    let combine = flash::expert::Combine {
                        layer: 0,
                        rows: m,
                        routed: coherent_routed,
                        slots: coherent_slots,
                        weights: at(B::ROUTE_WEIGHTS),
                        shared: at(B::SHARED_OUTPUT),
                        scalar: at(B::SHARED_SCALAR),
                        residual: at(B::RESIDUAL),
                        injection: at(B::INJECTION),
                        intermediate: Some(at(B::OUTPUT)),
                        next: None,
                    };
                    let compiled = model
                        .compile_shared_expert(
                            &shared,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| panic!("shared Expert slot{slot} rows{m}: {e:?}"));
                    let mut expected: Vec<_> =
                        active_arguments(&model, &compiled, &frame, &entries)
                            .into_iter()
                            .map(|(kernel, args)| (kernel, args.to_vec()))
                            .collect();
                    let shared_kernels = compiled.recording().kernels;
                    drop(compiled);
                    let compiled = model
                        .compile_expert_combine(
                            &combine,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| panic!("Expert combine slot{slot} rows{m}: {e:?}"));
                    expected.extend(
                        active_arguments(&model, &compiled, &frame, &entries)
                            .into_iter()
                            .map(|(kernel, args)| (kernel, args.to_vec())),
                    );
                    let combine_kernels = compiled.recording().kernels;
                    drop(compiled);
                    let empty_plans = [flash::vocabulary::GroupPlan {
                        join: None,
                        layer: 0,
                        table: coherent_slots,
                        routed: coherent_routed,
                        slots: coherent_slots,
                        ops: &[],
                        exchange: None,
                    }];
                    let compiled = model
                        .compile_graph(
                            &graph,
                            0..1,
                            (1 << flash::arch::segment::SHARED)
                                | ((1 << flash::arch::segment::EXPERTS)
                                    | (1 << flash::arch::segment::GROUPS)),
                            m,
                            composed_arena.virtual_address(),
                            &Nowhere,
                            &empty_plans,
                            &[],
                            &binding,
                            None,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| panic!("composed Experts slot{slot} rows{m}: {e:?}"));
                    let actual: Vec<_> = active_arguments(&model, &compiled, &frame, &entries)
                        .into_iter()
                        .map(|(kernel, args)| (kernel, args.to_vec()))
                        .collect();
                    assert_eq!(
                        actual, expected,
                        "composed shared/combine kernels and every argument"
                    );
                    if slot == 0 && m == 2949 {
                        compare_original_prompt_attention(
                            &model, &compiled, &frame, &entries, "ffn",
                        );
                    }
                    assert_eq!(
                        (compiled.recording().kernels, compiled.recording().roots),
                        (shared_kernels + combine_kernels, 1)
                    );
                    let mut composed_retained = retained.clone();
                    composed_retained.extend([
                        &composed_arena,
                        &routed_map,
                        &slots_map,
                        &readback_map,
                    ]);
                    drain_program(&compiled, &composed_retained, &signal);
                    println!("composed Flash Experts slot{slot} rows{m}: shared {shared_kernels} + combine {combine_kernels}; identical kernels and arguments, one root/Step/post; CPU only");
                    drop(compiled);
                    let last = g.layers - 1;
                    let final_combine = flash::expert::Combine {
                        layer: last,
                        intermediate: Some(at(B::OUTPUT)),
                        next: None,
                        ..combine
                    };
                    let compiled = model
                        .compile_expert_combine(
                            &final_combine,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| {
                            panic!("last Expert combine slot{slot} rows{m}: {e:?}")
                        });
                    let expected: Vec<_> = active_arguments(&model, &compiled, &frame, &entries)
                        .into_iter()
                        .map(|(kernel, args)| (kernel, args.to_vec()))
                        .collect();
                    assert_eq!(expected.len(), 2, "last layer's sum then hc_write");
                    drop(compiled);
                    let final_plans = [flash::vocabulary::GroupPlan {
                        join: None,
                        layer: last,
                        table: coherent_slots,
                        routed: coherent_routed,
                        slots: coherent_slots,
                        ops: &[],
                        exchange: None,
                    }];
                    let compiled = model
                        .compile_graph(
                            &graph,
                            last..last + 1,
                            (1 << flash::arch::segment::EXPERTS)
                                | (1 << flash::arch::segment::GROUPS),
                            m,
                            composed_arena.virtual_address(),
                            &Nowhere,
                            &final_plans,
                            &[],
                            &binding,
                            None,
                            registry,
                            staging(&frame, &mut stage, &mut push, &signal, local),
                            key,
                            &work,
                            &composed_operands,
                        )
                        .unwrap_or_else(|e| {
                            panic!("composed last Experts slot{slot} rows{m}: {e:?}")
                        });
                    let actual: Vec<_> = active_arguments(&model, &compiled, &frame, &entries)
                        .into_iter()
                        .map(|(kernel, args)| (kernel, args.to_vec()))
                        .collect();
                    assert_eq!(actual, expected, "final-layer combine and unfused HC write");
                    drain_program(&compiled, &composed_retained, &signal);
                    println!("composed Flash final Experts slot{slot} rows{m}: identical sum + HC write, one root/Step/post; CPU only");
                    drop(compiled);
                    // The graph uses exactly the original CPU exchange's CE
                    // copy/H, shared work, X acquire and combine. The actual
                    // worker gate runs, with CPU mathematics emulated.
                    {
                        use flash::expert::{CpuExchange, Exchange};
                        use flash::vocabulary::GroupPlan;
                        use gpu::program::CoherentFlag;
                        use std::sync::atomic::AtomicU32;
                        let input_bytes = row * u64::from(g.n) * 4;
                        let flags = (input_bytes + 255) & !255;
                        let mirror = owner.map_in(Tier::Ram, 0xea00000000, flags + 4096);
                        let cpu_input = MappedRange::new(&mirror, 0, input_bytes).unwrap();
                        let mut exchange_operands = composed_operands.clone();
                        exchange_operands.push(&mirror);
                        let mut retained = composed_retained.clone();
                        retained.push(&mirror);
                        for (fail, cancel) in [(false, false), (true, false), (false, true)] {
                            let h_cpu = AtomicU32::new(0);
                            let x_cpu = AtomicU32::new(0);
                            let h = unsafe {
                                CoherentFlag::after_prepare(
                                    MappedRange::new(&mirror, flags, 4).unwrap(),
                                    &h_cpu,
                                    EXCHANGE_VALUE,
                                )
                            }
                            .unwrap();
                            let x = unsafe {
                                CoherentFlag::after_prepare(
                                    MappedRange::new(&mirror, flags + 4, 4).unwrap(),
                                    &x_cpu,
                                    EXCHANGE_VALUE,
                                )
                            }
                            .unwrap();
                            let exchange = Exchange {
                                shared: &shared,
                                combine: &combine,
                                cpu_input,
                                h: &h,
                                x: &x,
                            };
                            let p = model
                                .compile_expert_exchange(
                                    &exchange,
                                    registry,
                                    staging(&frame, &mut stage, &mut push, &signal, local),
                                    key,
                                    &work,
                                    &exchange_operands,
                                )
                                .unwrap_or_else(|e| {
                                    panic!("Expert exchange slot{slot} rows{m}: {e:?}")
                                });
                            let expected: Vec<_> = active_arguments(&model, &p, &frame, &entries)
                                .into_iter()
                                .map(|(kernel, args)| (kernel, args.to_vec()))
                                .collect();
                            let commands = p.push_words().to_vec();
                            let recording = p.recording();
                            assert_eq!((recording.copies, recording.roots), (1, 2));
                            drop(p);
                            let plans = [GroupPlan {
                                join: None,
                                layer: 0,
                                table: coherent_slots,
                                routed: coherent_routed,
                                slots: coherent_slots,
                                ops: &[],
                                exchange: Some(CpuExchange {
                                    input: cpu_input,
                                    h: &h,
                                    x: &x,
                                }),
                            }];
                            let p = model
                                .compile_graph(
                                    &graph,
                                    0..1,
                                    (1 << flash::arch::segment::SHARED)
                                        | ((1 << flash::arch::segment::EXPERTS)
                                            | (1 << flash::arch::segment::GROUPS)),
                                    m,
                                    composed_arena.virtual_address(),
                                    &Nowhere,
                                    &plans,
                                    &[],
                                    &binding,
                                    None,
                                    registry,
                                    staging(&frame, &mut stage, &mut push, &signal, local),
                                    key,
                                    &work,
                                    &exchange_operands,
                                )
                                .unwrap_or_else(|e| {
                                    panic!("composed exchange slot{slot} rows{m}: {e:?}")
                                });
                            let actual: Vec<_> = active_arguments(&model, &p, &frame, &entries)
                                .into_iter()
                                .map(|(kernel, args)| (kernel, args.to_vec()))
                                .collect();
                            assert_eq!(actual, expected, "CPU exchange kernels and arguments");
                            assert_eq!(
                                p.push_words(),
                                commands,
                                "CPU exchange copy, H, roots and X acquire"
                            );
                            assert_eq!(p.recording(), recording);
                            drain_exchange(
                                &p, &retained, &signal, &h, &h_cpu, &x, &x_cpu, &work, fail,
                                cancel,
                            );
                        }
                        println!("composed Flash CPU exchange slot{slot} rows{m}: identical commands and arguments; worker success/failure/cancellation drain; CPU only");
                        owner.retire(mirror);
                    }
                    // A complete group's two MMQs, with their original input
                    // quantization and hidden transform, in the same EXPERTS
                    // segment as combine. Repeat with CE-streamed sources.
                    {
                        use flash::expert::{
                            ExpertBlob, Gather, Group, GroupInput, Hidden, MixedGroup, StreamGroup,
                            StreamInput,
                        };
                        use flash::mmq::{q8_bytes, Phase, Product, ProductBuffers, Quantize};
                        use flash::vocabulary::{ExpertOp, GroupPlan};
                        let f = model.experts().format(0).unwrap();
                        let source = owner.map(0xed00000000, f.bytes);
                        let ram = owner.map_in(Tier::Ram, 0xee00000000, f.bytes);
                        let ring = owner.map(0xef00000000, f.bytes);
                        let group_map = owner.map(0xe900000000, row * 200000 + (16 << 20));
                        let mut used = 0u64;
                        let mut take = |bytes| {
                            let start = (used + 255) & !255;
                            used = start + bytes;
                            MappedRange::new(&group_map, start, bytes).unwrap()
                        };
                        let table = take(12);
                        let ids = take(row * u64::from(g.top_k) * 4);
                        let gu = take(u64::from(g.ff) * 4 * f.gu_row + 4096);
                        let down = take(u64::from(g.n) * 2 * f.down_row + 4096);
                        let xq = take(q8_bytes(m * g.top_k, g.n).unwrap());
                        let hq = take(q8_bytes(m, g.ff).unwrap());
                        let gate_up = take(row * u64::from(g.top_k) * u64::from(g.ff) * 8);
                        let hidden = take(row * u64::from(g.top_k) * u64::from(g.ff) * 4);
                        let product = |phase, weights, quantized, output, fixup| Product {
                            layer: 0,
                            phase,
                            experts: 1,
                            total_rows: if phase == Phase::GateUp {
                                m * g.top_k
                            } else {
                                m
                            },
                            max_rows: m,
                            units: 170,
                            buffers: ProductBuffers {
                                weights,
                                quantized,
                                bounds: table,
                                identity: ids,
                                output,
                                fixup,
                            },
                        };
                        let a = model.select_mmq(0, Phase::GateUp, 1, m, 170).unwrap();
                        let b = model.select_mmq(0, Phase::Down, 1, m, 170).unwrap();
                        let gate_fixup = if a.fixup {
                            Some(take(a.fixup_bytes))
                        } else {
                            None
                        };
                        let down_fixup = if b.fixup {
                            Some(take(b.fixup_bytes))
                        } else {
                            None
                        };
                        let gate_product = product(Phase::GateUp, gu, xq, gate_up, gate_fixup);
                        let down_output = MappedRange::new(
                            &routed_map,
                            u64::from(m * (g.top_k - 1)) * u64::from(g.n) * 4,
                            u64::from(m) * u64::from(g.n) * 4,
                        )
                        .unwrap();
                        let down_product = product(Phase::Down, down, hq, down_output, down_fixup);
                        let mut group_operands = composed_operands.clone();
                        group_operands.extend([&source, &ram, &ring, &group_map]);
                        let resident = [unsafe {
                            ExpertBlob::after_transfer(
                                &model,
                                0,
                                0,
                                MappedRange::new(&source, 0, f.bytes).unwrap(),
                            )
                        }
                        .unwrap()];
                        let streamed = unsafe {
                            ExpertBlob::after_transfer(
                                &model,
                                0,
                                0,
                                MappedRange::new(&ram, 0, f.bytes).unwrap(),
                            )
                        }
                        .unwrap();
                        let inputs = [StreamInput {
                            source: &streamed,
                            destination: MappedRange::new(&ring, 0, f.bytes).unwrap(),
                        }];
                        let mixed_stream = [GroupInput::Streamed(StreamInput {
                            source: &streamed,
                            destination: inputs[0].destination,
                        })];
                        for mode in 0..3 {
                            let stream = mode != 0;
                            let group = |phase, product| {
                                if mode == 2 {
                                    ExpertOp::Mixed(MixedGroup {
                                        layer: 0,
                                        phase,
                                        inputs: &mixed_stream,
                                        gate_up: gu,
                                        down,
                                        product,
                                    })
                                } else if stream {
                                    ExpertOp::Streamed(StreamGroup {
                                        layer: 0,
                                        phase,
                                        inputs: &inputs,
                                        gate_up: gu,
                                        down,
                                        product,
                                    })
                                } else {
                                    ExpertOp::Resident(Group {
                                        gather: Gather {
                                            layer: 0,
                                            phase,
                                            blobs: &resident,
                                            gate_up: gu,
                                            down,
                                        },
                                        product,
                                    })
                                }
                            };
                            let ops = [
                                ExpertOp::Quantize(Quantize {
                                    layer: 0,
                                    phase: Phase::GateUp,
                                    active_rows: m,
                                    input: at(B::MIXED),
                                    slots: Some(coherent_slots),
                                    output: xq,
                                }),
                                group(Phase::GateUp, gate_product),
                                ExpertOp::Hidden(Hidden {
                                    layer: 0,
                                    active_rows: m,
                                    gate_up,
                                    hidden,
                                    quantized: hq,
                                }),
                                group(Phase::Down, down_product),
                            ];

                            let mut expected = Vec::new();
                            let mut copies = 0;
                            for op in &ops {
                                let storage =
                                    staging(&frame, &mut stage, &mut push, &signal, local);
                                let p = match op {
                                    ExpertOp::Native {
                                        groups,
                                        work: native,
                                        ..
                                    } => model.compile_native_expert_group(
                                        groups,
                                        native,
                                        registry,
                                        storage,
                                        key,
                                        &work,
                                        &group_operands,
                                    ),
                                    ExpertOp::Quantize(p) => model.compile_expert_quantize(
                                        p,
                                        registry,
                                        storage,
                                        key,
                                        &work,
                                        &group_operands,
                                    ),
                                    ExpertOp::ScanStage(p) => model.compile_scan_stage(
                                        p,
                                        registry,
                                        storage,
                                        key,
                                        &work,
                                        &group_operands,
                                    ),
                                    ExpertOp::Resident(p) | ExpertOp::ScanGroup(p) => model
                                        .compile_expert_group(
                                            p,
                                            registry,
                                            storage,
                                            key,
                                            &work,
                                            &group_operands,
                                        ),
                                    ExpertOp::Streamed(p) => model.compile_streamed_expert_group(
                                        p,
                                        registry,
                                        storage,
                                        key,
                                        &work,
                                        &group_operands,
                                    ),
                                    ExpertOp::Mixed(p) => model.compile_mixed_expert_group(
                                        p,
                                        registry,
                                        storage,
                                        key,
                                        &work,
                                        &group_operands,
                                    ),
                                    ExpertOp::Hidden(p) => model.compile_expert_hidden(
                                        p,
                                        registry,
                                        storage,
                                        key,
                                        &work,
                                        &group_operands,
                                    ),
                                }
                                .unwrap_or_else(|e| {
                                    panic!("group builder stream{stream} slot{slot} rows{m}: {e:?}")
                                });
                                let arguments = active_arguments(&model, &p, &frame, &entries);
                                match op {
                                    ExpertOp::Hidden(_) => {
                                        let (_, quantize) = arguments.last().unwrap();
                                        assert_eq!(
                                            u32::from_le_bytes(
                                                quantize[64..68].try_into().unwrap()
                                            ),
                                            m,
                                            "hidden quantize total_rows is the group's rows"
                                        );
                                    }
                                    ExpertOp::Resident(Group {
                                        product:
                                            Product {
                                                phase: Phase::Down, ..
                                            },
                                        ..
                                    })
                                    | ExpertOp::Streamed(StreamGroup {
                                        product:
                                            Product {
                                                phase: Phase::Down, ..
                                            },
                                        ..
                                    }) => {
                                        // Gather precedes MMQ; a stream-k fixup may follow it.
                                        let mmq = &arguments[1].1;
                                        assert_eq!(
                                            u64::from_le_bytes(mmq[32..40].try_into().unwrap()),
                                            down_output.address()
                                        );
                                        for at in [72, 80] {
                                            assert_eq!(
                                                u32::from_le_bytes(
                                                    mmq[at..at + 4].try_into().unwrap()
                                                ),
                                                m,
                                                "down MMQ uses group-local row strides"
                                            );
                                        }
                                    }
                                    _ => {}
                                }
                                expected.extend(
                                    arguments
                                        .into_iter()
                                        .map(|(kernel, args)| (kernel, args.to_vec())),
                                );
                                copies += p.recording().copies;
                            }
                            {
                                // A bounded source group records/fences without
                                // consuming routed rows from later groups.
                                let plans = [GroupPlan {
                                    join: None,
                                    layer: 0,
                                    table,
                                    routed: coherent_routed,
                                    slots: coherent_slots,
                                    ops: &ops,
                                    exchange: None,
                                }];
                                let p = model
                                    .compile_graph(
                                        &graph,
                                        0..1,
                                        1 << flash::arch::segment::GROUPS,
                                        m,
                                        composed_arena.virtual_address(),
                                        &Nowhere,
                                        &plans,
                                        &[],
                                        &binding,
                                        None,
                                        registry,
                                        staging(&frame, &mut stage, &mut push, &signal, local),
                                        key,
                                        &work,
                                        &group_operands,
                                    )
                                    .unwrap();
                                let args = active_arguments(&model, &p, &frame, &entries);
                                assert_eq!(args.len(), expected.len());
                                for ((kernel, args), (expected_kernel, expected_args)) in
                                    args.iter().zip(&expected)
                                {
                                    assert_eq!(
                                        (kernel, *args),
                                        (expected_kernel, expected_args.as_slice())
                                    );
                                }
                                assert_eq!(p.recording().copies, copies);
                                let mut retained = composed_retained.clone();
                                retained.extend([&source, &ram, &ring, &group_map]);
                                drain_program(&p, &retained, &signal);
                            }
                            // The regular (non-final) combine follows the groups.
                            let combine = flash::expert::Combine {
                                layer: 0,
                                rows: m,
                                routed: coherent_routed,
                                slots: coherent_slots,
                                weights: at(B::ROUTE_WEIGHTS),
                                shared: at(B::SHARED_OUTPUT),
                                scalar: at(B::SHARED_SCALAR),
                                residual: at(B::RESIDUAL),
                                injection: at(B::INJECTION),
                                intermediate: Some(at(B::OUTPUT)),
                                next: None,
                            };
                            let p = model
                                .compile_expert_combine(
                                    &combine,
                                    registry,
                                    staging(&frame, &mut stage, &mut push, &signal, local),
                                    key,
                                    &work,
                                    &group_operands,
                                )
                                .unwrap();
                            expected.extend(
                                active_arguments(&model, &p, &frame, &entries)
                                    .into_iter()
                                    .map(|(kernel, args)| (kernel, args.to_vec())),
                            );
                            drop(p);
                            let p = {
                                // Membership, blob proofs and plan nodes are
                                // temporary owner scratch. Only mappings and
                                // flags stay borrowed through GPU drainage.
                                let local_resident = [unsafe {
                                    ExpertBlob::after_transfer(
                                        &model,
                                        0,
                                        0,
                                        MappedRange::new(&source, 0, f.bytes).unwrap(),
                                    )
                                }
                                .unwrap()];
                                let local_streamed = unsafe {
                                    ExpertBlob::after_transfer(
                                        &model,
                                        0,
                                        0,
                                        MappedRange::new(&ram, 0, f.bytes).unwrap(),
                                    )
                                }
                                .unwrap();
                                let local_inputs = [StreamInput {
                                    source: &local_streamed,
                                    destination: MappedRange::new(&ring, 0, f.bytes).unwrap(),
                                }];
                                let local_mixed = [GroupInput::Streamed(StreamInput {
                                    source: &local_streamed,
                                    destination: local_inputs[0].destination,
                                })];
                                let mut local_ops = ops;
                                for op in &mut local_ops {
                                    match op {
                                        ExpertOp::Resident(p) => p.gather.blobs = &local_resident,
                                        ExpertOp::Streamed(p) => p.inputs = &local_inputs,
                                        ExpertOp::Mixed(p) => p.inputs = &local_mixed,
                                        _ => {}
                                    }
                                }
                                let plans = [GroupPlan {
                                    join: None,
                                    layer: 0,
                                    table,
                                    routed: coherent_routed,
                                    slots: coherent_slots,
                                    ops: &local_ops,
                                    exchange: None,
                                }];
                                model
                                    .compile_graph(
                                        &graph,
                                        0..1,
                                        (1 << flash::arch::segment::EXPERTS)
                                            | (1 << flash::arch::segment::GROUPS),
                                        m,
                                        composed_arena.virtual_address(),
                                        &Nowhere,
                                        &plans,
                                        &[],
                                        &binding,
                                        None,
                                        registry,
                                        staging(&frame, &mut stage, &mut push, &signal, local),
                                        key,
                                        &work,
                                        &group_operands,
                                    )
                                    .unwrap_or_else(|e| {
                                        panic!(
                                        "composed groups stream{stream} slot{slot} rows{m}: {e:?}"
                                    )
                                    })
                            };
                            let actual: Vec<_> = active_arguments(&model, &p, &frame, &entries)
                                .into_iter()
                                .map(|(kernel, args)| (kernel, args.to_vec()))
                                .collect();
                            assert_eq!(
                                actual, expected,
                                "group kernels and arguments after temporary plans drop, stream={stream}"
                            );
                            assert_eq!(p.recording().copies, copies);
                            assert_eq!(copies, if stream { 3 } else { 0 });
                            let mut retained = composed_retained.clone();
                            retained.extend([&source, &ram, &ring, &group_map]);
                            drain_program(&p, &retained, &signal);
                            println!("composed Flash groups stream{stream} slot{slot} rows{m}: identical quantize/gather/MMQ/hidden/combine and {copies} CE copies; CPU only");
                        }
                        // Two distinct Experts in one group: cache hit first,
                        // one streamed miss second. The production kernels'
                        // argument reference is the original Gather/MMQ with
                        // the miss already at its ring destination.
                        let miss = unsafe {
                            ExpertBlob::after_transfer(
                                &model,
                                0,
                                1,
                                MappedRange::new(&ram, 0, f.bytes).unwrap(),
                            )
                        }
                        .unwrap();
                        let ring_blob = unsafe {
                            ExpertBlob::after_transfer(
                                &model,
                                0,
                                1,
                                MappedRange::new(&ring, 0, f.bytes).unwrap(),
                            )
                        }
                        .unwrap();
                        let mixed_inputs = [
                            GroupInput::Resident(&resident[0]),
                            GroupInput::Streamed(StreamInput {
                                source: &miss,
                                destination: ring_blob.data(),
                            }),
                        ];
                        // Source values/transfers are emulated here, as for
                        // the resident and all-streamed groups above.
                        let reference_blobs = [
                            unsafe { ExpertBlob::after_transfer(&model, 0, 0, resident[0].data()) }
                                .unwrap(),
                            ring_blob,
                        ];
                        for (phase, mut product) in
                            [(Phase::GateUp, gate_product), (Phase::Down, down_product)]
                        {
                            product.experts = 2;
                            let reference = Group {
                                gather: Gather {
                                    layer: 0,
                                    phase,
                                    blobs: &reference_blobs,
                                    gate_up: gu,
                                    down,
                                },
                                product,
                            };
                            let compiled = model
                                .compile_expert_group(
                                    &reference,
                                    registry,
                                    staging(&frame, &mut stage, &mut push, &signal, local),
                                    key,
                                    &work,
                                    &group_operands,
                                )
                                .unwrap();
                            let expected: Vec<_> =
                                active_arguments(&model, &compiled, &frame, &entries)
                                    .into_iter()
                                    .map(|(k, a)| (k, a.to_vec()))
                                    .collect();
                            drop(compiled);
                            let mixed = MixedGroup {
                                layer: 0,
                                phase,
                                inputs: &mixed_inputs,
                                gate_up: gu,
                                down,
                                product,
                            };
                            let compiled = model
                                .compile_mixed_expert_group(
                                    &mixed,
                                    registry,
                                    staging(&frame, &mut stage, &mut push, &signal, local),
                                    key,
                                    &work,
                                    &group_operands,
                                )
                                .unwrap();
                            let actual: Vec<_> =
                                active_arguments(&model, &compiled, &frame, &entries)
                                    .into_iter()
                                    .map(|(k, a)| (k, a.to_vec()))
                                    .collect();
                            assert_eq!(actual, expected, "mixed cache/ring membership preserves original gather and MMQ arguments");
                            let lengths = if phase == Phase::GateUp {
                                vec![
                                    (0, u64::from(g.ff) * f.gu_row),
                                    (f.up, u64::from(g.ff) * f.gu_row),
                                ]
                            } else {
                                vec![(f.down, u64::from(g.n) * f.down_row)]
                            };
                            let copies: Vec<_> = compiled
                                .push_words()
                                .windows(17)
                                .enumerate()
                                .filter(|(_, w)| w[0] == 0x20018000 && w[1] == 0xcab5)
                                .collect();
                            assert_eq!(copies.len(), lengths.len());
                            assert_eq!(compiled.recording().copies as usize, lengths.len());
                            for ((at, words), (offset, bytes)) in copies.into_iter().zip(lengths) {
                                let release = (u64::from(words[12]) << 32) | u64::from(words[13]);
                                let value = words[14];
                                let expected = gpu::dma::DmaCopy {
                                    source: miss.data().address() + offset,
                                    destination: reference_blobs[1].data().address() + offset,
                                    bytes: bytes as u32,
                                    release,
                                    value,
                                }
                                .build()
                                .unwrap();
                                assert_eq!(words, &expected);
                                assert_eq!(
                                    &compiled.push_words()[at + 17..at + 23],
                                    &gpu::launch::acquire_pushbuffer(release, value).unwrap()
                                );
                            }
                            let mut retained = composed_retained.clone();
                            retained.extend([&source, &ram, &ring, &group_map]);
                            drain_program(&compiled, &retained, &signal);
                            drop(compiled);
                            if m == 1 && phase == Phase::GateUp {
                                let alias = owner.alias(&source, 0xf500000000);
                                let unsafe_inputs = [
                                    GroupInput::Resident(&resident[0]),
                                    GroupInput::Streamed(StreamInput {
                                        source: &miss,
                                        destination: MappedRange::new(&alias, 0, f.bytes).unwrap(),
                                    }),
                                ];
                                let bad = MixedGroup {
                                    inputs: &unsafe_inputs,
                                    ..mixed
                                };
                                let mut bad_operands = group_operands.clone();
                                bad_operands.push(&alias);
                                assert!(matches!(model.compile_mixed_expert_group(&bad, registry,
                                    staging(&frame, &mut stage, &mut push, &signal, local), key, &work, &bad_operands),
                                    Err(gpu::Error::Invalid)), "a streamed miss cannot overwrite a retained cache hit through a physical alias");
                                owner.unmap(alias);
                            }
                        }
                        for mapping in [source, ram, ring, group_map] {
                            owner.retire(mapping);
                        }
                    }
                }
                owner.retire(readback_map);
                owner.retire(slots_map);
                owner.retire(routed_map);
                owner.retire(composed_arena);
            }
            half.write.value = half.gdn.buffers.value;
            assert!(matches!(
                model.compile_gdn_half(
                    &half,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
            let p = half.gdn;
            // QSA layers, oversized batches, missing chunk workspace and
            // aliased output must never produce a submit-ready object.
            let too_many = prompt.chunk().checked_add(1).unwrap();
            let invalid_work = [Work {
                count: too_many,
                ..work[0]
            }];
            let original_output = p.buffers.output;
            let bad = Gdn {
                layer: g.attention_interval - 1,
                ..p
            };
            assert!(model
                .compile_gdn(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                )
                .is_err());
            let mut bad = Gdn {
                layer: 0,
                rows: too_many,
                ..bad
            };
            assert!(matches!(
                model.compile_gdn(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &invalid_work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
            bad.rows = m;
            bad.buffers.output = MappedRange::new(
                &arena,
                bad.buffers.mixed_f16.address() - arena.virtual_address(),
                original_output.bytes(),
            )
            .unwrap();
            assert!(model
                .compile_gdn(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                )
                .is_err());
            if m >= 128 {
                bad.buffers.output = original_output;
                bad.buffers.chunks = None;
                assert!(matches!(
                    model.compile_gdn(
                        &bad,
                        registry,
                        staging(&frame, &mut stage, &mut push, &signal, local),
                        key,
                        &work,
                        &operands
                    ),
                    Err(gpu::Error::Missing)
                ));
            }
            owner.retire(arena);
            owner.retire(scratch);
        }
        drop(binding);
        drop(objects);
        for lease in leases {
            owner.memory.unpin(lease).unwrap();
        }
        for mapped in banks.into_iter().chain(weights) {
            owner.retire(mapped);
        }
    }

    // A QSA layer's attention half through the OS's one composer, against its
    // stage builders compiled one by one on the same arena (docs/todo.md item 4).
    {
        use flash::arch::buffer as B;
        use flash::hc::{Buffers as HcBuffers, Half, Read as HcRead};
        use flash::qsa::{Buffers as QsaBuffers, PositionRows, Qsa};
        use modelos_core::image::BankObject;
        use modelos_core::model::graph::{Graph, Places, MAX_BUFFERS};
        struct Nowhere;
        impl Places for Nowhere {
            fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                Err(modelos_core::Error::Invalid)
            }
            fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                Err(modelos_core::Error::Invalid)
            }
            fn live(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                Err(modelos_core::Error::Invalid)
            }
        }
        let layer = g.attention_interval - 1;
        let slot = 0;
        let schema = model.slot_schema(slot).unwrap();
        let banks = state_banks(&model, slot, &mut owner);
        let leases: Vec<_> = banks
            .iter()
            .map(|m| owner.memory.pin(m.object()).unwrap())
            .collect();
        let objects: Vec<_> = banks
            .iter()
            .take(schema.ranges() as usize)
            .enumerate()
            .map(|(i, m)| BankObject {
                range: i as u32,
                owner: &leases[i],
                mapping: m,
            })
            .collect();
        let assigned = model.bind_slot(slot, &objects).unwrap();
        let state_mappings: Vec<_> = banks.iter().collect();
        let binding =
            unsafe { modelos_core::image::BankBinding::after_activation(schema, &state_mappings) }
                .unwrap();
        for i in 0..schema.ranges() {
            let r = schema.range(i).unwrap();
            let expected = assigned.range(r.canonical, r.bytes).unwrap();
            let current = binding.range(r.canonical, r.bytes).unwrap();
            assert_eq!(
                (current.object(), current.address(), current.bytes()),
                (expected.object(), expected.address(), expected.bytes())
            );
        }
        // The layer's hyper-connection and QSA weights, and the rotary tables.
        let mut views = Vec::new();
        for role in [0u32, 1, 2, 3, 4, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26] {
            let w = prompt.weights().tensor(layer, role).unwrap();
            let n = u64::from(w.ne1.max(1));
            let k = u64::from(w.ne0);
            let (address, bytes) = if w.kind == 30 {
                (w.data, k * n * 2)
            } else if w.kind == 0 {
                (w.data, k * n * 4)
            } else {
                let b = (0..prompt.weights().blocks())
                    .map(|i| prompt.weights().block(i).unwrap())
                    .find(|b| b.kind == w.kind)
                    .unwrap();
                (w.native, k / u64::from(b.elements) * u64::from(b.bytes) * n)
            };
            views.push((address & !4095, (address + bytes + 4095) & !4095));
        }
        let rotary = prompt.weights().state().unwrap().rotary;
        for table in [rotary.cos, rotary.sin] {
            let bytes = u64::from(rotary.max_pos) * 32 * 4;
            views.push((table & !4095, (table + bytes + 4095) & !4095));
        }
        views.retain(|&(base, end)| {
            !banks.iter().any(|bank| {
                bank.virtual_address() <= base && end <= bank.virtual_address() + bank.bytes()
            })
        });
        views.sort();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (base, end) in views {
            if let Some(last) = spans.last_mut() {
                if base <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            spans.push((base, end));
        }
        let weights: Vec<_> = spans
            .iter()
            .map(|&(base, end)| owner.map(base, end - base))
            .collect();
        let mut bytes = vec![0u8; flash::arch::GRAPH_BYTES];
        let used = flash::arch::prompt_pass(&model, &mut bytes).unwrap();
        let graph = Graph::parse(&bytes[..used]).unwrap();
        for m in [1u32, 64, prompt.chunk()] {
            let mut offsets = [0u64; MAX_BUFFERS];
            let need = graph.layout(m, &mut offsets).unwrap();
            let arena = owner.map(0xe800000000, need.next_multiple_of(2 << 20));
            let host = owner.map_in(Tier::Ram, 0xec00000000, (u64::from(m) * 16 + 4095) & !4095);
            let position = if m == 2949 { 1 } else { 7 };
            let mut words = vec![0i32; m as usize * 4];
            PositionRows::write(&mut words, position, m, g.idx_top_k, 4).unwrap();
            let positions = unsafe {
                PositionRows::after_upload(
                    &words,
                    MappedRange::new(&host, 0, u64::from(m) * 16).unwrap(),
                )
            }
            .unwrap();
            let work = [Work {
                handle: Handle {
                    slot,
                    generation: 1,
                },
                request: 1,
                position,
                token: 7,
                count: m,
            }];
            let mut operands = vec![&arena, &host];
            operands.extend(weights.iter());
            operands.extend(banks.iter());
            let registry = Registry {
                entries: &entries,
                functions: &functions,
            };
            let key = Key {
                program: 31,
                segment: 0,
                bindings: 1,
            };
            let composed = model
                .compile_graph(
                    &graph,
                    layer..layer + 1,
                    1 << flash::arch::segment::ATTENTION,
                    m,
                    arena.virtual_address(),
                    &Nowhere,
                    &[],
                    &[],
                    &binding,
                    Some(positions),
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| panic!("composed QSA half layer{layer} rows{m}: {e:?}"));
            let composed_kernels = composed.recording().kernels;
            assert_eq!(composed.recording().roots, 1);
            if m == 2949 {
                compare_original_prompt_attention(&model, &composed, &frame, &entries, "qsa");
            }
            drop(composed);
            // The same stages, one by one, on the same buffers.
            let at = |i: u32| {
                MappedRange::new(
                    &arena,
                    offsets[i as usize],
                    graph.buffer_bytes(i, m).unwrap(),
                )
                .unwrap()
            };
            let read = HcRead {
                layer,
                half: Half::Attention,
                rows: m,
                normalized: true,
                buffers: HcBuffers {
                    residual: at(B::RESIDUAL),
                    scales: at(B::SCALES),
                    normalized: at(B::NORMALIZED),
                    low_rank: at(B::LOW_RANK),
                    low_rank_bf16: at(B::LOW_RANK_BF16),
                    gated: Some(at(B::GATED)),
                    mixed: at(B::MIXED),
                    mixed_bf16: at(B::MIXED_BF16),
                    mixed_f16: at(B::MIXED_F16),
                    mixed_low: at(B::MIXED_LOW),
                    injection: at(B::INJECTION),
                },
            };
            let read_kernels = model
                .compile_hc_read(
                    &read,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| panic!("HC read layer{layer} rows{m}: {e:?}"))
                .recording()
                .kernels;
            let qsa = Qsa {
                layer,
                rows: m,
                position,
                bank: &binding,
                positions,
                buffers: QsaBuffers {
                    mixed_f16: at(B::MIXED_F16),
                    mixed_bf16: at(B::MIXED_BF16),
                    mixed_low: Some(at(B::MIXED_LOW)),
                    key: at(B::KEYS),
                    value: at(B::VALUES),
                    query_gate: at(B::QUERY_GATE),
                    query: at(B::QUERY),
                    index_key: at(B::INDEX_KEY),
                    index_query: at(B::INDEX_QUERY),
                    scores: at(B::SCORES),
                    ids: at(B::IDS),
                    attention: at(B::ATTENTION),
                    attention_f16: at(B::ATTENTION_F16),
                    output: at(B::OUTPUT),
                    scratch: at(B::SCRATCH),
                },
            };
            let qsa_kernels = model
                .compile_qsa(
                    &qsa,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| panic!("QSA layer{layer} rows{m}: {e:?}"))
                .recording()
                .kernels;
            assert_eq!(
                composed_kernels,
                read_kernels + qsa_kernels + 1,
                "the graph composes the read, QSA and the fused write"
            );
            println!("composed Flash QSA half layer{layer} rows{m}: {composed_kernels} kernels = HC read {read_kernels} + QSA {qsa_kernels} + write");
            owner.retire(host);
            owner.retire(arena);
        }
        drop(binding);
        drop(objects);
        for lease in leases {
            owner.memory.unpin(lease).unwrap();
        }
        for mapped in banks.into_iter().chain(weights) {
            owner.retire(mapped);
        }
    }
}
#[test]
fn solo_live_keeps_the_sources_absent_batch_commit_port() {
    use core::mem::{offset_of, size_of};
    let data = current();
    let model = flash::Model::parse(&data).unwrap();
    let raw = model
        .image()
        .part(modelos_core::image::Part::Live)
        .unwrap()
        .unwrap();
    let mut solo = raw[..size_of::<flash::Live>()].to_vec();
    solo[8..12].copy_from_slice(&4u32.to_le_bytes());
    let length = solo.len() as u64;
    solo[16..24].copy_from_slice(&length.to_le_bytes());
    let slots = offset_of!(flash::Live, slots);
    solo[slots..slots + 32].fill(0);
    solo[slots..slots + 4].copy_from_slice(&1u32.to_le_bytes());
    solo[slots + 24..slots + 28].copy_from_slice(&(length as u32).to_le_bytes());
    let batch = offset_of!(flash::Live, roles.commit_b);
    solo[batch..batch + 16].fill(0);
    let parsed = flash::Live::parse(&solo).unwrap();
    assert_eq!(
        (parsed.roles.commit_b.va, parsed.roles.commit_b.bytes),
        (0, 0)
    );
    assert_ne!(parsed.roles.commit.va, 0);
    // A half-present batch port and an absent ordinary commit are invalid.
    solo[batch + 8..batch + 16].copy_from_slice(&4u64.to_le_bytes());
    assert!(flash::Live::parse(&solo).is_err());
    solo[batch + 8..batch + 16].fill(0);
    let commit = offset_of!(flash::Live, roles.commit);
    solo[commit..commit + 16].fill(0);
    assert!(flash::Live::parse(&solo).is_err());
    // Existing multiple-slot Images still need their actual batch port.
    let original = flash::Live::parse(raw).unwrap();
    if original.slots.count > 1 {
        let mut batch_image = raw.to_vec();
        batch_image[batch..batch + 16].fill(0);
        assert!(flash::Live::parse(&batch_image).is_err());
    }
}

#[test]
fn actual_flash_stages_retain_original_programs_and_selected_state() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(actual)
        .unwrap()
        .join()
        .unwrap();
}

/// The in-order launch scan grades the same launches as the rank-by-rank
/// rescan it replaced, for every template on the Image, including the two
/// with out-of-order QMDs (window rows 1 has 15 of them on the Workspace's
/// disk). The recorder emits launches from the scan, so a different order or
/// count is a different Program.
#[test]
fn every_template_lists_the_same_launches_in_order() {
    let data = current();
    let model = flash::Model::parse(&data).unwrap();
    let graphs = model.image().graphs;
    assert!(graphs.count() > 0, "the Image carries templates");
    for index in 0..graphs.count() {
        let t = graphs.get(index).unwrap();
        let n = t.qmds();
        // Rank first, QMD index second: exactly the old nested scan's
        // ordering, using the library sort for the auto chunk's 218K QMDs.
        let mut ordered: Vec<_> = (0..n).map(|q| (t.rank(q).unwrap(), q)).collect();
        ordered.sort_unstable();
        let launches = |q| {
            let w = t.qmd(q).unwrap().words;
            w[39] != 0 && w[40] & 0xffff != 0 && w[41] & 0xffff != 0
        };
        let before: Vec<_> = ordered
            .into_iter()
            .map(|(_, q)| q)
            .filter(|&q| launches(q))
            .collect();
        // The scan now: each rank from its own position, wrapping once.
        let mut after = Vec::new();
        for rank in 0..n {
            let at = rank.min(n);
            if let Some(q) = (at..n).chain(0..at).find(|&q| t.rank(q).unwrap() == rank) {
                if launches(q) {
                    after.push(q);
                }
            }
        }
        assert_eq!(
            before,
            after,
            "template {index} kind {} rows {}",
            t.kind(),
            t.rows()
        );
        assert!(!before.is_empty(), "template {index} launches something");
    }
}

/// What a capture that recorded the prefill Program carries: a kind 4 template
/// of rows 505 and 512, 769 distinct live source VAs in the wider one, and the
/// selection rule `template_for` follows — the width, and `Capacity` past it.
///
/// Skipped unless `MODELOS_FLASH_PARTS` names such a container; the
/// Workspace's own parts disk carries no `prefill` template, which is why
/// `template_for` answers `Capacity` for rows above 8 there. The compile
/// itself is the `actual` test's prefill block, which needs that test's
/// uploaded modules, staging and local storage.
///
/// It also carries the prefill's *own* CPU roles: `prefill:group_ids`
/// (20,480 B = 512 rows x 10 top_k x 4) and `prefill:group_inputs`
/// (45,328 B), both mapped in the Image's bank alongside the ports. They are
/// not pre-staged inputs though — `group_ids` is the routing result the
/// prefill's own CPU writes each layer, and the tokens come to it as an
/// argument, filled into a pinned `tok_host` and uploaded to a
/// `cudaMalloc`'d `tok_dev` (`src/prefill/prefill.cpp`), never read from the
/// Verifier's `h_tok`. So a prefill round stages the tokens and positions a
/// window stages, but keeps its own row count: what bounds it is the round's
/// `MAX_WINDOW` arrays and `stage_inputs`' port check, not a missing role.
#[test]
fn a_prefill_template_compiles_through_the_same_recorder() {
    // The compile branch needs the Image itself, so this test reads the same
    // disk `MODELOS_FLASH_PARTS` names; a disk with no kind 4 skips. The
    // Workspace's own parts disk carries none, which is why `template_for`
    // answers `Capacity` above 8 rows there.
    let path = parts_path();
    use modelos_core::image::{modules::Registry, ProgramPayload};
    use modelos_models::flash::program::Entry;
    let mut f = File::open(&path).unwrap();
    let mut h = [0u8; 512];
    f.read_exact(&mut h).unwrap();
    assert_eq!(&h[..8], b"MOSFLC01");
    let u = |at| u64::from_le_bytes(h[at..at + 8].try_into().unwrap());
    let mut data = vec![0u8; u(56) as usize];
    f.seek(SeekFrom::Start(u(48))).unwrap();
    f.read_exact(&mut data).unwrap();
    let model = flash::Model::parse(&data).unwrap();
    let graphs = model.image().graphs;
    // The widest prefill: a capture may record several widths, and the one
    // that answers "past every template" is the widest.
    let prefill = (0..graphs.count())
        .filter(|&i| graphs.get(i).unwrap().kind() == 4)
        .max_by_key(|&i| graphs.get(i).unwrap().rows());
    let Some(prefill) = prefill else {
        eprintln!("{path} carries no prefill template; the compile branch does not run");
        return;
    };
    let template = graphs.get(prefill).unwrap();
    eprintln!(
        "prefill: index {} rows {} qmds {}",
        prefill,
        template.rows(),
        template.qmds()
    );
    assert!(
        template.rows() > 8,
        "a prefill template holds more than a window"
    );
    // The template's own live sources, which is what the recorder looks an
    // Entry up by; the prompt role names a different set.
    let mut live = std::collections::BTreeSet::new();
    for q in 0..template.qmds() {
        let w = template.qmd(q).unwrap().words;
        if w[39] != 0 && w[40] & 0xffff != 0 && w[41] & 0xffff != 0 {
            live.insert(w[39]);
        }
    }
    eprintln!("distinct live sources: {}", live.len());
    assert!(live.len() > 1, "the template launches more than one kernel");
    // The round's own choice, from the recorder's rule: a window first, then
    // the prefill a wider round needs, taking the fewest rows that hold it.
    // This is `FlashSlot::template_for`'s decision, reproduced against the same
    // Image so the rule is checked where the kind exists.
    let choose = |rows: u32| -> Option<(u32, u32)> {
        for kind in [0u32, 4u32] {
            let mut best: Option<(u32, u32)> = None;
            for index in 0..graphs.count() {
                let t = graphs.get(index).unwrap();
                if t.kind() == kind && t.rows() >= rows && best.is_none_or(|(_, f)| t.rows() < f) {
                    best = Some((index, t.rows()));
                }
            }
            if best.is_some() {
                return best;
            }
        }
        None
    };
    // A window serves what it holds; a prefill is what makes a longer prompt
    // reachable at all, and above the widest template nothing is.
    let wide = graphs.get(prefill).unwrap().rows();
    assert_eq!(
        choose(wide).map(|(_, r)| r),
        Some(wide),
        "the prefill serves its own width"
    );
    if wide > 1 {
        assert_eq!(
            choose(wide - 1).map(|(_, r)| r),
            Some(wide),
            "and everything just under it, since no narrower prefill exists"
        );
    }
    assert_eq!(
        choose(wide + 1),
        None,
        "past the widest template is Capacity"
    );
    // `distinct live sources` above is why this test cannot also compile the
    // template through `flash_program.rs`'s entry set: the recorder matches an
    // Entry by its source VA, and a prefill launch names a source per program
    // bank, not one per prompt kernel. The boot path builds one Entry per
    // module for exactly that reason (`os/image/modules/upload.rs`).
    let _ = (
        Registry {
            entries: &[],
            functions: &[],
        },
        ProgramPayload::new,
    );
    let _ = Entry::after_module_upload;
}

#[test]
fn resident_cache_packs_original_blob_formats_with_unchanged_slot_and_part_identity() {
    let input = current();
    let model = flash::Model::parse(&input).unwrap();
    let mut entries = vec![u32::MAX; modelos_models::activation::MAX_CACHE_SLOTS];
    let named = model.cache_slots(&mut entries).unwrap() as usize;
    let mut offsets = vec![u64::MAX; entries.len()];
    let mut chunks =
        [modelos_core::model::CacheChunk::EMPTY; modelos_models::activation::MAX_CACHE_CHUNKS];
    let count = model
        .pack_cache(&entries[..named], &mut offsets, &mut chunks)
        .unwrap();
    let (
        mut next_slot,
        mut next_byte,
        mut mapped,
        mut payload,
        mut slot_padding,
        mut chunk_padding,
    ) = (0usize, 0u64, 0u64, 0u64, 0u64, 0u64);
    let experts = model.experts().experts();
    let mut formats = std::collections::BTreeSet::new();
    for chunk in &chunks[..count] {
        assert_eq!(chunk.first as usize, next_slot);
        assert!(chunk.offset >= next_byte);
        assert_eq!(chunk.offset % (2 << 20), 0);
        assert_eq!(chunk.bytes % (2 << 20), 0);
        assert!(chunk.slots > 0);
        let mut end = chunk.offset;
        for slot in chunk.first as usize..(chunk.first + chunk.slots) as usize {
            assert_eq!(offsets[slot], end);
            assert_eq!(offsets[slot] % 4096, 0);
            let entry = entries[slot];
            let format = model.experts().format(entry / experts).unwrap();
            let parts = model
                .expert_parts(entry / experts, entry % experts)
                .unwrap();
            formats.insert(format.bytes);
            let bytes = (format.bytes + 4095) & !4095;
            for part in parts {
                // Disk payload destination and GPU's slot base use exactly
                // the same packed address; original part offsets are intact.
                assert!(part.bytes > 0 && part.destination + part.bytes <= format.bytes);
                let destination = offsets[slot] - chunk.offset + part.destination;
                assert_eq!(chunk.offset + destination, offsets[slot] + part.destination);
                assert!(destination + part.bytes <= chunk.bytes);
                payload += part.bytes;
            }
            assert_eq!(
                parts.iter().map(|part| part.bytes).sum::<u64>(),
                format.bytes
            );
            slot_padding += bytes - format.bytes;
            end += bytes;
        }
        assert!(end <= chunk.offset + chunk.bytes);
        chunk_padding += chunk.offset + chunk.bytes - end;
        next_slot += chunk.slots as usize;
        next_byte = chunk.offset + chunk.bytes;
        mapped += chunk.bytes;
    }
    let fixed = named as u64 * model.live().plan.cache_blob;
    assert_eq!(next_slot, named);
    assert_eq!(payload + slot_padding + chunk_padding, mapped);
    assert!(formats.len() > 1 && mapped < fixed);
    assert!(offsets[named..].iter().all(|offset| *offset == u64::MAX));
    eprintln!("packed_cache slots={named} chunks={count} payload={payload} slot_padding={slot_padding} chunk_padding={chunk_padding} bytes={mapped} va_span={next_byte} old_fixed_bytes={fixed} saved={}", fixed-mapped);
}

#[test]
fn packed_cache_addresses_do_not_overlap_original_bank_aliases() {
    let input = current();
    let model = flash::Model::parse(&input).unwrap();
    let image = model.image();
    let mut entries = vec![u32::MAX; 16384];
    let named = model.cache_slots(&mut entries).unwrap() as usize;
    let mut offsets = vec![0; named];
    let mut chunks = [modelos_core::model::CacheChunk::EMPTY; 64];
    let count = model
        .pack_cache(&entries[..named], &mut offsets, &mut chunks)
        .unwrap();
    let mut aliases = Vec::new();
    for a in 0..image.program_aliases() {
        let alias = image.alias(a).unwrap();
        aliases.push((
            "program",
            alias.bank,
            alias.va,
            image.bank(alias.bank).unwrap().bytes,
        ));
    }
    for (class, tensors) in [("tensor", &image.tensors), ("control", image.controls())] {
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).unwrap();
            for a in 0..bank.aliases {
                let alias = tensors.alias(bank.alias + a).unwrap();
                aliases.push((class, b, alias.va, bank.bytes));
            }
        }
    }
    let base = model.live().plan.cache_base;
    let mut conflicts = Vec::new();
    for (c, chunk) in chunks[..count].iter().enumerate() {
        let va = base + chunk.offset;
        for &(class, bank, at, bytes) in &aliases {
            if va < at + bytes && at < va + chunk.bytes {
                conflicts.push((c, class, bank, va, chunk.bytes, at, bytes));
            }
        }
    }
    eprintln!(
        "packed_cache_address base={base:#x} chunks={count} aliases={} conflicts={conflicts:x?}",
        aliases.len()
    );
    assert!(conflicts.is_empty());
    // Use the same real VA broker as Residency, including the model's
    // logical driver windows. This failed before the chunk relocation.
    let mut addresses = memory::AddressReservations::<1024>::new(memory::Range {
        address: 0,
        bytes: 1 << 49,
    })
    .unwrap();
    for &(_, _, va, bytes) in &aliases {
        let align = if va % (2 << 20) == 0 && bytes % (2 << 20) == 0 {
            2 << 20
        } else {
            4096
        };
        addresses
            .reserve_at(memory::Range { address: va, bytes }, align)
            .unwrap();
    }
    let context = image.graphs.context().unwrap();
    let end = (context.local_window + (1 << 32)).min(context.shared_window);
    addresses
        .reserve_at(
            memory::Range {
                address: context.local_window,
                bytes: end - context.local_window,
            },
            4096,
        )
        .unwrap();
    addresses
        .reserve_at(
            memory::Range {
                address: context.shared_window,
                bytes: 1 << 32,
            },
            4096,
        )
        .unwrap();
    for chunk in &chunks[..count] {
        addresses
            .reserve_at(
                memory::Range {
                    address: base + chunk.offset,
                    bytes: chunk.bytes,
                },
                2 << 20,
            )
            .unwrap();
    }
}

#[test]
fn program_overlap_uses_physical_offsets_of_submapping_aliases() {
    use modelos_core::gpu::program::overlap;
    let mut owner = Owner::new();
    let whole = owner.map(0x6000000000, 16384);
    let left = owner.part(&whole, 4096, 8192, 0x6100000000);
    let right = owner.part(&whole, 8192, 4096, 0x6200000000);
    let first = MappedRange::new(&left, 0, 4096).unwrap();
    let second = MappedRange::new(&right, 0, 4096).unwrap();
    assert!(!overlap(first, second));
    assert!(!overlap(second, first));
    let shared = MappedRange::new(&left, 4096, 64).unwrap();
    assert!(overlap(shared, second));
    assert!(overlap(second, shared));
    let canonical = MappedRange::new(&whole, 8192, 64).unwrap();
    assert!(overlap(canonical, shared));
    assert!(overlap(shared, canonical));
    owner.unmap(right);
    owner.unmap(left);
    owner.retire(whole);
}

#[test]
fn composed_decode_inputs_match_the_captured_launches() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        use flash::arch::{self, window_input as B};
        use modelos_core::model::graph::{Graph, Places, MAX_BUFFERS};
        struct OriginalPorts<'a,'image>(&'a flash::Model<'image>);
        impl Places for OriginalPorts<'_, '_> {
            fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> { panic!("input graph reads no weights") }
            fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> { panic!("input graph reads no state") }
            fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                use flash::vocabulary as V;
                let p=&self.0.live().roles;
                let p=match role {V::NATIVE_WINDOW_TOKENS=>p.tok,V::NATIVE_WINDOW_STEPS=>p.step,V::NATIVE_WINDOW_POSITIONS=>p.pos,_=>panic!("unexpected source input role")};
                Ok((p.va,p.bytes))
            }
        }
        let data = current();
        let model = flash::Model::parse(&data).unwrap();
        let mut owner = Owner::new();
        let flash_registry::Modules { modules, code, indices, mut templates, max_local } =
            flash_registry::modules(&model, &mut owner);
        let frame = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 8192);
        let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
        let (entries, functions) = flash_registry::register(&model, &indices, &modules,
            &code, &mut templates, frame.virtual_address(), &windows);
        let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
        let local_map = owner.map(0x6000000000, local_bytes);
        let local = LocalStorage { address: local_map.virtual_address(), bytes: local_map.bytes(),
            bytes_per_thread: max_local, tpc_slots: 512 };
        let ports = &model.live().roles;
        let lo = [ports.tok.va, ports.step.va, ports.pos.va].into_iter().min().unwrap() & !4095;
        let hi = [ports.tok, ports.step, ports.pos].into_iter().map(|p| p.va + p.bytes).max().unwrap();
        let input = owner.map_in(Tier::Ram, lo, hi - lo);
        let arena = owner.map(0x9000000000, 1 << 20);
        let schema = modelos_core::memory::Bank::new(&[], 1, 0).unwrap();
        let bank = unsafe { modelos_core::image::BankBinding::after_activation(schema, &[]) }.unwrap();
        let mut operands: Vec<_> = code.iter().collect();
        operands.extend([&input, &arena, &local_map]);
        let copy_role = model.prompt().routing_roles().unwrap().0[6];
        let kernel = model.prompt().kernel(copy_role).unwrap().unwrap();
        let module = model.prompt().module(kernel.module).unwrap();
        let pc_offset = gpu::Cubin::parse(module).unwrap().kernel(kernel.name).unwrap().program_file_offset().unwrap();
        let controls = model.image().controls();
        // Read the captured constant through its existing typed initializer
        // metadata. No capture or private copy of model state is produced.
        let captured_parameters = |address: u64| -> &[u8] {
            for i in 0..controls.maps() {
                let alias = controls.alias(i).unwrap();
                let b = controls.bank(alias.bank).unwrap();
                if address < alias.va || address + 20 > alias.va + b.bytes { continue; }
                let offset = address - alias.va;
                for j in b.first..b.first + b.count {
                    let span = controls.span(j).unwrap();
                    if span.offset <= offset && offset + 20 <= span.offset + span.bytes {
                        assert_eq!(span.kind, 1);
                        let at = (span.source + offset - span.offset) as usize;
                        return &data[at..at + 20];
                    }
                }
            }
            panic!("captured input parameters are initialized")
        };
        let mut source = File::open(parts_path()).unwrap();
        let mut container = [0; 512]; source.read_exact(&mut container).unwrap();
        let program_origin = u64::from_le_bytes(container[32..40].try_into().unwrap());
        for index in 0..model.image().graphs.count() {
            let reference = model.image().graphs.get(index).unwrap();
            if reference.kind() != modelos_core::image::TEMPLATE_WINDOW { continue; }
            let rows = reference.rows();
            let mut bytes = vec![0; arch::GRAPH_BYTES];
            let n = arch::decode_inputs(&model, model.live().max_tokens, &mut bytes).unwrap();
            let graph = Graph::parse(&bytes[..n]).unwrap();
            let mut offsets = [0; MAX_BUFFERS];
            assert!(graph.layout(rows, &mut offsets).unwrap() <= arena.bytes());
            let work = [Work { handle: Handle { slot: 0, generation: 1 }, request: 1,
                position: 0, token: 1, count: rows }];
            let mut descriptors = vec![0; 1 << 20]; let mut push = vec![0; 1024];
            let signal = UnsafeCell::new(0);
            let program = model.compile_graph(&graph, 0..1, 1 << arch::segment::PRELUDE,
                rows, arena.virtual_address(), &OriginalPorts(&model), &[], &[], &bank, None,
                Registry { entries: &entries, functions: &functions },
                staging(&frame, &mut descriptors, &mut push, &signal, local),
                Key { program: 700, segment: 0, bindings: 0 }, &work, &operands).unwrap();
            let actual = active_arguments(&model, &program, &frame, &entries);
            let actual_qmds = active_qmds(&program, &frame);
            assert_eq!(actual.len(), 3);
            let mut launches: Vec<_> = (0..reference.qmds()).filter_map(|i| {
                let w = reference.qmd(i).unwrap().words;
                (w[39] != 0 && w[40] & 65535 != 0 && w[41] & 65535 != 0)
                    .then(|| (reference.rank(i).unwrap(), w))
            }).collect();
            launches.sort_by_key(|(rank, _)| *rank);
            for (i, buffer) in [B::TOKENS, B::STEPS, B::POSITIONS].into_iter().enumerate() {
                let w = &launches[i].1;
                let pc = (u64::from(w[32]) << 4) | (u64::from(w[33] & 0x1fffff) << 36);
                let alias = (0..model.image().program_aliases()).map(|j| model.image().alias(j).unwrap())
                    .find(|a| pc >= a.va && pc + 96 <= a.va + model.image().bank(a.bank).unwrap().bytes).unwrap();
                source.seek(SeekFrom::Start(program_origin + model.image().bank(alias.bank).unwrap().source + pc - alias.va)).unwrap();
                let mut head = [0; 96]; source.read_exact(&mut head).unwrap();
                assert_eq!(&head, &module[pc_offset..pc_offset + 96], "same original kernel");
                let cb0 = (u64::from(w[42]) << 6) | (u64::from(w[43] & 0x7ffff) << 38);
                let mut expected = captured_parameters(cb0 + 0x380).to_vec();
                expected[..8].copy_from_slice(&(arena.virtual_address() + offsets[buffer as usize]).to_le_bytes());
                assert_eq!(actual[i], (copy_role, expected.as_slice()), "window rows {rows}, input {i}");
                for field in [18, 39, 40, 41] {
                    assert_eq!(actual_qmds[i][field], w[field], "launch shape field {field}");
                }
            }
            // The same architecture can lay out a capacity absent from this
            // capture; full position planes depend on capacity, not active T.
            let n = arch::decode_inputs(&model, 13, &mut bytes).unwrap();
            let independent = Graph::parse(&bytes[..n]).unwrap();
            assert_eq!(independent.buffer_bytes(B::TOKENS, 9).unwrap(), 9 * 4);
            assert_eq!(independent.buffer_bytes(B::STEPS, 9).unwrap(), 9 * 16);
            let g = model.prompt().weights().geometry().unwrap();
            assert_eq!(independent.buffer_bytes(B::POSITIONS, 9).unwrap(),
                u64::from(13 * (g.heads + g.kv_heads + g.idx_heads)) * 4);
            println!("composed decode input rows{rows}: three original kernels, arguments and grids match after destination binding; GPU execution emulated");
        }
        drop(operands); drop(entries); drop(functions);
        for mapping in code.into_iter().chain([frame, input, arena, local_map]) { owner.retire(mapping); }
    }).unwrap().join().unwrap();
}

/// Compare the composed E-9 graph against publication-versioned original
/// argument uploads. Differences are observations, not a numerical gate.
#[test]
fn composed_e9_launches_against_retained_post_prefill_roots() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        use modelos_core::model::graph::{Graph, Places};
        use serde_json::Value;
        let source = std::process::Command::new("python3").current_dir("/workspaces/repository")
            .arg("-c").arg(r#"
import json,struct
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
from kernels.capture.recording.decode import find_qmd
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('/workspaces/repository/kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'e9-post-prefill-r3/linked',r/'e9-post-prefill-r1/banks',r/'e9-post-prefill-r1/controls',kernel_modules=recipe['prefill_kernel_modules']+recipe['prefill_gemm_modules'])
p=a.programs['programs'][0]
indices={struct.unpack_from('<Q',a.qmds,p['qmd_offset']+i*392)[0]:i for i in range(p['qmds'])}
roots=[]
for pub in p['publications']:
 for span in pub['push']:
  for _,_,address in find_qmd(a.qmds[span['source_offset']:span['source_offset']+span['bytes']],any_geometry=True):roots.append(indices[address])
calls=a.invocations(p['name'],ordinals=set(roots))
named={c['qmd']:c for c in calls}
result=[];begun=False;appends=0
for i in roots:
 c=named.get(i)
 if c is None:continue
 if 'iota_kernel' in c['name']:begun=True
 if not begun:continue
 size=max((off+n for _,off,n in c['layout']),default=0)
 data=a.parameter_bytes(next(pub for pub in p['publications'] if pub['seq']==c['publication']),c['constant0']+0x380,size)
 result.append(dict(name=c['name'],grid=c['grid'],block=c['block'],parameters=list(data)))
 if '16kv_append_kernel' in c['name']:
  appends+=1
  if appends==2:break
print(json.dumps(result))
"#).output().unwrap();
        assert!(source.status.success(),"{}",String::from_utf8_lossy(&source.stderr));
        let reference:Vec<Value>=serde_json::from_slice(&source.stdout).unwrap();
        let data=current();let model=flash::Model::parse(&data).unwrap();
        let prompt=model.prompt();let weights=prompt.weights();
        let mut owner=Owner::new();
        let flash_registry::Modules {modules,code,indices,mut templates,max_local}=flash_registry::modules(&model,&mut owner);
        let windows=DriverWindows{shared:0x5000000000,local:0x5800000000};
        let (entries,functions)=flash_registry::register(&model,&indices,&modules,&code,&mut templates,0x4000000000,&windows);
        let registry=Registry{entries:&entries,functions:&functions};
        let mut graph_bytes=vec![0;flash::arch::GRAPH_BYTES];
        let used=flash::arch::draft_kv(&model,1728,170,weights.draft_options().unwrap(),&mut graph_bytes).unwrap();
        let graph=Graph::parse(&graph_bytes[..used]).unwrap();
        let mut offsets=[0;modelos_core::model::graph::MAX_BUFFERS];
        let arena_bytes=graph.layout(1728,&mut offsets).unwrap();
        let arena=owner.map(0xa000000000,arena_bytes);
        let ports=owner.map(0xa800000000,(128<<20)+32);
        // Use the selected Image's actual aliases for state, norms, tables
        // and learned tensors. Only graph scratch and input staging are new.
        let ts=&model.image().tensors;
        let mut mappings=Vec::new();
        for i in 0..ts.maps() {
            let a=ts.alias(i).unwrap();let b=ts.bank(a.bank).unwrap();
            mappings.push(owner.map(a.va,b.bytes));
        }
        let state_maps:Vec<_>=mappings.iter().collect();
        let bank=unsafe {modelos_core::image::BankBinding::after_activation(model.slot_schema(0).unwrap(),&state_maps)}.unwrap();
        let mut operands=state_maps.clone();operands.extend([&arena,&ports]);
        struct Inputs<'a> {model:&'a flash::Model<'a>,ports:&'a Mapping,rows:u32}
        impl Places for Inputs<'_> {
            fn weight(&self,_:u32,role:u32)->modelos_core::Result<(u64,u64)> {
                let w=self.model.prompt().weights().draft_tensor(role)?;
                let size=match w.kind {0=>4*u64::from(w.ne0)*u64::from(w.ne1),30=>2*u64::from(w.ne0)*u64::from(w.ne1),8=>u64::from(w.ne0/32)*34*u64::from(w.ne1),_=>unreachable!()};
                Ok((if w.kind==8 {w.native}else{w.data},size))
            }
            fn state(&self,_:u32)->modelos_core::Result<(u64,u64)>{unreachable!()}
            fn live(&self,_:u32,role:u32)->modelos_core::Result<(u64,u64)> {
                use flash::vocabulary::*;
                let (offset,size)=match role {MTP_NEXT_TOKENS=>(0,u64::from(self.rows)*4),MTP_RESIDUAL=>(1<<20,u64::from(self.rows)*40960),MTP_BOUNDS=>(100<<20,16),MTP_MMQ_FIXUP=>(104<<20,24<<20),_=>unreachable!()};
                Ok((self.ports.virtual_address()+offset,size))
            }
        }
        let frame=owner.map(0x7000000000, (1<<20)+4096+4);
        let (_,local_bytes)=LocalStorage::requirements(max_local,512).unwrap();
        let local_map=owner.map(0x6000000000,local_bytes);
        let local=LocalStorage {address:local_map.virtual_address(),bytes:local_map.bytes(),bytes_per_thread:max_local,tpc_slots:512};
        let mut stage=vec![0;1<<20];let mut push=vec![0;1024];let signal=UnsafeCell::new(0);
        let mut reference_at=0;let mut comparisons=0;let mut mismatches=0;
        let mut rebound=std::collections::BTreeMap::new();
        for (rows,position,setup) in [(1728,1,true),(1221,1729,false)] {
            let work=[Work{handle:Handle{slot:0,generation:1},request:1,position,token:7,count:rows}];
            let input=Inputs{model:&model,ports:&ports,rows};
            let p=model.compile_graph(&graph,0..1,(1<<flash::arch::segment::MTP)|if setup {1<<flash::arch::segment::MTP_SETUP}else{0},rows,arena.virtual_address(),&input,&[],&[],&bank,None,registry,staging(&frame,&mut stage,&mut push,&signal,local),Key{program:1,segment:position,bindings:1},&work,&operands).unwrap();
            let actual=active_arguments(&model,&p,&frame,&entries);let qmds=active_qmds(&p,&frame);
            let mut used=std::collections::BTreeSet::new();
            for (i,(index,args)) in actual.iter().enumerate() {
                let name=prompt.kernel(*index).unwrap().unwrap().name;
                // Library GEMM selection differs with batch size. Compare
                // shared source kernels in their original order and report
                // the unmatched original/selected library variants separately.
                let matched=(reference_at..reference.len()).find(|&j|reference[j]["name"].as_str()==Some(name));
                let Some(j)=matched else {continue};
                if !used.insert(j) {continue;}
                reference_at=j+1;
                let r=&reference[j];
                let mut expected:Vec<u8>=r["parameters"].as_array().unwrap().iter().map(|v|v.as_u64().unwrap() as u8).collect();
                let pointers:&[usize]=if name.contains("iota_kernel"){&[0]}
                    else if name.contains("embed_rows_kernel"){&[24,40]}
                    else if name.contains("rms_rows_kernel"){&[0]}
                    else if name.contains("quantize_mmq_q8_1"){&[0,16]}
                    else if name.contains("mul_mat_qIL"){&[8,16,24,32,40]}
                    else if name.contains("add_streams_broadcast"){&[0,8,16]}
                    else if name.contains("gr_norm_rs_kernel"){&[0,24,32]}
                    else if name.contains("gr_silu_kernel"){&[0,8]}
                    else if name.contains("gr_mix_r_kernel"){&[0,8,24,32,56]}
                    else if name.contains("rope_kernel"){&[0]}
                    else if name.contains("fwht256_kernel"){&[0,8]}
                    else if name.contains("16kv_append_kernel"){&[0,8]}
                    else {continue};
                for &at in pointers {
                    let old=u64::from_le_bytes(expected[at..at+8].try_into().unwrap());
                    let new=u64::from_le_bytes(args[at..at+8].try_into().unwrap());
                    if old==0 {continue;}
                    if let Some(prior)=rebound.insert(old,new) {assert_eq!(prior,new,"consistent scratch rebinding");}
                    expected[at..at+8].copy_from_slice(&new.to_le_bytes());
                }
                // CUDA copies unnamed alignment holes too; those bytes are
                // not arguments. Compare only the original ELF parameter fields.
                let entry=prompt.kernel(*index).unwrap().unwrap();
                let cubin=gpu::Cubin::parse(prompt.module(entry.module).unwrap()).unwrap();
                let kernel=cubin.kernel(entry.name).unwrap();
                let mut fields=vec![false;args.len()];
                for field in kernel.parameters() {
                    let field=field.unwrap();
                    fields[field.offset as usize..field.offset as usize+field.bytes as usize].fill(true);
                }
                for (at,declared) in fields.iter().enumerate() {if !declared {expected[at]=args[at];}}
                let q=&qmds[i];
                let grid=[q[39],q[40]&65535,q[41]&65535];let block=[q[34]&65535,q[34]>>16,q[35]&255];
                let wanted_grid:Vec<_>=r["grid"].as_array().unwrap().iter().map(|v|v.as_u64().unwrap() as u32).collect();
                let wanted_block:Vec<_>=r["block"].as_array().unwrap().iter().map(|v|v.as_u64().unwrap() as u32).collect();
                let mismatch=expected!=*args || grid.as_slice()!=wanted_grid || block.as_slice()!=wanted_block;
                if mismatch {println!("E9 source difference rows{rows} {name}: words{:?} grid{grid:?}/{wanted_grid:?} block{block:?}/{wanted_block:?}", expected.chunks(4).zip(args.chunks(4)).enumerate().filter(|(_, (a,b))|a!=b).map(|(i,(a,b))|(i*4,a.to_vec(),b.to_vec())).collect::<Vec<_>>());}
                comparisons+=1;mismatches+=usize::from(mismatch);
            }
            println!("E9 rows{rows}: composed{} kernels; named source comparisons{} cumulative differences{}; library variants/driver-copy descriptors remain separate",actual.len(),comparisons,mismatches);
        }
        assert!(comparisons>30,"both actual source batches were decoded");
        drop(operands);drop(bank);drop(state_maps);
        for m in mappings {owner.retire(m);}
        for m in [local_map,frame,ports,arena] {owner.retire(m);}
        for m in code {owner.retire(m);}
    }).unwrap().join().unwrap();
}

/// Retained Strata prefill roots, independently of our launch builders.
/// Pointer changes bind graph scratch; numerical/variant differences remain
/// observations, as required by the reference-comparison contract.
fn compare_original_prompt_attention(
    model: &flash::Model<'_>,
    compiled: &flash::program::Program<'_, '_>,
    frame: &Mapping,
    entries: &[Entry<'_>],
    section: &str,
) {
    let source = std::process::Command::new("python3")
        .current_dir("/workspaces/repository").arg("-c").arg(r#"import json,struct,sys
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
from kernels.capture.recording.decode import find_qmd
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
section=sys.argv[1]
limit=28 if section=='gdn' else 400
witness='prompt-prefix-witness' if section=='gdn' else 'prompt-qsa-witness'
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/witness/'linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules']+recipe['prefill_gemm_modules'])
p=a.programs['programs'][0]
indices={struct.unpack_from('<Q',a.qmds,p['qmd_offset']+i*392)[0]:i for i in range(p['qmds'])}
roots=[]
for pub in p['publications']:
 for span in pub['push']:
  for _,_,address in find_qmd(a.qmds[span['source_offset']:span['source_offset']+span['bytes']],any_geometry=True):
   if address in indices: roots.append(indices[address])
calls=a.invocations(p['name'],ordinals=set(roots[:limit]))
named={c['qmd']:c for c in calls}
out=[]
for order,i in enumerate(roots[:limit]):
 c=named.get(i)
 if not c:continue
 size=max((off+n for _,off,n in c['layout']),default=0)
 pub=next((v for v in p['publications'] if v['seq']==c['publication']),None)
 raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
 out.append(dict(order=order,name=c['name'],grid=c['grid'],block=c['block'],parameters=list(raw)))
if section=='qsa':
 first=next(i for i,c in enumerate(out) if 'rope_kernel' in c['name'])
 start=max(i for i,c in enumerate(out[:first]) if 'gr_silu_kernel' in c['name'])
 attn=next(i for i,c in enumerate(out[first:],first) if 'prompt_attn' in c['name'])
 end=next(i for i,c in enumerate(out[attn:],attn) if 'gr_write_norm' in c['name'])
 out=out[start:end+1]
elif section=='ffn':
 start=next(i for i,c in enumerate(out) if 'gr_write_norm' in c['name'])+1
 end=next(i for i,c in enumerate(out[start:],start) if 'gr_write_kernel' in c['name'])
 out=out[start:end+1]
print(json.dumps(out))
"#)
        .arg(section)
        .output().unwrap();
    assert!(
        source.status.success(),
        "{}",
        String::from_utf8_lossy(&source.stderr)
    );
    let reference: Vec<serde_json::Value> = serde_json::from_slice(&source.stdout).unwrap();
    let actual = active_arguments(model, compiled, frame, entries);
    let qmds = active_qmds(compiled, frame);
    let mut at = 0;
    let mut compared = 0;
    let mut different = 0;
    let mut bindings = std::collections::BTreeMap::new();
    for (i, (index, args)) in actual.iter().enumerate() {
        let entry = model.prompt().kernel(*index).unwrap().unwrap();
        let name = entry.name;
        let pointers: &[usize] = if name.contains("gr_norm_rs_kernel") {
            &[0, 24, 32, 40]
        } else if name.contains("gr_silu_kernel") {
            &[0, 8, 16]
        } else if name.contains("gr_upmix_cuda_kernel") {
            &[0, 16, 24, 40, 48, 56, 64]
        } else if name.contains("gdn_gates_kernel") {
            &[0, 24, 32]
        } else if name.contains("gdn_conv_tiled_kernel") {
            &[8, 24]
        } else if name.contains("gdn_conv_hist_kernel") {
            &[8]
        } else if name.contains("gdn_l2_kernel") {
            &[0]
        } else if name.contains("gdn_chunk_prep_kernel") {
            &[0, 8, 16, 24, 32, 40]
        } else if name.contains("gdn_chunk_scan_kernel") {
            &[8, 16, 24, 32, 40, 48]
        } else if name.contains("gdn_out_norm_kernel") {
            &[0, 24, 32]
        } else if name.contains("gr_write_norm_rs_kernel") {
            &[0, 8, 16, 48, 56, 64]
        } else if name.contains("rms_rows_kernel") || name.contains("rope_kernel") {
            &[0]
        } else if name.contains("fwht256_kernel")
            || name.contains("16kv_append_kernel")
            || name.contains("split_q_kernel")
        {
            &[0, 8]
        } else if name.contains("append_blocks") || name.contains("append_tail") {
            &[0]
        } else if name.contains("block_scores_tc_kernel") {
            &[8, 16, 48]
        } else if name.contains("block_scores_tail_kernel") {
            &[8, 16, 32]
        } else if name.contains("block_topk_reg_kernel") {
            &[0, 8, 32]
        } else if name.contains("prompt_attn_i8v3_kernel") {
            &[0, 80, 88, 112]
        } else if name.contains("gate_attn_kernel")
            || name.contains("route_kernel")
            || name.contains("swiglu_pair_kernel")
            || name.contains("gr_write_kernel")
        {
            &[0, 8, 16]
        } else if name.contains("moe_combine4_kernel") {
            &[0, 8, 16, 24, 32, 40]
        } else {
            continue;
        };
        let matched = (at..reference.len()).find(|&j| reference[j]["name"].as_str() == Some(name));
        let Some(j) = matched else { continue };
        at = j + 1;
        let r = &reference[j];
        let mut expected: Vec<u8> = r["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        assert_eq!(
            expected.len(),
            args.len(),
            "same original entry's argument extent"
        );
        for &offset in pointers {
            let old = u64::from_le_bytes(expected[offset..offset + 8].try_into().unwrap());
            let new = u64::from_le_bytes(args[offset..offset + 8].try_into().unwrap());
            if old == 0 {
                continue;
            }
            if let Some(prior) = bindings.insert(old, new) {
                assert_eq!(prior, new, "consistent source scratch binding");
            }
            expected[offset..offset + 8].copy_from_slice(&new.to_le_bytes());
        }
        let cubin = gpu::Cubin::parse(model.prompt().module(entry.module).unwrap()).unwrap();
        let kernel = cubin.kernel(name).unwrap();
        let mut fields = vec![false; args.len()];
        for f in kernel.parameters() {
            let f = f.unwrap();
            fields[f.offset as usize..(f.offset + f.bytes) as usize].fill(true);
        }
        for (offset, field) in fields.iter().enumerate() {
            if !field {
                expected[offset] = args[offset];
            }
        }
        let q = &qmds[i];
        let grid = [q[39], q[40] & 65535, q[41] & 65535];
        let block = [q[34] & 65535, q[34] >> 16, q[35] & 255];
        let rgrid: Vec<_> = r["grid"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let rblock: Vec<_> = r["block"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let mismatch = expected != *args || grid.as_slice() != rgrid || block.as_slice() != rblock;
        if mismatch {
            let words: Vec<_> = expected
                .chunks(4)
                .zip(args.chunks(4))
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, (a, b))| (i * 4, a.to_vec(), b.to_vec()))
                .collect();
            println!("prompt attention source difference {name}: words{words:?} grid{grid:?}/{rgrid:?} block{block:?}/{rblock:?}");
        }
        compared += 1;
        different += usize::from(mismatch);
    }
    assert!(compared > 0, "actual source launches were decoded");
    println!("prompt {section} retained source: {compared} shared launches, {different} differences; dense library variants remain separate");
}
