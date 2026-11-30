// SPDX-License-Identifier: MIT
//! Actual Flash Image bindings, capture order and composed decode arguments.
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
    step::{Device, Node, Status, Step},
    Handle, Work,
};
use modelos_models::flash::{
    self,
    decision,
    program::{Entry, Registry},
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
fn current() -> Vec<u8> {
    let mut f = File::open(paths::flash_parts()).unwrap();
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
    batch: &[Work],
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
    let mut step = Step::<1>::new(
        1024,
        &[Node {
            device: 0,
            op: compiled.op(),
            after: &[],
        }],
        batch,
    )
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
}
// Actual CpuQueue + GpuDevice and ONE two-Op Step. CPU math, H production
// and GPU release are emulated. The actual worker gate and release ports run;
// this is not original CPU Expert mathematics or physical GPU execution.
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
            &model,
            std::slice::from_raw_parts_mut(cpu, native_layout.frame.size()),
        )
    }
    .unwrap();
    unsafe { frame.bind_mapping(frame_range) }.unwrap();
    let (composition, native) = frame.finish(graph, arena_range).unwrap();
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
            let strategies = vec![mode as u32; g.layers as usize];
            let targets = split.repeat(g.layers as usize);
            unsafe { composition.join_bank().publish(&strategies, &targets, g.experts as usize) }.unwrap();
            let policy = unsafe {
                composition.publish_join(layer, rows, &[], &[], 0, 0, &[])
            }.unwrap();
            split.fill(Target::Cpu as u32);
            assert_eq!(policy.table.strategy, mode);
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
        H::JoinWriter,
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
                    modelos_models::flash::vocabulary::StateBanks::One(&bank),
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
                    &work,
                    &operands,
                    &[],
                    modelos_models::flash::vocabulary::MtpRows::all(rows),
                )
                .unwrap();
            let active = active_arguments(model, &program, &command_frame, registry.entries);
            assert_eq!(program.recording().kernels as usize, active.len());
            for address in [
                composition
                    .buffer(flash::arch::buffer::ROUTE_IDS, rows)
                    .unwrap()
                    .address(),
                composition.device(D::JoinBounds).unwrap().address(),
            ] {
                assert!(active.iter().any(|(_, args)| {
                    args.windows(8).any(|field| field == address.to_le_bytes())
                }), "production Join graph retains route input {address:#x}");
            }
            assert_eq!(
                (program.recording().roots, program.recording().copies),
                (1, 6),
                "one graph root, policy tier publication and five integer readbacks"
            );
            assert!(program
                .push_words()
                .ends_with(&gpu::dma::semaphore(program.release(), 91, false).unwrap()));
            assert!(unsafe { program.submission(&[&command_frame]) }.is_err());
            drain_program(&program, &operands, &signal, &work);
            drop(program);
            for (registry, operands) in [
                (
                    Registry { entries: &[], functions: registry.functions },
                    operands.as_slice(),
                ),
                (registry, &[][..]),
            ] {
                assert!(model
                    .compile_graph(
                        &graph,
                        0..1,
                        1 << flash::arch::segment::JOIN_ROWS,
                        rows,
                        arena.virtual_address(),
                        &composition,
                        &[],
                        &[],
                        modelos_models::flash::vocabulary::StateBanks::One(&bank),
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
                        &work,
                        operands,
                        &[],
                        modelos_models::flash::vocabulary::MtpRows::all(rows),
                    )
                    .is_err(), "production Join cannot record without its entries and operands");
            }
            println!("composed Flash Join rows{rows}: production route inputs, one root, policy copy + five fenced readbacks; CPU only");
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
        let strategies = vec![modelos_core::model::join::Strategy::Scan as u32; g.layers as usize];
        let targets = vec![modelos_core::model::join::Target::Probe as u32;
            g.layers as usize * g.experts as usize];
        unsafe { composition.join_bank().publish(&strategies, &targets, g.experts as usize) }.unwrap();
        let policy = unsafe { composition.publish_join(0, 2, &[], &[], 0, 0, &[]) }.unwrap();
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
                        modelos_models::flash::vocabulary::StateBanks::One(&bank),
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
                        &work,
                        &retained,
                        &[],
                        modelos_models::flash::vocabulary::MtpRows::all(2),
                    )
                    .unwrap()
            };
            drop(sources); // Source proof arrays are only recording scratch.
            assert_eq!(program.recording().kernels, 0);
            assert_eq!(program.recording().copies, count as u32);
            assert!(
                !unsafe { program.submission(&retained) }
                    .unwrap()
                    .requires_compute(),
                "production scan staging contains only copy/acquire commands"
            );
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
                    w[..17] == copy
                        && gpu::launch::acquire_pushbuffer(release, w[14])
                            .is_ok_and(|a| w[17..] == a)
                });
                assert!(
                    found,
                    "full Expert {first}+{i} blob, independent of routing"
                );
            }
            drain_program(&program, &retained, &signal, &work);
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
                        .compile_graph(
                            &graph,
                            0..1,
                            1 << flash::arch::segment::INPUT,
                            rows,
                            arena.virtual_address(),
                            &composition,
                            &[],
                            &[],
                            modelos_models::flash::vocabulary::StateBanks::One(&bank),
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
                .build();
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
                drain_program(&program, retained, &signal, &work);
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
        use flash::{
            expert::{Gather, Group},
            vocabulary::{ExpertOp, GroupPlan},
        };
        use flash::runtime::ResidentSources;
        let f = model.experts().format(0).unwrap();
        let offsets = [128, ((f.bytes + 4095) & !4095) + 256];
        let cache_map = owner.map(model.live().plan.cache_base, offsets[1] + f.bytes);
        let chunks = [modelos_core::model::CacheChunk {
            first: 0,
            slots: 2,
            offset: 0,
            bytes: cache_map.bytes(),
        }];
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
            ResidentSources::after_activation(
                model,
                table,
                &offsets,
                2,
                &chunks,
                &cache_operands,
            )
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
        let ops = [ExpertOp::Group(Group {
            gather: Gather {
                layer: 0,
                phase: flash::mmq::Phase::GateUp,
                blobs: &sources,
                gate_up: p.gate_up.buffers.weights,
                down: p.down.buffers.weights,
            },
            product: p.gate_up,
        })];
        let plans = [GroupPlan {
            join: None,
            layer: 0,
            table: composition.host(H::Bounds).unwrap(),
            routed: composition.host(H::Routed).unwrap(),
            slots: composition.host(H::Slots).unwrap(),
            ops: &ops,
            exchange: None,
        }];
        let binding =
            modelos_core::image::BankBinding::new(modelos_core::memory::Bank::identity(), &[])
                .unwrap();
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
            .compile_graph(
                &graph,
                0..1,
                1 << flash::arch::segment::GROUPS,
                1,
                arena.virtual_address(),
                &composition,
                &plans,
                &[],
                modelos_models::flash::vocabulary::StateBanks::One(&binding),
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
                &work,
                &cache_operands,
                &[],
                modelos_models::flash::vocabulary::MtpRows::all(1),
            )
            .unwrap();
        let args = active_arguments(model, &compiled, &command_frame, registry.entries);
        assert_eq!(args[0].0, 48, "production graph records the resident gather");
        assert_eq!(
            u64::from_le_bytes(args[0].1[..8].try_into().unwrap()),
            cache_map.virtual_address() + offsets[0]
        );
        drain_program(&compiled, &cache_operands, &signal, &work);
        drop(compiled);
        drop(plans);
        drop(ops);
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
            ResidentSources::after_activation(
                model,
                table,
                &offsets,
                1,
                &chunks,
                &cache_operands,
            )
        }
        .unwrap();
        assert!(unsafe { short.blob(0, 42) }.unwrap().is_none());
        let invalid_offsets = [offsets[0], offsets[1] + f.bytes * 10];
        let invalid = unsafe {
            ResidentSources::after_activation(
                model,
                table,
                &invalid_offsets,
                2,
                &chunks,
                &cache_operands,
            )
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
        let input = composition.expert_input(0, rows).unwrap();
        assert_eq!(
            (input.layer, input.phase, input.active_rows),
            (0, flash::mmq::Phase::GateUp, rows)
        );
        assert_eq!(
            input.input.address(),
            composition
                .buffer(flash::arch::buffer::MIXED, rows)
                .unwrap()
                .address()
        );
        assert_eq!(
            input.slots.unwrap().address(),
            composition.host(H::Slots).unwrap().address()
        );
        assert_eq!(
            input.output.address(),
            composition.device(D::QuantizedInput).unwrap().address()
        );
        for group in groups {
            let p = composition.expert_group(model, 0, rows, group).unwrap();
            assert_eq!(p.gate_up.total_rows, rows * g.top_k);
            assert_eq!(p.down.total_rows, group.rows);
            assert_eq!(p.hidden.active_rows, group.rows);
            for product in [p.gate_up, p.down] {
                assert_eq!(product.total_rows, if product.phase == flash::mmq::Phase::GateUp {
                    rows * g.top_k
                } else {
                    group.rows
                });
                assert_eq!(
                    product.buffers.bounds.address(),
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
                    assert_eq!(product.buffers.output.address(), expected);
                    assert_eq!(product.buffers.output.mapping().object(), object);
                    assert_eq!(
                        product.buffers.output.bytes(),
                        u64::from(group.rows) * u64::from(g.n) * 4
                    );
                }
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
    let data = current();
    let model = flash::Model::parse(&data).unwrap();
    let mut owner = Owner::new();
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
    let _composition_backing = composition_binding(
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
        let mut source = File::open(paths::flash_parts()).unwrap();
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
                rows, arena.virtual_address(), &OriginalPorts(&model), &[], &[], modelos_models::flash::vocabulary::StateBanks::One(&bank), None,
                Registry { entries: &entries, functions: &functions },
                staging(&frame, &mut descriptors, &mut push, &signal, local),
                Key { program: 700, segment: 0, bindings: 0 }, &work, &work, &operands, &[], modelos_models::flash::vocabulary::MtpRows::all(rows)).unwrap();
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
