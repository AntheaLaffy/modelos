// SPDX-License-Identifier: MIT
//! Full original-entry recipe with real MMU Object owners, emulated data.
use modelos_core::{
    image::{MappedPart, NativeBinding, NativeHeader},
    memory::state::transfer::MappedRange,
};
use modelos_models::qwen3_5::{
    commands::Command,
    forward::{Inputs, Tables, Wave},
    layers::Scratch,
    plan, sampling, state,
    workspace::{Buffer as B, Layout},
    Model, Op,
};
use std::collections::BTreeMap;
#[path = "support/hybrid_commands.rs"]
mod hybrid_commands;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[path = "support/model_modules.rs"]
mod model_modules;
#[path = "support/gpu_program.rs"]
mod support;
use hybrid_input::input;
fn drive_compiled(
    compiled: &modelos_models::qwen3::program::Compiled<'_, '_>,
    maps: &[&modelos_core::gpu::page_tables::Mapping],
    signal: &std::cell::UnsafeCell<u32>,
    serial: u64,
) {
    use modelos_core::{
        gpu::{
            channel::{Aliases, Channel, Pending},
            execution::{Flight, GpuDevice},
        },
        step::Device,
    };
    let submissions = [unsafe { compiled.submission(maps) }.unwrap()];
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
            modelos_core::memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut step = compiled.step(serial, 0).unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(userd[35], 1);
    assert_eq!(device.poll(), Ok(None));
    assert!(!step.is_drained());
    unsafe { core::ptr::write_volatile(signal.get(), 91) };
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert!(step.is_drained());
    assert!(device.into_channel().is_ok());
}
fn build_all(record: bool, cold: bool, bridge: bool) {
    build_modes(record, cold, bridge, false)
}
fn build_modes(record: bool, cold: bool, bridge: bool, verify: bool) {
    let (p, d, s) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let directory = h.bind(&d).unwrap();
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000, h.weights().bytes);
    let rotary = owner.map(0x1000000000, h.rotary().bytes);
    let parts = [
        MappedPart {
            more: &[],
            source: h.weights(),
            mapping: &weights,
        },
        MappedPart {
            more: &[],
            source: h.rotary(),
            mapping: &rotary,
        },
    ];
    let model = Model::bind(NativeBinding::new(directory, &parts).unwrap(), &s).unwrap();
    let state_layout = state::Layout::for_tokens(model.schema(), 64).unwrap();
    let layers: Vec<_> = (0..model.facts().layers)
        .map(|i| model.layer(i).unwrap())
        .collect();
    let mut code = Vec::new();
    let mut slots = Vec::new();
    let mut templates = Vec::new();
    let mut max_local = 16;
    let sources: Vec<_> = if record {
        model.programs().map(Result::unwrap).collect()
    } else {
        Vec::new()
    };
    let programs = modelos_core::image::Programs::Native(directory);
    let payload_bytes = if record {
        if verify {
            hybrid_input::preview_programs(h)
        } else {
            support::current(hybrid_input::image().to_str().unwrap()).2
        }
    } else {
        Vec::new()
    };
    let mut va = 0x8000000000;
    for (i, source) in sources.iter().enumerate() {
        let payload =
            modelos_core::image::ProgramPayload::new(h.programs(), &payload_bytes).unwrap();
        let c = modelos_core::gpu::Cubin::parse(payload.module(*source).unwrap()).unwrap();
        let bank = if source.function_only {
            0
        } else {
            let p = modelos_core::gpu::entry::requirements(
                c,
                std::str::from_utf8(source.entry).unwrap(),
            )
            .unwrap();
            max_local = max_local.max(p.local_bytes.div_ceil(16) * 16);
            p.constant0_bytes
        };
        templates.push(vec![0; bank]);
        let first = modelos_core::image::modules::upload::owner(&programs, i).unwrap();
        if first == i {
            let map = owner.map(va, c.image_bytes().unwrap() as u64);
            va += (map.bytes() + (2 << 20) - 1) & !((2 << 20) - 1);
            slots.push(code.len());
            code.push(map);
        } else {
            slots.push(slots[first]);
        }
    }
    let code_refs: Vec<_> = slots.iter().map(|&i| &code[i]).collect();
    let uploaded = if record {
        let payload =
            modelos_core::image::ProgramPayload::new(h.programs(), &payload_bytes).unwrap();
        Some(model_modules::upload(
            &mut owner,
            modelos_core::image::modules::upload::Modules::new(programs, payload, &code_refs)
                .unwrap(),
        ))
    } else {
        None
    };
    let frame = if record {
        Some(owner.map_in(modelos_core::memory::Tier::Ram, 0x6500000000, 1 << 20))
    } else {
        None
    };
    let windows = modelos_core::gpu::entry::DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let functions: Vec<_> = sources
        .iter()
        .enumerate()
        .filter(|(_, s)| s.function_only)
        .map(|(i, _)| uploaded.as_ref().unwrap().function(i).unwrap())
        .collect();
    let entries: Vec<_> = sources
        .iter()
        .zip(templates.iter_mut())
        .enumerate()
        .filter(|(_, (s, _))| !s.function_only)
        .map(|(i, (_, t))| {
            uploaded
                .as_ref()
                .unwrap()
                .entry(i, t, frame.as_ref().unwrap().virtual_address(), &windows)
                .unwrap()
        })
        .collect();
    let registry = modelos_core::image::modules::Registry {
        entries: &entries,
        functions: &functions,
    };
    let local_map = if record {
        Some(
            owner.map(
                0x6000000000,
                modelos_core::gpu::launch::LocalStorage::requirements(max_local, 512)
                    .unwrap()
                    .1,
            ),
        )
    } else {
        None
    };
    let local = modelos_core::gpu::launch::LocalStorage {
        address: local_map.as_ref().map_or(0, |m| m.virtual_address()),
        bytes: local_map.as_ref().map_or(0, |m| m.bytes()),
        bytes_per_thread: max_local,
        tpc_slots: 512,
    };
    let state = owner.map(0x2000000000, state_layout.bytes());
    let metadata = owner.map(0x3000000000, 65536);
    let at = |offset, bytes| MappedRange::new(&metadata, offset, bytes).unwrap();
    for rows in [1, 16] {
        if verify && rows == 1 {
            continue;
        }
        let layout = Layout::for_rows(model.schema(), rows).unwrap();
        let workspace = owner.map(0x4000000000, layout.bytes());
        let scratch_range = MappedRange::new(&workspace, 0, layout.bytes()).unwrap();
        let scratch = Scratch::bind(&model, rows, scratch_range).unwrap();
        #[cfg(not(modelos_observe_stages))]
        assert!(
            scratch.get(B::Observation).is_err(),
            "ordinary builds have no observation allocation"
        );
        let pages: Vec<Vec<u32>> = (0..if verify { 1 } else { rows })
            .map(|r| vec![r * 3 + 1, r * 3 + 2, r * 3 + 3])
            .collect();
        let sequences: Vec<_> = pages
            .iter()
            .map(|p| plan::Sequence {
                queries: if verify { 3 } else { 1 },
                pages: p,
                last_page: 1,
            })
            .collect();
        let mut q = vec![0; rows as usize + 1];
        let mut kv = q.clone();
        let mut output = q.clone();
        let mut merge = q.clone();
        let mut indices = vec![0; rows as usize * 3];
        let mut last = vec![0; rows as usize];
        let mut requests = vec![0; rows as usize * 2];
        let mut qt = requests.clone();
        let mut kt = requests.clone();
        let mut valid = vec![0; requests.len()];
        let mut chunk = 0;
        let mut total = 0;
        let summary = plan::Configuration {
            query_heads: 24,
            kv_heads: 4,
            query_tile: if verify { 64 } else { 16 },
            page_size: 1,
            cache_pages: 65,
            kv_chunk: Some(2),
        }
        .stage(
            &sequences,
            plan::Tables {
                query_indptr: &mut q,
                kv_indptr: &mut kv,
                indices: &mut indices,
                last_page: &mut last,
                requests: &mut requests,
                query_tiles: &mut qt,
                kv_tiles: &mut kt,
                output_indptr: &mut output,
                merge_indptr: &mut merge,
                valid: &mut valid,
                chunk_size: &mut chunk,
                total_rows: &mut total,
            },
        )
        .unwrap();
        // Vecs represent staged source values only; no alias/data upload or
        // hardware completion is implied by these MMU-mapped addresses.
        let tables = Tables {
            query_indptr: at(2048, 256),
            kv_indptr: at(2304, 256),
            indices: at(2560, 256),
            last_page: at(2816, 256),
            requests: at(3072, 256),
            query_tiles: at(3328, 256),
            kv_tiles: at(3584, 256),
            merge_indptr: at(3840, 256),
            output_indptr: at(4096, 256),
            valid: at(4352, 256),
            chunk_size: at(4608, 4),
            total_rows: at(4864, 4),
        };
        let spec_requests = [modelos_models::qwen3_5::forward::Request {
            slot: 3,
            tokens: 3,
            previous: 2,
        }];
        let inputs = Inputs {
            causal: verify,
            requests: if verify { &spec_requests } else { &[] },
            verification: if verify {
                Some(modelos_models::qwen3_5::forward::Verification {
                    requests: &spec_requests,
                    state_indices: at(16384, state_layout.mtp_columns() as u64 * 4),
                    cu_seqlens: at(17408, 8),
                    accepted: at(17664, 4),
                })
            } else {
                None
            },
            ids: at(0, rows as u64 * 8),
            positions: at(256, rows as u64 * 24),
            gdn_indices: at(768, rows as u64 * 4),
            store_indices: at(1024, rows as u64 * 8),
            expert_mask: at(1280, 4),
            tables,
            summary,
        };
        let device = sampling::Device {
            compute_units: 170,
            max_threads_per_sm: 1536,
        };
        let fresh: Vec<_> = (0..rows).collect();
        let wave = Wave {
            model: &model,
            layers: &layers,
            scratch,
            state_layout,
            state: MappedRange::new(&state, 0, state_layout.bytes()).unwrap(),
            inputs,
            device,
            initialize_slots: if cold { &fresh } else { &[] },
        };
        let observation_copies = if cfg!(modelos_observe_stages) {
            modelos_models::qwen3_5::observation::Geometry::of(model.schema())
                .unwrap()
                .count()
        } else {
            0
        };
        let staging = if record {
            Some(if bridge {
                model.staging_layout(registry).unwrap()
            } else {
                modelos_core::gpu::program::StagingLayout::for_launches(
                    entries
                        .iter()
                        .map(|e| e.resources().constant0_bytes)
                        .max()
                        .unwrap(),
                    1046,
                    1046,
                    (if cold { 12417 } else { 129 }) + observation_copies,
                )
                .unwrap()
            })
        } else {
            None
        };
        let descriptor_map = staging.map(|l| owner.map(0x7000000000, l.descriptors as u64));
        let mut descriptors = vec![0; staging.map_or(0, |l| l.descriptors)];
        let mut push = vec![0; staging.map_or(0, |l| l.push_words)];
        let mut sequence = descriptor_map.as_ref().filter(|_| !bridge).map(|m| {
            modelos_core::gpu::program::Sequence::new(
                &mut descriptors,
                m.virtual_address(),
                &mut push,
                &windows,
                &local,
                at(5120, 4).address(),
                91,
                true,
            )
            .unwrap()
        });
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut copies = Vec::new();
        let mut last_copy = false;
        let mut kernels = 0;
        let mut original = Vec::new();
        wave.build_reference(true, |command| {
            original.push(hybrid_commands::own(&command));
            if let Some(sequence) = sequence.as_mut() {
                command.record(directory, registry, sequence)?;
            }
            match command {
                Command::Copy {
                    source,
                    destination,
                    bytes,
                } => {
                    copies.push((source, destination, bytes));
                    last_copy = true;
                }
                Command::Kernel(k) => {
                    kernels += 1;
                    *counts.entry(format!("{:?}", k.op)).or_default() += 1;
                    assert!(!directory.program(k.program).unwrap().function_only);
                    if matches!(k.op, Op::Fp8Gemm | Op::ArgMax) {
                        assert!(
                            last_copy,
                            "Workspace reset precedes the original dependent entry"
                        );
                    }
                    if k.op == Op::ArgMax {
                        assert_eq!(k.parameters.len(), 1064);
                        assert_eq!(
                            u64::from_le_bytes(k.parameters[1008..1016].try_into().unwrap()),
                            wave.scratch.get(B::Tokens).unwrap().address()
                        );
                    }
                    if verify && k.op == Op::GateMatrix {
                        assert_eq!(
                            u32::from_le_bytes(k.parameters[32..36].try_into().unwrap()),
                            1,
                            "verification retains FP32 gate accumulation until the final BF16 store"
                        );
                    }
                    last_copy = false;
                }
            }
            Ok(())
        })
        .unwrap();
        let mut composed = Vec::new();
        wave.build_graph(true, |command| {
            composed.push(hybrid_commands::own(&command));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            composed, original,
            "graph preserves every original command/argument at rows{rows}"
        );
        let mut hidden_original = Vec::new();
        wave.build_reference(false, |command| {
            hidden_original.push(hybrid_commands::own(&command));
            Ok(())
        })
        .unwrap();
        let mut hidden_graph = Vec::new();
        wave.build_graph(false, |command| {
            hidden_graph.push(hybrid_commands::own(&command));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            hidden_graph, hidden_original,
            "hidden-only graph preserves commands at rows{rows}"
        );
        if let Some(sequence) = sequence {
            let recording = sequence.finish().unwrap();
            assert_eq!(recording.kernels as usize, kernels);
            assert_eq!(recording.copies as usize, copies.len());
            println!("rows={rows} actual_original_entries={} common_sequence_bytes={} push_words={} roots={}; original module relocation/entry admission, EMULATED upload only",entries.len(),recording.bytes,recording.words,recording.roots);
        }
        if verify {
            let [gdn, attention] = state_layout.layer_counts();
            assert_eq!(counts.get("Convolution"), Some(&(gdn as usize * 3)));
            assert_eq!(counts.get("Recurrence"), Some(&(gdn as usize)));
            assert_eq!(counts.get("PrefillAttention"), Some(&(attention as usize)));
            assert_eq!(counts.get("AttentionMerge"), Some(&(attention as usize)));
            assert!(!counts.contains_key("GatedNorm"));
            assert!(!counts.contains_key("PagedAttention"));
            assert!(!counts.contains_key("GateReduction"));
            let draft = modelos_models::qwen3_5::mtp::Draft {
                wave: Wave {
                    model: &model,
                    layers: &layers,
                    scratch: Scratch::bind(&model, rows, scratch_range).unwrap(),
                    state_layout,
                    state: wave.state,
                    inputs: Inputs {
                        verification: None,
                        ..wave.inputs
                    },
                    device,
                    initialize_slots: &[],
                },
                ids: at(20000, u64::from(rows) * 4),
                hidden: wave.scratch.get(B::MtpTarget).unwrap(),
            };
            let mut attention_requests = Vec::new();
            draft
                .build(&mut |command| {
                    if let Command::Kernel(k) = command {
                        assert!(!matches!(
                            k.op,
                            Op::PagedAttention | Op::Recurrence | Op::Convolution
                        ));
                        if k.op == Op::PrefillAttention {
                            attention_requests
                                .push(u32::from_le_bytes(k.parameters[36..40].try_into().unwrap()));
                        }
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(
                attention_requests,
                [1],
                "three shifted rows share one causal Request"
            );

            let target = wave.scratch.get(B::MtpTarget).unwrap();
            assert!(copies.contains(&(
                wave.scratch.get(B::Hidden).unwrap().address(),
                target.address(),
                3 * model.facts().hidden * 2,
            )));
            for column in 0..3 {
                let hidden = state_layout
                    .mtp_row(
                        model.schema(),
                        wave.state,
                        2,
                        column,
                        state::MtpField::TargetHidden,
                    )
                    .unwrap();
                assert!(copies.contains(&(
                    target.address() + u64::from(column) * state_layout.hidden_row_bytes(),
                    hidden.address(),
                    state_layout.hidden_row_bytes() as u32,
                )));
            }
        } else {
            let mut source: BTreeMap<String, usize> =
                include_str!("fixtures/qwen35-wave-classes.txt")
                    .lines()
                    .filter(|l| !l.starts_with('#'))
                    .map(|line| {
                        let (name, count) = line.split_once(' ').unwrap();
                        (name.to_string(), count.parse().unwrap())
                    })
                    .collect();
            // Native Memory has no separate SGLang prefix-cache row. Its actual
            // sampler is scheduled in this recipe instead of outside the graph.
            assert_eq!(source.remove("ReferenceCacheTrack"), Some(1));
            source.insert("ArgMax".into(), 1);
            if rows == 16 {
                let fp8 = source.remove("Fp8Gemv").unwrap();
                source.insert("Fp8Gemm".into(), fp8);
                let gate = source.remove("GateVector").unwrap();
                source.insert("GateMatrix".into(), gate);
                source.insert("GateReduction".into(), gate);
            }
            assert_eq!(counts, source);
            assert_eq!(
                copies.len(),
                (if rows == 1 { 1 } else { 129 })
                    + (if cold {
                        if rows == 1 {
                            768
                        } else {
                            1152
                        }
                    } else {
                        0
                    })
                    + observation_copies
                    + usize::from(state_layout.has_mtp())
            );
        }
        #[cfg(modelos_observe_stages)]
        {
            let observed = wave.scratch.get(B::Observation).unwrap();
            let views = modelos_models::qwen3_5::observation::Geometry::of(model.schema()).unwrap();
            assert_eq!(observed.address(), scratch_range.address());
            for index in 0..views.count() {
                let (at, bytes) = views.view(index).unwrap();
                let saved: Vec<_> = copies
                    .iter()
                    .filter(|&&(_, d, n)| d == observed.address() + at && n as u64 == bytes)
                    .collect();
                assert_eq!(saved.len(), 1, "each original stage has one retained copy");
                assert!(
                    saved[0].0 >= observed.address() + observed.bytes(),
                    "copies read live scratch without aliasing snapshots"
                );
            }
            // The first attention layer's diagnostic views read its real
            // last logical row, including B16's nonzero row offset.
            for (n, b) in [
                B::Hidden,
                B::Packed,
                B::Query,
                B::Attention,
                B::Normalized,
                B::Hidden,
                B::Hidden,
                B::GateUp,
                B::Activation,
            ]
            .into_iter()
            .enumerate()
            {
                let (at, bytes) = views.view(views.attention_start() + n).unwrap();
                let live = wave.scratch.get(b).unwrap();
                let actual = copies
                    .iter()
                    .find(|&&(_, d, _)| d == observed.address() + at)
                    .unwrap();
                assert_eq!(
                    *actual,
                    (
                        // The original projection's logical row width,
                        // independent of the larger reusable arena capacity.
                        live.address() + (rows - 1) as u64 * bytes,
                        observed.address() + at,
                        bytes as u32
                    )
                );
            }
        }
        let zeros = wave.scratch.get(B::Zeros).unwrap();
        let semaphores = wave.scratch.get(B::Semaphores).unwrap();
        assert_eq!(
            *copies.last().unwrap(),
            (zeros.address(), semaphores.address(), rows * 4)
        );
        assert!(sampling::build(
            rows,
            248320,
            device,
            wave.scratch.get(B::LogitsFloat).unwrap(),
            at(8192, 16),
            semaphores,
            wave.scratch.get(B::Tokens).unwrap(),
            zeros
        )
        .is_err());
        if bridge {
            let l = staging.unwrap();
            let push_offset = (l.descriptors as u64 + 255) & !255;
            let signal_offset = push_offset + l.push_words as u64 * 4;
            let cpu_frame = owner.map_in(
                modelos_core::memory::Tier::Ram,
                0x7100000000,
                signal_offset + 4,
            );
            let signal = std::cell::UnsafeCell::new(0u32);
            let mut operands = vec![
                &weights,
                &rotary,
                &state,
                &metadata,
                &workspace,
                descriptor_map.as_ref().unwrap(),
                &cpu_frame,
                local_map.as_ref().unwrap(),
            ];
            operands.extend(code_refs.iter().copied());
            let work: Vec<_> = (0..if verify { 1 } else { rows })
                .map(|i| modelos_core::Work {
                    handle: modelos_core::Handle {
                        slot: if verify { 2 } else { i },
                        generation: 1,
                    },
                    request: i + 1,
                    position: if cold { 0 } else { 2 },
                    count: 1,
                    token: 17,
                })
                .collect();
            for (sample, serial) in [(true, 1001), (false, 1002)] {
                let storage = modelos_core::gpu::program::Storage {
                    timing: None,
                    descriptors: MappedRange::new(
                        descriptor_map.as_ref().unwrap(),
                        0,
                        l.descriptors as u64,
                    )
                    .unwrap(),
                    descriptor_source: Some(
                        MappedRange::new(&cpu_frame, 0, l.descriptors as u64).unwrap(),
                    ),
                    descriptor_bytes: &mut descriptors,
                    push: MappedRange::new(&cpu_frame, push_offset, l.push_words as u64 * 4)
                        .unwrap(),
                    push_words: &mut push,
                    signal: MappedRange::new(&cpu_frame, signal_offset, 4).unwrap(),
                    signal_cpu: &signal,
                    value: 91,
                    windows: modelos_core::gpu::entry::DriverWindows {
                        shared: windows.shared,
                        local: windows.local,
                    },
                    local: modelos_core::gpu::launch::LocalStorage {
                        address: local.address,
                        bytes: local.bytes,
                        bytes_per_thread: local.bytes_per_thread,
                        tpc_slots: local.tpc_slots,
                    },
                    initialize_context: true,
                };
                let key = modelos_core::gpu::execution::Key {
                    program: model.facts().key,
                    segment: 1,
                    bindings: serial,
                };
                let compiled = model
                    .compile_wave(&wave, registry, storage, key, &work, &operands, sample)
                    .unwrap();
                assert_eq!(
                    compiled.kernel_count(),
                    kernels as u32 - if sample { 0 } else { 4 }
                );
                assert_eq!(
                    compiled.copy_count(),
                    copies.len() as u32 + if sample { 1 } else { 0 }
                );
                assert_eq!(
                    compiled.product(),
                    if sample {
                        qwen3::program::Product::Tokens(
                            wave.scratch.get(B::Tokens).unwrap().address(),
                        )
                    } else {
                        qwen3::program::Product::Hidden(
                            wave.scratch.get(B::Hidden).unwrap().address(),
                        )
                    }
                );
                assert!(compiled.descriptor_upload_bytes() > 0);
                drive_compiled(&compiled, &operands, &signal, serial);
                println!("rows={rows} sample={sample} common_compiled_kernels={} copies={} descriptor_bytes={} roots={} ONE Submission/Step, final SYS tail EMULATED",compiled.kernel_count(),compiled.copy_count(),compiled.descriptor_upload_bytes(),compiled.root_count());
            }
            drop(operands);
            owner.retire(cpu_frame);
        }
        let mut emitted = 0;
        let short = Wave {
            state: MappedRange::new(&state, 0, 4096).unwrap(),
            ..wave
        };
        assert!(short
            .build(|_| {
                emitted += 1;
                Ok(())
            })
            .is_err());
        assert_eq!(emitted, 0);
        println!("rows={rows} cold={cold} kernels={kernels} ordered_copies={} workspace_bytes={} source_class_differences=0; pure recipe, EMULATED MMU/data, no GPU",copies.len(),layout.bytes());
        drop(short);
        if let Some(m) = descriptor_map {
            owner.retire(m);
        }
        owner.retire(workspace);
    }
    assert!(Layout::for_rows(model.schema(), 2).is_err());
    drop(model);
    owner.retire(state);
    owner.retire(metadata);
    owner.retire(weights);
    owner.retire(rotary);
    drop(entries);
    drop(functions);
    drop(uploaded);
    drop(code_refs);
    if let Some(m) = frame {
        owner.retire(m);
    }
    if let Some(m) = local_map {
        owner.retire(m);
    }
    for m in code {
        owner.retire(m);
    }
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the actual published v2 metadata"]
fn original_b1_and_b16_whole_model_waves_preserve_source_classes_and_dependencies() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| build_all(false, false, false))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_IMAGE; actual original modules, EMULATED upload"]
fn original_whole_model_waves_encode_through_the_common_sequence() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| build_all(true, false, false))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_IMAGE; actual modules, EMULATED fresh-state/data fences"]
fn original_cold_waves_encode_state_initialization_before_any_gdn_reader() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| build_all(true, true, false))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_IMAGE; original modules, EMULATED aliases/upload/tail"]
fn hybrid_recipes_use_the_same_compiled_submission_and_step() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| build_all(true, true, true))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the MTP Image metadata"]
fn three_candidate_rows_use_saved_gdn_histories_and_causal_attention() {
    build_modes(false, false, false, true);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the MTP Image metadata"]
fn true_target_rows_keep_their_workspace_offset_across_draft_shape_changes() {
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = modelos_models::qwen3_5::image::Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let maximum = Layout::maximum(&schema).unwrap();
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, maximum.bytes());
    let range = MappedRange::new(&map, 0, maximum.bytes()).unwrap();
    let saved = maximum.view(range, B::MtpTarget).unwrap();
    assert_eq!(
        saved.bytes(),
        u64::from(schema.facts().rows) * u64::from(schema.facts().hidden) * 2
    );
    let prompt_rows = schema.facts().rows;
    let chunk = schema.compiled().unwrap().prefill(&schema).unwrap().1.chunk;
    for layout in [
        Layout::for_rows(&schema, 1).unwrap(),
        Layout::for_rows(&schema, 16).unwrap(),
        Layout::for_prompt(&schema, prompt_rows, 1, prompt_rows.div_ceil(chunk)).unwrap(),
    ] {
        let target = layout.view(range, B::MtpTarget).unwrap();
        assert_eq!(
            (target.address(), target.bytes()),
            (saved.address(), saved.bytes())
        );
        for buffer in [B::Residual, B::Hidden, B::MtpConcat, B::MtpWorkspace] {
            assert!(!target.overlaps(layout.view(range, buffer).unwrap()));
        }
    }
    owner.retire(map);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_IMAGE; original modules, EMULATED device fences"]
fn verification_compiles_one_request_with_three_queries_through_the_common_step() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| build_modes(true, false, true, true))
        .unwrap()
        .join()
        .unwrap();
}
