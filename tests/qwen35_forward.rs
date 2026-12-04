// SPDX-License-Identifier: MIT
//! Full original-entry recipe with real MMU Object owners, emulated data.
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
use modelos_core::gpu::program::Step;
use modelos_models::qwen::{arch::segment, binding::Model};
use modelos_core::{
    image::{MappedPart, NativeBinding},
    memory::state::transfer::MappedRange,
};
use modelos_models::qwen3_5::{
    forward::{Inputs, Round, Tables, Wave},
    layers::Scratch,
    plan, sampling, state,
    workspace::{Buffer as B, Layout},
    Op,
};
use std::collections::BTreeMap;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[path = "support/model_modules.rs"]
mod model_modules;
#[path = "support/gpu_program.rs"]
mod support;
use hybrid_input::input;
fn build_all(record: bool, cold: bool) {
    build_modes(record, cold, false)
}
fn build_modes(record: bool, cold: bool, verify: bool) {
    let (p, d, s) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = InputHeader::parse(&p, bytes).unwrap();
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
    let model = Model::bind_hybrid(NativeBinding::new(directory, &parts), &s).unwrap();
    let state_layout = state::Layout::for_tokens(model.schema(), 64).unwrap();
    let layers: Vec<_> = model.layers()
        .collect();
    let mut code = Vec::new();
    let mut slots = Vec::new();
    let mut templates = Vec::new();
    let mut max_local = 16;
    let sources: Vec<_> = if record {
        directory.programs().collect()
    } else {
        Vec::new()
    };
    let programs: &[modelos_core::image::Program<'_>] = Box::leak(directory.programs().collect::<Vec<_>>().into_boxed_slice());
    let payload_bytes = if record {
        if verify {
            hybrid_input::preview_programs(h.programs())
        } else {
            support::current(hybrid_input::image().to_str().unwrap()).3
        }
    } else {
        Vec::new()
    };
    let mut va = 0x8000000000;
    let modules = if record { model_modules::metadata(programs, modelos_core::image::ProgramPayload::new(h.programs(), &payload_bytes)).1 } else { Vec::new() };
    for (i, source) in sources.iter().enumerate() {
        let payload =
            modelos_core::image::ProgramPayload::new(h.programs(), &payload_bytes);
        let c = modelos_core::gpu::Cubin::parse(payload.module(*source)).unwrap();
        let bank = if source.function_only {
            0
        } else {
            let p = modelos_core::gpu::entry::requirements(c, c.kernel(std::str::from_utf8(source.entry).unwrap()).unwrap(), c.image_bytes().unwrap())
            .unwrap();
            max_local = max_local.max(p.local_bytes.div_ceil(16) * 16);
            p.constant0_bytes
        };
        templates.push(vec![0; bank]);
        let first = modules[i].owner;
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
            modelos_core::image::ProgramPayload::new(h.programs(), &payload_bytes);
        Some(model_modules::upload(
            &mut owner,
            programs, payload, &code_refs,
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
    let entries: Vec<_> = sources
        .iter()
        .zip(templates.iter_mut())
        .enumerate()
        .filter(|(_, (s, _))| !s.function_only)
        .map(|(i, (_, t))| {
            let uploaded = uploaded.as_ref().unwrap();
            unsafe { modelos_core::image::modules::Entry::after_module_upload(
                &uploaded.modules[i], uploaded.code[i], t, frame.as_ref().unwrap().virtual_address(), &windows,
            ) }.unwrap()
        })
        .collect();
    let registry = modelos_core::image::modules::Registry {
        entries: &entries,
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
    let at = |offset, bytes| MappedRange::new(&metadata, offset, bytes);
    for rows in [1, 16] {
        if verify && rows == 1 {
            continue;
        }
        let layout = Layout::for_shape(model.schema(), &model.architecture(), rows, None).unwrap();
        let workspace = owner.map(0x4000000000, layout.bytes());
        let scratch_range = MappedRange::new(&workspace, 0, layout.bytes());
        let scratch = Scratch::bind(layout, scratch_range, at(0, 4096), at(61440, 128));
        let pages: Vec<Vec<u32>> = (0..if verify { 1 } else { rows })
            .map(|r| vec![r * 3 + 1, r * 3 + 2, r * 3 + 3])
            .collect();
        let sequences: Vec<_> = pages
            .iter()
            .map(|p| plan::Sequence {
                queries: if verify { 3 } else { 1 },
                pages: p.len() as u32,
                last_page: 1,
            })
            .collect();
        let mut q = vec![0; rows as usize + 1];
        let mut kv = q.clone();
        let mut output = q.clone();
        let mut merge = q.clone();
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
            kv_chunk: Some(2),
        }
        .stage(
            &sequences,
            plan::Tables {
                query_indptr: &mut q,
                kv_indptr: &mut kv,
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
        );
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
            state: MappedRange::new(&state, 0, state_layout.bytes()),
            inputs,
            device,
            initialize_slots: if cold { &fresh } else { &[] },
            round: Round::Decode,
        };
        if !record && !verify && rows == 1 {
            let mut checked = std::collections::BTreeSet::new();
            let mask = modelos_models::qwen::arch::mask(false, state_layout.has_mtp(), true);
            hybrid_input::walk_mask(&wave, &layout, scratch_range.address(), mask, |op, layer, operands| {
                if matches!(op, "gated_delta" | "attention" | "feed_forward") && checked.insert(op.to_owned()) {
                    let mut rebound = operands.to_vec();
                    let input = usize::from(op == "feed_forward");
                    rebound[input].value += 16;
                    let mut first = None;
                    hybrid_input::lower(&wave, op, layer, &rebound, &mut |step| {
                        if let Step::Kernel { parameters, .. } = step {
                            first.get_or_insert(u64::from_le_bytes(parameters[..8].try_into().unwrap()));
                        }
                        Ok(())
                    })?;
                    assert_eq!(first, Some(rebound[input].value), "{op} must read its graph operand");
                }
                Ok(())
            }).unwrap();
            assert_eq!(checked.len(), 3);
        }
        let staging = if record {
            Some(
                modelos_core::gpu::program::StagingLayout::for_launches(
                    entries
                        .iter()
                        .map(|e| e.resources().constant0_bytes)
                        .max()
                        .unwrap(),
                    1046,
                    1046,
                    if cold { 12417 } else { 129 },
                )
                .unwrap(),
            )
        } else {
            None
        };
        let descriptor_map = staging.map(|l| owner.map(0x7000000000, l.descriptors as u64));
        let mut descriptors = vec![0; staging.map_or(0, |l| l.descriptors)];
        let mut push = vec![0; staging.map_or(0, |l| l.push_words)];
        let mut relocation_slots = vec![core::mem::MaybeUninit::uninit(); staging.map_or(0, |l| l.relocation_slots())];
        let mut sequence = descriptor_map.as_ref().map(|m| {
            modelos_core::gpu::program::Sequence::new(
                &mut descriptors, m.virtual_address(), &mut push,
                &windows, &local, at(5120, 4).address(), 91, true,
                modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
            )
        });
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut copies = Vec::new();
        let mut last_copy = false;
        let mut kernels = 0;
        hybrid_input::walk(&wave, &layout, scratch_range.address(), true, |command| {
            match command {
                Step::Copy {
                    source,
                    destination,
                    bytes,
                } => {
                    if let Some(sequence) = sequence.as_mut() { sequence.copy(source, destination, bytes, None, None)?; }
                    copies.push((source, destination, bytes));
                    last_copy = true;
                }
                Step::Kernel { role, parameters, grid, block, shared } => {
                    let (program, op) = hybrid_input::tag(role);
                    if let Some(sequence) = sequence.as_mut() {
                        let entry = &registry.entries[directory.program_ordinal(program) as usize];
                        sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, None, entry.vendor)?;
                    }
                    kernels += 1;
                    *counts.entry(format!("{:?}", op)).or_default() += 1;
                    assert!(!directory.program(program).function_only);
                    if matches!(op, Op::Fp8Gemm | Op::ArgMax) {
                        assert!(
                            last_copy,
                            "Workspace reset precedes the original dependent entry"
                        );
                    }
                    if op == Op::ArgMax {
                        assert_eq!(parameters.len(), 1064);
                        assert_eq!(
                            u64::from_le_bytes(parameters[1008..1016].try_into().unwrap()),
                            wave.scratch.get(B::Tokens).address()
                        );
                    }
                    if verify && op == Op::GateMatrix {
                        assert_eq!(
                            u32::from_le_bytes(parameters[32..36].try_into().unwrap()),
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
        hybrid_input::walk(&wave, &layout, scratch_range.address(), false, |command| {
            if let Step::Kernel { role, .. } = command {
                assert!(!matches!(hybrid_input::tag(role).1, Op::ArgMax | Op::LogitsFloat32));
            }
            Ok(())
        }).unwrap();
        if let Some(mut sequence) = sequence {
            let recording = sequence.finish_template().map(|program| program.recording).unwrap();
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
            let draft = Wave {
                model: &model,
                layers: &layers,
                scratch: Scratch::bind(layout, scratch_range, at(0, 4096), at(61440, 128)),
                state_layout,
                state: wave.state,
                inputs: Inputs {
                    verification: None,
                    ..wave.inputs
                },
                device,
                initialize_slots: &[],
                round: Round::Draft {
                    ids: at(20000, u64::from(rows) * 4),
                    hidden: wave.scratch.get(B::MtpTarget),
                },
            };
            let mut attention_requests = Vec::new();
            let mut raw_draft = Vec::new();
            let mut sink = |command: Step<'_>| {
                raw_draft.extend(match &command {
                    Step::Copy { source, destination, bytes } => format!("copy {source} {destination} {bytes}").into_bytes(),
                    Step::Kernel { role, parameters, .. } => {
                        let (program, op) = hybrid_input::tag(role);
                        [format!("kernel {:?} {:?}", op, program).as_bytes(), parameters].concat()
                    }
                });
                if let Step::Kernel { role, parameters, .. } = command {
                    let (_, op) = hybrid_input::tag(role);
                    assert!(!matches!(op, Op::PagedAttention | Op::Recurrence | Op::Convolution));
                    match op {
                        Op::ArgMax => assert_eq!(u64::from_le_bytes(parameters[1008..1016].try_into().unwrap()), draft.scratch.get(B::Tokens).address()),
                        Op::PrefillAttention => attention_requests.push(u32::from_le_bytes(parameters[36..40].try_into().unwrap())),
                        _ => {}
                    }
                }
                Ok(())
            };
            hybrid_input::walk_mask(&draft, &layout, scratch_range.address(), (1 << segment::DRAFT) | (1 << segment::DECODE_SAMPLE), |op, layer, o| {
                hybrid_input::lower(&draft, op, layer, o, &mut sink)
            })
            .unwrap();
            if let Some(dir) = std::env::var_os("MODELOS_OP_RECORDS") { std::fs::write(std::path::Path::new(&dir).join("draft.bin"), &raw_draft).unwrap(); }
            assert_eq!(
                attention_requests,
                [1],
                "three shifted rows share one causal Request"
            );

            let target = wave.scratch.get(B::MtpTarget);
            assert!(copies.contains(&(
                wave.scratch.get(B::Hidden).address(),
                target.address(),
                3 * model.schema().facts().hidden * 2,
            )));
            let hidden = state_layout.mtp_hidden(wave.state, 2, 0);
            assert_eq!(copies.iter().filter(|(_, destination, _)| *destination >= hidden.address()
                && *destination < hidden.address() + 3 * state_layout.hidden_row_bytes()).collect::<Vec<_>>(),
                [&(target.address(), hidden.address(), 3 * state_layout.hidden_row_bytes() as u32)]);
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
                    + usize::from(state_layout.has_mtp())
            );
        }
        let zeros = wave.scratch.get(B::Zeros);
        let semaphores = wave.scratch.get(B::Semaphores);
        assert_eq!(
            *copies.last().unwrap(),
            (zeros.address(), semaphores.address(), rows * 4)
        );
        println!("rows={rows} cold={cold} kernels={kernels} ordered_copies={} workspace_bytes={} source_class_differences=0; pure recipe, EMULATED MMU/data, no GPU",copies.len(),layout.bytes());
        if let Some(m) = descriptor_map {
            owner.retire(m);
        }
        owner.retire(workspace);
    }
    assert!(Layout::for_shape(model.schema(), &model.architecture(), 2, None).is_ok());
    drop(model);
    owner.retire(state);
    owner.retire(metadata);
    owner.retire(weights);
    owner.retire(rotary);
    drop(entries);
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
        .spawn(|| build_all(false, false))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_IMAGE; actual original modules, EMULATED upload"]
fn original_whole_model_waves_encode_through_the_common_sequence() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| build_all(true, false))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_IMAGE; actual modules, EMULATED fresh-state/data fences"]
fn original_cold_waves_encode_state_initialization_before_any_gdn_reader() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| build_all(true, true))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the MTP Image metadata"]
fn three_candidate_rows_use_saved_gdn_histories_and_causal_attention() {
    build_modes(false, false, true);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the MTP Image metadata"]
fn true_target_rows_keep_their_workspace_offset_across_draft_shape_changes() {
    let (p, d, s) = input();
    let h = InputHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = modelos_models::qwen3_5::image::Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let graph = modelos_core::model::graph::Graph::parse(h.bind(&d).unwrap().tensor_inline_named(b"modelos.arch").unwrap().unwrap()).unwrap();
    let maximum = Layout::maximum(&schema, &graph).unwrap();
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, maximum.bytes());
    let range = MappedRange::new(&map, 0, maximum.bytes());
    let saved = maximum.view(range, B::MtpTarget);
    assert_eq!(
        saved.bytes(),
        u64::from(schema.facts().rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS)) * u64::from(schema.facts().hidden) * 2
    );
    let prompt_rows = schema.facts().rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS);
    let chunk = schema.program.fact(0);
    for layout in [
        Layout::for_shape(&schema, &graph, 1, None).unwrap(),
        Layout::for_shape(&schema, &graph, 16, None).unwrap(),
        Layout::for_shape(&schema, &graph, prompt_rows, Some((1, prompt_rows.div_ceil(chunk)))).unwrap(),
    ] {
        let target = layout.view(range, B::MtpTarget);
        assert_eq!(
            (target.address(), target.bytes()),
            (saved.address(), saved.bytes())
        );
    }
    owner.retire(map);
}
