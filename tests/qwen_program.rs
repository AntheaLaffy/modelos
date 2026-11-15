// SPDX-License-Identifier: MIT
//! Actual 8B Image/modules -> original calls -> QMD chain -> Step/Channel.
//! All GPU data/upload/MMU/releases are CPU-emulated; no GPU arithmetic claim.
use modelos_core::{
    gpu::{
        self,
        channel::{Aliases, Channel, Pending},
        checkpoint::MappedRange,
        entry::DriverWindows,
        execution::{Flight, GpuDevice, Key},
        launch::LocalStorage,
        page_tables::Mapping,
    },
    image::{MappedPart, NativeBinding, ProgramPayload},
    memory,
    models::qwen3::{
        self,
        native::{
            self,
            vllm_attention::{Attention, Buffers, Shape, StorageLayout},
            vllm_embedding::EmbeddingRms,
            vllm_forward as forward, vllm_output as output,
        },
        program::{Entry, Function, Product, Registry, Storage},
    },
    step::{Device, Status},
    Handle, Work,
};
use std::cell::UnsafeCell;
#[path = "support/model_owner.rs"]
mod model_owner;
#[path = "support/gpu_program.rs"]
mod support;
use support::{current, Owner};
fn storage<'a>(
    frame: &'a Mapping,
    stage: &'a mut [u8],
    push: &'a mut [u32],
    signal: &'a UnsafeCell<u32>,
    local: LocalStorage,
) -> Storage<'a> {
    Storage {
        descriptors: MappedRange::new(frame, 0, 4 << 20).unwrap(),
        descriptor_bytes: stage,
        push: MappedRange::new(frame, 4 << 20, 4096).unwrap(),
        push_words: push,
        signal: MappedRange::new(frame, (4 << 20) + 4096, 4).unwrap(),
        signal_cpu: signal,
        value: 91,
        windows: DriverWindows {
            shared: 0x5000000000,
            local: 0x5800000000,
        },
        local,
        initialize_context: true,
    }
}
// Fixture storage carving only: every span stays within one actual mapped
// Object and reserves its full shape-derived bytes, including all KV layers.
struct Scratch {
    base: u64,
    used: u64,
    bytes: u64,
}
impl Scratch {
    fn take(&mut self, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let at = (self.used + 255) & !255;
        self.used = at.checked_add(bytes).unwrap();
        assert!(self.used <= self.bytes);
        self.base + at
    }
}
fn actual(shape: Shape, sample: bool) {
    let (rows, sequences, count) = match shape {
        Shape::Decode { sequences } => (sequences, sequences, 1),
        Shape::Prefill { tokens } | Shape::ChunkedPrefill { tokens } => (tokens, 1, tokens),
        Shape::PackedPrefill {
            tokens_per_sequence,
        } => (tokens_per_sequence * 16, 16, tokens_per_sequence),
    };
    let packed = matches!(shape, Shape::PackedPrefill { .. });

    let (header, directory, data) =
        current("/workspaces/modelos/assets/qwen3-8b-native-image-runtime-v3-r1/image.bin");
    let d = header.bind(&directory).unwrap();
    let mut owner = Owner::new();
    let weights = owner.map(0x100000000, header.weights().bytes);
    let rotary = owner.map(0x1000000000, header.rotary().bytes);
    let parts = [
        MappedPart {
            source: header.weights(),
            mapping: &weights,
        },
        MappedPart {
            source: header.rotary(),
            mapping: &rotary,
        },
    ];
    let model = qwen3::Model::bind(NativeBinding::new(d, &parts).unwrap()).unwrap();
    let facts = model.facts();
    let dimensions = native::dimensions(&model).unwrap();
    let payload = ProgramPayload::new(header.programs(), &data).unwrap();
    payload.validate(&d).unwrap();
    let sources: Vec<_> = model.programs().map(Result::unwrap).collect();
    let mut code = Vec::new();
    let mut templates = Vec::new();
    let mut base = 0x2000000000u64;
    let mut max_local = 16;
    for source in &sources {
        let module = gpu::Cubin::parse(payload.module(*source).unwrap()).unwrap();
        let name = std::str::from_utf8(source.entry).unwrap();
        let constant = if source.function_only {
            module.function_offset(name).unwrap();
            0
        } else {
            let p = gpu::entry::requirements(module, name).unwrap_or_else(|e| {
                panic!(
                    "actual Image kernel {} / {}: {e:?}",
                    String::from_utf8_lossy(source.role),
                    name
                )
            });
            max_local = max_local.max(p.local_bytes.div_ceil(16) * 16);
            p.constant0_bytes
        };
        let m = owner.map(base, module.image_bytes().unwrap() as u64);
        base += (m.bytes() + ((2 << 20) - 1)) & !((2 << 20) - 1);
        code.push(m);
        templates.push(vec![0; constant]);
    }
    // Execute the actual sole loader and all relocations on CPU storage. Only
    // uploads and GPU execution are emulated; external calls use actual symbol
    // offsets in the Image's original function modules, never guessed addresses.
    let targets: Vec<_> = sources
        .iter()
        .zip(&code)
        .filter(|(s, _)| s.function_only)
        .map(|(s, m)| {
            let module = gpu::Cubin::parse(payload.module(*s).unwrap()).unwrap();
            (
                std::str::from_utf8(s.entry).unwrap(),
                m.virtual_address()
                    + module
                        .function_offset(std::str::from_utf8(s.entry).unwrap())
                        .unwrap() as u64,
            )
        })
        .collect();
    for (source, m) in sources.iter().zip(&code) {
        let module = gpu::Cubin::parse(payload.module(*source).unwrap()).unwrap();
        let mut uploaded = vec![0; module.image_bytes().unwrap()];
        module
            .load_with(&mut uploaded, m.virtual_address(), |name| {
                targets.iter().find(|(n, _)| *n == name).map(|(_, va)| *va)
            })
            .unwrap_or_else(|e| {
                panic!(
                    "actual full module {} relocation: {e:?}",
                    String::from_utf8_lossy(source.role)
                )
            });
    }
    let functions: Vec<_> = sources
        .iter()
        .zip(&code)
        .filter(|(s, _)| s.function_only)
        .map(|(s, m)| unsafe { Function::after_module_upload(*s, payload, m) }.unwrap())
        .collect();
    let frame = owner.map_in(memory::Tier::Ram, 0x4000000000, (4 << 20) + 8192);
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let entries: Vec<_> = sources
        .iter()
        .zip(code.iter())
        .zip(templates.iter_mut())
        .filter(|((s, _), _)| !s.function_only)
        .map(|((source, code), template)| {
            unsafe {
                Entry::after_module_upload(
                    *source,
                    payload,
                    code,
                    template,
                    frame.virtual_address(),
                    &windows,
                )
            }
            .unwrap()
        })
        .collect();
    let registry = Registry {
        entries: &entries,
        functions: &functions,
    };
    let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local_map = owner.map(0x6000000000, local_bytes);
    let local = LocalStorage {
        address: local_map.virtual_address(),
        bytes: local_map.bytes(),
        bytes_per_thread: max_local,
        tpc_slots: 512,
    };
    let work_map = owner.map(0x9000000000, 16 << 30);
    let mut scratch = Scratch {
        base: work_map.virtual_address(),
        used: 0,
        bytes: work_map.bytes(),
    };
    let hidden_bytes = u64::from(rows) * u64::from(dimensions.hidden) * 2;
    let ids = scratch.take(u64::from(rows) * 4);
    let positions = scratch.take(u64::from(rows) * 8);
    let key_cu = scratch.take(u64::from(sequences + 1) * 4);
    let query_cu = if matches!(shape, Shape::Decode { .. }) {
        0
    } else {
        scratch.take(u64::from(sequences + 1) * 4)
    };
    let used = scratch.take(u64::from(sequences) * 4);
    let table = scratch.take(u64::from(sequences) * 512 * 4);
    let slots = scratch.take(u64::from(rows) * 8);
    let k_scale = scratch.take(4);
    let v_scale = scratch.take(4);
    let raw = scratch.take(hidden_bytes);
    let normalized = scratch.take(hidden_bytes);
    let attention_plan = shape.plan(170).unwrap();
    let mut layers = Vec::new();
    for i in 0..model.facts().layers {
        let w = model.layer(i).unwrap();
        let workspace = forward::Workspace {
            qkv: scratch
                .take(u64::from(rows) * u64::from(dimensions.query + 2 * dimensions.kv) * 2),
            query: scratch.take(attention_plan.query_output_bytes),
            key: scratch.take(u64::from(rows) * u64::from(dimensions.kv) * 2),
            attention: scratch.take(attention_plan.query_output_bytes),
            projected: scratch.take(hidden_bytes),
            mlp_normalized: scratch.take(hidden_bytes),
            gate_up: scratch.take(u64::from(rows) * u64::from(dimensions.intermediate) * 4),
            activated: scratch.take(u64::from(rows) * u64::from(dimensions.intermediate) * 2),
            down: scratch.take(hidden_bytes),
        };
        let grouped = attention_plan.layout == StorageLayout::GroupMajor;
        let buffers = Buffers {
            query: if grouped {
                scratch.take(attention_plan.query_output_bytes)
            } else {
                workspace.query
            },
            cache: scratch.take(512 * 16 * 8 * 128 * 2 * 2),
            cache_blocks: 512,
            output: if grouped {
                scratch.take(attention_plan.query_output_bytes)
            } else {
                workspace.attention
            },
            lse: scratch.take(attention_plan.lse_bytes),
            partial_output: scratch.take(attention_plan.partial_output_bytes),
            partial_lse: scratch.take(attention_plan.partial_lse_bytes),
            query_cu_lengths: query_cu,
            key_cu_lengths: key_cu,
            used_key_lengths: used,
            block_table: table,
        };
        let destination = if i + 1 == model.facts().layers {
            forward::Destination::Final
        } else {
            forward::Destination::Next(forward::State {
                normalized: scratch.take(hidden_bytes),
                residual: scratch.take(hidden_bytes),
            })
        };
        layers.push(forward::Layer {
            weights: forward::Weights {
                input_norm: w.input_norm.address,
                qkv: w.qkv.address,
                q_norm: w.query_norm.address,
                k_norm: w.key_norm.address,
                output: w.output.address,
                post_norm: w.output_norm.address,
                gate_up: w.gate_up.address,
                down: w.down.address,
            },
            workspace,
            destination,
            attention: Attention {
                shape,
                device_sms: 170,
                buffers,
            },
            slots,
            k_scale,
            v_scale,
        });
    }
    let forward = forward::Forward {
        dimensions,
        layer_count: model.facts().layers,
        embedding: EmbeddingRms {
            hidden: dimensions.hidden,
            vocabulary: dimensions.vocabulary,
            rows,
            token_ids_i32: ids,
            embedding_weight: model.embedding().unwrap().address,
            norm_weight: model.layer(0).unwrap().input_norm.address,
            raw_embedding: raw,
            normalized,
        },
        layers: &layers,
        positions_i64: positions,
        cos_sin: model.rotary().unwrap().address,
        final_norm: model.final_norm().unwrap().address,
    };
    let outputs = sequences;
    let token_map = owner.map_in(memory::Tier::Ram, 0xb000000000, u64::from(facts.batch) * 8);
    let token_cells: Vec<_> = (0..facts.batch).map(|_| UnsafeCell::new(-1i64)).collect();
    let output = output::Greedy {
        dimensions,
        device_sms: 170,
        selection: if packed {
            output::Selection {
                hidden: scratch.take(u64::from(outputs) * u64::from(dimensions.hidden) * 2),
                hidden_rows: outputs,
                first_row: 0,
                outputs,
            }
        } else {
            output::Selection {
                hidden: layers.last().unwrap().workspace.down,
                hidden_rows: rows,
                first_row: if sequences == 1 { rows - 1 } else { 0 },
                outputs,
            }
        },
        head_weight: model.head().unwrap().address,
        logits_bf16: scratch.take(u64::from(outputs) * u64::from(dimensions.vocabulary) * 2),
        logits_f32: scratch.take(u64::from(outputs) * u64::from(dimensions.vocabulary) * 4),
        tokens_i64: token_map.virtual_address(),
        reduction_workspace: scratch.take(16 << 20),
        counters: scratch.take(u64::from(outputs) * 8),
        counter_zero: scratch.take(u64::from(outputs) * 8),
    };
    let contiguous = output::Step {
        forward: &forward,
        output: &output,
    };
    let packed_plan = output::PackedStep {
        forward: &forward,
        output: &output,
        tokens_per_sequence: count,
    };
    let work: Vec<_> = (0..sequences)
        .map(|n| Work {
            handle: Handle {
                slot: n,
                generation: 1,
            },
            request: n + 1,
            position: if matches!(shape, Shape::ChunkedPrefill { .. }) {
                10
            } else if matches!(shape, Shape::Decode { .. }) {
                7
            } else {
                0
            },
            token: if matches!(shape, Shape::Prefill { .. } | Shape::PackedPrefill { .. }) {
                0
            } else {
                7
            },
            count,
        })
        .collect();
    let key = Key {
        program: 19,
        segment: 0,
        bindings: 7,
    };
    let mut stage = vec![0u8; 4 << 20];
    let mut push = [0u32; 1024];
    let signal = UnsafeCell::new(0);
    macro_rules! compile {
        ($registry:expr,$storage:expr,$batch:expr) => {
            if !sample {
                model.compile_forward(&forward, $registry, $storage, key, $batch)
            } else if packed {
                model.compile_greedy(&packed_plan, $registry, $storage, key, $batch)
            } else {
                model.compile_greedy(&contiguous, $registry, $storage, key, $batch)
            }
        };
    }
    assert!(compile!(
        Registry {
            entries: &[],
            functions: &functions
        },
        storage(&frame, &mut stage, &mut push, &signal, local),
        &work
    )
    .is_err());
    assert!(push.iter().all(|&v| v == 0));
    let mut wrong = work.clone();
    wrong[0].count += 1;
    assert!(compile!(
        registry,
        storage(&frame, &mut stage, &mut push, &signal, local),
        &wrong
    )
    .is_err());
    if work.len() > 1 {
        let mut duplicate = work.clone();
        duplicate[1] = duplicate[0];
        assert!(compile!(
            registry,
            storage(&frame, &mut stage, &mut push, &signal, local),
            &duplicate
        )
        .is_err());
    }
    if matches!(shape, Shape::Prefill { .. } | Shape::PackedPrefill { .. }) {
        let mut stale = work.clone();
        stale[0].position = 1;
        assert!(compile!(
            registry,
            storage(&frame, &mut stage, &mut push, &signal, local),
            &stale
        )
        .is_err());
    }
    assert!(compile!(
        Registry {
            entries: &entries,
            functions: &[]
        },
        storage(&frame, &mut stage, &mut push, &signal, local),
        &work
    )
    .is_err());
    assert!(push.iter().all(|&v| v == 0)); // missing linked functions cannot publish
    for (source, m) in sources.iter().zip(&code) {
        if source.function_only {
            assert!(unsafe {
                Entry::after_module_upload(
                    *source,
                    payload,
                    m,
                    &mut [],
                    frame.virtual_address(),
                    &windows,
                )
            }
            .is_err());
        } else {
            assert!(unsafe { Function::after_module_upload(*source, payload, m) }.is_err());
        }
    }
    let compiled = compile!(
        registry,
        storage(&frame, &mut stage, &mut push, &signal, local),
        &work
    )
    .unwrap();
    let mut expected = 0;
    let mut sink = |_: native::vllm_stage::Call<'_>| {
        expected += 1;
        Ok(())
    };
    if !sample {
        forward.build(&mut sink).unwrap();
    } else if packed {
        packed_plan.build(&mut sink).unwrap();
    } else {
        contiguous.build(&mut sink).unwrap();
    }
    assert_eq!(compiled.kernel_count(), expected);
    assert!(expected > model.facts().layers * 8);
    assert_eq!(
        compiled.tokens_address(),
        if sample {
            Some(output.tokens_i64)
        } else {
            None
        }
    );
    assert_eq!(
        compiled.product(),
        if sample {
            Product::Tokens(output.tokens_i64)
        } else {
            Product::Hidden(layers.last().unwrap().workspace.down)
        }
    );
    assert_eq!(compiled.push_words().len(), 21);
    let mut at = compiled.root();
    let mut traversed = 0;
    loop {
        let offset = (at - frame.virtual_address()) as usize;
        let bytes = &compiled.descriptor_bytes()[offset..offset + 384];
        let word = |n: usize| u32::from_le_bytes(bytes[n * 4..n * 4 + 4].try_into().unwrap());
        traversed += 1;
        if traversed == expected {
            assert_eq!(word(9) & 1, 1);
            assert_eq!(word(17), 91);
            break;
        }
        assert_eq!(word(9) & 1, 0);
        assert_ne!(word(10) & (1 << 16), 0);
        at = (word(12) as u64) << 8;
    }
    assert_eq!(traversed, expected);
    let mut retained = vec![&weights, &rotary, &frame, &local_map, &work_map, &token_map];
    retained.extend(code.iter());
    assert!(unsafe { compiled.submission(&[&frame]) }.is_err());
    let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut doorbell = [0u32; 37];
    let mut pending = [Pending::FREE; 3];
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: doorbell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 9,
            },
            memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let mut flights = [Flight::FREE; 3];
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut step = compiled.step(18, 0).unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(userd[35], 1);
    assert_eq!(doorbell[36], 9);
    assert_eq!(device.poll(), Ok(None));
    assert_eq!(owner.memory.free(frame.object()), Err(memory::Error::Busy));
    unsafe { std::ptr::write_volatile(signal.get(), 91) };
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Complete);
    let channel = device.into_channel().ok().unwrap();
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut cancelled = compiled.step(19, 0).unwrap();
    assert_eq!(cancelled.post_ready(&mut [&mut device]), Ok(1));
    cancelled.cancel();
    assert_eq!(cancelled.status(), Status::Draining);
    assert_eq!(device.poll(), Ok(None));
    let mut device = device.into_channel().err().unwrap();
    // Cancellation does not invent a fence, reclaim callable modules, or turn
    // a QMD release into successful Request/cache publication.
    assert_eq!(
        owner.memory.free(functions[0].code().object()),
        Err(memory::Error::Busy)
    );
    unsafe { std::ptr::write_volatile(signal.get(), 91) };
    cancelled
        .complete(0, device.poll().unwrap().unwrap())
        .unwrap();
    assert_eq!(cancelled.status(), Status::Cancelled);
    assert!(cancelled.is_drained());
    assert!(device.into_channel().is_ok());
    println!("actual8B {shape:?}: {} layers/{} original kernels + {} functions -> {} QMDs, workspace {}B; one root/Step/doorbell, CPU only",model.facts().layers,entries.len(),functions.len(),expected,scratch.used);
    drop(submissions);
    drop(compiled);
    let mut fifo_for_owner = [0u64; 4];
    let mut userd_for_owner = [0u32; 36];
    let mut bell_for_owner = [0u32; 37];
    let mut pending_for_owner = [Pending::FREE; 3];
    let mut flights_for_owner = [Flight::FREE; 3];
    let mut channel_for_owner = || {
        unsafe {
            Channel::inherit_fenced(
                Aliases {
                    fifo: fifo_for_owner.as_mut_ptr(),
                    entries: 4,
                    userd: userd_for_owner.as_mut_ptr(),
                    userd_bytes: 144,
                    doorbell: bell_for_owner.as_mut_ptr(),
                    doorbell_bytes: 148,
                    token: 9,
                },
                memory::table::Table::from_raw_parts(pending_for_owner.as_mut_ptr(), 3),
            )
        }
        .unwrap()
    };
    let prompt_words = usize::try_from(u64::from(facts.sequence) * u64::from(facts.batch)).unwrap();
    let prompt_bytes = prompt_words * 4
        + facts.batch as usize * std::mem::size_of::<modelos_core::engine::model::InputSlot>();
    let prompt_map = owner.map_in(memory::Tier::Ram, 0xc000000000, prompt_bytes as u64);
    let mut prompt_cells = vec![0u32; prompt_words];
    let mut prompt_slots =
        vec![modelos_core::engine::model::InputSlot::EMPTY; facts.batch as usize];
    retained.push(&prompt_map);
    let inputs = unsafe {
        modelos_core::engine::model::Inputs::after_mapping(
            MappedRange::new(&prompt_map, 0, prompt_bytes as u64).unwrap(),
            &mut prompt_cells,
            &mut prompt_slots,
            facts.sequence,
        )
    }
    .unwrap();
    let paged_layout =
        modelos_core::engine::model::VllmInputLayout::for_shape(shape, facts.layers as usize)
            .unwrap();
    let paged_map = owner.map_in(memory::Tier::Ram, 0xd000000000, paged_layout.bytes as u64);
    let mut paged_words = vec![0u64; paged_layout.bytes.div_ceil(8)];
    let mut next_page = 0u32;
    let slot_tables: Vec<Vec<u32>> = work
        .iter()
        .map(|w| {
            let end = w.position + w.count;
            let pages = end.div_ceil(16);
            let start = next_page * 16 + 1;
            next_page += pages;
            (start..start + end).collect()
        })
        .collect();
    let assignments: Vec<_> = work
        .iter()
        .zip(&slot_tables)
        .map(|(w, slots)| {
            unsafe {
                qwen3::native::metadata::KvAssignment::after_reservation(
                    w.handle, w.request, slots, &work_map,
                )
            }
            .unwrap()
        })
        .collect();
    let paged_inputs = unsafe {
        modelos_core::engine::model::VllmInputs::after_mapping(
            MappedRange::new(&paged_map, 0, paged_layout.bytes as u64).unwrap(),
            &mut paged_words,
            shape,
            facts.layers as usize,
            &assignments,
        )
    }
    .unwrap();
    retained.push(&paged_map);
    let reject = matches!(shape, Shape::Decode { .. } | Shape::ChunkedPrefill { .. });
    let stale_map = owner.map_in(memory::Tier::Ram, 0xe000000000, paged_layout.bytes as u64);
    let permuted_map = owner.map_in(memory::Tier::Ram, 0xf000000000, paged_layout.bytes as u64);
    let mut stale_words = vec![0xa5a5a5a5a5a5a5a5u64; paged_layout.bytes.div_ceil(8)];
    let mut permuted_words = stale_words.clone();
    let stale_assignments: Vec<_> = work
        .iter()
        .zip(&slot_tables)
        .enumerate()
        .map(|(i, (w, slots))| {
            unsafe {
                qwen3::native::metadata::KvAssignment::after_reservation(
                    Handle {
                        generation: w.handle.generation + u32::from(i == 0),
                        ..w.handle
                    },
                    w.request,
                    slots,
                    &work_map,
                )
            }
            .unwrap()
        })
        .collect();
    let mut permuted_tables = slot_tables.clone();
    permuted_tables[0].swap(0, 1);
    let permuted_assignments: Vec<_> = work
        .iter()
        .zip(&permuted_tables)
        .map(|(w, slots)| {
            unsafe {
                qwen3::native::metadata::KvAssignment::after_reservation(
                    w.handle, w.request, slots, &work_map,
                )
            }
            .unwrap()
        })
        .collect();
    let stale_inputs = unsafe {
        modelos_core::engine::model::VllmInputs::after_mapping(
            MappedRange::new(&stale_map, 0, paged_layout.bytes as u64).unwrap(),
            &mut stale_words,
            shape,
            facts.layers as usize,
            &stale_assignments,
        )
    }
    .unwrap();
    let permuted_inputs = unsafe {
        modelos_core::engine::model::VllmInputs::after_mapping(
            MappedRange::new(&permuted_map, 0, paged_layout.bytes as u64).unwrap(),
            &mut permuted_words,
            shape,
            facts.layers as usize,
            &permuted_assignments,
        )
    }
    .unwrap();
    retained.extend([&stale_map, &permuted_map]);
    let activation = model_owner::activation();
    let readback = unsafe {
        modelos_core::engine::model::Readback::after_mapping(
            MappedRange::new(&token_map, 0, u64::from(facts.batch) * 8).unwrap(),
            &token_cells,
        )
    }
    .unwrap();
    let binding = unsafe {
        modelos_core::engine::model::Binding::after_activation(
            &activation,
            channel_for_owner(),
            37, // Synthetic fixture ID; production supplies the OS/runlist ID.
            &mut flights_for_owner,
            &model,
            registry,
            storage(&frame, &mut stage, &mut push, &signal, local),
            &retained,
            readback,
            inputs,
        )
    }
    .ok()
    .unwrap();
    let image = modelos_core::Image::native(&model.envelope().unwrap(), header.weights().bytes)
        .unwrap()
        .named(model.name().unwrap())
        .unwrap();
    let round = modelos_core::engine::model::Round {
        phase: if matches!(shape, Shape::Decode { .. }) {
            modelos_core::Phase::Decode
        } else {
            modelos_core::Phase::Prefill
        },
        work: &work,
        plan: modelos_core::engine::model::Plan::Vllm {
            forward: &forward,
            greedy: sample.then_some(&output),
            packed: packed.then_some(count),
            inputs: &paged_inputs,
        },
    };
    let rejected: Vec<_> = if reject {
        [&stale_inputs, &permuted_inputs]
            .into_iter()
            .map(|inputs| modelos_core::engine::model::Round {
                plan: modelos_core::engine::model::Plan::Vllm {
                    forward: &forward,
                    greedy: sample.then_some(&output),
                    packed: packed.then_some(count),
                    inputs,
                },
                ..round
            })
            .collect()
    } else {
        Vec::new()
    };
    model_owner::drive_with_rejected(
        binding,
        image,
        round,
        expected,
        &signal,
        &token_cells,
        &rejected,
    );
    drop(rejected);
    drop(stale_inputs);
    drop(permuted_inputs);
    drop(stale_assignments);
    drop(permuted_assignments);
    assert!(stale_words.iter().all(|&value| value == 0xa5a5a5a5a5a5a5a5));
    assert!(permuted_words
        .iter()
        .all(|&value| value == 0xa5a5a5a5a5a5a5a5));
    owner.retire(stale_map);
    owner.retire(permuted_map);
    println!("actual8B owner input {shape:?}: wire{}B/fullframe{}B, original paged serializer + charged CPU layers, rejected{}; CPU only",paged_layout.wire.bytes,paged_layout.bytes,if reject{2}else{0});
    drop(paged_inputs);
    drop(assignments);
    let bytes = unsafe {
        std::slice::from_raw_parts(paged_words.as_ptr().cast::<u8>(), paged_layout.bytes)
    };
    let wire = paged_layout.wire;
    let dword =
        |at: u32| u32::from_le_bytes(bytes[at as usize..at as usize + 4].try_into().unwrap());
    let wide =
        |at: u32| u64::from_le_bytes(bytes[at as usize..at as usize + 8].try_into().unwrap());
    let mut row = 0;
    for w in &work {
        for p in w.position..w.position + w.count {
            assert_eq!(
                dword(wire.ids + row * 4),
                if matches!(shape, Shape::Decode { .. }) {
                    w.token
                } else {
                    (p + 7) % facts.vocab
                }
            );
            assert_eq!(wide(wire.positions + row * 8), p as u64);
            assert_eq!(
                wide(wire.slots + row * 8),
                u64::from(slot_tables[w.handle.slot as usize][p as usize] - 1)
            );
            row += 1;
        }
    }
    let embedding = entries
        .iter()
        .find(|entry| entry.source().entry == qwen3::native::vllm_embedding::ENTRY.as_bytes())
        .unwrap();
    let parameter = embedding.resources().parameter_base as usize;
    assert_eq!(
        u64::from_le_bytes(stage[parameter..parameter + 8].try_into().unwrap()),
        paged_map.virtual_address() + u64::from(wire.ids)
    );
    assert_ne!(
        paged_map.virtual_address() + u64::from(wire.ids),
        forward.embedding.token_ids_i32
    );
    owner.retire(paged_map);
    owner.retire(token_map);
    owner.retire(prompt_map);
    drop(entries);
    drop(functions);
    drop(model);
    for m in code {
        owner.retire(m);
    }
    owner.retire(frame);
    owner.retire(local_map);
    owner.retire(work_map);
    owner.retire(weights);
    owner.retire(rotary);
}
fn run(shape: Shape, sample: bool) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || actual(shape, sample))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
fn actual_image_decode1() {
    run(Shape::Decode { sequences: 1 }, true);
}
#[test]
fn actual_image_decode16() {
    run(Shape::Decode { sequences: 16 }, true);
}
#[test]
fn actual_image_prefill128() {
    run(Shape::Prefill { tokens: 128 }, true);
}
#[test]
fn actual_image_packed16x128() {
    run(
        Shape::PackedPrefill {
            tokens_per_sequence: 128,
        },
        true,
    );
}

#[test]
fn actual_image_continuation257_forward_only() {
    run(Shape::ChunkedPrefill { tokens: 257 }, false);
}
