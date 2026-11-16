// SPDX-License-Identifier: MIT
//! Actual 8B Image/modules -> original calls -> QMD chain -> Step/Channel.
//! All GPU data/upload/MMU/releases are CPU-emulated; no GPU arithmetic claim.
use modelos_core::{gpu::{
        self,
        channel::{Aliases, Channel, Pending},
        checkpoint::MappedRange,
        entry::DriverWindows,
        execution::{Flight, GpuDevice, Key},
        launch::LocalStorage,
        page_tables::Mapping,
    },image::{modules::{Entry, Function, Registry}, MappedPart, NativeBinding, ProgramPayload},memory,step::{Device, Status},Handle,Work};
use modelos_models::{qwen3::{
        self,
        native::{
            self,
            paged_attention::{Attention, Buffers, Shape, StorageLayout},
            embedding_norm::EmbeddingRms,
            paged_ops as forward, greedy as output,
        },
        program::{Product, Storage},
    }};
use std::cell::UnsafeCell;
#[path = "support/model_modules.rs"]
mod model_modules;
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
fn actual(shape: Shape, sample: bool, automatic: bool) {
    let bridge=automatic;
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
    let selected=modelos_models::activation::Qwen::bind(NativeBinding::new(d,&parts).unwrap()).unwrap();
    use modelos_core::model::activation::Factory;
    let context_layout=modelos_models::activation::FACTORY.native_layout(&d).unwrap();
    assert!(context_layout.align()<=std::mem::align_of::<u64>());
    let mut context_words=vec![0xa5a5_a5a5_a5a5_a5a5u64;context_layout.size().div_ceil(8)];
    let context_bytes=unsafe{std::slice::from_raw_parts_mut(context_words.as_mut_ptr().cast::<u8>(),context_layout.size())};
    assert!(unsafe{modelos_models::activation::FACTORY.bind_native(
        NativeBinding::new(d,&parts).unwrap(),&mut context_bytes[..context_layout.size()-1])}.is_err());
    assert!(context_bytes.iter().all(|b|*b==0xa5));
    let os_model=unsafe{modelos_models::activation::FACTORY.bind_native(
        NativeBinding::new(d,&parts).unwrap(),context_bytes)}.unwrap();
    let model=selected.model();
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
    let code_refs: Vec<_> = code.iter().collect();
    let modules = modelos_core::image::modules::upload::Modules::new(d, payload, &code_refs).unwrap();
    let uploaded = model_modules::upload(&mut owner, modules);
    let functions: Vec<_> = sources
        .iter()
        .enumerate()
        .filter(|(_, s)| s.function_only)
        .map(|(i, _)| uploaded.function(i).unwrap())
        .collect();
    let frame = owner.map_in(memory::Tier::Ram, 0x4000000000, (4 << 20) + 8192);
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let entries: Vec<_> = sources
        .iter()
        .zip(&mut templates)
        .enumerate()
        .filter(|(_, (s, _))| !s.function_only)
        .map(|(i, (_, template))| {
            uploaded
                .entry(i, template, frame.virtual_address(), &windows)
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
    let state=selected.state_layout().unwrap();
    assert_eq!(state.page_tokens,16);
    assert_eq!(state.kv_tokens,(facts.kv_slots-1)/16*16);
    let cache_blocks=if automatic {state.kv_tokens/16}else{512};
    let cache_bytes=u64::from(cache_blocks)*16*u64::from(dimensions.kv)*4;
    let mut kv_pool = memory::state::kv::KvPool::<1024>::allocate(
        &mut owner.memory,
        memory::Tier::Vram,
        cache_bytes * u64::from(model.facts().layers),
        2 << 20,
        cache_blocks * 16,
        16,
    )
    .unwrap();
    let kv_map = owner.map_object(kv_pool.object(), 0x9800000000);
    let mut kv_scratch = Scratch {
        base: kv_map.virtual_address(),
        bytes: kv_map.bytes(),
        used: 0,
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
            cache: kv_scratch.take(cache_bytes),
            cache_blocks,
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
    let mut sink = |_: native::paged_attention_stage::Call<'_>| {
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
    let mut retained = vec![
        &weights, &rotary, &frame, &local_map, &work_map, &token_map, &kv_map,
    ];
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
    let input_arena_layout =
        modelos_models::qwen3::execution::InputsLayout::new(facts.sequence, facts.batch as usize)
            .unwrap();
    let prompt_bytes = input_arena_layout.bytes;
    let prompt_map = owner.map_in(memory::Tier::Ram, 0xc000000000, prompt_bytes as u64);
    let mut prompt_cells = vec![0u64; prompt_bytes.div_ceil(8)];
    retained.push(&prompt_map);
    // Actual ObjectMemory allocation/pins and PTE mapping, but physical pool
    // initialization, its CPU alias and device/MMU visibility are EMULATED.
    let mut kv_source =
        unsafe { memory::state::kv::PoolSource::after_pool_init(&mut owner.memory, &mut kv_pool) }
            .unwrap();
    let inputs=if bridge {
        unsafe{modelos_core::model::activation::Model::initialize_inputs(os_model,
            MappedRange::new(&prompt_map,0,prompt_bytes as u64).unwrap(),&mut prompt_cells,&mut kv_source)}.unwrap();None
    }else{Some(unsafe {
        selected.initialize_inputs(
            MappedRange::new(&prompt_map, 0, prompt_bytes as u64).unwrap(),
            &mut prompt_cells,
            &mut kv_source,
        )
    }
    .unwrap())};

    let paged_layout =
        modelos_models::qwen3::execution::PagedInputLayout::capacity(
            facts.rows, facts.batch, facts.layers as usize).unwrap();
    let paged_map = owner.map_in(memory::Tier::Ram, 0xd000000000, paged_layout.bytes as u64);
    let mut paged_words = vec![0u64; paged_layout.bytes.div_ceil(8)];
    // Expected logical IDs follow the SAME broker's admission order, including
    // its page granularity; these tables are observations, never reservations.
    let mut next_slot = 1u32;
    let slot_tables: Vec<Vec<u32>> = work
        .iter()
        .map(|w| {
            let demand = model_owner::prompt_length(*w, !sample) + 1;
            let start = next_slot;
            next_slot += demand.div_ceil(16) * 16;
            (start..start + demand).collect()
        })
        .collect();
    let metadata=unsafe{selected.initialize_metadata(
        MappedRange::new(&paged_map,0,paged_layout.bytes as u64).unwrap(),
        std::slice::from_raw_parts(paged_words.as_mut_ptr().cast::<UnsafeCell<u8>>(),paged_layout.bytes),
        &kv_map,
    )}.unwrap();
    let modelos_models::activation::Metadata::Qwen3Paged(paged_inputs)=&metadata
        else{panic!("paged Image selected native metadata")};
    retained.push(&paged_map);
    let reject = matches!(shape, Shape::Decode { .. } | Shape::ChunkedPrefill { .. });
    let layer_map = owner.map_in(memory::Tier::Ram, 0xe000000000, paged_layout.bytes as u64);
    let missing_map = owner.map_in(memory::Tier::Ram, 0xf000000000, paged_layout.bytes as u64);
    let mut layer_words = vec![0xa5a5a5a5a5a5a5a5u64; paged_layout.bytes.div_ceil(8)];
    let mut missing_words = layer_words.clone();
    let layer_inputs = unsafe {
        modelos_models::qwen3::execution::PagedInputs::after_mapping(
            MappedRange::new(&layer_map, 0, paged_layout.bytes as u64).unwrap(),
            &mut layer_words,
            shape,
            1,
            &kv_map,
        )
    }
    .unwrap();
    let missing_inputs = unsafe {
        modelos_models::qwen3::execution::PagedInputs::after_mapping(
            MappedRange::new(&missing_map, 0, paged_layout.bytes as u64).unwrap(),
            &mut missing_words,
            shape,
            facts.layers as usize,
            &kv_map,
        )
    }
    .unwrap();
    // First frame has insufficient layer-view capacity; second mapping is not
    // retained by the Binding. Both must refuse BEFORE writing the input frame.
    retained.push(&layer_map);
    let activation = model_owner::activation();
    let readback=if bridge {
        unsafe{modelos_core::model::activation::Model::initialize_metadata(os_model,MappedRange::new(&paged_map,0,paged_layout.bytes as u64).unwrap(),std::slice::from_raw_parts(paged_words.as_ptr().cast::<UnsafeCell<u8>>(),paged_layout.bytes),&kv_map)}.unwrap();
        unsafe{modelos_core::model::activation::Model::initialize_output(os_model,
            MappedRange::new(&token_map,0,u64::from(facts.batch)*8).unwrap(),&token_cells)}.unwrap();None
    }else{Some(unsafe {
        selected.initialize_output(
            MappedRange::new(&token_map, 0, u64::from(facts.batch) * 8).unwrap(),
            &token_cells,
        )
    }
    .unwrap())};

    let image = modelos_core::Image::native(&model.envelope().unwrap(), header.weights().bytes)
        .unwrap()
        .named(model.name().unwrap())
        .unwrap();
    let recipe=selected.execution_layout(registry).unwrap();
    assert!(recipe.frame().align()<=core::mem::align_of::<u64>());
    let mut argument_words=vec![0u64;recipe.frame().size().div_ceil(8)];
    if automatic { println!("paged Image requirements CPU: scratch{}B/argument{}B/descriptor{}B/push{}words/KV{}B/page{}tokens/{}cacheblocks; no GPU execution",
        recipe.workspace_bytes(),recipe.frame().size(),recipe.staging().descriptors,
        recipe.staging().push_words,state.kv_bytes,state.page_tokens,cache_blocks); }
    let mut manual_runtime=std::mem::MaybeUninit::uninit();
    let binding=if bridge {
        unsafe{modelos_core::model::activation::Model::initialize_arguments(os_model,registry,
            std::slice::from_raw_parts_mut(argument_words.as_mut_ptr().cast(),recipe.frame().size()),
            MappedRange::new(&kv_map,0,kv_map.bytes()).unwrap(),cache_bytes/2)}.unwrap();
        unsafe {modelos_core::model::activation::Model::bind_execution(os_model,
                &activation,channel_for_owner(),37,&mut flights_for_owner,registry,
                storage(&frame,&mut stage,&mut push,&signal,local),&retained,
                MappedRange::new(&work_map,0,work_map.bytes()).unwrap(),state.kv_tokens+1,170)
            }.ok().unwrap()
    }else if automatic {
        let arguments=unsafe{recipe.initialize(&selected,
            std::slice::from_raw_parts_mut(argument_words.as_mut_ptr().cast(),recipe.frame().size()),
            MappedRange::new(&kv_map,0,kv_map.bytes()).unwrap(),cache_bytes/2)}.unwrap();
        let rounds=unsafe{arguments.rounds(&selected,registry,
            MappedRange::new(&work_map,0,work_map.bytes()).unwrap(),&metadata,state.kv_tokens+1,170)}.unwrap();
        (unsafe {
        selected.bind_execution(
            &activation,
            channel_for_owner(),
            37, // Synthetic fixture ID; production supplies the OS/runlist ID.
            &mut flights_for_owner,
            registry,
            storage(&frame, &mut stage, &mut push, &signal, local),
            &retained,
            readback.unwrap(),
            inputs.unwrap(),
        )
    }
    .ok()
    .unwrap()).with_automatic(rounds).ok().unwrap()
    }else{manual_runtime.write(qwen3::execution::RuntimeSlot::new(unsafe {
        selected.bind_execution(
            &activation,
            channel_for_owner(),
            37, // Synthetic fixture ID; production supplies the OS/runlist ID.
            &mut flights_for_owner,
            registry,
            storage(&frame, &mut stage, &mut push, &signal, local),
            &retained,
            readback.unwrap(),
            inputs.unwrap(),
        )
    }
    .ok()
    .unwrap())).binding().unwrap()};
    let round = modelos_models::qwen3::execution::Round {
        phase: if matches!(shape, Shape::Decode { .. }) {
            modelos_core::Phase::Decode
        } else {
            modelos_core::Phase::Prefill
        },
        work: &work,
        plan: modelos_models::qwen3::execution::Plan::Paged {
            forward: &forward,
            greedy: sample.then_some(&output),
            packed: packed.then_some(count),
            inputs: &paged_inputs,
        },
    };
    let rejected: Vec<_> = if reject {
        [&layer_inputs, &missing_inputs]
            .into_iter()
            .map(|inputs| modelos_models::qwen3::execution::Round {
                plan: modelos_models::qwen3::execution::Plan::Paged {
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
    if automatic {
        model_owner::drive_automatic(binding,image,round,&signal,&token_cells);
        if bridge{unsafe{os_model.retire()};assert_eq!(os_model.facts().key,facts.key);assert!(os_model.state_layout().is_err());}

    }else {
    model_owner::drive_with_rejected(
        binding,
        image,
        round,
        expected,
        &signal,
        &token_cells,
        &rejected,
    );
    }
    drop(rejected);
    drop(layer_inputs);
    drop(missing_inputs);
    assert!(layer_words.iter().all(|&value| value == 0xa5a5a5a5a5a5a5a5));
    assert!(missing_words
        .iter()
        .all(|&value| value == 0xa5a5a5a5a5a5a5a5));
    owner.retire(layer_map);
    owner.retire(missing_map);
    println!("actual8B owner input {shape:?}: capacity_wire{}B/fullframe{}B, original paged serializer + charged CPU layers, rejected{}; CPU only",paged_layout.wire.bytes,paged_layout.bytes,if reject{2}else{0});
    drop(metadata);
    drop(kv_source);
    assert_eq!(kv_pool.token_stats().allocated_bytes, 0);
    owner.unmap(kv_map);
    kv_pool.retire(&mut owner.memory).ok().unwrap();
    let bytes = unsafe {
        std::slice::from_raw_parts(paged_words.as_ptr().cast::<u8>(), paged_layout.bytes)
    };
    let observed_shape=if automatic{Shape::Decode{sequences:1}}else{shape};
    let wire = qwen3::native::paged_metadata::Layout::for_shape(observed_shape).unwrap();
    let dword =
        |at: u32| u32::from_le_bytes(bytes[at as usize..at as usize + 4].try_into().unwrap());
    let wide =
        |at: u32| u64::from_le_bytes(bytes[at as usize..at as usize + 8].try_into().unwrap());
    let observed_work=if automatic{vec![Work{position:128,count:1,token:17,..work[0]}]}else{work.clone()};
    let mut row = 0;
    for w in &observed_work {
        for p in w.position..w.position + w.count {
            assert_eq!(
                dword(wire.ids + row * 4),
                if matches!(observed_shape, Shape::Decode { .. }) {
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
        .find(|entry| entry.source().entry == qwen3::native::embedding_norm::ENTRY.as_bytes())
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
    drop(uploaded);
    drop(code_refs);
    drop(selected);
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
        .spawn(move || actual(shape, sample, false))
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

#[test]
fn actual_image_automatic_prefill128_decode1() {
    std::thread::Builder::new().stack_size(16<<20)
        .spawn(||actual(Shape::Prefill{tokens:128},true,true)).unwrap().join().unwrap();
}

#[test]
fn actual_image_serial_workspace_preserves_live_versions_in_bounded_memory() {
    let (header,directory,_programs)=current("/workspaces/modelos/assets/qwen3-8b-native-image-runtime-v3-r1/image.bin");
    let mut owner=Owner::new();
    let weights=owner.map(0x100000000,header.weights().bytes);
    let rotary=owner.map(0x1000000000,header.rotary().bytes);
    let parts=[MappedPart{source:header.weights(),mapping:&weights},MappedPart{source:header.rotary(),mapping:&rotary}];
    let model=qwen3::Model::bind(NativeBinding::new(header.bind(&directory).unwrap(),&parts).unwrap()).unwrap();
    let layout=native::paged_workspace::Layout::for_model(&model).unwrap();
    let state=qwen3::execution::activation::StateLayout::for_model(&model).unwrap();
    // A bounded CPU allocator scenario, not the real guest's free-VRAM grant.
    // The original full-Image per-layer temporary plan cannot admit this model
    // beside its weights and private KV here; never shrink those Image facts.
    let mut bounded=memory::ObjectMemory::<16,32>::new(147);
    bounded.add_range(memory::Tier::Vram,memory::Range{address:2<<20,bytes:(32<<30)-(2<<20)}).unwrap();
    // The preceding catalogue model is retained, as in the real failing job.
    // Account only its original weight extent: other prior allocations would
    // reduce free space further, never rescue a too-large temporary lifetime.
    use std::io::Read;
    let mut prior=std::fs::File::open("/workspaces/modelos/assets/qwen3-0.6b-native-image-runtime-v3-r1/image.bin").unwrap();
    let mut page=[0u8;4096];prior.read_exact(&mut page).unwrap();
    let prior_header=modelos_core::image::NativeHeader::parse(&page,prior.metadata().unwrap().len()).unwrap();
    let charge=|bytes:u64|(bytes+(2<<20)-1)&!((2<<20)-1);
    let prior_weights=bounded.allocate(memory::Kind::Tensor,memory::Tier::Vram,charge(prior_header.weights().bytes),2<<20).unwrap();
    let w=bounded.allocate(memory::Kind::Tensor,memory::Tier::Vram,charge(header.weights().bytes),2<<20).unwrap();
    let kv=bounded.allocate(memory::Kind::KvBlock,memory::Tier::Vram,charge(state.kv_bytes),2<<20).unwrap();
    // Original full-Image plan from the retained pre-fix CPU receipt. It is
    // an input to this failed-boundary regression, not a runtime size rule.
    let before=bounded.stats(memory::Tier::Vram);
    assert_eq!(bounded.allocate(memory::Kind::Tensor,memory::Tier::Vram,charge(11_995_620_352),2<<20),Err(memory::Error::NoSpace));
    assert_eq!(bounded.stats(memory::Tier::Vram),before);
    let scratch=bounded.allocate(memory::Kind::Tensor,memory::Tier::Vram,charge(layout.bytes),2<<20).unwrap();
    assert_eq!(bounded.get(prior_weights).unwrap().bytes,charge(prior_header.weights().bytes));
    assert_eq!(bounded.get(w).unwrap().bytes,charge(header.weights().bytes));
    assert_eq!(bounded.get(kv).unwrap().bytes,charge(state.kv_bytes));
    assert_eq!(bounded.get(scratch).unwrap().bytes,charge(layout.bytes));
    let workspace=owner.map(0x9000000000,layout.bytes);
    let cache=owner.map(0x9800000000,state.kv_bytes);
    let metadata=owner.map_in(memory::Tier::Ram,0xa000000000,1<<20);
    let tokens=owner.map_in(memory::Tier::Ram,0xb000000000,128);
    let blocks=state.kv_tokens/state.page_tokens;
    let cache_bytes=state.kv_bytes/u64::from(model.facts().layers);
    for shape in [Shape::Decode{sequences:1},Shape::Prefill{tokens:128},Shape::Prefill{tokens:model.facts().rows}] {
        let mut layers:Vec<std::mem::MaybeUninit<forward::Layer>>=
            (0..model.facts().layers).map(|_|std::mem::MaybeUninit::uninit()).collect();
        let (f,g)=unsafe{layout.forward(&model,layers.as_mut_ptr().cast(),shape,
            workspace.virtual_address(),cache.virtual_address(),cache_bytes,blocks,
            metadata.virtual_address(),(metadata.virtual_address()+0x80000,metadata.virtual_address()+0x80004),
            metadata.virtual_address()+0x80010,tokens.virtual_address(),170)}.unwrap();
        assert_eq!(f.layers.len(),model.facts().layers as usize);
        let first=f.layers[0].workspace;
        let mut version=forward::State{normalized:f.embedding.normalized,residual:f.embedding.raw_embedding};
        let initial=version;
        let mut alternate=None;
        for (i,l) in f.layers.iter().enumerate(){
            // All non-KV temporaries have one serial lifetime. Their old values
            // have no consumer after that block's complete dependent kernel chain.
            assert_eq!((l.workspace.qkv,l.workspace.query,l.workspace.key,l.workspace.attention,
                l.workspace.projected,l.workspace.mlp_normalized,l.workspace.gate_up,l.workspace.activated,l.workspace.down),
                (first.qkv,first.query,first.key,first.attention,first.projected,first.mlp_normalized,first.gate_up,first.activated,first.down));
            assert_eq!(l.attention.buffers.cache,cache.virtual_address()+i as u64*cache_bytes);
            let norm=if i+1==f.layers.len(){f.final_norm}else{f.layers[i+1].weights.input_norm};
            let product=l.build(f.dimensions,version,f.positions_i64,f.cos_sin,norm,|_|Ok(())).unwrap();
            match product {
                forward::Product::Next(next)=>{
                    assert_ne!(next.normalized,version.normalized);
                    assert_ne!(next.residual,version.residual);
                    assert_ne!(next.normalized,next.residual);
                    assert_ne!(next.normalized,l.workspace.down);
                    assert_ne!(next.residual,l.workspace.down);
                    if i==0 {alternate=Some(next);}
                    assert_eq!(next,if i&1==0{alternate.unwrap()}else{initial});
                    version=next;
                },
                forward::Product::Final{normalized}=>{
                    assert_eq!(i+1,f.layers.len());
                    assert_eq!(normalized,g.selection.hidden);
                },
            }
        }
        let mut calls=0;
        f.build(|_|{calls+=1;Ok(())}).unwrap();
        assert!(calls>model.facts().layers*8);
    }
    println!("actual Image serial-lifetime CPU: {} layers, scratch{}B, KV{}B unchanged, two live state versions; bounded32GiB allocator and original kernel argument factories only, no device arithmetic/fence",model.facts().layers,layout.bytes,state.kv_bytes);
}
