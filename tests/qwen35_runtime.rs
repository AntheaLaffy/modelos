// SPDX-License-Identifier: MIT
//! Actual original Image/Memory/MMU and the one Engine runtime. Data, aliases,
//! activation visibility, kernel math and final GPU releases are EMULATED.
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    engine::ModelGpu,
    gpu::{
        channel::{Aliases, Channel, Pending},
        entry::DriverWindows,
        execution::Flight,
        launch::LocalStorage,
        program::Storage,
    },
    image::{modules::Registry, MappedPart, NativeBinding, ProgramPayload},
    memory::{
        self,
        state::kv::{KvPool, PoolSource},
    },
    model::{BindFailure, Factory as _},
    Engine, Error, Handle, Image, Phase, Work,
};
use modelos_models::activation::FACTORY;
use std::cell::UnsafeCell;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[path = "support/model_modules.rs"]
mod model_modules;
#[path = "support/model_owner.rs"]
mod model_owner;
#[path = "support/paths.rs"]
mod paths;
#[path = "support/gpu_program.rs"]
mod support;
fn drive(rows: u32, cancel: bool) {
    drive_project(rows, cancel, false)
}
fn drive_project(rows: u32, cancel: bool, project: bool) {
    drive_case(rows, cancel, project, None)
}
fn drive_case(rows: u32, cancel: bool, project: bool, parallel: Option<(u32, u32)>) {
    drive_mtp_case(rows, cancel, project, parallel, None)
}
fn drive_mtp_case(
    rows: u32,
    cancel: bool,
    project: bool,
    parallel: Option<(u32, u32)>,
    mtp_keep: Option<u32>,
) {
    drive_mtp_case_with_kv(rows, cancel, project, parallel, mtp_keep, KvFixture::Device)
}
#[derive(Clone, Copy)]
enum KvFixture {
    Device,
    Mixed,
    FullMixed,
    RestoredMixed,
}
fn drive_mtp_case_with_kv(
    rows: u32,
    cancel: bool,
    project: bool,
    parallel: Option<(u32, u32)>,
    mtp_keep: Option<u32>,
    fixture: KvFixture,
) {
    let split_kv = !matches!(fixture, KvFixture::Device);
    let full_context = matches!(fixture, KvFixture::FullMixed | KvFixture::RestoredMixed);
    let restored_context = matches!(fixture, KvFixture::RestoredMixed);
    let mixed = mtp_keep == Some(4);
    let short = mtp_keep == Some(5);
    let mixed_prefill = mtp_keep == Some(6);
    let tiled_prefill = mtp_keep == Some(8);
    let accepted = if short {
        2
    } else {
        mtp_keep.unwrap_or(3).min(3)
    };
    let mtp = mtp_keep.is_some();
    let (prompt_len, quantum) = parallel.unwrap_or((2, 1));
    let warm_position = if parallel.is_some() { quantum } else { 1 };
    let input_tokens: Vec<u32> = if parallel.is_some() {
        (0..prompt_len).map(|n| 101 + n).collect()
    } else {
        vec![101, 201]
    };
    let (h, d, data) = if mtp {
        let (header, directory, _) = if full_context {
            hybrid_input::published_input()
        } else {
            hybrid_input::input()
        };
        let h = modelos_core::image::NativeHeader::parse(
            &header,
            u64::from_le_bytes(header[16..24].try_into().unwrap()),
        )
        .unwrap();
        let data = if !full_context && std::env::var_os("MODELOS_HYBRID_PREVIEW").is_some() {
            hybrid_input::preview_programs(h)
        } else {
            support::current(hybrid_input::image().to_str().unwrap()).2
        };
        (h, directory, data)
    } else {
        let path = std::env::var("MODELOS_QWEN35_IMAGE").expect("sole native Image");
        support::current(&path)
    };
    let directory = h.bind(&d).unwrap();
    let facts = directory.metadata();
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
    let context_layout = FACTORY.native_layout(&directory).unwrap();
    let mut context_words = vec![0u64; context_layout.size().div_ceil(8)];
    assert!(context_layout.align() <= 8);
    let context_bytes = unsafe {
        std::slice::from_raw_parts_mut(context_words.as_mut_ptr().cast(), context_layout.size())
    };
    let model = unsafe {
        FACTORY.bind_native(
            NativeBinding::new(directory, &parts).unwrap(),
            context_bytes,
        )
    }
    .unwrap();
    let sources: Vec<_> = directory.programs().map(Result::unwrap).collect();
    let programs = modelos_core::image::Programs::Native(directory);
    let payload = ProgramPayload::new(h.programs(), &data).unwrap();
    let mut code = Vec::new();
    let mut slots = Vec::new();
    let mut templates = Vec::new();
    let mut max_local = 16;
    let mut va = 0x8000000000;
    for (i, s) in sources.iter().enumerate() {
        let c = modelos_core::gpu::Cubin::parse(payload.module(*s).unwrap()).unwrap();
        let bank = if s.function_only {
            0
        } else {
            let p =
                modelos_core::gpu::entry::requirements(c, std::str::from_utf8(s.entry).unwrap())
                    .unwrap();
            max_local = max_local.max(p.local_bytes.div_ceil(16) * 16);
            p.constant0_bytes
        };
        templates.push(vec![0; bank]);
        let first = modelos_core::image::modules::upload::owner(&programs, i).unwrap();
        if first == i {
            let m = owner.map(va, c.image_bytes().unwrap() as u64);
            va += (m.bytes() + (2 << 20) - 1) & !((2 << 20) - 1);
            slots.push(code.len());
            code.push(m);
        } else {
            slots.push(slots[first]);
        }
    }
    let code_refs: Vec<_> = slots.iter().map(|&i| &code[i]).collect();
    let uploaded = model_modules::upload(
        &mut owner,
        modelos_core::image::modules::upload::Modules::new(programs, payload, &code_refs).unwrap(),
    );
    let template_frame = owner.map_in(memory::Tier::Ram, 0x6500000000, 1 << 20);
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let functions: Vec<_> = sources
        .iter()
        .enumerate()
        .filter(|(_, s)| s.function_only)
        .map(|(i, _)| uploaded.function(i).unwrap())
        .collect();
    let entries: Vec<_> = sources
        .iter()
        .zip(templates.iter_mut())
        .enumerate()
        .filter(|(_, (s, _))| !s.function_only)
        .map(|(i, (_, t))| {
            uploaded
                .entry(i, t, template_frame.virtual_address(), &windows)
                .unwrap()
        })
        .collect();
    let registry = Registry {
        entries: &entries,
        functions: &functions,
    };
    model.validate_registry(registry).unwrap();
    let execution = model.execution_layout(registry).unwrap();
    let state = model
        .state_layout_for_tokens(if full_context {
            facts.sequence
        } else if tiled_prefill {
            16384
        } else if parallel.is_some() {
            8192
        } else {
            256
        })
        .unwrap();
    let ceiling = model.state_layout_for_tokens(u32::MAX).unwrap();
    assert_eq!(ceiling.kv_tokens, facts.kv_slots - 1);
    if !mtp {
        assert_eq!(ceiling.kv_bytes, 7219937280);
    }
    let initial = model.state_layout().unwrap();
    assert_eq!(
        initial.kv_tokens,
        if mtp {
            facts.sequence.min(facts.rows)
        } else {
            ceiling.kv_tokens
        }
    );
    if mtp {
        assert!(initial.kv_bytes < ceiling.kv_bytes);
        assert_eq!(
            initial.kv_bytes,
            model
                .state_layout_for_tokens(facts.sequence.min(facts.rows))
                .unwrap()
                .kv_bytes
        );
    }
    assert!(model.state_layout_for_tokens(0).is_err());
    if full_context {
        // Address capacity in the emulated allocator, not a guest RAM allocation.
        owner
            .memory
            .add_range(
                memory::Tier::Ram,
                memory::Range {
                    address: 16 << 30,
                    bytes: 64 << 30,
                },
            )
            .unwrap();
    }
    println!(
        "mixed KV host layout sequence={} kv_tokens={} kv_bytes={}",
        facts.sequence, state.kv_tokens, state.kv_bytes
    );
    if full_context {
        assert_eq!(state.kv_tokens, 262144);
    }
    let mut pool = if split_kv {
        let first = if full_context {
            12 << 30
        } else {
            (state.kv_bytes / 2) & !((2 << 20) - 1)
        };
        assert!(first > 0 && first < state.kv_bytes);
        let backing = memory::KvBacking::reserve_split(
            &mut owner.memory,
            &[memory::Tier::Vram, memory::Tier::Ram],
            &[first, state.kv_bytes - first],
            2 << 20,
            state.kv_tokens,
            1,
        )
        .unwrap();
        KvPool::<32>::from_backing(&owner.memory, backing)
            .ok()
            .unwrap()
    } else {
        let pool_backing = memory::KvBacking::reserve(
            &mut owner.memory,
            memory::Tier::Vram,
            state.kv_bytes,
            2 << 20,
            state.kv_tokens,
            1,
        )
        .unwrap();
        KvPool::<32>::from_backing(&owner.memory, pool_backing).unwrap()
    };
    let kv = owner.map_object(pool.object(), 0x2000000000);
    let mut at = kv.virtual_address() + kv.bytes();
    let kv_tail: Vec<_> = pool.extents()[1..]
        .iter()
        .map(|extent| {
            let mapping = owner.map_object(extent.id, at);
            at += mapping.bytes();
            mapping
        })
        .collect();
    let kv_more: Vec<_> = kv_tail.iter().collect();
    let kv_range = MappedRange::over(&kv, &kv_more, 0, state.kv_bytes).unwrap();
    let metadata_source = owner.map_in(memory::Tier::Ram, 0x3000000000, state.metadata_bytes);
    let metadata_dest = owner.map(0x3100000000, state.metadata_bytes);
    let cells: Vec<_> = (0..state.metadata_bytes)
        .map(|_| UnsafeCell::new(0xa5u8))
        .collect();
    let workspace = owner.map(0x4000000000, execution.workspace_bytes);
    let local_map = owner.map(
        0x6000000000,
        LocalStorage::requirements(max_local, 512).unwrap().1,
    );
    let prompt = owner.map_in(memory::Tier::Ram, 0x6200000000, state.input_bytes as u64);
    let mut prompt_words = vec![0u64; state.input_bytes.div_ceil(8)];
    let output = owner.map_in(memory::Tier::Ram, 0x6300000000, facts.batch as u64 * 8);
    let token_cells: Vec<_> = (0..facts.batch).map(|_| UnsafeCell::new(-1i64)).collect();
    let l = execution.staging;
    let descriptors = owner.map(0x7000000000, l.descriptors as u64);
    let push_offset = (l.descriptors as u64 + 255) & !255;
    let signal_offset = push_offset + l.push_words as u64 * 4;
    let cpu_frame = owner.map_in(memory::Tier::Ram, 0x7100000000, signal_offset + 4);
    let signal = UnsafeCell::new(0u32);
    let mut descriptor_bytes = vec![0; l.descriptors];
    let mut push = vec![0; l.push_words];
    let mut arguments = vec![0xa5a5_a5a5_a5a5_a5a5u64; execution.frame.size().div_ceil(8)];
    let argument_bytes = unsafe {
        std::slice::from_raw_parts_mut(arguments.as_mut_ptr().cast(), execution.frame.size())
    };
    let mut mappings = vec![
        &weights,
        &rotary,
        &kv,
        &metadata_source,
        &metadata_dest,
        &workspace,
        &local_map,
        &prompt,
        &output,
        &descriptors,
        &cpu_frame,
        &template_frame,
    ];
    mappings.extend(code_refs.iter().copied());
    mappings.extend(kv_more.iter().copied());
    let mut source = unsafe { PoolSource::after_pool_init(&mut owner.memory, &mut pool) }.unwrap();
    // Preserve the production Resources -> Acceptance initialization order.
    unsafe {
        model
            .initialize_inputs(
                MappedRange::new(&prompt, 0, state.input_bytes as u64).unwrap(),
                &mut prompt_words,
                &mut source,
            )
            .unwrap();
        model
            .initialize_metadata(
                MappedRange::new(&metadata_source, 0, state.metadata_bytes).unwrap(),
                &cells,
                MappedRange::new(&metadata_dest, 0, state.metadata_bytes).unwrap(),
                kv_range,
            )
            .unwrap();
        model
            .initialize_output(
                MappedRange::new(&output, 0, facts.batch as u64 * 8).unwrap(),
                &token_cells,
            )
            .unwrap();
        model
            .initialize_arguments(registry, argument_bytes, kv_range, state.kv_stride)
            .unwrap();
    }
    let storage = Storage {
        descriptors: MappedRange::new(&descriptors, 0, l.descriptors as u64).unwrap(),
        descriptor_source: Some(MappedRange::new(&cpu_frame, 0, l.descriptors as u64).unwrap()),
        descriptor_bytes: &mut descriptor_bytes,
        push: MappedRange::new(&cpu_frame, push_offset, l.push_words as u64 * 4).unwrap(),
        push_words: &mut push,
        signal: MappedRange::new(&cpu_frame, signal_offset, 4).unwrap(),
        signal_cpu: &signal,
        value: 91,
        windows,
        local: LocalStorage {
            address: local_map.virtual_address(),
            bytes: local_map.bytes(),
            bytes_per_thread: max_local,
            tpc_slots: 512,
        },
        timing: None,
        initialize_context: true,
    };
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
    let binding = unsafe {
        model.bind_execution(
            &model_owner::activation(),
            channel,
            37,
            &mut flights,
            registry,
            storage,
            &mappings,
            MappedRange::new(&workspace, 0, execution.workspace_bytes).unwrap(),
            state.kv_tokens + 1,
            170,
        )
    }
    .unwrap_or_else(|e| match e {
        BindFailure::Channel(e, _) | BindFailure::Binding(e, _) => panic!("bind_execution: {e:?}"),
    });
    let mut image = Image::native(&directory.envelope().unwrap(), h.weights().bytes)
        .unwrap()
        .named(directory.name().unwrap())
        .unwrap();
    image.validate(image.identity()).unwrap();
    let mut gpu = ModelGpu::with_binding(binding);
    let mut arena = vec![
        Work {
            handle: Handle {
                slot: 0,
                generation: 1
            },
            request: 1,
            position: 0,
            count: 2,
            token: 999
        };
        facts.batch as usize
    ];
    Engine::load(&mut gpu, &image).unwrap();
    unsafe { Engine::bind_batch_storage(&mut gpu, arena.as_mut_ptr(), arena.len()) };
    let mut work: Vec<_> = (0..rows)
        .map(|i| Work {
            handle: Handle {
                slot: i,
                generation: 1,
            },
            request: i + 1,
            position: 0,
            count: if mixed_prefill && i == 0 {
                quantum
            } else {
                prompt_len
            },
            token: 999,
        })
        .collect();
    for w in &work {
        gpu.reserve(
            *w,
            &input_tokens[..w.count as usize],
            if short {
                3
            } else if mtp {
                12
            } else {
                2
            },
        )
        .unwrap();
    }
    if restored_context {
        let consumed = 45056usize;
        for w in &work {
            let restored = modelos_core::memory::Version {
                epoch: 7,
                position: consumed as u64,
                history: [
                    input_tokens[consumed - 2] as i32,
                    input_tokens[consumed - 1] as i32,
                ],
                valid: 1,
                reserved: 0,
            };
            let destination = gpu.request_version(*w).unwrap();
            // Original restore port; CPU-fenced fixture stands only for the emulated transfer.
            let copy = model_owner::activation();
            let Some(Ok(done)) = (unsafe { copy.retirement() }) else {
                panic!("the emulated restore must fence");
            };
            unsafe { gpu.restore_request_prefix(*w, &restored, &done) }
                .unwrap();
            // copy_version retains consumed history and advances this destination's own epoch.
            let mut expected = restored;
            expected.epoch = destination.epoch + 1;
            assert_eq!(gpu.request_version(*w).unwrap(), expected);
        }
    }
    if mtp {
        // Verify three real target inputs in one engine Work. Each producing
        // prefix gets its own emulated release; Version stays frozen until
        // the full Step (target + prime + two proposals) finishes.
        let mut next_input = 17;
        let positions = if full_context {
            ((if restored_context { 45056 } else { 0 })..prompt_len)
                .step_by(quantum as usize)
                .chain([prompt_len, prompt_len + accepted])
                .collect()
        } else if mixed_prefill {
            assert!(
                gpu.mixed_steps(),
                "hybrid dispatch admits prompt and decode together"
            );
            vec![0, quantum]
        } else {
            [0, prompt_len, prompt_len + accepted]
                .into_iter()
                .chain(if mixed {
                    Some(prompt_len + accepted + 1)
                } else {
                    None
                })
                .take(if tiled_prefill {
                    1
                } else if short {
                    2
                } else {
                    usize::MAX
                })
                .collect()
        };
        for position in positions {
            let cached = mixed && position == prompt_len + accepted + 1;
            for (index, w) in work.iter_mut().enumerate() {
                w.position = position + if cached && index == 1 { 2 } else { 0 };
                w.token = next_input;
            }
            let frozen: Vec<_> = work
                .iter()
                .map(|w| gpu.request_version(*w).unwrap().position)
                .collect();
            let mut out = vec![u32::MAX; rows as usize];
            let phase = if position < prompt_len {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            if phase == Phase::Prefill {
                assert_eq!(
                    gpu.prefill_quantum(quantum, image.bounds().prefill_quantum, &work),
                    Ok(quantum)
                );
            }
            let mut ready = model_owner::ready_batch(&work);
            assert_eq!(
                gpu.submit_batch(1, rows, phase, &work, &mut out, &mut ready),
                Ok(false)
            );
            let mut passes = 0;
            let mut known_prime = None;
            loop {
                assert_eq!(
                    gpu.poll_batch(&mut out),
                    Ok(false),
                    "post this pass before emulating its release"
                );
                for (index, w) in work.iter().enumerate() {
                    assert_eq!(gpu.request_version(*w).unwrap().position, frozen[index]);
                }
                let known_fragment = tiled_prefill && position == 0 && passes == 1;
                for cell in &token_cells {
                    // The first fragment has not reached either prompt's
                    // end: its prime must not read a sampled token at all.
                    unsafe {
                        core::ptr::write_volatile(cell.get(), if known_fragment { -1 } else { 17 })
                    };
                }
                if tiled_prefill && position == 0 {
                    let info = gpu.current_program().unwrap();
                    if passes == 1 {
                        known_prime = Some((info.kernels, info.copies));
                    } else if passes == 3 {
                        let (kernels, copies) = known_prime.unwrap();
                        assert!(
                            info.kernels > kernels,
                            "only the final fragment samples its proposal"
                        );
                        assert!(
                            info.copies > copies,
                            "only the sampled prime gathers its head row"
                        );
                    }
                }
                if passes == 0 && position >= prompt_len && accepted < 3 && !short {
                    unsafe {
                        core::ptr::write_volatile(token_cells[accepted as usize - 1].get(), 19)
                    };
                }
                unsafe { core::ptr::write_volatile(signal.get(), 91) };
                passes += 1;
                if gpu.poll_batch(&mut out).unwrap() {
                    break;
                }
                assert!(
                    passes
                        <= (rows * prompt_len).div_ceil(2048)
                            + rows * (prompt_len.div_ceil(2048) + 2),
                    "a bounded target/prime/draft round must finish"
                );
                assert!(out.iter().all(|&token| token == u32::MAX));
            }
            assert_eq!(
                passes,
                if full_context {
                    if phase == Phase::Prefill {
                        let count = (prompt_len - position).min(quantum);
                        let wave = facts
                            .rows
                            .min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS);
                        count.div_ceil(wave)
                            + count.div_ceil(2048)
                            + u32::from(position + count == prompt_len)
                    } else {
                        3
                    }
                } else if tiled_prefill {
                    // A tile may divide a Request; every fragment primes its
                    // own hidden rows before the next original target pass.
                    let mut targets = 0;
                    let mut primes = 0;
                    let mut capacity = 2048;
                    for _ in 0..rows {
                        let mut remaining = prompt_len;
                        while remaining != 0 {
                            if capacity == 2048 {
                                targets += 1;
                            }
                            let count = remaining.min(capacity);
                            primes += count.div_ceil(2048);
                            remaining -= count;
                            capacity -= count;
                            if capacity == 0 {
                                capacity = 2048;
                            }
                        }
                    }
                    targets + primes + rows
                } else if mixed_prefill {
                    if position == 0 {
                        4
                    } else {
                        5
                    }
                } else {
                    1 + (if cached { 1 } else { rows })
                        * ((if position == 0 {
                            prompt_len.div_ceil(2048)
                        } else {
                            1
                        }) + u32::from(!(short && position >= prompt_len)))
                },
                "one target, shifted prime groups, and following drafts"
            );
            assert!(out.iter().enumerate().all(|(index, &token)| token
                == if full_context && phase == Phase::Prefill && position + quantum < prompt_len {
                    0
                } else if mixed_prefill && position == 0 && index == 1 {
                    0 // This Request still has an unfinished prompt.
                } else if position >= prompt_len && accepted == 1 {
                    19
                } else {
                    17
                }));
            next_input = if position >= prompt_len && accepted < 3 && !short {
                19
            } else {
                17
            };
            for (index, w) in work.iter().enumerate() {
                assert_eq!(
                    gpu.request_version(*w).unwrap().position,
                    if full_context && phase == Phase::Prefill {
                        u64::from((position + quantum).min(prompt_len))
                    } else if mixed_prefill {
                        u64::from(
                            w.position
                                + if position != 0 && index == 0 {
                                    1
                                } else {
                                    quantum
                                },
                        )
                    } else if cached && index == 0 {
                        frozen[index]
                    } else {
                        u64::from(w.position + if position == 0 { prompt_len } else { accepted })
                    }
                );
            }
            if split_kv {
                println!(
                    "mixed KV original Step position={} committed={} drained_passes={}",
                    position,
                    gpu.request_version(work[0]).unwrap().position,
                    passes
                );
            }
            assert!(gpu.current_program().is_none());
            if short && position >= prompt_len {
                let saved = gpu
                    .request_checkpoint_layout(work[0], modelos_core::model::StateCopy::Save)
                    .unwrap()
                    .unwrap();
                assert_eq!(saved.version.position, u64::from(prompt_len + 2));
                assert_eq!(saved.version.history, [17, 17]);
            }
            if position >= prompt_len && !mixed {
                let frontier: Vec<_> = work
                    .iter()
                    .map(|w| gpu.request_version(*w).unwrap())
                    .collect();
                for offset in 1..accepted {
                    for w in &mut work {
                        w.position = position + offset;
                        w.token = 17;
                    }
                    for cell in &token_cells {
                        unsafe { core::ptr::write_volatile(cell.get(), -1) };
                    }
                    let tail = userd[35];
                    let mut held = vec![u32::MAX; rows as usize];
                    let mut ready = model_owner::ready_batch(&work);
                    assert_eq!(
                        gpu.submit_batch(1, rows, Phase::Decode, &work, &mut held, &mut ready,),
                        Ok(false)
                    );
                    assert!(
                        gpu.current_program().is_none(),
                        "held output creates no GPU Program"
                    );
                    assert_eq!(
                        gpu.release(work[0]),
                        Err(Error::State),
                        "empty Step still retains its Request"
                    );
                    assert_eq!(gpu.poll_batch(&mut held), Ok(true));
                    assert!(held
                        .iter()
                        .all(|&token| token == if accepted == 2 && !short { 19 } else { 17 }));
                    assert_eq!(userd[35], tail, "held output rings no GPU doorbell");
                    for (index, w) in work.iter().enumerate() {
                        assert_eq!(gpu.request_version(*w).unwrap(), frontier[index]);
                    }
                }
            }
        }
    } else {
        assert_eq!(gpu.preferred_prefix_tokens(0, 124), Ok(Some(64)));
        assert_eq!(gpu.preferred_prefix_tokens(64, 60), Ok(None));
        let positions: Vec<u32> = if parallel.is_some() {
            (0..prompt_len)
                .step_by(quantum as usize)
                .chain(std::iter::once(prompt_len))
                .collect()
        } else {
            (0..if cancel { 2 } else { 3 }).collect()
        };
        for position in positions {
            for w in &mut work {
                w.position = position;
                if position >= prompt_len {
                    w.token = 17;
                }
            }
            let consumed = if position < prompt_len {
                quantum.min(prompt_len - position)
            } else {
                1
            };
            let sampled = position + consumed >= prompt_len;
            let mut out = vec![u32::MAX; rows as usize];
            let phase = if position < prompt_len {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            if phase == Phase::Prefill {
                assert_eq!(
                    gpu.prefill_quantum(quantum, image.bounds().prefill_quantum, &work),
                    Ok(consumed)
                );
            }
            let mut ready = model_owner::ready_batch(&work);
            assert_eq!(
                gpu.submit_batch(1, rows, phase, &work, &mut out, &mut ready),
                Ok(false)
            );
            let info = gpu.current_program().unwrap();
            assert_eq!(info.key.program, facts.key);
            assert_eq!(
                info.kernels,
                if phase == Phase::Prefill {
                    1462
                } else if rows == 1 {
                    998
                } else {
                    1046
                } - if sampled { 0 } else { 4 }
            );
            assert!(!info.encoding_reused);
            assert_eq!(gpu.poll_batch(&mut out), Ok(false));
            assert!(out.iter().all(|&v| v == u32::MAX));
            assert_eq!(gpu.release(work[0]), Err(Error::State));
            for w in &work {
                assert_eq!(gpu.request_version(*w).unwrap().position, position as u64);
            }
            if cancel && position == warm_position {
                gpu.cancel_step().unwrap();
            }
            for cell in &token_cells {
                unsafe { core::ptr::write_volatile(cell.get(), 17) }
            }
            unsafe { core::ptr::write_volatile(signal.get(), 91) };
            if cancel && position == warm_position {
                assert_eq!(gpu.poll_batch(&mut out), Err(Error::Quarantined));
                assert!(out.iter().all(|&v| v == u32::MAX));
                assert!(gpu.current_program().is_some());
                assert_eq!(gpu.request_version(work[0]), Err(Error::Quarantined));
                assert_eq!(gpu.release(work[0]), Err(Error::State));
                assert_eq!(Engine::unload(&mut gpu), Err(Error::State));
                println!("rows={rows} cancelled_after_warm_gdn_write retains current Program/writer/pins; no old Version/Commit/output exposed, EMULATED data/tail");
                return;
            }
            assert_eq!(gpu.poll_batch(&mut out), Ok(true));
            assert!(gpu.current_program().is_none());
            assert!(out.iter().all(|&v| v == if sampled { 17 } else { 0 }));
            for w in &work {
                let v = gpu.request_version(*w).unwrap();
                assert_eq!(v.position, (position + consumed) as u64);
                assert_eq!(
                    v.history[1],
                    if position < prompt_len {
                        input_tokens[(position + consumed - 1) as usize] as i32
                    } else {
                        17
                    }
                );
            }
            if project && position < prompt_len {
                use modelos_core::{memory::Region, model::StateCopy};
                let saved = gpu
                    .request_checkpoint_layout(work[0], StateCopy::Save)
                    .unwrap()
                    .unwrap();
                assert_eq!(saved.version, gpu.request_version(work[0]).unwrap());
                assert_eq!(saved.frozen, saved.version);
                assert_eq!(
                    (saved.schema_bytes, saved.space.region_capacity),
                    (336, 128)
                );
                let mut schema = vec![0xa5; saved.schema_bytes];
                let sentinel = Region {
                    address: 77,
                    ..Default::default()
                };
                let mut regions = vec![sentinel; 128];
                if position != 0 {
                    assert_eq!(
                        gpu.request_checkpoint_layout(work[0], StateCopy::SavePrefix(position))
                            .unwrap(),
                        None
                    );
                    assert_eq!(
                        gpu.encode_request_checkpoint(
                            work[0],
                            StateCopy::SavePrefix(position),
                            &mut schema,
                            &mut regions
                        ),
                        Err(Error::State)
                    );
                    assert!(schema.iter().all(|&b| b == 0xa5));
                    assert!(regions.iter().all(|&r| r == sentinel));
                }
                assert_eq!(
                    gpu.encode_request_checkpoint(
                        work[0],
                        StateCopy::Save,
                        &mut schema,
                        &mut regions
                    ),
                    Ok(saved)
                );
                assert_eq!(
                    gpu.request_checkpoint_layout(
                        work[0],
                        StateCopy::SavePrefix(position + consumed)
                    )
                    .unwrap(),
                    Some(saved)
                );
                let mut roles = [0; 4];
                let mut bytes = 0;
                for r in &regions {
                    assert_eq!(r.offset, bytes);
                    bytes += r.bytes;
                    roles[r.role as usize] += 1;
                }
                assert_eq!(bytes, saved.space.payload_bytes);
                assert_eq!(roles, [48, 48, 16, 16]);
                let target = Work {
                    handle: Handle {
                        slot: rows,
                        generation: position + 1,
                    },
                    request: 99 + position,
                    position: 0,
                    count: prompt_len,
                    token: 0,
                };
                gpu.reserve(target, &input_tokens, 2).unwrap();
                let target_version = gpu.request_version(target).unwrap();
                let restore = gpu
                    .request_checkpoint_layout(target, StateCopy::Restore(saved.version))
                    .unwrap()
                    .unwrap();
                let mut target_schema = vec![0; saved.schema_bytes];
                let mut target_regions = vec![Region::default(); 128];
                assert_eq!(
                    gpu.encode_request_checkpoint(
                        target,
                        StateCopy::Restore(saved.version),
                        &mut target_schema,
                        &mut target_regions
                    ),
                    Ok(restore)
                );
                assert_eq!(schema, target_schema);
                assert_eq!(saved.space, restore.space);
                assert_ne!(regions[0].address, target_regions[0].address);
                assert_eq!(gpu.request_version(target).unwrap(), target_version);
                gpu.release(target).unwrap();
                println!("bound hybrid codec: consumed={} regions=128 payload={} source/target schema agree; projections only, NO copy/restore/Version publication",saved.version.position,bytes);
            }
            println!("rows={rows} position_before={position} consumed_per_request={consumed} sampled={sampled} kernels={} commits={rows} SAME Engine/RuntimeSlot/Memory/Step, EMULATED math/MMU/activation/tail",info.kernels);
        }
    }
    if mtp_keep == Some(7) {
        // The owner polls/acknowledges a terminal publication and posts the
        // surviving Requests before serving releases the finished Request.
        let finished = work.pop().unwrap();
        for w in &mut work {
            w.position = gpu
                .request_version(*w)
                .unwrap()
                .position
                .try_into()
                .unwrap();
            w.token = 17;
        }
        let count = work.len() as u32;
        let mut out = vec![u32::MAX; work.len()];
        let mut ready = model_owner::ready_batch(&work);
        assert_eq!(
            gpu.submit_batch(1, count, Phase::Decode, &work, &mut out, &mut ready,),
            Ok(false)
        );
        assert!(gpu.current_program().is_some());
        assert_eq!(gpu.release(work[0]), Err(Error::State));
        assert_eq!(
            gpu.release(finished),
            Ok(()),
            "another Request's MTP Step must not retain this completed lease"
        );
        let mut passes = 0;
        loop {
            assert_eq!(gpu.poll_batch(&mut out), Ok(false));
            for cell in &token_cells {
                unsafe { core::ptr::write_volatile(cell.get(), 17) };
            }
            unsafe { core::ptr::write_volatile(signal.get(), 91) };
            passes += 1;
            if gpu.poll_batch(&mut out).unwrap() {
                break;
            }
            assert!(passes <= 1 + count * 2);
        }
        assert!(out.iter().all(|&token| token == 17));
        for w in &work {
            assert!(gpu.request_version(*w).unwrap().position > u64::from(w.position));
        }
    }
    for w in &work {
        gpu.release(*w).unwrap();
    }
    Engine::unload(&mut gpu).unwrap();
    // These emulated arenas end with the fixture. Actual backing retirement
    // requires the placement owner's Runtime::detach and model.retire scope;
    // Engine::unload alone supplies no such physical teardown receipt.
}
#[test]
#[ignore = "set MODELOS_QWEN35_IMAGE; actual Image/one runtime, EMULATED visibility/math"]
fn native_runtime_commits_known_inputs_through_the_same_owner() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            drive(1, false);
            drive(16, false)
        })
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "set MODELOS_QWEN35_IMAGE; actual Memory pins, EMULATED in-place GDN/tail"]
fn native_runtime_retains_failed_in_place_gdn_state_for_recovery() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive(1, true))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "set MODELOS_QWEN35_IMAGE; live Work/pins only, original padded entries, EMULATED math"]
fn partial_runtime_batches_keep_only_live_work_and_commit_records() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            drive(2, false);
            drive(15, false)
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "set MODELOS_QWEN35_IMAGE; actual bound codec/Memory, EMULATED math/activation/tail"]
fn bound_runtime_projects_current_hybrid_state_and_fresh_restore_targets() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_project(1, false, true))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "actual sole Image/common owner; EMULATED data/activation/math/tails"]
fn native_parallel_prompts_commit_known_spans_and_decode_with_one_owner() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            drive_case(1, false, false, Some((2048, 2048)));
            drive_case(16, false, false, Some((128, 128)));
            drive_case(1, false, false, Some((256, 128)));
        })
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "actual sole Image/one owner; decode split and merge commands, EMULATED data/fences"]
fn native_decode_crosses_original128_split_with_same_owner() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_case(1, false, false, Some((128, 128))))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "actual Memory pins/common owner; EMULATED in-place GDN and cancellation tail"]
fn native_parallel_prompt_cancel_retains_in_place_writer() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_case(1, true, false, Some((256, 128))))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "actual sole Image/common owner and current-only codec; EMULATED GPU data/fences"]
fn native_parallel_prompt_exposes_a_current_checkpoint_before_the_tail() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_case(1, false, true, Some((128, 127))))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "actual sole 27B Image; composition factory routing, CPU metadata/MMU fixture only"]
fn composition_factory_binds_the_actual_hybrid_image_contract() {
    let (header, raw, _) = hybrid_input::input();
    let total = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let h = modelos_core::image::NativeHeader::parse(&header, total).unwrap();
    let directory = h.bind(&raw).unwrap();
    let layout = FACTORY
        .native_layout(&directory)
        .unwrap_or_else(|error| panic!("composition native_layout: {error:?}"));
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
    let mut words = vec![0u64; layout.size().div_ceil(8)];
    assert!(layout.align() <= 8);
    let storage =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), layout.size()) };
    let model =
        unsafe { FACTORY.bind_native(NativeBinding::new(directory, &parts).unwrap(), storage) }
            .unwrap_or_else(|error| panic!("composition bind_native: {error:?}"));
    let f = model.facts();
    let expected = directory.metadata();
    assert_eq!(
        (f.key, f.hidden, f.layers, f.vocab, f.batch, f.rows),
        (
            expected.key,
            expected.hidden,
            expected.layers,
            expected.vocab,
            expected.batch,
            expected.rows
        )
    );
    let schema = modelos_models::qwen3_5::image::Schema::parse(
        directory
            .tensor_inline_named(b"modelos.qwen3_5")
            .unwrap()
            .unwrap(),
        directory,
    )
    .unwrap();
    let tokens = if schema.mtp().unwrap().is_some() {
        f.sequence.min(f.rows)
    } else {
        f.kv_slots - 1
    };
    let expected_state =
        modelos_models::qwen3_5::state::Layout::for_tokens(&schema, tokens).unwrap();
    assert_eq!(
        model.state_layout().unwrap().kv_bytes,
        expected_state.bytes()
    );
    let graph = model
        .execution_graph(modelos_models::qwen3_5::arch::HYBRID_DECODE_CLASS)
        .expect("the shared binding exposes the fixed hybrid decode graph");
    assert_eq!(graph.shape().passes[0].rows, 1);
    assert!(model
        .execution_graph(modelos_core::model::graph::ShapeClassId(u32::MAX))
        .is_err());
    unsafe { model.retire() };
    owner.retire(weights);
    owner.retire(rotary);
}

#[test]
fn composition_factory_admits_qwen3_without_the_hybrid_tensor() {
    use std::io::{Read, Seek, SeekFrom};
    // Read only the existing Image directory; tensor payload and GPU execution
    // are outside this routing regression.
    let path = paths::present(paths::native_image("0.6b"));
    let mut file = std::fs::File::open(path).unwrap();
    let mut header = [0; 4096];
    file.read_exact(&mut header).unwrap();
    let h =
        modelos_core::image::NativeHeader::parse(&header, file.metadata().unwrap().len()).unwrap();
    let extent = h.directory();
    let mut raw = vec![0; extent.bytes as usize];
    file.seek(SeekFrom::Start(extent.offset)).unwrap();
    file.read_exact(&mut raw).unwrap();
    let directory = h.bind(&raw).unwrap();
    assert!(
        directory.tensor_inline_named(b"modelos.qwen3_5").is_err(),
        "the absent optional schema is a lookup error"
    );
    modelos_models::qwen3::validate(&directory).unwrap();
    let factory = &modelos_models::activation::FACTORY;
    let layout = factory
        .native_layout(&directory)
        .expect("Qwen3 remains routable without the hybrid schema");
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
    let mut words = vec![0u64; layout.size().div_ceil(8)];
    assert!(layout.align() <= 8);
    let storage =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), layout.size()) };
    let model =
        unsafe { factory.bind_native(NativeBinding::new(directory, &parts).unwrap(), storage) }
            .expect("the same optional-schema routing applies during binding");
    assert_eq!(
        (
            model.facts().key,
            model.facts().hidden,
            model.facts().layers
        ),
        (directory.metadata().key, 1024, 28)
    );
    unsafe { model.retire() };
    owner.retire(weights);
    owner.retire(rotary);
}

#[test]
#[ignore = "retained MTP metadata/modules; real owner/Step, EMULATED math and fences"]
fn mtp_target_priming_drafts_and_prefix_commit_share_one_step_writer() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_mtp_case(1, false, false, Some((3, 3)), Some(3)))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "retained MTP metadata/modules; real owner/Step, EMULATED mismatch samples and fences"]
fn mtp_rejections_commit_only_the_matching_target_prefix() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            drive_mtp_case(1, false, false, Some((3, 3)), Some(1));
            drive_mtp_case(1, false, false, Some((3, 3)), Some(2));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "retained MTP metadata/modules; EMULATED mixed held output and target passes"]
fn mtp_cached_output_and_another_requests_verify_share_one_step() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_mtp_case(2, false, false, Some((3, 3)), Some(4)))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "retained MTP metadata/modules; EMULATED prime groups and final partial matrix"]
fn mtp_prompt_priming_keeps_true_hidden_across_full_and_partial_groups() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_mtp_case(1, false, false, Some((145, 145)), Some(3)))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "retained MTP metadata/modules; EMULATED final output budget and committed checkpoint"]
fn mtp_finished_state_contains_only_the_returned_output_prefix() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_mtp_case(1, false, false, Some((3, 3)), Some(5)))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "retained MTP metadata/modules; original mixed extend/decode, EMULATED fences"]
fn mtp_decode_and_prompt_tail_share_one_step() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_mtp_case(2, false, false, Some((6, 3)), Some(6)))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "retained MTP metadata/modules; original concurrent release, EMULATED fences"]
fn mtp_finished_request_releases_while_other_requests_run() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| drive_mtp_case(4, false, false, Some((3, 3)), Some(7)))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "8192-row Image descriptor; original target tiles, EMULATED data/fences"]
fn mtp_prompt_budget_spans_original_waves_and_commits_once() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            // Four original target waves plus four prime groups reuse the
            // Step's resident descriptor capacity and exercise fenced reuse.
            drive_mtp_case(2, false, false, Some((4096, 4096)), Some(8));
            // A tile boundary runs through one Request and the next one's
            // start. Assignments, output rows and initialization stay local.
            drive_mtp_case(2, false, false, Some((3001, 3001)), Some(8));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "retained MTP metadata; mixed-tier owners and Engine, EMULATED math/fences"]
fn restored_full_context_mixed_tier_kv_serves_original_mtp_rounds() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            drive_mtp_case_with_kv(
                1,
                false,
                false,
                Some((49152, 4096)),
                Some(3),
                KvFixture::RestoredMixed,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "retained MTP metadata; mixed-tier owners and Engine, EMULATED math/fences"]
fn mixed_tier_kv_drives_original_mtp_rounds_on_the_same_engine() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            drive_mtp_case_with_kv(1, false, false, Some((3, 3)), Some(3), KvFixture::Mixed);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "current Image; full-size mixed KV original Engine/MTP, EMULATED math/fences"]
fn full_context_mixed_tier_kv_crosses_the_pre_growth_position() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            drive_mtp_case_with_kv(
                1,
                false,
                false,
                Some((49152, 4096)),
                Some(3),
                KvFixture::FullMixed,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}
