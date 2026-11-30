// SPDX-License-Identifier: MIT
//! Model-owned prompt tables/scratch/recipe, real metadata but no GPU math.
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::Error,
    image::{MappedPart, NativeBinding, NativeHeader},
};
use modelos_models::qwen3_5::{
    binding::Mixing,
    commands::Command,
    layers::Scratch,
    prompt,
    prompt_tables::{Plan, Request, Tables},
    state,
    workspace::{prompt_rows, Buffer as B, Layout},
    Model, Op,
};
#[path = "support/hybrid_commands.rs"]
mod hybrid_commands;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[path = "support/model_modules.rs"]
mod model_modules;
#[path = "support/gpu_program.rs"]
mod support;
/// Execute only the actual recipe's CE transfers on poisoned reused scratch.
/// The original KKT's ten stored16x16 blocks are marked with a sentinel; no
/// model arithmetic is emulated. Its consumer must see zero in every block
/// that that original producer deliberately leaves unwritten.
fn verify_kkt_reset(recipe: &prompt::Gdn<'_, '_>, requests: &[Request]) {
    let spec = recipe
        .model
        .compiled()
        .unwrap()
        .prefill(recipe.model.schema())
        .unwrap()
        .1;
    let a = recipe.scratch.get(B::PromptA).unwrap();
    let zeros = recipe.scratch.get(B::Zeros).unwrap();
    let row_bytes = spec.value_heads as usize * spec.chunk as usize * 2;
    let live = recipe.shape.tokens as usize * row_bytes;
    let mut data = vec![0xa5; a.bytes() as usize];
    for poison in [0xa5, 0x5b] {
        data.fill(poison);
        let (mut producer, mut consumer) = (0, 0);
        recipe.build(&mut |command|{match command{
            Command::Copy{source,destination,bytes}if a.address()<=destination&&destination<a.address()+a.bytes()=>{
                let d=(destination-a.address())as usize;let n=bytes as usize;assert!(d+n<=live);
                if source==zeros.address(){assert!(bytes as u64<=zeros.bytes());data[d..d+n].fill(0);}
                else{let s=source.checked_sub(a.address()).unwrap()as usize;assert!(s+n<=d,"zeroing copies must consume an already initialized nonoverlapping prefix");data.copy_within(s..s+n,d);}
            },
            Command::Kernel(k)if k.op==Op::PrefillKkt=>{
                assert_eq!(u64::from_le_bytes(k.parameters[24..32].try_into().unwrap()),a.address());
                assert!(data[..live].iter().all(|&b|b==0),"KKT reuses a matrix with unwritten upper tiles: each invocation needs the original wrapper's zero initialization");
                assert!(data[live..].iter().all(|&b|b==poison),"only the live logical tensor is initialized");producer+=1;
                let mut bos=0;
                for request in requests{for row in 0..request.tokens as usize{for head in 0..spec.value_heads as usize{for column in 0..spec.chunk as usize{
                    if column/16<=(row%spec.chunk as usize)/16{
                        let at=((bos+row)*spec.value_heads as usize+head)*spec.chunk as usize*2+column*2;data[at..at+2].copy_from_slice(&0x3f80u16.to_le_bytes());
                    }
                }}}bos+=request.tokens as usize;}
            },
            Command::Kernel(k)if k.op==Op::PrefillRecompute=>{
                assert_eq!(producer,1);let mut bos=0;
                for request in requests{for row in 0..request.tokens as usize{for head in 0..spec.value_heads as usize{for column in 0..spec.chunk as usize{
                    let at=((bos+row)*spec.value_heads as usize+head)*spec.chunk as usize*2+column*2;
                    let expected=if column/16<=(row%spec.chunk as usize)/16{0x3f80u16}else{0};assert_eq!(&data[at..at+2],&expected.to_le_bytes());
                }}}bos+=request.tokens as usize;}consumer+=1;
            },_=>{},}Ok(())}).unwrap();
        assert_eq!((producer, consumer), (1, 1));
    }
}
#[test]
fn ragged_chunk_tables_follow_each_live_sequence_and_refuse_before_writes() {
    let req = [
        Request {
            slot: 2,
            tokens: 65,
            has_initial: true,
        },
        Request {
            slot: 15,
            tokens: 1,
            has_initial: false,
        },
        Request {
            slot: 3,
            tokens: 127,
            has_initial: true,
        },
    ];
    let plan = Plan::new(&req, 64, 19, 2048).unwrap();
    let shape = plan.shape();
    assert_eq!(
        (shape.tokens, shape.sequences, shape.chunks, shape.maximum),
        (193, 3, 5, 127)
    );
    let (mut indices, mut initial, mut indptr, mut chunks, mut offsets) =
        ([0; 3], [0; 3], [0; 4], [0; 10], [0; 4]);
    plan.write(Tables {
        indices: &mut indices,
        has_initial: &mut initial,
        indptr: &mut indptr,
        chunk_indices: &mut chunks,
        chunk_offsets: &mut offsets,
    })
    .unwrap();
    assert_eq!(indices, [2, 15, 3]);
    assert_eq!(initial, [1, 0, 1]);
    assert_eq!(indptr, [0, 65, 66, 193]);
    assert_eq!(offsets, [0, 2, 3, 5]);
    assert_eq!(chunks, [0, 0, 0, 1, 1, 0, 2, 0, 2, 1]);
    assert_eq!(
        [
            plan.last_row(0).unwrap(),
            plan.last_row(1).unwrap(),
            plan.last_row(2).unwrap()
        ],
        [64, 65, 192]
    );
    assert_eq!(plan.last_row(3), Err(Error::Bounds));
    let before = (indices, initial, indptr, chunks, offsets);
    assert_eq!(
        plan.write(Tables {
            indices: &mut indices,
            has_initial: &mut initial,
            indptr: &mut indptr,
            chunk_indices: &mut chunks[..9],
            chunk_offsets: &mut offsets
        })
        .err(),
        Some(Error::Bounds)
    );
    assert_eq!((indices, initial, indptr, chunks, offsets), before);
    assert_eq!(
        Plan::new(&[req[0], req[0]], 64, 19, 2048).err().unwrap(),
        Error::Invalid
    );
    assert_eq!(Plan::new(&req, 64, 19, 192).err().unwrap(), Error::Bounds);
    assert_eq!(
        (prompt_rows(125).unwrap(), prompt_rows(193).unwrap()),
        (128, 2048)
    );
    // A prepared recipe retains values after a caller's temporary table dies.
    let retained = {
        let temporary = [Request {
            slot: 1,
            tokens: 7,
            has_initial: false,
        }];
        Plan::new(&temporary, 64, 19, 2048).unwrap()
    };
    assert_eq!((retained.last_row(0).unwrap(), retained.chunk()), (6, 64));
}
fn exercise(record: bool, whole: bool) {
    let (page, directory_raw, _schema) = hybrid_input::input();
    let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&page, bytes).unwrap();
    let directory = h.bind(&directory_raw).unwrap();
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
    let model = Model::bind_inline(NativeBinding::new(directory, &parts).unwrap()).unwrap();
    let layer = model.layer(0).unwrap();
    let Mixing::GatedDelta(w) = &layer.mixing else {
        unreachable!()
    };
    let state_layout = state::Layout::for_tokens(model.schema(), 4096).unwrap();
    let state = owner.map(0x2000000000, state_layout.bytes());
    let metadata = owner.map(0x3000000000, 262144);
    let at = |offset, bytes| MappedRange::new(&metadata, offset, bytes).unwrap();
    // One owner reserves its maximum arena once. Replacing a smaller mapping
    // at this VA would leave its retired small-directory tail in the fixture.
    let maximum = Layout::for_prompt(model.schema(), 2048, 16, 47).unwrap();
    let workspace = owner.map(0x4000000000, maximum.bytes());
    let layers: Vec<_> = (0..model.facts().layers)
        .map(|i| model.layer(i).unwrap())
        .collect();
    let mut code = Vec::new();
    let mut slots = Vec::new();
    let mut banks = Vec::new();
    let sources: Vec<_> = if record {
        model.programs().map(Result::unwrap).collect()
    } else {
        Vec::new()
    };
    let payload = if record {
        support::current(hybrid_input::image().to_str().unwrap()).2
    } else {
        Vec::new()
    };
    let programs = modelos_core::image::Programs::Native(directory);
    let mut va = 0x8000000000;
    for (i, source) in sources.iter().enumerate() {
        let p = modelos_core::image::ProgramPayload::new(h.programs(), &payload).unwrap();
        let c = modelos_core::gpu::Cubin::parse(p.module(*source).unwrap()).unwrap();
        let bank = if source.function_only {
            0
        } else {
            modelos_core::gpu::entry::requirements(c, std::str::from_utf8(source.entry).unwrap())
                .unwrap()
                .constant0_bytes
        };
        banks.push(vec![0; bank]);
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
    let refs: Vec<_> = slots.iter().map(|&i| &code[i]).collect();
    let uploaded = if record {
        Some(model_modules::upload(
            &mut owner,
            modelos_core::image::modules::upload::Modules::new(
                programs,
                modelos_core::image::ProgramPayload::new(h.programs(), &payload).unwrap(),
                &refs,
            )
            .unwrap(),
        ))
    } else {
        None
    };
    let templates = if record {
        Some(owner.map(0x6500000000, 1 << 20))
    } else {
        None
    };
    let windows = modelos_core::gpu::entry::DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let entries: Vec<_> = sources
        .iter()
        .zip(banks.iter_mut())
        .enumerate()
        .filter(|(_, (s, _))| !s.function_only)
        .map(|(i, (_, b))| {
            uploaded
                .as_ref()
                .unwrap()
                .entry(
                    i,
                    b,
                    templates.as_ref().unwrap().virtual_address(),
                    &windows,
                )
                .unwrap()
        })
        .collect();
    let functions: Vec<_> = sources
        .iter()
        .enumerate()
        .filter(|(_, s)| s.function_only)
        .map(|(i, _)| uploaded.as_ref().unwrap().function(i).unwrap())
        .collect();
    let registry = modelos_core::image::modules::Registry {
        entries: &entries,
        functions: &functions,
    };
    let local_map = if record {
        Some(
            owner.map(
                0x6000000000,
                modelos_core::gpu::launch::LocalStorage::requirements(16, 512)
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
        bytes_per_thread: 16,
        tpc_slots: 512,
    };
    for (tokens, requests) in [(125, 1), (2048, 16)] {
        let req: Vec<_> = (0..requests)
            .map(|slot| Request {
                slot,
                tokens: if requests == 1 {
                    tokens
                } else {
                    tokens / requests
                },
                has_initial: requests != 1,
            })
            .collect();
        let plan = Plan::new(&req, 64, 19, model.facts().rows).unwrap();
        let shape = plan.shape();
        let (mut ids, mut initial, mut indptr, mut chunk_indices, mut offsets) = (
            vec![0; requests as usize],
            vec![0; requests as usize],
            vec![0; requests as usize + 1],
            vec![0; shape.chunks as usize * 2],
            vec![0; requests as usize + 1],
        );
        plan.write(Tables {
            indices: &mut ids,
            has_initial: &mut initial,
            indptr: &mut indptr,
            chunk_indices: &mut chunk_indices,
            chunk_offsets: &mut offsets,
        })
        .unwrap();
        let rows = prompt_rows(tokens).unwrap();
        let layout = Layout::for_prompt(model.schema(), rows, requests, shape.chunks).unwrap();
        let scratch = Scratch::bind_prompt(
            &model,
            rows,
            requests,
            shape.chunks,
            MappedRange::new(&workspace, 0, layout.bytes()).unwrap(),
        )
        .unwrap();
        let head = scratch.sample().unwrap();
        assert_eq!(head.rows(), if requests == 1 { 1 } else { 16 });
        assert_eq!(
            head.get(B::Hidden).unwrap().address(),
            scratch.get(B::HeadHidden).unwrap().address()
        );
        assert_eq!(
            head.get(B::Logits).unwrap().bytes(),
            head.rows() as u64 * model.facts().vocab as u64 * 2
        );
        assert_eq!(
            scratch.get(B::PromptG).unwrap().bytes(),
            rows as u64 * 48 * 4
        );
        assert_eq!(
            scratch.get(B::PromptH).unwrap().bytes(),
            shape.chunks as u64 * 48 * 128 * 128 * 2
        );
        let tables = prompt::Tables {
            indices: at(0, requests as u64 * 4),
            has_initial: at(64, requests as u64),
            indptr: at(128, (requests as u64 + 1) * 4),
            chunk_indices: at(256, shape.chunks as u64 * 8),
            chunk_offsets: at(1024, (requests as u64 + 1) * 8),
        };
        let (conv, recurrent) = state_layout
            .gdn(
                model.schema(),
                0,
                MappedRange::new(&state, 0, state_layout.bytes()).unwrap(),
            )
            .unwrap();
        let recipe = prompt::Gdn {
            model: &model,
            scratch: &scratch,
            weights: w,
            state: [conv, recurrent],
            tables,
            shape,
        };
        verify_kkt_reset(&recipe, &req);
        if requests == 16 {
            let mixed: Vec<_> = (0..16)
                .map(|slot| Request {
                    slot,
                    tokens: if slot == 0 { 1 } else { 61 },
                    has_initial: true,
                })
                .collect();
            let plan = Plan::new(&mixed, 64, 19, 2048).unwrap();
            let mixed_scratch = Scratch::bind_prompt(
                &model,
                2048,
                16,
                plan.shape().chunks,
                MappedRange::new(&workspace, 0, maximum.bytes()).unwrap(),
            )
            .unwrap();
            verify_kkt_reset(
                &prompt::Gdn {
                    model: &model,
                    scratch: &mixed_scratch,
                    weights: w,
                    state: [conv, recurrent],
                    tables,
                    shape: plan.shape(),
                },
                &mixed,
            );
        }
        let staging =
            modelos_core::gpu::program::StagingLayout::for_launches(3200, 32, 32, 16).unwrap();
        let descriptors = if record {
            Some(owner.map(0x7000000000, staging.descriptors as u64))
        } else {
            None
        };
        let mut stage = vec![0; if record { staging.descriptors } else { 0 }];
        let mut push = vec![0; if record { staging.push_words } else { 0 }];
        let mut sequence = descriptors.as_ref().map(|m| {
            modelos_core::gpu::program::Sequence::new(
                &mut stage,
                m.virtual_address(),
                &mut push,
                &windows,
                &local,
                at(2048, 4).address(),
                91,
                true,
            )
            .unwrap()
        });
        let (mut ops, mut copies, mut resets) = (Vec::new(), 0, 0);
        recipe
            .build(&mut |command| {
                if let Some(s) = sequence.as_mut() {
                    command.record(directory, registry, s)?;
                }
                match command {
                    Command::Kernel(k) => {
                        if k.op == Op::PrefillGating {
                            assert_eq!(
                                u64::from_le_bytes(k.parameters[24..32].try_into().unwrap()),
                                scratch.get(B::GateBa).unwrap().address() + 96
                            );
                            assert_eq!(
                                u64::from_le_bytes(k.parameters[32..40].try_into().unwrap()),
                                scratch.get(B::GateBa).unwrap().address()
                            );
                        }
                        if k.op == Op::PrefillNorm {
                            assert_eq!(
                                u64::from_le_bytes(k.parameters[24..32].try_into().unwrap()),
                                scratch.get(B::Packed).unwrap().address() + 20480
                            );
                        }
                        if matches!(k.op, Op::GateMatrix | Op::GateTensor) {
                            let split =
                                u32::from_le_bytes(k.parameters[32..36].try_into().unwrap());
                            assert_eq!(split, if rows == 128 { 8 } else { 5 });
                            assert_eq!(k.parameters.len(), if rows == 128 { 360 } else { 440 });
                            assert_eq!(
                                (k.block, k.shared),
                                ([128, 1, 1], if rows == 128 { 33792 } else { 73728 })
                            );
                        }
                        ops.push(k.op);
                    }
                    Command::Copy { destination, .. } => {
                        copies += 1;
                        let a = scratch.get(B::PromptA).unwrap();
                        if a.address() <= destination && destination < a.address() + a.bytes() {
                            resets += 1;
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(
            ops,
            [
                Op::Fp8Quant,
                Op::Fp8Nvjet,
                if rows == 2048 {
                    Op::GateTensor
                } else {
                    Op::GateMatrix
                },
                Op::GateReduction,
                Op::PrefillConvolution,
                Op::PrefillQkv,
                Op::PrefillL2,
                Op::PrefillL2,
                Op::PrefillGating,
                Op::PrefillCumsum,
                Op::PrefillKkt,
                Op::PrefillRecompute,
                Op::PrefillState,
                Op::PrefillOutput,
                Op::PrefillNorm,
                Op::Fp8Quant,
                Op::Fp8Nvjet
            ]
        );
        assert!(resets > 0);
        assert_eq!(copies, resets + if tokens == 125 { 5 } else { 0 });
        if let Some(s) = sequence {
            let r = s.finish().unwrap();
            assert_eq!((r.kernels, r.copies), (17, copies));
            println!("tokens={tokens} requests={requests} original_GDN_parallel_common_sequence_bytes={} push_words={} roots={}; EMULATED upload/data/MMU/fences",r.bytes,r.words,r.roots);
        }
        let mut gathered = Vec::new();
        prompt::gather_head(&model, &scratch, &plan, &mut |c| {
            if let Command::Copy {
                source,
                destination,
                bytes,
            } = c
            {
                gathered.push((source, destination, bytes));
            } else {
                panic!("head gather emits only original CE copies");
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(gathered.len(), requests as usize);
        for (i, &(source, destination, bytes)) in gathered.iter().enumerate() {
            assert_eq!(
                (source, destination, bytes),
                (
                    scratch.get(B::Hidden).unwrap().address()
                        + plan.last_row(i as u32).unwrap() as u64 * 10240,
                    head.get(B::Hidden).unwrap().address() + i as u64 * 10240,
                    10240
                )
            );
        }
        println!("parallel_GDN tokens={tokens} physical_rows={rows} live_requests={requests} chunks={} kernels=17 copies={copies} kkt_reset_copies={resets} scratch_bytes={} head_rows={}; same Model/Mapping, no GPU math",shape.chunks,layout.bytes(),head.rows());
        drop(recipe);
        drop(head);
        drop(scratch);
        if let Some(m) = descriptors {
            owner.retire(m);
        }
        if whole {
            use modelos_models::qwen3_5::{forward, plan as attention_plan, sampling};
            let positions: Vec<_> = req.iter().map(|r| u32::from(r.has_initial)).collect();
            let mut next = 1;
            let pages: Vec<Vec<u32>> = req
                .iter()
                .zip(&positions)
                .map(|(r, &p)| {
                    let v = (next..next + r.tokens + p).collect();
                    next += r.tokens + p;
                    v
                })
                .collect();
            let seqs: Vec<_> = req
                .iter()
                .zip(&pages)
                .map(|(r, p)| attention_plan::Sequence {
                    queries: r.tokens,
                    pages: p,
                    last_page: 1,
                })
                .collect();
            let mut q = vec![0; requests as usize + 1];
            let mut kv = q.clone();
            let mut output = q.clone();
            let mut merge = vec![0; tokens as usize + 1];
            let mut indices = vec![0; 4096];
            let mut last = vec![0; requests as usize];
            let mut rq = vec![0; 1024];
            let mut qt = rq.clone();
            let mut kt = rq.clone();
            let mut valid = vec![0; 1024];
            let (mut chunk, mut total) = (0, 0);
            let summary = attention_plan::Configuration {
                query_heads: model.facts().query_heads,
                kv_heads: model.facts().kv_heads,
                query_tile: model.compiled().unwrap().attention(true).unwrap().1,
                page_size: 1,
                cache_pages: 4097,
                kv_chunk: None,
            }
            .stage(
                &seqs,
                attention_plan::Tables {
                    query_indptr: &mut q,
                    kv_indptr: &mut kv,
                    indices: &mut indices,
                    last_page: &mut last,
                    requests: &mut rq,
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
            assert_eq!((summary.rows, total), (tokens, tokens));
            assert_eq!(q.last(), Some(&tokens));
            assert_eq!(summary.partial_rows, tokens);
            let attention = forward::Tables {
                query_indptr: at(131072, 256),
                kv_indptr: at(131328, 256),
                indices: at(132096, 16384),
                last_page: at(148480, 256),
                requests: at(149504, 4096),
                query_tiles: at(153600, 4096),
                kv_tiles: at(157696, 4096),
                merge_indptr: at(162048, 16384),
                output_indptr: at(178432, 256),
                valid: at(179456, 1024),
                chunk_size: at(180480, 4),
                total_rows: at(180484, 4),
            };
            let inputs = forward::Inputs {
                causal: true,
                requests: &[],
                verification: None,
                ids: at(4096, rows as u64 * 8),
                positions: at(32768, rows as u64 * 24),
                gdn_indices: tables.indices,
                store_indices: at(98304, rows as u64 * 8),
                expert_mask: at(180488, 4),
                tables: attention,
                summary,
            };
            let fresh: Vec<_> = req
                .iter()
                .filter(|r| !r.has_initial)
                .map(|r| r.slot)
                .collect();
            let device = sampling::Device {
                compute_units: 170,
                max_threads_per_sm: 512,
            };
            let full = prompt::Wave {
                wave: forward::Wave {
                    model: &model,
                    layers: &layers,
                    scratch: Scratch::bind_prompt(
                        &model,
                        rows,
                        requests,
                        shape.chunks,
                        MappedRange::new(&workspace, 0, layout.bytes()).unwrap(),
                    )
                    .unwrap(),
                    state_layout,
                    state: MappedRange::new(&state, 0, state_layout.bytes()).unwrap(),
                    inputs,
                    device,
                    initialize_slots: &fresh,
                },
                plan,
                tables,
            };
            let (
                mut kernels,
                mut copies,
                mut attentions,
                mut prefill_layers,
                mut kv_stores,
                mut heads,
                mut tma_quantizers,
            ) = (0, 0, 0, 0, 0, 0, 0);
            let mut final_norm = false;
            let mut gathered = 0;
            #[cfg(modelos_observe_stages)]
            let projection_snapshot = {
                let g = modelos_models::qwen3_5::observation::Geometry::of(model.schema()).unwrap();
                let (at, bytes) = g.view(g.attention_start() + 1).unwrap();
                let width = 2
                    * (model.facts().query_heads + model.facts().kv_heads)
                    * model.facts().head_dim
                    * 2;
                (
                    full.wave.scratch.get(B::Observation).unwrap().address() + at,
                    full.wave.scratch.get(B::Packed).unwrap().address()
                        + (tokens - 1) as u64 * width as u64,
                    bytes,
                )
            };
            #[cfg(modelos_observe_stages)]
            let mut projection_copies = 0;
            let mut original = Vec::new();
            full.build_reference(true, |command|{original.push(hybrid_commands::own(&command));match command{
                Command::Copy{source,destination,bytes:_bytes}=>{
                    #[cfg(modelos_observe_stages)]
                    if destination==projection_snapshot.0{
                        assert_eq!((source,u64::from(_bytes)),(projection_snapshot.1,projection_snapshot.2),"projection rows follow the operation's14336 columns, not the Packed arena's16384-column capacity");projection_copies+=1;
                    }
                    copies+=1;if source>=full.wave.scratch.get(B::Hidden).unwrap().address()&&source<full.wave.scratch.get(B::Hidden).unwrap().address()+tokens as u64*10240&&destination>=full.wave.scratch.get(B::HeadHidden).unwrap().address()&&destination<full.wave.scratch.get(B::HeadHidden).unwrap().address()+requests as u64*10240{assert!(final_norm);gathered+=1;}
                },
                Command::Kernel(k)=>{kernels+=1;match k.op{
                    Op::PrefillAttention=>{attentions+=1;let entry=directory.program(k.program).unwrap();let name=std::str::from_utf8(entry.entry).unwrap();assert!(name.contains("MaskModeE1ELj64"));assert_eq!((k.block,k.shared),([32,4,1],98304));assert_eq!(k.grid,[summary.blocks,1,model.facts().kv_heads]);assert_eq!(u32::from_le_bytes(k.parameters[36..40].try_into().unwrap()),requests);assert_eq!(u32::from_le_bytes(k.parameters[360..364].try_into().unwrap()),tokens);assert_eq!(k.parameters[380],0);},
                    Op::KvStore=>{kv_stores+=1;assert_eq!(u32::from_le_bytes(k.parameters[80..84].try_into().unwrap()),tokens);},
                    Op::PrefillConvolution=>prefill_layers+=1,
                    Op::ResidualNorm=>{if u64::from_le_bytes(k.parameters[32..40].try_into().unwrap())==model.final_norm().unwrap().range().address(){final_norm=true;}},
                    Op::Fp4QuantTma=>{tma_quantizers+=1;assert_eq!(rows,2048);assert_eq!(k.parameters.len(),256);assert_eq!(&k.parameters[16..24],&k.parameters[128..136]);assert_eq!(&k.parameters[52..128],&[0;76]);},
                    Op::ArgMax=>{heads+=1;assert_eq!(gathered,requests);},
                    Op::Convolution|Op::Recurrence|Op::GatedNorm|Op::Fp4SiluQuant=>panic!("prompt uses parallel recurrence and original dense SiLU quantization"),
                    _=>{},
                }}
            }Ok(())}).unwrap();
            let mut composed = Vec::new();
            full.build_graph(true, |command| {
                composed.push(hybrid_commands::own(&command));
                Ok(())
            })
            .unwrap();
            assert_eq!(
                composed, original,
                "prompt graph preserves commands at {tokens} tokens/{requests} requests"
            );
            let mut hidden_original = Vec::new();
            full.build_reference(false, |command| {
                hidden_original.push(hybrid_commands::own(&command));
                Ok(())
            })
            .unwrap();
            let mut hidden_graph = Vec::new();
            full.build_graph(false, |command| {
                hidden_graph.push(hybrid_commands::own(&command));
                Ok(())
            })
            .unwrap();
            assert_eq!(hidden_graph, hidden_original, "hidden-only prompt graph preserves commands at {tokens} tokens/{requests} requests");
            #[cfg(modelos_observe_stages)]
            assert_eq!(projection_copies, 1);
            assert_eq!(
                (
                    kernels,
                    attentions,
                    prefill_layers,
                    kv_stores,
                    heads,
                    gathered
                ),
                (1462, 16, 48, 16, 1, requests)
            );
            assert_eq!(
                tma_quantizers,
                if model.fp4_tma(rows, model.facts().hidden).unwrap().is_some() {
                    128
                } else {
                    0
                }
            );
            let wrong_plan = Plan::new(&req, 32, 19, 2048).unwrap();
            let wrong = prompt::Wave {
                plan: wrong_plan,
                ..full
            };
            let mut staged = 0;
            assert_eq!(
                wrong.build(|_| {
                    staged += 1;
                    Ok(())
                }),
                Err(Error::Invalid)
            );
            assert_eq!(staged, 0);
            let full = prompt::Wave { plan, ..wrong };
            println!("whole_prompt tokens={tokens} physical_rows={rows} requests={requests} kernels={kernels} copies={copies} attention_blocks={} original_parallel_layers={prefill_layers} original_TMA_quantizers={tma_quantizers}; metadata/math EMULATED",summary.blocks);
            if record {
                let l = model.staging_layout(registry).unwrap();
                let dm = owner.map(0x7200000000, l.descriptors as u64);
                let push_offset = (l.descriptors as u64 + 255) & !255;
                let signal_offset = push_offset + l.push_words as u64 * 4;
                let cpu = owner.map_in(
                    modelos_core::memory::Tier::Ram,
                    0x7300000000,
                    signal_offset + 4,
                );
                let mut descriptors = vec![0; l.descriptors];
                let mut push = vec![0; l.push_words];
                let signal = std::cell::UnsafeCell::new(0u32);
                let work: Vec<_> = req
                    .iter()
                    .zip(&positions)
                    .enumerate()
                    .map(|(i, (r, &position))| modelos_core::Work {
                        handle: modelos_core::Handle {
                            slot: r.slot,
                            generation: 1,
                        },
                        request: i as u32 + 1,
                        position,
                        count: r.tokens,
                        token: 17,
                    })
                    .collect();
                let mut operands = vec![
                    &weights,
                    &rotary,
                    &state,
                    &metadata,
                    &workspace,
                    &dm,
                    &cpu,
                    local_map.as_ref().unwrap(),
                ];
                operands.extend(refs.iter().copied());
                let mut wrong = work.clone();
                wrong[0].count -= 1;
                for (sample, serial, batch) in [
                    (true, 1100, wrong.as_slice()),
                    (true, 1101, work.as_slice()),
                    (false, 1102, work.as_slice()),
                ] {
                    unsafe {
                        *signal.get() = 0;
                    }
                    let storage = modelos_core::gpu::program::Storage {
                        timing: None,
                        descriptors: MappedRange::new(&dm, 0, l.descriptors as u64).unwrap(),
                        descriptor_source: Some(
                            MappedRange::new(&cpu, 0, l.descriptors as u64).unwrap(),
                        ),
                        descriptor_bytes: &mut descriptors,
                        push: MappedRange::new(&cpu, push_offset, l.push_words as u64 * 4).unwrap(),
                        push_words: &mut push,
                        signal: MappedRange::new(&cpu, signal_offset, 4).unwrap(),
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
                    let result = model
                        .compile_prompt(&full, registry, storage, key, batch, &operands, sample);
                    if serial == 1100 {
                        assert_eq!(result.err(), Some(Error::Invalid));
                        continue;
                    }
                    let compiled = result.unwrap();
                    assert_eq!(compiled.kernel_count(), if sample { 1462 } else { 1458 });
                    assert_eq!(
                        compiled.product(),
                        if sample {
                            qwen3::program::Product::Tokens(
                                full.wave.scratch.get(B::Tokens).unwrap().address(),
                            )
                        } else {
                            qwen3::program::Product::Hidden(
                                full.wave.scratch.get(B::Hidden).unwrap().address(),
                            )
                        }
                    );
                    drive_compiled(&compiled, &operands, &signal, serial);
                    println!("whole_prompt tokens={tokens} requests={requests} sample={sample} common_Compiled_kernels={} copies={} bytes={} roots={}; SAME Submission/Step, EMULATED data/tail",compiled.kernel_count(),compiled.copy_count(),compiled.descriptor_upload_bytes(),compiled.root_count());
                }
                drop(operands);
                owner.retire(cpu);
                owner.retire(dm);
            }
        }
    }
    // Ragged live rows gather actual sequence tails and clear the thirteen
    // unused head lanes. No dummy Request or token-row logits allocation.
    let req = [
        Request {
            slot: 2,
            tokens: 65,
            has_initial: true,
        },
        Request {
            slot: 15,
            tokens: 1,
            has_initial: false,
        },
        Request {
            slot: 3,
            tokens: 127,
            has_initial: true,
        },
    ];
    let plan = Plan::new(&req, 64, 19, 2048).unwrap();
    let scratch = Scratch::bind_prompt(
        &model,
        2048,
        3,
        5,
        MappedRange::new(&workspace, 0, maximum.bytes()).unwrap(),
    )
    .unwrap();
    let head = scratch.sample().unwrap();
    assert_eq!(head.rows(), 16);
    let mut copies = Vec::new();
    prompt::gather_head(&model, &scratch, &plan, &mut |c| {
        let Command::Copy {
            source,
            destination,
            bytes,
        } = c
        else {
            unreachable!()
        };
        copies.push((source, destination, bytes));
        Ok(())
    })
    .unwrap();
    for (i, last) in [64u64, 65, 192].into_iter().enumerate() {
        assert_eq!(
            copies[i],
            (
                scratch.get(B::Hidden).unwrap().address() + last * 10240,
                head.get(B::Hidden).unwrap().address() + i as u64 * 10240,
                10240
            )
        );
    }
    let target = head.get(B::Hidden).unwrap().address() + 3 * 10240;
    let zeros = scratch.get(B::Zeros).unwrap().address();
    let mut cleared = 0u64;
    for &(source, destination, bytes) in &copies[3..] {
        assert_eq!(destination, target + cleared);
        assert_eq!(source, if cleared == 0 { zeros } else { target });
        assert!(bytes as u64 <= if cleared == 0 { 4096 } else { cleared });
        cleared += bytes as u64;
    }
    assert_eq!(cleared, 13 * 10240);
    assert_eq!(
        head.get(B::Logits).unwrap().bytes(),
        16 * model.facts().vocab as u64 * 2
    );
    println!("ragged_head rows=3/16 tails=64,65,192 cleared_bytes={cleared}; maximum_prompt_arena_bytes={}",maximum.bytes());
    drop(head);
    drop(scratch);
    drop(entries);
    drop(functions);
    drop(uploaded);
    drop(refs);
    if let Some(m) = local_map {
        owner.retire(m);
    }
    if let Some(m) = templates {
        owner.retire(m);
    }
    for m in code {
        owner.retire(m);
    }
    drop(model);
    owner.retire(workspace);
    owner.retire(metadata);
    owner.retire(state);
    owner.retire(weights);
    owner.retire(rotary);
}
#[test]
#[ignore = "published original Image metadata; data/MMU visibility EMULATED"]
fn original_parallel_gdn_recipe_composes_both_prompt_shapes() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| exercise(false, false))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "actual original Image/modules, EMULATED upload/data/MMU/fences"]
fn original_parallel_gdn_recipe_encodes_through_the_common_sequence() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| exercise(true, false))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "actual published Image metadata; no GPU arithmetic"]
fn original_parallel_whole_prompt_uses_actual_varlen_rows_and_one_tail_head() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| exercise(false, true))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
#[ignore = "original modules through SAME Compiled/Submission/Step; EMULATED data/tails"]
fn original_parallel_whole_prompt_uses_common_compiled_submission_and_step() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| exercise(true, true))
        .unwrap()
        .join()
        .unwrap();
}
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
