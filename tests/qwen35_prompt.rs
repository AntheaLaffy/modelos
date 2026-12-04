// SPDX-License-Identifier: MIT
//! Model-owned prompt tables/scratch/recipe, real metadata but no GPU math.
#[path = "../tools/arch/specialization.rs"]
mod specialization;
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
use modelos_core::gpu::program::Step;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::Error,
    image::{MappedPart, NativeBinding},
};
use modelos_models::qwen::binding::Model;
use modelos_models::qwen3_5::{
    layers::Scratch,
    forward::{self, Wave},
    plan as attention_plan, sampling,
    prompt,
    prompt_tables::{Plan, Request, Tables},
    state,
    workspace::{prompt_rows, Buffer as B, Layout},
    Op,
};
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
fn verify_prompt_copies(recipe: &Wave<'_, '_>, layout: &Layout, arena: u64, requests: &[Request]) {
    let chunk = recipe.model.schema().program.fact(0) as usize;
    let heads = recipe.model.schema().linear_geometry()[1] as usize;
    let a = recipe.scratch.get(B::PromptA);
    let zeros = recipe.scratch.get(B::Zeros);
    let head = recipe.scratch.get(B::HeadHidden);
    let row_bytes = heads * chunk * 2;
    let live = requests.iter().map(|r| r.tokens as usize).sum::<usize>() * row_bytes;
    let mut data = vec![0xa5; a.bytes() as usize];
    let stored = 0x3f80u16.to_le_bytes().repeat(chunk);
    let zero = vec![0; chunk * 2];
    for poison in [0xa5, 0x5b] {
        data.fill(poison);
        let (mut producer, mut consumer) = (0, 0);
        let (mut gathered, mut tail) = (0, 0);
        hybrid_input::walk(recipe, layout, arena, true, |command|{match command{
            Step::Copy{source,destination,bytes}if a.address()<=destination&&destination<a.address()+a.bytes()=>{
                assert_eq!(producer,0,"only the first layer initializes shared KKT scratch");
                let d=(destination-a.address())as usize;let n=bytes as usize;assert!(d+n<=live);
                if source==zeros.address(){assert!(bytes as u64<=zeros.bytes());data[d..d+n].fill(0);}
                else{let s=source.checked_sub(a.address()).unwrap()as usize;assert!(s+n<=d,"zeroing copies must consume an already initialized nonoverlapping prefix");data.copy_within(s..s+n,d);}
            },
            Step::Copy { source, destination, bytes } if head.address() <= destination && destination < head.address() + requests.len() as u64 * 10240 => {
                tail += requests[gathered].tokens;
                assert_eq!((source, destination, bytes), (recipe.scratch.get(B::Hidden).address() + u64::from(tail - 1) * 10240, head.address() + gathered as u64 * 10240, 10240));
                gathered += 1;
            },
            Step::Kernel { role, parameters, .. }if hybrid_input::tag(role).1==Op::PrefillKkt=>{
                assert_eq!(u64::from_le_bytes(parameters[24..32].try_into().unwrap()),a.address());
                if producer == 0 { assert!(data[..live].iter().all(|&b|b==0)); }
                assert!(data[live..].iter().all(|&b|b==poison),"only the live logical tensor is initialized");producer+=1;
                let mut bos=0;
                for request in requests {
                    for row in 0..request.tokens as usize {
                        let at = (bos + row) * row_bytes;
                        let prefix = (row % chunk / 16 + 1) * 32;
                        for cell in data[at..at + row_bytes].chunks_exact_mut(chunk * 2) {
                            cell[..prefix].copy_from_slice(&stored[..prefix]);
                        }
                    }
                    bos += request.tokens as usize;
                }
            },
            Step::Kernel { role, .. }if hybrid_input::tag(role).1==Op::PrefillRecompute=>{
                assert_eq!(producer,consumer+1);let mut bos=0;
                for request in requests {
                    for row in 0..request.tokens as usize {
                        let at = (bos + row) * row_bytes;
                        let prefix = (row % chunk / 16 + 1) * 32;
                        for cell in data[at..at + row_bytes].chunks_exact(chunk * 2) {
                            assert_eq!(&cell[..prefix], &stored[..prefix]);
                            assert_eq!(&cell[prefix..], &zero[prefix..]);
                        }
                    }
                    bos += request.tokens as usize;
                }
                consumer += 1;
            },_=>{},}Ok(())}).unwrap();
        assert_eq!((producer, consumer), (48, 48));
        assert_eq!(gathered, requests.len());
    }
}
#[test]
fn ragged_chunk_tables_follow_each_live_sequence() {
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
    let plan = Plan::new(&req, 64);
    let shape = plan.shape();
    assert_eq!(
        (shape.tokens, shape.sequences, shape.chunks, shape.maximum),
        (193, 3, 5, 127)
    );
    let (mut indices, mut initial, mut chunks, mut offsets) =
        ([0; 3], [0; 3], [0; 10], [0; 4]);
    plan.write(Tables {
        indices: &mut indices,
        has_initial: &mut initial,
        chunk_indices: &mut chunks,
        chunk_offsets: &mut offsets,
    });
    assert_eq!(indices, [2, 15, 3]);
    assert_eq!(initial, [1, 0, 1]);
    assert_eq!(offsets, [0, 2, 3, 5]);
    assert_eq!(chunks, [0, 0, 0, 1, 1, 0, 2, 0, 2, 1]);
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
        Plan::new(&temporary, 64)
    };
    assert_eq!((retained.shape().tokens, retained.chunk()), (7, 64));
}
fn exercise(record: bool, whole: bool) {
    let (page, directory_raw, _schema) = hybrid_input::input();
    let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h = InputHeader::parse(&page, bytes).unwrap();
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
    let model = Model::bind_hybrid(NativeBinding::new(directory, &parts), directory.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap()).unwrap();
    let state_layout = state::Layout::for_tokens(model.schema(), 4096).unwrap();
    let state = owner.map(0x2000000000, state_layout.bytes());
    let metadata = owner.map(0x3000000000, 262144);
    let at = |offset, bytes| MappedRange::new(&metadata, offset, bytes);
    // One owner reserves its maximum arena once. Replacing a smaller mapping
    // at this VA would leave its retired small-directory tail in the fixture.
    let maximum = Layout::for_shape(model.schema(), &model.architecture(), 2048, Some((16, 47))).unwrap();
    let workspace = owner.map(0x4000000000, maximum.bytes());
    let layers: Vec<_> = model.layers().map(Result::unwrap)
        .collect();
    let mut code = Vec::new();
    let mut slots = Vec::new();
    let mut banks = Vec::new();
    let sources: Vec<_> = if record {
        directory.programs().collect()
    } else {
        Vec::new()
    };
    let payload = if record {
        support::current(hybrid_input::image().to_str().unwrap()).3
    } else {
        Vec::new()
    };
    let programs: &[modelos_core::image::Program<'_>] = Box::leak(directory.programs().collect::<Vec<_>>().into_boxed_slice());
    let mut va = 0x8000000000;
    let modules = if record { model_modules::metadata(programs, modelos_core::image::ProgramPayload::new(h.programs(), &payload)).1 } else { Vec::new() };
    for (i, source) in sources.iter().enumerate() {
        let p = modelos_core::image::ProgramPayload::new(h.programs(), &payload);
        let c = modelos_core::gpu::Cubin::parse(p.module(*source)).unwrap();
        let bank = if source.function_only {
            0
        } else {
            modelos_core::gpu::entry::requirements(c, c.kernel(std::str::from_utf8(source.entry).unwrap()).unwrap(), c.image_bytes().unwrap())
                .unwrap()
                .constant0_bytes
        };
        banks.push(vec![0; bank]);
        let first = modules[i].owner;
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
            programs,
                modelos_core::image::ProgramPayload::new(h.programs(), &payload),
                &refs,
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
            let uploaded = uploaded.as_ref().unwrap();
            unsafe { modelos_core::image::modules::Entry::after_module_upload(
                &uploaded.modules[i], uploaded.code[i], b, templates.as_ref().unwrap().virtual_address(), &windows,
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
    for (tokens, requests) in [(125, 1), (2048, 1), (2048, 16)] {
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
        let plan = Plan::new(&req, 64);
        let shape = plan.shape();
        let (mut ids, mut initial, mut chunk_indices, mut offsets) = (
            vec![0; requests as usize],
            vec![0; requests as usize],
            vec![0; shape.chunks as usize * 2],
            vec![0; requests as usize + 1],
        );
        plan.write(Tables {
            indices: &mut ids,
            has_initial: &mut initial,
            chunk_indices: &mut chunk_indices,
            chunk_offsets: &mut offsets,
        });
        let rows = prompt_rows(tokens).unwrap();
        let layout = Layout::for_shape(model.schema(), &model.architecture(), rows, Some((requests, shape.chunks))).unwrap();
        let scratch = Scratch::bind(layout, MappedRange::new(&workspace, 0, layout.bytes()), at(0, 4096), at(261120, 128));
        let head_rows = layout.sample_rows();
        assert_eq!(head_rows, if requests == 1 { 1 } else { 16 });
        assert_eq!(
            scratch.get(B::Logits).bytes(),
            head_rows as u64 * model.schema().facts().vocab as u64 * 2
        );
        assert_eq!(
            scratch.get(B::PromptG).bytes(),
            rows as u64 * 48 * 4
        );
        assert_eq!(
            scratch.get(B::PromptH).bytes(),
            shape.chunks as u64 * 48 * 128 * 128 * 2
        );
        let tables = prompt::Tables {
            indices: at(0, requests as u64 * 4),
            has_initial: at(64, requests as u64),
            indptr: at(131072, 256),
            chunk_indices: at(256, shape.chunks as u64 * 8),
            chunk_offsets: at(1024, (requests as u64 + 1) * 8),
        };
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
                pages: p.len() as u32,
                last_page: 1,
            })
            .collect();
        let mut q = vec![0; requests as usize + 1];
        let mut kv = q.clone();
        let mut output = q.clone();
        let mut merge = vec![0; tokens as usize + 1];
        let mut last = vec![0; requests as usize];
        let mut rq = vec![0; 1024];
        let mut qt = rq.clone();
        let mut kt = rq.clone();
        let mut valid = vec![0; 1024];
        let (mut chunk, mut total) = (0, 0);
        let summary = attention_plan::Configuration {
            query_heads: model.schema().facts().query_heads,
            kv_heads: model.schema().facts().kv_heads,
            query_tile: model.schema().program.fact(3),
            page_size: 1,
            kv_chunk: None,
        }
        .stage(
            &seqs,
            attention_plan::Tables {
                query_indptr: &mut q,
                kv_indptr: &mut kv,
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
        );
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
        let full = forward::Wave {
            model: &model,
            layers: &layers,
            scratch: Scratch::bind(layout, MappedRange::new(&workspace, 0, layout.bytes()), at(0, 4096), at(261120, 128)),
            state_layout,
            state: MappedRange::new(&state, 0, state_layout.bytes()),
            inputs,
            device,
            initialize_slots: &fresh,
            round: forward::Round::Prompt(plan, tables),
        };
        verify_prompt_copies(&full, &layout, workspace.virtual_address(), &req);
        if requests == 16 {
            let mixed: Vec<_> = (0..16)
                .map(|slot| Request {
                    slot,
                    tokens: if slot == 0 { 1 } else { 61 },
                    has_initial: true,
                })
                .collect();
            let plan = Plan::new(&mixed, 64);
            let mixed_layout = Layout::for_shape(model.schema(), &model.architecture(), 2048, Some((16, plan.shape().chunks))).unwrap();
            verify_prompt_copies(
                &Wave {
                    scratch: Scratch::bind(mixed_layout, MappedRange::new(&workspace, 0, maximum.bytes()), at(0, 4096), at(261120, 128)),
                    round: forward::Round::Prompt(plan, tables),
                    ..full
                },
                &mixed_layout, workspace.virtual_address(), &mixed,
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
        let mut relocation_slots = vec![core::mem::MaybeUninit::uninit(); staging.relocation_slots()];
        let mut sequence = descriptors.as_ref().map(|m| {
            modelos_core::gpu::program::Sequence::new(
                &mut stage, m.virtual_address(), &mut push,
                &windows, &local, at(2048, 4).address(), 91, true,
                modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
            )
        });
        let (mut ops, mut copies, mut resets) = (Vec::new(), 0, 0);
        hybrid_input::walk_mask(&full, &layout, workspace.virtual_address(), 1 << modelos_models::qwen::arch::segment::PROMPT_MIXING, |op, layer, operands| {
            if layer != 0 { return Ok(()); }
            hybrid_input::lower(&full, op, layer, operands, &mut |command| {
                if let Some(s) = sequence.as_mut() {
                    modelos_models::qwen3_5::commands::record(&command, directory, registry, s, None)?;
                }
                match command {
                    Step::Kernel { role, parameters, block, shared, .. } => {
                        let (_, op) = hybrid_input::tag(role);
                        if op == Op::PrefillGating {
                            assert_eq!(
                                u64::from_le_bytes(parameters[24..32].try_into().unwrap()),
                                scratch.get(B::GateBa).address() + 96
                            );
                            assert_eq!(
                                u64::from_le_bytes(parameters[32..40].try_into().unwrap()),
                                scratch.get(B::GateBa).address()
                            );
                        }
                        if op == Op::PrefillNorm {
                            assert_eq!(
                                u64::from_le_bytes(parameters[24..32].try_into().unwrap()),
                                scratch.get(B::Packed).address() + 20480
                            );
                        }
                        if matches!(op, Op::GateMatrix | Op::GateTensor) {
                            let split =
                                u32::from_le_bytes(parameters[32..36].try_into().unwrap());
                            assert_eq!(split, if rows == 128 { 8 } else { 5 });
                            assert_eq!(parameters.len(), if rows == 128 { 360 } else { 440 });
                            assert_eq!(
                                (block, shared),
                                ([128, 1, 1], if rows == 128 { 33792 } else { 73728 })
                            );
                        }
                        ops.push(op);
                    }
                    Step::Copy { destination, .. } => {
                        copies += 1;
                        let a = scratch.get(B::PromptA);
                        if a.address() <= destination && destination < a.address() + a.bytes() {
                            resets += 1;
                        }
                    }
                }
                Ok(())
            })
        }).unwrap();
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
        assert_eq!(resets, 0);
        assert_eq!(copies, resets + if tokens == 125 { 5 } else { 0 });
        if let Some(mut s) = sequence {
            let r = s.finish_template().map(|program| program.recording).unwrap();
            assert_eq!((r.kernels, r.copies), (17, copies));
            println!("tokens={tokens} requests={requests} original_GDN_parallel_common_sequence_bytes={} push_words={} roots={}; EMULATED upload/data/MMU/fences",r.bytes,r.words,r.roots);
        }
        let mut gathered = Vec::new();
        prompt::gather_head(&model, &scratch, [scratch.get(B::Hidden), scratch.get(B::HeadHidden)], (0..requests).map(|i| (i + 1) * tokens / requests - 1), &mut |c| {
            if let Step::Copy {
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
                    scratch.get(B::Hidden).address()
                        + u64::from((i as u32 + 1) * tokens / requests - 1) * 10240,
                    scratch.get(B::HeadHidden).address() + i as u64 * 10240,
                    10240
                )
            );
        }
        println!("parallel_GDN tokens={tokens} physical_rows={rows} live_requests={requests} chunks={} kernels=17 copies={copies} kkt_reset_copies={resets} scratch_bytes={} head_rows={}; same Model/Mapping, no GPU math",shape.chunks,layout.bytes(),head_rows);
        drop(scratch);
        if let Some(m) = descriptors {
            owner.retire(m);
        }
        if whole {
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
                hybrid_input::walk(&full, &layout, workspace.virtual_address(), true, |command|{match command{
                Step::Copy{source,destination,bytes:_bytes}=>{
                    let (_, recurrent) = state_layout.gdn(0, full.state);
                    assert!(destination < full.state.address() || destination >= recurrent.address(),
                        "prompt convolution writes its own history; no preceding convolution clear");
                    copies+=1;if source>=full.scratch.get(B::Hidden).address()&&source<full.scratch.get(B::Hidden).address()+tokens as u64*10240&&destination>=full.scratch.get(B::HeadHidden).address()&&destination<full.scratch.get(B::HeadHidden).address()+requests as u64*10240{assert!(final_norm);gathered+=1;}
                },
                Step::Kernel { role, parameters, grid, block, shared }=>{let (program, op)=hybrid_input::tag(role);kernels+=1;match op{
                    Op::PrefillAttention=>{attentions+=1;let entry=directory.program(program);let name=std::str::from_utf8(entry.entry).unwrap();assert!(name.contains("MaskModeE1ELj64"));assert_eq!((block,shared),([32,4,1],98304));assert_eq!(grid,[summary.blocks,1,model.schema().facts().kv_heads]);assert_eq!(u32::from_le_bytes(parameters[36..40].try_into().unwrap()),requests);assert_eq!(u32::from_le_bytes(parameters[360..364].try_into().unwrap()),tokens);assert_eq!(parameters[380],0);},
                    Op::KvStore=>{kv_stores+=1;assert_eq!(u32::from_le_bytes(parameters[80..84].try_into().unwrap()),tokens);},
                    Op::PrefillConvolution=>prefill_layers+=1,
                    Op::ResidualNorm=>{if u64::from_le_bytes(parameters[32..40].try_into().unwrap())==model.binding.mapped(model.binding.directory().tensor_named(b"model.norm.weight").unwrap()).unwrap().address(){final_norm=true;}},
                    Op::Fp4QuantTma=>{tma_quantizers+=1;assert_eq!(rows,2048);assert_eq!(parameters.len(),256);assert_eq!(&parameters[16..24],&parameters[128..136]);assert_eq!(&parameters[52..128],&[0;76]);},
                    Op::ArgMax=>{heads+=1;assert_eq!(gathered,requests);},
                    Op::Convolution|Op::Recurrence|Op::GatedNorm|Op::Fp4SiluQuant=>panic!("prompt uses parallel recurrence and original dense SiLU quantization"),
                    _=>{},
                }}
            }Ok(())}).unwrap();
            hybrid_input::walk(&full, &layout, workspace.virtual_address(), false, |command| {
            if let Step::Copy { destination, .. } = command {
                let head = full.scratch.get(B::HeadHidden);
                assert!(destination < head.address() || destination >= head.address() + head.bytes());
            }
            if let Step::Kernel { role, .. } = command {
                assert!(!matches!(hybrid_input::tag(role).1, Op::ArgMax | Op::LogitsFloat32));
            }
            Ok(())
        }).unwrap();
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
                if specialization::Source::parse(&hybrid_input::source()).unwrap().templates.iter().any(|&(_,kind,raw)| kind == 4 && u32::from_le_bytes(raw[16..20].try_into().unwrap()) == rows) {
                    128
                } else {
                    0
                }
            );
            println!("whole_prompt tokens={tokens} physical_rows={rows} requests={requests} kernels={kernels} copies={copies} attention_blocks={} original_parallel_layers={prefill_layers} original_TMA_quantizers={tma_quantizers}; metadata/math EMULATED",summary.blocks);
            // MTP priming samples the last live hidden row, even when its
            // matrix has padded rows. It uses the same one-row head storage.
            let draft_layout = Layout::for_shape(model.schema(), &model.architecture(), rows, Some((1, 1))).unwrap();
            let draft = forward::Wave {
                scratch: Scratch::bind(draft_layout, MappedRange::new(&workspace, 0, maximum.bytes()), at(0, 4096), at(261120, 128)),
                round: forward::Round::Draft {
                    ids: inputs.ids,
                    hidden: full.scratch.get(B::MtpTarget),
                },
                initialize_slots: &[],
                ..full
            };
            let hidden = draft.scratch.get(B::Hidden);
            let head = draft.scratch.get(B::HeadHidden);
            let mut gathers = Vec::new();
            let mut picks = 0;
            hybrid_input::walk_mask(
                &draft, &draft_layout, workspace.virtual_address(), 1 << modelos_models::qwen::arch::segment::DECODE_SAMPLE,
                |op, layer, operands| hybrid_input::lower(&draft, op, layer, operands, &mut |command| {
                    match command {
                        Step::Copy { source, destination, bytes }
                            if hidden.address() <= source
                                && source < hidden.address() + hidden.bytes()
                                && destination == head.address() => {
                            gathers.push((source, destination, bytes));
                        }
                        Step::Kernel { role, .. } if hybrid_input::tag(role).1 == Op::ArgMax => picks += 1,
                        _ => {}
                    }
                    Ok(())
                }),
            ).unwrap();
            assert_eq!(gathers, [(hidden.address() + u64::from(tokens - 1) * 10240, head.address(), 10240)]);
            assert_eq!((draft_layout.sample_rows(), picks), (1, 1));
        }
    }
    // Ragged live rows gather actual sequence tails and clear the thirteen
    // unused head lanes. No dummy Request or token-row logits allocation.
    let scratch = Scratch::bind(Layout::for_shape(model.schema(), &model.architecture(), 2048, Some((3, 5))).unwrap(), MappedRange::new(&workspace, 0, maximum.bytes()), at(0, 4096), at(261120, 128));
    let head_rows = scratch.get(B::Logits).bytes() / (u64::from(model.schema().facts().vocab) * 2);
    assert_eq!(head_rows, 16);
    let mut copies = Vec::new();
    prompt::gather_head(&model, &scratch, [scratch.get(B::Hidden), scratch.get(B::HeadHidden)], [64, 65, 192].into_iter(), &mut |c| {
        let Step::Copy {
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
                scratch.get(B::Hidden).address() + last * 10240,
                scratch.get(B::HeadHidden).address() + i as u64 * 10240,
                10240
            )
        );
    }
    let target = scratch.get(B::HeadHidden).address() + 3 * 10240;
    let zeros = scratch.get(B::Zeros).address();
    let mut cleared = 0u64;
    for &(source, destination, bytes) in &copies[3..] {
        assert_eq!(destination, target + cleared);
        assert_eq!(source, if cleared == 0 { zeros } else { target });
        assert!(bytes as u64 <= if cleared == 0 { 4096 } else { cleared });
        cleared += bytes as u64;
    }
    assert_eq!(cleared, 13 * 10240);
    assert_eq!(
        scratch.get(B::Logits).bytes(),
        16 * model.schema().facts().vocab as u64 * 2
    );
    println!("ragged_head rows=3/16 tails=64,65,192 cleared_bytes={cleared}; maximum_prompt_arena_bytes={}",maximum.bytes());
    drop(scratch);
    drop(entries);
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
