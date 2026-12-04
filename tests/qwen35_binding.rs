// SPDX-License-Identifier: MIT
//! Original Image weights over real ObjectMemory/MMU mappings, emulated fences.
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
use modelos_core::gpu::program::Step;
use modelos_models::qwen::binding::Model;
use modelos_core::image::{MappedPart, NativeBinding};
use modelos_models::qwen3_5::{
    image::Layer as Kind,
    image::{Schema},
};
#[path = "support/gpu_program.rs"]
mod support;
fn input() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let p = std::path::PathBuf::from(
        std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("original source Image preview"),
    );
    (
        std::fs::read(p.join("header.bin")).unwrap(),
        std::fs::read(p.join("directory.bin")).unwrap(),
        std::fs::read(p.join("schema.bin")).unwrap(),
    )
}
fn bind_all() {
    let (page, directory, data) = input();
    let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h = InputHeader::parse(&page, bytes).unwrap();
    let d = h.bind(&directory).unwrap();
    for (weight_va, rotary_va) in [(0x100000000, 0x1000000000), (0x1800000000, 0x2400000000)] {
        let mut owner = support::Owner::new();
        let weights = owner.map(weight_va, h.weights().bytes);
        let rotary = owner.map(rotary_va, h.rotary().bytes);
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
        let model = Model::bind_hybrid(NativeBinding::new(d, &parts), &data).unwrap();
        assert_eq!(
            model.tensor(b"model.embed_tokens.weight").unwrap().range.address(),
            weight_va + model.tensor(b"model.embed_tokens.weight").unwrap().view.offset - h.weights().offset
        );
        assert_eq!(
            model.tensor(b"model.norm.weight").unwrap().view.ordinal,
            model.schema().named(b"model.norm.weight").unwrap().ordinal
        );
        assert_eq!(
            model.tensor(b"lm_head.weight").unwrap().view.shape[..2],
            [248320, 2560]
        );
        let graph = model.architecture();
        for stage in 0..graph.stages() {
            let stage = graph.stage(stage).unwrap();
            for operand in &stage.operands[..stage.count as usize] {
                if operand.kind == modelos_core::model::graph::Operand::WEIGHT {
                    model.binding.mapped(d.tensor(operand.index).unwrap()).unwrap();
                }
            }
        }
        let mut gdn = 0;
        let mut full = 0;
        let mut shared_rope = None;
        let mut actual_norms = Vec::new();
        for (i, layer) in model.layers().enumerate() {
            let layer = layer.unwrap();
            let tensor = |suffix: &str| model.tensor(format!("model.layers.{i}.{suffix}").as_bytes()).unwrap();
            for suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                let t = tensor(suffix);
                actual_norms.push(String::from_utf8(d.tensor(t.view.ordinal).unwrap().name.to_vec()).unwrap());
            }
            assert_eq!(tensor("input_layernorm.weight").view.ordinal,
                model.schema().named(format!("model.layers.{i}.input_layernorm.weight").as_bytes()).unwrap().ordinal);
            assert_eq!(tensor("mlp.gate_up_proj.weight_scale_interleaved").view.shape[..2], [34816, 320]);
            match layer.kind {
                Kind::GatedDelta => {
                    assert_eq!(layer.state_rank, gdn); gdn += 1;
                    assert_eq!(tensor("linear_attn.attn.conv_weights").range.address(), tensor("linear_attn.conv1d.weight").range.address());
                    assert_eq!(tensor("linear_attn.in_proj_ba.weight").view.shape[..2], [96, 5120]);
                    assert_eq!(tensor("linear_attn.in_proj_qkvz.weight").view.stride[..2], [1, 5120]);
                }
                Kind::Attention => {
                    assert_eq!(layer.state_rank, full); full += 1;
                    let raw = tensor("q_norm.weight");
                    let shifted = tensor("q_norm.gemma_weight");
                    assert_eq!(raw.view.ordinal, model.schema().named(format!("model.layers.{i}.q_norm.weight").as_bytes()).unwrap().ordinal);
                    assert_ne!(raw.view.ordinal, shifted.view.ordinal);
                    let rope = tensor("rotary_emb.cos_sin_cache");
                    let address = rope.range.address();
                    assert_eq!(*shared_rope.get_or_insert(address), address);
                    assert!(address >= rotary_va && address + rope.range.bytes() <= rotary_va + rotary.bytes());
                }
            }
        }
        actual_norms.push(
            String::from_utf8(
                d.tensor(model.tensor(b"model.norm.weight").unwrap().view.ordinal)
                    .unwrap()
                    .name
                    .to_vec(),
            )
            .unwrap(),
        );
        let source: Vec<_> = include_str!("fixtures/qwen35-norm-weights.txt")
            .lines()
            .filter(|s| !s.starts_with('#'))
            .collect();
        assert_eq!(
            actual_norms, source,
            "Every native norm weight follows the actual original operand, not a naming convention"
        );
        assert_eq!((gdn, full), (48, 16));
        assert!(model.layers().nth(64).is_none());
        assert!(model.tensor(b"missing").is_err());
        println!("weights_va={weight_va:#x} rotary_va={rotary_va:#x} layers=64 original_templates={}; actual Mapping geometry, EMULATED MMU fences, no data upload/GPU",model.schema().templates());
        drop(model);
        owner.retire(weights);
        owner.retire(rotary);
    }
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn all_layers_and_original_matrix_shapes_follow_two_actual_mapping_layouts() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(bind_all)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to an inline model-directory preview"]
fn activation_binds_private_schema_from_the_directory_without_a_cpu_weight_alias() {
    let p = std::path::PathBuf::from(std::env::var_os("MODELOS_HYBRID_PREVIEW").unwrap());
    // Deliberately read no schema.bin or CPU tensor payload. The directory
    // alone supplies model metadata, and MMU mappings supply GPU tensor views.
    let page = std::fs::read(p.join("header.bin")).unwrap();
    let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h = InputHeader::parse(&page, bytes).unwrap();
    let raw = std::fs::read(p.join("directory.bin")).unwrap();
    let directory = h.bind(&raw).unwrap();
    let inline = directory
        .tensor_inline_named(b"modelos.qwen3_5")
        .unwrap()
        .unwrap();
    assert_eq!(
        inline.len() as u64,
        directory.tensor_named(b"modelos.qwen3_5").unwrap().bytes
    );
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
    let model = Model::bind_hybrid(NativeBinding::new(directory, &parts), inline).unwrap();
    let kernels = directory
        .programs()
        .filter(|p| !p.as_ref().unwrap().function_only)
        .count() as u32;
    assert_eq!(
        (
            model.schema().facts().layers,
            model.schema().count(),
            model.schema().compiled().count()
        ),
        (64, 2186, kernels)
    );
    assert_eq!(
        model.tensor(b"model.embed_tokens.weight").unwrap().range.mapping().object(),
        weights.object()
    );
    assert_eq!(
        model.tensor(b"lm_head.weight").unwrap().view.shape[..2],
        [248320, 2560]
    );
    println!("inline_schema_bytes={} model_layers=64 original_program_facts={kernels}; actual Mapping/EMULATED fences, no CPU weight alias/GPU upload",inline.len());
    drop(model);
    owner.retire(weights);
    owner.retire(rotary);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the original prefill extension preview"]
fn original_prefill_ports_and_all_new_shapes_bind_in_the_same_model() {
    let (page, raw, _) = input();
    let h =
        InputHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    let d = h.bind(&raw).unwrap();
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
    let model = Model::bind_hybrid(NativeBinding::new(d, &parts), d.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap()).unwrap();
    let table = model.schema().compiled();
    for op in [
        modelos_models::qwen3_5::Op::PrefillConvolution,
        modelos_models::qwen3_5::Op::PrefillGating,
        modelos_models::qwen3_5::Op::PrefillL2,
        modelos_models::qwen3_5::Op::PrefillCumsum,
        modelos_models::qwen3_5::Op::PrefillKkt,
        modelos_models::qwen3_5::Op::PrefillRecompute,
        modelos_models::qwen3_5::Op::PrefillState,
        modelos_models::qwen3_5::Op::PrefillOutput,
        modelos_models::qwen3_5::Op::PrefillNorm,
        modelos_models::qwen3_5::Op::PrefillQkv,
    ] {
        assert!(!d.program(table.unique(op).unwrap().program).unwrap().function_only);
    }
    for layer in model.layers() {
        layer.unwrap();
    }
    let coalesced = model
        .tensor(b"model.layers.4.linear_attn.out_proj.weight")
        .unwrap();
    assert_eq!(coalesced.range.mapping().object(), rotary.object());
    println!("original_prefill_image views={} programs={} compiled={} templates={} GDNentries=9 materialization=1 new_matrix_shapes=10; SAMEModel/Mapping, EMULATED data/visibility, no GPU",model.schema().count(),d.metadata().program_count,table.count(),model.schema().templates());
    drop(model);
    owner.retire(weights);
    owner.retire(rotary);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the original MTP metadata preview"]
fn original_mtp_weights_and_programs_bind_without_another_embedding_or_readout() {
    std::thread::Builder::new().stack_size(16<<20).spawn(||{
        use modelos_models::qwen3_5::mtp::Weight;
        let(page,raw,data)=input();let h=InputHeader::parse(&page,u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();let d=h.bind(&raw).unwrap();
        let schema=Schema::parse(&data,d).unwrap();let desc=schema.mtp();assert_eq!(desc.count(),15);
        assert!(schema.named(b"mtp.embed_tokens.weight").is_err());assert!(schema.named(b"mtp.lm_head.weight").is_err());
        for (weights_va,rope_va)in[(0x100000000,0x1000000000),(0x1800000000,0x2400000000)]{
            let mut owner=support::Owner::new();let weights=owner.map(weights_va,h.weights().bytes);let rotary=owner.map(rope_va,h.rotary().bytes);
            let parts=[MappedPart{ more: &[], source:h.weights(),mapping:&weights},MappedPart{ more: &[], source:h.rotary(),mapping:&rotary}];
            let model=Model::bind_hybrid(NativeBinding::new(d,&parts), d.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap()).unwrap();let mtp=model.schema().mtp();
            assert_eq!(model.tensor(Weight::Fc.name()).unwrap().view.shape[..2],[5120,10240]);assert_eq!(model.tensor(Weight::Qkv.name()).unwrap().view.shape[..2],[14336,5120]);
            let rope=model.tensor(b"mtp.layers.0.self_attn.rotary_emb.cos_sin_cache").unwrap();
            assert_eq!((rope.view.dtype,rope.view.shape[..2].to_vec()),(0,vec![262144,64]));
            for w in Weight::ALL{let t=model.tensor(w.name()).unwrap();assert_eq!(t.range.address(),weights_va+t.view.offset-h.weights().offset);assert_eq!(t.range.mapping().object(),weights.object());
                for rows in [1,16,128,2048]{let p=mtp.projection(w,rows).unwrap();assert_eq!([p.columns as u64,p.inner as u64],t.view.shape[..2]);assert!(!d.program(p.program).unwrap().function_only);}}
            let(_,input)=mtp.input(model.schema());assert_eq!((input.hidden,input.vocabulary),(5120,248320));
            let(_,rope,positions)=mtp.rotary(model.schema());assert_eq!((rope.query_heads,rope.kv_heads,rope.head_dim,rope.rotary_dim,positions),(24,4,256,64,262144));
            let(_,gdn)=mtp.gdn(model.schema()).unwrap();assert_eq!((gdn.key_heads,gdn.value_heads,gdn.state_columns),(16,48,3));
            drop(model);owner.retire(weights);owner.retire(rotary);
        }
        println!("original MTP views=19 projection_recipes=15 mapping_layouts=2; existing embedding/readout, no GPU upload or inference");
    }).unwrap().join().unwrap();
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_MTP_LINEARS to original production inputs"]
fn image_mtp_recipes_reconstruct_all_original_projection_calls() {
    use modelos_models::qwen3_5::mtp::Weight;

    fn word(p: &mut &[u8]) -> u32 {
        let v = u32::from_le_bytes(p[..4].try_into().unwrap());
        *p = &p[4..];
        v
    }
    fn wide(p: &mut &[u8]) -> u64 {
        let v = u64::from_le_bytes(p[..8].try_into().unwrap());
        *p = &p[8..];
        v
    }
    let (page, raw, data) = input();
    let h =
        InputHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    let d = h.bind(&raw).unwrap();
    let schema = Schema::parse(&data, d).unwrap();
    let desc = schema.mtp();
    let bank =
        std::fs::read(std::env::var_os("MODELOS_MTP_LINEARS").expect("original MTP projections"))
            .unwrap();
    assert_eq!(&bank[..8], b"MOSBA001");
    let mut p = &bank[8..];
    let count = word(&mut p);
    let mut bytes = 0;
    for _ in 0..count {
        let rows = word(&mut p);
        let columns = word(&mut p);
        let inner = word(&mut p);
        let splits = word(&mut p);
        let n = word(&mut p);
        let objects: Vec<_> = (0..n).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let mut owner = support::Owner::new();
        let maps = captured::captured_maps(&mut owner, &objects);
        let v = captured::capture_views(&maps, &objects);
        let zero_map = owner.map(0x500000000000, 4096);
        let zeros =
            modelos_core::memory::state::transfer::MappedRange::new(&zero_map, 0, 4096);
        let weight = Weight::ALL
            .into_iter()
            .find(|w| {
                let t = schema.named(w.name()).unwrap();
                t.shape[..2] == [columns as u64, inner as u64]
            })
            .unwrap();
        let projection = desc.projection(weight, rows).unwrap();
        assert_eq!(projection.splits, splits);
        let (weight_name, input_name, output_name): (&[u8], &[u8], &[u8]) = match weight {
            Weight::Fc => (b"mtp.fc", b"MtpConcat", b"Residual"),
            Weight::Qkv => (b"mtp.qkv", b"Hidden", b"Packed"),
            Weight::Output => (b"mtp.output", b"Normalized", b"Hidden"),
            Weight::GateUp => (b"mtp.gate_up", b"Hidden", b"GateUp"),
            Weight::Down => (b"mtp.down", b"Activation", b"Hidden"),
        };
        let recipe = &schema.recipe;
        let frames = |rows: u32| {
            let entry: &[u8] = match (projection.mode, projection.variant) {
                (0, _) => b"gemv128", (1 | 2, 0) => b"gemm", (1 | 2, _) => b"gemm_w32_k128",
                (_, 0) => b"gemm_t128x64_k64", _ => b"gemm_t256x64_k32",
            };
            let args = if rows == 1 { [1, columns.into(), inner.into(), 32, 4] }
                else { [rows.into(), columns.into(), inner.into(), splits.into(), if n == 5 {v[4].address() as i64} else {0}] };
            let addresses = [v[0].address(), v[1].address(), v[2].address(), if n == 4 {v[3].address()} else {v[2].address()}];
            let mut calls = vec![recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(entry).unwrap(), &args, &addresses[..if rows == 1 {3} else {4}]).unwrap()];
            if n == 4 {
                let args = [rows.into(), columns.into(), inner.into(), splits.into(), if projection.mode == 2 {16} else {projection.reduction_rows.into()}];
                calls.push(recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(b"splitk").unwrap(), &args, &[v[3].address(), v[2].address()]).unwrap());
            }
            calls.into_iter().map(|l| (l.grid, l.block, l.shared, l.parameters[..l.bytes].to_vec())).collect::<Vec<_>>()
        };
        // Captures have 4/125 live rows; serving uses the existing 16/128 shape classes.
        let shape = [1u32, 16, 128, 2048].into_iter().find(|n| *n >= rows).unwrap();
        let stage = [b"draft".as_slice(), &shape.to_le_bytes()].concat();
        let input = |name: &[u8]| Ok(if name == weight_name { v[1].address() as i64 }
            else if name == input_name { v[0].address() as i64 }
            else if name == output_name { v[2].address() as i64 }
            else { (match name {
                b"MtpWorkspace" => if n > 3 {v[3].address()} else {0},
                b"Semaphores" => if n == 5 {v[4].address()} else {0},
                b"semaphore_bytes" => if n == 5 {v[4].bytes()} else {0},
                b"tokens" | b"requests" => rows.into(), b"cores" | b"blocks" | b"kv_slots" => 1,
                b"Zeros" => zeros.address(), b"zero_bytes" => zeros.bytes(), _ => 0,
            }) as i64 });
        let mut calls = Vec::new();
        let mut selected = false;
        recipe.stage(&stage, 0, input, &[0; 3], &mut |c, _| {
            if let Step::Kernel { role, parameters, grid, block, shared } = c {
                let program = u32::from_le_bytes(role[..4].try_into().unwrap());
                let op = u32::from_le_bytes(role[4..8].try_into().unwrap());
                let reduction = op == modelos_models::qwen3_5::Op::GateReduction as u32;
                let bound_weight = match parameters.len() {
                    152 => parameters.get(..8), 360 => parameters.get(288..296), 440 => parameters.get(352..360), _ => None,
                };
                selected = if reduction {selected && program == projection.reduction}
                    else {program == projection.program && bound_weight == Some(v[1].address().to_le_bytes().as_slice())};
                if selected {
                    calls.push((grid, block, shared, parameters.to_vec()));
                }
            }
            Ok(())
        }).unwrap();
        assert_eq!(calls, frames(shape), "published draft {shape} weight {weight:?}");
        for (grid, block, shared, args) in frames(rows) {
            let expected_grid = core::array::from_fn(|_| word(&mut p));
            let expected_block = core::array::from_fn(|_| word(&mut p));
            let expected_shared = word(&mut p);
            let size = word(&mut p) as usize;
            assert_eq!(
                (grid, block, shared),
                (expected_grid, expected_block, expected_shared)
            );
            assert_eq!(args, &p[..size]);
            p = &p[size..];
            bytes += size;
        }
    }
    assert!(p.is_empty());
    assert_eq!(count, 15);
    println!("Image MTP original projections={count} parameter_bytes={bytes} differences=0");
}

#[path = "support/capture_views.rs"]
mod captured;
