// SPDX-License-Identifier: MIT
//! Original Image weights over real ObjectMemory/MMU mappings, emulated fences.
use modelos_core::image::{MappedPart, NativeBinding, NativeHeader};
use modelos_models::qwen3_5::{
    binding::{validate, Mixing},
    image::{Schema, Template},
    Model,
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
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn original_semantics_reject_a_byte_valid_wrong_ba_orientation() {
    let (page, directory, data) = input();
    let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&page, bytes).unwrap();
    let d = h.bind(&directory).unwrap();
    let schema = Schema::parse(&data, d).unwrap();
    validate(&schema).unwrap();
    let ba = schema
        .named(b"model.layers.0.linear_attn.in_proj_ba.weight")
        .unwrap();
    let at = 88 + ba.ordinal as usize * 96;
    let mut bad = data.clone();
    // Swap shape and strides together: same dtype, span and physical extent.
    // The common schema accepts this view, architecture semantics refuse it.
    bad[at + 32..at + 40].copy_from_slice(&ba.shape[1].to_le_bytes());
    bad[at + 40..at + 48].copy_from_slice(&ba.shape[0].to_le_bytes());
    bad[at + 64..at + 72].copy_from_slice(&ba.stride[1].to_le_bytes());
    bad[at + 72..at + 80].copy_from_slice(&ba.stride[0].to_le_bytes());
    let wrong = Schema::parse(&bad, d).unwrap();
    assert!(validate(&wrong).is_err());
}
fn bind_all() {
    let (page, directory, data) = input();
    let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&page, bytes).unwrap();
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
        let model = Model::bind(NativeBinding::new(d, &parts).unwrap(), &data).unwrap();
        assert_eq!(
            model.embedding().unwrap().range().address(),
            weight_va + model.embedding().unwrap().view().offset - h.weights().offset
        );
        assert_eq!(
            model.final_norm().unwrap().view().ordinal,
            model.schema().named(b"model.norm.weight").unwrap().ordinal
        );
        assert_eq!(
            model.head().unwrap().weight.view().shape[..2],
            [248320, 2560]
        );
        let mut gdn = 0;
        let mut full = 0;
        let mut shared_rope = None;
        let mut actual_norms = Vec::new();
        for i in 0..model.facts().layers {
            let layer = model.layer(i).unwrap();
            for tensor in [&layer.input_norm, &layer.output_norm] {
                actual_norms.push(
                    String::from_utf8(d.tensor(tensor.view().ordinal).unwrap().name.to_vec())
                        .unwrap(),
                );
            }
            assert_eq!(
                layer.input_norm.view().ordinal,
                model
                    .schema()
                    .named(format!("model.layers.{i}.input_layernorm.weight").as_bytes())
                    .unwrap()
                    .ordinal
            );
            assert_eq!(layer.gate_up.weight_scale.view().shape[..2], [34816, 320]);
            match layer.mixing {
                Mixing::GatedDelta(a) => {
                    gdn += 1;
                    let alias = model
                        .tensor(format!("model.layers.{i}.linear_attn.conv1d.weight").as_bytes())
                        .unwrap();
                    assert_eq!(a.convolution.range().address(), alias.range().address());
                    assert_eq!(a.ba.view().shape[..2], [96, 5120]);
                    assert_eq!(a.qkvz.weight.view().stride[..2], [1, 5120]);
                }
                Mixing::Attention(a) => {
                    full += 1;
                    let raw = model
                        .tensor(format!("model.layers.{i}.q_norm.weight").as_bytes())
                        .unwrap();
                    let shifted = model
                        .tensor(format!("model.layers.{i}.q_norm.gemma_weight").as_bytes())
                        .unwrap();
                    assert_eq!(a.query_norm.view().ordinal, raw.view().ordinal);
                    assert_ne!(raw.view().ordinal, shifted.view().ordinal);
                    let address = a.rotary.range().address();
                    assert_eq!(*shared_rope.get_or_insert(address), address);
                    assert!(
                        address >= rotary_va
                            && address + a.rotary.range().bytes() <= rotary_va + rotary.bytes()
                    );
                }
            }
        }
        actual_norms.push(
            String::from_utf8(
                d.tensor(model.final_norm().unwrap().view().ordinal)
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
        assert!(model.layer(64).is_err());
        assert!(model.tensor(b"missing").is_err());
        for rows in [1, 16] {
            for (n, k) in [(34816, 5120), (5120, 17408), (248320, 5120)] {
                let (program, t) = model.matrix(true, rows, n, k).unwrap();
                assert!(matches!(t, Template::Fp4(_)));
                assert!(!d.program(program).unwrap().function_only);
            }
        }
        for (n, k) in [(16384, 5120), (5120, 6144), (14336, 5120)] {
            assert!(matches!(
                model.matrix(false, 16, n, k).unwrap().1,
                Template::Fp8(_)
            ));
        }
        assert!(model.matrix(true, 2, 34816, 5120).is_err());
        assert!(model.matrix(false, 1, 16384, 5120).is_err());
        println!("weights_va={weight_va:#x} rotary_va={rotary_va:#x} layers=64 original_templates={}; actual Mapping geometry, EMULATED MMU fences, no data upload/GPU",model.schema().templates().unwrap());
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
    let h = NativeHeader::parse(&page, bytes).unwrap();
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
    let model = Model::bind_inline(NativeBinding::new(directory, &parts).unwrap()).unwrap();
    let kernels = directory
        .programs()
        .filter(|p| !p.as_ref().unwrap().function_only)
        .count() as u32;
    assert_eq!(
        (
            model.facts().layers,
            model.schema().count().unwrap(),
            model.compiled().unwrap().count()
        ),
        (64, 2186, kernels)
    );
    assert_eq!(
        model.embedding().unwrap().range().mapping().object(),
        weights.object()
    );
    assert_eq!(
        model.head().unwrap().weight.view().shape[..2],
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
        NativeHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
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
    let model = Model::bind_inline(NativeBinding::new(d, &parts).unwrap()).unwrap();
    let schema = model.schema();
    let table = model.compiled().unwrap();
    let (programs, p) = table.prefill(schema).unwrap();
    let (qkv, q) = table.prefill_qkv(schema).unwrap();
    assert_eq!(
        (
            p.key_heads,
            p.value_heads,
            p.key_dim,
            p.value_dim,
            p.chunk,
            p.state_slots
        ),
        (16, 48, 128, 128, 64, 19)
    );
    assert_eq!(
        (q.key_heads, q.value_heads, q.dimension, q.token_tile),
        (16, 48, 128, 16)
    );
    for id in programs.into_iter().chain([qkv]) {
        assert!(!d.program(id).unwrap().function_only);
    }
    for (rows, n, k) in [
        (128, 16384, 5120),
        (128, 5120, 6144),
        (2048, 16384, 5120),
        (2048, 5120, 6144),
        (2048, 14336, 5120),
    ] {
        assert!(matches!(
            model.matrix(false, rows, n, k).unwrap().1,
            Template::Nvjet(_)
        ));
    }
    assert!(matches!(
        model.matrix(false, 128, 14336, 5120).unwrap().1,
        Template::Fp8(_)
    ));
    for rows in [128, 2048] {
        for (n, k) in [(34816, 5120), (5120, 17408)] {
            assert!(matches!(
                model.matrix(true, rows, n, k).unwrap().1,
                Template::Fp4(_)
            ));
        }
    }
    for layer in 0..64 {
        model.layer(layer).unwrap();
    }
    let coalesced = model
        .tensor(b"model.layers.4.linear_attn.out_proj.weight")
        .unwrap();
    assert_eq!(coalesced.range().mapping().object(), rotary.object());
    println!("original_prefill_image views={} programs={} compiled={} templates={} GDNentries=9 materialization=1 new_matrix_shapes=10; SAMEModel/Mapping, EMULATED data/visibility, no GPU",schema.count().unwrap(),d.metadata().program_count,table.count(),schema.templates().unwrap());
    drop(model);
    owner.retire(weights);
    owner.retire(rotary);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the original MTP metadata preview"]
fn original_mtp_weights_and_programs_bind_without_another_embedding_or_readout() {
    std::thread::Builder::new().stack_size(16<<20).spawn(||{
        use modelos_models::qwen3_5::mtp::Weight;
        let(page,raw,data)=input();let h=NativeHeader::parse(&page,u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();let d=h.bind(&raw).unwrap();
        let schema=Schema::parse(&data,d).unwrap();validate(&schema).unwrap();let desc=schema.mtp().unwrap().unwrap();assert_eq!(desc.count(),15);
        assert!(schema.named(b"mtp.embed_tokens.weight").is_err());assert!(schema.named(b"mtp.lm_head.weight").is_err());
        for (weights_va,rope_va)in[(0x100000000,0x1000000000),(0x1800000000,0x2400000000)]{
            let mut owner=support::Owner::new();let weights=owner.map(weights_va,h.weights().bytes);let rotary=owner.map(rope_va,h.rotary().bytes);
            let parts=[MappedPart{ more: &[], source:h.weights(),mapping:&weights},MappedPart{ more: &[], source:h.rotary(),mapping:&rotary}];
            let model=Model::bind_inline(NativeBinding::new(d,&parts).unwrap()).unwrap();let mtp=model.mtp().unwrap().unwrap();
            assert_eq!(mtp.fc.view().shape[..2],[5120,10240]);assert_eq!(mtp.qkv.view().shape[..2],[14336,5120]);
            assert_eq!((mtp.rotary.view().dtype,mtp.rotary.view().shape[..2].to_vec()),(0,vec![262144,64]));
            for w in Weight::ALL{let t=model.tensor(w.name()).unwrap();assert_eq!(t.range().address(),weights_va+t.view().offset-h.weights().offset);assert_eq!(t.range().mapping().object(),weights.object());
                for rows in [1,16,128,2048]{let p=mtp.descriptor.projection(w,rows).unwrap();assert_eq!([p.columns as u64,p.inner as u64],t.view().shape[..2]);assert!(!d.program(p.program).unwrap().function_only);}}
            let(_,input)=mtp.descriptor.input(model.schema()).unwrap();assert_eq!((input.hidden,input.vocabulary),(5120,248320));
            let(_,rope,positions)=mtp.descriptor.rotary(model.schema()).unwrap();assert_eq!((rope.query_heads,rope.kv_heads,rope.head_dim,rope.rotary_dim,positions),(24,4,256,64,262144));
            let(_,gdn)=mtp.descriptor.gdn(model.schema()).unwrap();assert_eq!((gdn.key_heads,gdn.value_heads,gdn.state_columns),(16,48,3));
            drop(mtp);drop(model);owner.retire(weights);owner.retire(rotary);
        }
        let at=data.windows(8).rposition(|b|b==b"MOSMTP01").unwrap();
        let mut bad=data.clone();bad[at+88+32..at+88+36].copy_from_slice(&u32::MAX.to_le_bytes());assert!(Schema::parse(&bad,d).is_err());
        let mut bad=data.clone();bad[at+24+3*4..at+24+4*4].copy_from_slice(&128u32.to_le_bytes());assert!(Schema::parse(&bad,d).is_err());
        let matrix=(0..desc.count()).find(|&i|desc.get(i).unwrap().phase==1).unwrap()as usize;
        let mut bad=data.clone();let v=at+88+matrix*44+24;bad[v..v+4].copy_from_slice(&1u32.to_le_bytes());assert!(Schema::parse(&bad,d).is_err());
        let mut bad=data.clone();bad[at+88+12..at+88+16].copy_from_slice(&5121u32.to_le_bytes());let s=Schema::parse(&bad,d).unwrap();assert!(validate(&s).is_err());
        println!("original MTP views=19 projection_recipes=15 mapping_layouts=2; existing embedding/readout, no GPU upload or inference");
    }).unwrap().join().unwrap();
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_MTP_LINEARS to original production inputs"]
fn image_mtp_recipes_reconstruct_all_original_projection_calls() {
    use modelos_models::qwen3_5::{commands::Command, gate::Buffers, mtp::Weight};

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
        NativeHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    let d = h.bind(&raw).unwrap();
    let schema = Schema::parse(&data, d).unwrap();
    let desc = schema.mtp().unwrap().unwrap();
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
            modelos_core::memory::state::transfer::MappedRange::new(&zero_map, 0, 4096).unwrap();
        let weight = Weight::ALL
            .into_iter()
            .find(|w| {
                let t = schema.named(w.name()).unwrap();
                t.shape[..2] == [columns as u64, inner as u64]
            })
            .unwrap();
        let recipe = desc.projection(weight, rows).unwrap();
        assert_eq!(recipe.splits, splits);
        let mut calls = Vec::new();
        recipe
            .emit(
                rows,
                &schema.recipe().unwrap(),
                Buffers {
                    input: v[0],
                    weight: v[1],
                    output: v[2],
                },
                if n > 3 { v[3] } else { zeros },
                if n == 5 { v[4] } else { zeros },
                zeros,
                &mut |c| {
                    if let Command::Kernel(k) = c {
                        calls.push((k.grid, k.block, k.shared, k.parameters.to_vec()));
                    }
                    Ok(())
                },
            )
            .unwrap();
        for (grid, block, shared, args) in calls {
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
