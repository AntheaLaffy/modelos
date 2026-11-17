// SPDX-License-Identifier: MIT
//! Original Image weights over real ObjectMemory/MMU mappings, emulated fences.
use modelos_core::image::{NativeHeader,NativeBinding,MappedPart};
use modelos_models::qwen3_5::{Model,binding::{validate,Mixing},image::{Schema,Template}};
#[path="support/gpu_program.rs"] mod support;
fn input()->(Vec<u8>,Vec<u8>,Vec<u8>) {
    let p=std::path::PathBuf::from(std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("original source Image preview"));
    (std::fs::read(p.join("header.bin")).unwrap(),std::fs::read(p.join("directory.bin")).unwrap(),std::fs::read(p.join("schema.bin")).unwrap())
}
#[test]
#[ignore="set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn original_semantics_reject_a_byte_valid_wrong_ba_orientation() {
    let (page,directory,data)=input();let bytes=u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h=NativeHeader::parse(&page,bytes).unwrap();let d=h.bind(&directory).unwrap();let schema=Schema::parse(&data,d).unwrap();
    validate(&schema).unwrap();
    let ba=schema.named(b"model.layers.0.linear_attn.in_proj_ba.weight").unwrap();let at=88+ba.ordinal as usize*96;
    let mut bad=data.clone();
    // Swap shape and strides together: same dtype, span and physical extent.
    // The common schema accepts this view, architecture semantics refuse it.
    bad[at+32..at+40].copy_from_slice(&ba.shape[1].to_le_bytes());bad[at+40..at+48].copy_from_slice(&ba.shape[0].to_le_bytes());
    bad[at+64..at+72].copy_from_slice(&ba.stride[1].to_le_bytes());bad[at+72..at+80].copy_from_slice(&ba.stride[0].to_le_bytes());
    let wrong=Schema::parse(&bad,d).unwrap();assert!(validate(&wrong).is_err());
}
fn bind_all() {
    let (page,directory,data)=input();let bytes=u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h=NativeHeader::parse(&page,bytes).unwrap();let d=h.bind(&directory).unwrap();
    for (weight_va,rotary_va) in [(0x100000000,0x1000000000),(0x1800000000,0x2400000000)] {
        let mut owner=support::Owner::new();let weights=owner.map(weight_va,h.weights().bytes);let rotary=owner.map(rotary_va,h.rotary().bytes);
        let parts=[MappedPart{source:h.weights(),mapping:&weights},MappedPart{source:h.rotary(),mapping:&rotary}];
        let model=Model::bind(NativeBinding::new(d,&parts).unwrap(),&data).unwrap();
        assert_eq!(model.embedding().unwrap().range().address(),weight_va+model.embedding().unwrap().view().offset-h.weights().offset);
        assert_eq!(model.final_norm().unwrap().view().ordinal,model.schema().named(b"model.norm.weight").unwrap().ordinal);
        assert_eq!(model.head().unwrap().weight.view().shape[..2],[248320,2560]);
        let mut gdn=0;let mut full=0;let mut shared_rope=None;
        let mut actual_norms=Vec::new();
        for i in 0..model.facts().layers {
            let layer=model.layer(i).unwrap();
            for tensor in [&layer.input_norm,&layer.output_norm] {actual_norms.push(String::from_utf8(d.tensor(tensor.view().ordinal).unwrap().name.to_vec()).unwrap());}
            assert_eq!(layer.input_norm.view().ordinal,model.schema().named(format!("model.layers.{i}.input_layernorm.weight").as_bytes()).unwrap().ordinal);
            assert_eq!(layer.gate_up.weight_scale.view().shape[..2],[34816,320]);
            match layer.mixing {
                Mixing::GatedDelta(a)=>{
                    gdn+=1;let alias=model.tensor(format!("model.layers.{i}.linear_attn.conv1d.weight").as_bytes()).unwrap();
                    assert_eq!(a.convolution.range().address(),alias.range().address());
                    assert_eq!(a.ba.view().shape[..2],[96,5120]);assert_eq!(a.qkvz.weight.view().stride[..2],[1,5120]);
                },
                Mixing::Attention(a)=>{
                    full+=1;let raw=model.tensor(format!("model.layers.{i}.q_norm.weight").as_bytes()).unwrap();
                    let shifted=model.tensor(format!("model.layers.{i}.q_norm.gemma_weight").as_bytes()).unwrap();
                    assert_eq!(a.query_norm.view().ordinal,raw.view().ordinal);assert_ne!(raw.view().ordinal,shifted.view().ordinal);
                    let address=a.rotary.range().address();assert_eq!(*shared_rope.get_or_insert(address),address);
                    assert!(address>=rotary_va && address+a.rotary.range().bytes()<=rotary_va+rotary.bytes());
                },
            }
        }
        actual_norms.push(String::from_utf8(d.tensor(model.final_norm().unwrap().view().ordinal).unwrap().name.to_vec()).unwrap());
        let source:Vec<_>=include_str!("fixtures/qwen35-norm-weights.txt").lines().filter(|s|!s.starts_with('#')).collect();
        assert_eq!(actual_norms,source,"Every native norm weight follows the actual original operand, not a naming convention");
        assert_eq!((gdn,full),(48,16));assert!(model.layer(64).is_err());assert!(model.tensor(b"missing").is_err());
        for rows in [1,16] {for (n,k) in [(34816,5120),(5120,17408),(248320,5120)] {
            let (program,t)=model.matrix(true,rows,n,k).unwrap();assert!(matches!(t,Template::Fp4(_)));assert!(!d.program(program).unwrap().function_only);
        }}
        for (n,k) in [(16384,5120),(5120,6144),(14336,5120)] {assert!(matches!(model.matrix(false,16,n,k).unwrap().1,Template::Fp8(_)));}
        assert!(model.matrix(true,2,34816,5120).is_err());assert!(model.matrix(false,1,16384,5120).is_err());
        println!("weights_va={weight_va:#x} rotary_va={rotary_va:#x} layers=64 original_templates={}; actual Mapping geometry, EMULATED MMU fences, no data upload/GPU",model.schema().templates().unwrap());
        drop(model);owner.retire(weights);owner.retire(rotary);
    }
}
#[test]
#[ignore="set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn all_layers_and_original_matrix_shapes_follow_two_actual_mapping_layouts() {
    std::thread::Builder::new().stack_size(16<<20).spawn(bind_all).unwrap().join().unwrap();
}

#[test]
#[ignore="set MODELOS_HYBRID_PREVIEW to an inline model-directory preview"]
fn activation_binds_private_schema_from_the_directory_without_a_cpu_weight_alias() {
    let p=std::path::PathBuf::from(std::env::var_os("MODELOS_HYBRID_PREVIEW").unwrap());
    // Deliberately read no schema.bin or CPU tensor payload. The directory
    // alone supplies model metadata, and MMU mappings supply GPU tensor views.
    let page=std::fs::read(p.join("header.bin")).unwrap();let bytes=u64::from_le_bytes(page[16..24].try_into().unwrap());let h=NativeHeader::parse(&page,bytes).unwrap();
    let raw=std::fs::read(p.join("directory.bin")).unwrap();let directory=h.bind(&raw).unwrap();
    let inline=directory.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap();assert_eq!(inline.len() as u64,directory.tensor_named(b"modelos.qwen3_5").unwrap().bytes);
    let mut owner=support::Owner::new();let weights=owner.map(0x100000000,h.weights().bytes);let rotary=owner.map(0x1000000000,h.rotary().bytes);
    let parts=[MappedPart{source:h.weights(),mapping:&weights},MappedPart{source:h.rotary(),mapping:&rotary}];
    let model=Model::bind_inline(NativeBinding::new(directory,&parts).unwrap()).unwrap();
    let kernels=directory.programs().filter(|p|!p.as_ref().unwrap().function_only).count() as u32;
    assert_eq!((model.facts().layers,model.schema().count().unwrap(),model.compiled().unwrap().count()),(64,2186,kernels));
    assert_eq!(model.embedding().unwrap().range().mapping().object(),weights.object());
    assert_eq!(model.head().unwrap().weight.view().shape[..2],[248320,2560]);
    println!("inline_schema_bytes={} model_layers=64 original_program_facts={kernels}; actual Mapping/EMULATED fences, no CPU weight alias/GPU upload",inline.len());
    drop(model);owner.retire(weights);owner.retire(rotary);
}

#[test]
#[ignore="set MODELOS_HYBRID_PREVIEW to the original prefill extension preview"]
fn original_prefill_ports_and_all_new_shapes_bind_in_the_same_model(){
    let(page,raw,_)=input();let h=NativeHeader::parse(&page,u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();let d=h.bind(&raw).unwrap();
    let mut owner=support::Owner::new();let weights=owner.map(0x100000000,h.weights().bytes);let rotary=owner.map(0x1000000000,h.rotary().bytes);
    let parts=[MappedPart{source:h.weights(),mapping:&weights},MappedPart{source:h.rotary(),mapping:&rotary}];let model=Model::bind_inline(NativeBinding::new(d,&parts).unwrap()).unwrap();
    let schema=model.schema();let table=model.compiled().unwrap();let(programs,p)=table.prefill(schema).unwrap();let(qkv,q)=table.prefill_qkv(schema).unwrap();
    assert_eq!((p.key_heads,p.value_heads,p.key_dim,p.value_dim,p.chunk,p.state_slots),(16,48,128,128,64,19));assert_eq!((q.key_heads,q.value_heads,q.dimension,q.token_tile),(16,48,128,16));
    for id in programs.into_iter().chain([qkv]){assert!(!d.program(id).unwrap().function_only);}
    for (rows,n,k) in [(128,16384,5120),(128,5120,6144),(2048,16384,5120),(2048,5120,6144),(2048,14336,5120)]{assert!(matches!(model.matrix(false,rows,n,k).unwrap().1,Template::Nvjet(_)));}
    assert!(matches!(model.matrix(false,128,14336,5120).unwrap().1,Template::Fp8(_)));
    for rows in [128,2048]{for (n,k)in [(34816,5120),(5120,17408)]{assert!(matches!(model.matrix(true,rows,n,k).unwrap().1,Template::Fp4(_)));}}
    for layer in 0..64{model.layer(layer).unwrap();}
    let coalesced=model.tensor(b"model.layers.4.linear_attn.out_proj.weight").unwrap();assert_eq!(coalesced.range().mapping().object(),rotary.object());
    println!("original_prefill_image views={} programs={} compiled={} templates={} GDNentries=9 materialization=1 new_matrix_shapes=10; SAMEModel/Mapping, EMULATED data/visibility, no GPU",schema.count().unwrap(),d.metadata().program_count,table.count(),schema.templates().unwrap());
    drop(model);owner.retire(weights);owner.retire(rotary);
}
