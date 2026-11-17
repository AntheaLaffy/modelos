// SPDX-License-Identifier: MIT
//! Full original-entry recipe with real MMU Object owners, emulated data.
use modelos_core::{image::{NativeHeader,NativeBinding,MappedPart},gpu::checkpoint::MappedRange};
use modelos_models::qwen3_5::{Model,Op,workspace::{Layout,Buffer as B},layers::Scratch,state,forward::{Wave,Inputs,Tables},plan,sampling,commands::Command};
use std::collections::BTreeMap;
#[path="support/gpu_program.rs"] mod support;
fn input()->(Vec<u8>,Vec<u8>,Vec<u8>) {
    let p=std::path::PathBuf::from(std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("original Image metadata"));
    (std::fs::read(p.join("header.bin")).unwrap(),std::fs::read(p.join("directory.bin")).unwrap(),std::fs::read(p.join("schema.bin")).unwrap())
}
fn build_all() {
    let (p,d,s)=input();let bytes=u64::from_le_bytes(p[16..24].try_into().unwrap());let h=NativeHeader::parse(&p,bytes).unwrap();let directory=h.bind(&d).unwrap();
    let mut owner=support::Owner::new();let weights=owner.map(0x100000000,h.weights().bytes);let rotary=owner.map(0x1000000000,h.rotary().bytes);
    let parts=[MappedPart{source:h.weights(),mapping:&weights},MappedPart{source:h.rotary(),mapping:&rotary}];
    let model=Model::bind(NativeBinding::new(directory,&parts).unwrap(),&s).unwrap();let state_layout=state::Layout::for_tokens(model.schema(),64).unwrap();
    let state=owner.map(0x2000000000,state_layout.bytes());let metadata=owner.map(0x3000000000,65536);
    let at=|offset,bytes|MappedRange::new(&metadata,offset,bytes).unwrap();
    for rows in [1,16] {
        let layout=Layout::for_rows(model.schema(),rows).unwrap();let workspace=owner.map(0x4000000000,layout.bytes());
        let scratch_range=MappedRange::new(&workspace,0,layout.bytes()).unwrap();let scratch=Scratch::bind(&model,rows,scratch_range).unwrap();
        let pages:Vec<Vec<u32>>=(0..rows).map(|r|vec![r*3+1,r*3+2,r*3+3]).collect();
        let sequences:Vec<_>=pages.iter().map(|p|plan::Sequence{queries:1,pages:p,last_page:1}).collect();
        let mut q=vec![0;rows as usize+1];let mut kv=q.clone();let mut output=q.clone();let mut merge=q.clone();
        let mut indices=vec![0;rows as usize*3];let mut last=vec![0;rows as usize];
        let mut requests=vec![0;rows as usize*2];let mut qt=requests.clone();let mut kt=requests.clone();let mut valid=vec![0;requests.len()];let mut chunk=0;let mut total=0;
        let summary=plan::Configuration{query_heads:24,kv_heads:4,query_tile:16,page_size:1,cache_pages:65,kv_chunk:Some(2)}.stage(&sequences,plan::Tables{
            query_indptr:&mut q,kv_indptr:&mut kv,indices:&mut indices,last_page:&mut last,requests:&mut requests,query_tiles:&mut qt,kv_tiles:&mut kt,
            output_indptr:&mut output,merge_indptr:&mut merge,valid:&mut valid,chunk_size:&mut chunk,total_rows:&mut total}).unwrap();
        // Vecs represent staged source values only; no alias/data upload or
        // hardware completion is implied by these MMU-mapped addresses.
        let tables=Tables{query_indptr:at(2048,256),kv_indptr:at(2304,256),indices:at(2560,256),last_page:at(2816,256),requests:at(3072,256),query_tiles:at(3328,256),
            kv_tiles:at(3584,256),merge_indptr:at(3840,256),output_indptr:at(4096,256),valid:at(4352,256),chunk_size:at(4608,4),total_rows:at(4864,4)};
        let inputs=Inputs{ids:at(0,rows as u64*8),positions:at(256,rows as u64*24),gdn_indices:at(768,rows as u64*4),store_indices:at(1024,rows as u64*8),expert_mask:at(1280,4),tables,summary};
        let device=sampling::Device{compute_units:170,max_threads_per_sm:1536};
        let wave=Wave{model:&model,scratch,state_layout,state:MappedRange::new(&state,0,state_layout.bytes()).unwrap(),inputs,device};
        let mut counts:BTreeMap<String,usize>=BTreeMap::new();let mut copies=Vec::new();let mut last_copy=false;let mut kernels=0;
        wave.build(|command|{match command {
            Command::Copy{source,destination,bytes}=>{copies.push((source,destination,bytes));last_copy=true;},
            Command::Kernel(k)=>{
                kernels+=1;*counts.entry(format!("{:?}",k.op)).or_default()+=1;
                assert!(!directory.program(k.program).unwrap().function_only);
                if matches!(k.op,Op::Fp8Gemm|Op::ArgMax) {assert!(last_copy,"Workspace reset precedes the original dependent entry");}
                if k.op==Op::ArgMax {assert_eq!(k.parameters.len(),1064);assert_eq!(u64::from_le_bytes(k.parameters[1008..1016].try_into().unwrap()),wave.scratch.get(B::Tokens).unwrap().address());}
                last_copy=false;
            },
        }Ok(())}).unwrap();
        let mut source:BTreeMap<String,usize>=include_str!("fixtures/qwen35-wave-classes.txt").lines().filter(|l|!l.starts_with('#')).map(|line|{let (name,count)=line.split_once(' ').unwrap();(name.to_string(),count.parse().unwrap())}).collect();
        // Native Memory has no separate SGLang prefix-cache row. Its actual
        // sampler is scheduled in this recipe instead of outside the graph.
        assert_eq!(source.remove("ReferenceCacheTrack"),Some(1));source.insert("ArgMax".into(),1);
        if rows==16 {let fp8=source.remove("Fp8Gemv").unwrap();source.insert("Fp8Gemm".into(),fp8);let gate=source.remove("GateVector").unwrap();source.insert("GateMatrix".into(),gate);source.insert("GateReduction".into(),gate);}
        assert_eq!(counts,source);assert_eq!(copies.len(),if rows==1 {1}else {129});
        let zeros=wave.scratch.get(B::Zeros).unwrap();let semaphores=wave.scratch.get(B::Semaphores).unwrap();
        assert_eq!(*copies.last().unwrap(),(zeros.address(),semaphores.address(),rows*4));
        assert!(sampling::build(rows,248320,device,wave.scratch.get(B::LogitsFloat).unwrap(),at(8192,16),semaphores,wave.scratch.get(B::Tokens).unwrap(),zeros).is_err());
        let mut emitted=0;let short=Wave{state:MappedRange::new(&state,0,4096).unwrap(),..wave};
        assert!(short.build(|_|{emitted+=1;Ok(())}).is_err());assert_eq!(emitted,0);
        println!("rows={rows} kernels={kernels} ordered_copies={} workspace_bytes={} source_class_differences=0; pure recipe, EMULATED MMU/data, no GPU",copies.len(),layout.bytes());
        drop(short);owner.retire(workspace);
    }
    assert!(Layout::for_rows(model.schema(),2).is_err());drop(model);owner.retire(state);owner.retire(metadata);owner.retire(weights);owner.retire(rotary);
}
#[test]
#[ignore="set MODELOS_HYBRID_PREVIEW to the actual published v2 metadata"]
fn original_b1_and_b16_whole_model_waves_preserve_source_classes_and_dependencies() {
    std::thread::Builder::new().stack_size(16<<20).spawn(build_all).unwrap().join().unwrap();
}
