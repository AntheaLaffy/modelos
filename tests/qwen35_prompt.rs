// SPDX-License-Identifier: MIT
//! Model-owned prompt tables/scratch/recipe, real metadata but no GPU math.
use modelos_core::{gpu::{checkpoint::MappedRange,Error},image::{NativeHeader,NativeBinding,MappedPart}};
use modelos_models::qwen3_5::{Model,Op,binding::Mixing,workspace::{Layout,Buffer as B,prompt_rows},layers::Scratch,prompt,prompt_tables::{Plan,Request,Tables},commands::Command,state};
#[path="support/gpu_program.rs"]mod support;
#[path="support/model_modules.rs"]mod model_modules;
#[test]
fn ragged_chunk_tables_follow_each_live_sequence_and_refuse_before_writes(){
    let req=[Request{slot:2,tokens:65,has_initial:true},Request{slot:15,tokens:1,has_initial:false},Request{slot:3,tokens:127,has_initial:true}];
    let plan=Plan::new(&req,64,19,2048).unwrap();let shape=plan.shape();assert_eq!((shape.tokens,shape.sequences,shape.chunks,shape.maximum),(193,3,5,127));
    let(mut indices,mut initial,mut indptr,mut chunks,mut offsets)=([0;3],[0;3],[0;4],[0;10],[0;4]);
    plan.write(Tables{indices:&mut indices,has_initial:&mut initial,indptr:&mut indptr,chunk_indices:&mut chunks,chunk_offsets:&mut offsets}).unwrap();
    assert_eq!(indices,[2,15,3]);assert_eq!(initial,[1,0,1]);assert_eq!(indptr,[0,65,66,193]);assert_eq!(offsets,[0,2,3,5]);assert_eq!(chunks,[0,0,0,1,1,0,2,0,2,1]);
    assert_eq!([plan.last_row(0).unwrap(),plan.last_row(1).unwrap(),plan.last_row(2).unwrap()],[64,65,192]);assert_eq!(plan.last_row(3),Err(Error::Bounds));
    let before=(indices,initial,indptr,chunks,offsets);
    assert_eq!(plan.write(Tables{indices:&mut indices,has_initial:&mut initial,indptr:&mut indptr,chunk_indices:&mut chunks[..9],chunk_offsets:&mut offsets}).err(),Some(Error::Bounds));assert_eq!((indices,initial,indptr,chunks,offsets),before);
    assert_eq!(Plan::new(&[req[0],req[0]],64,19,2048).err().unwrap(),Error::Invalid);
    assert_eq!(Plan::new(&req,64,19,192).err().unwrap(),Error::Bounds);
    assert_eq!((prompt_rows(125).unwrap(),prompt_rows(193).unwrap()),(128,2048));
}
fn exercise(record:bool){
    let root=std::path::PathBuf::from(std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("published hybrid directory"));let page=std::fs::read(root.join("header.bin")).unwrap();let bytes=u64::from_le_bytes(page[16..24].try_into().unwrap());let h=NativeHeader::parse(&page,bytes).unwrap();let directory_raw=std::fs::read(root.join("directory.bin")).unwrap();let directory=h.bind(&directory_raw).unwrap();
    let mut owner=support::Owner::new();let weights=owner.map(0x100000000,h.weights().bytes);let rotary=owner.map(0x1000000000,h.rotary().bytes);
    let parts=[MappedPart{source:h.weights(),mapping:&weights},MappedPart{source:h.rotary(),mapping:&rotary}];let model=Model::bind_inline(NativeBinding::new(directory,&parts).unwrap()).unwrap();let layer=model.layer(0).unwrap();let Mixing::GatedDelta(w)=&layer.mixing else{unreachable!()};
    let state_layout=state::Layout::for_tokens(model.schema(),64).unwrap();let state=owner.map(0x2000000000,state_layout.bytes());let metadata=owner.map(0x3000000000,4096);let at=|offset,bytes|MappedRange::new(&metadata,offset,bytes).unwrap();
    // One owner reserves its maximum arena once. Replacing a smaller mapping
    // at this VA would leave its retired small-directory tail in the fixture.
    let maximum=Layout::for_prompt(model.schema(),2048,16,47).unwrap();let workspace=owner.map(0x4000000000,maximum.bytes());
    let mut code=Vec::new();let mut slots=Vec::new();let mut banks=Vec::new();let sources:Vec<_>=if record{model.programs().map(Result::unwrap).collect()}else{Vec::new()};
    let payload=if record{support::current(&std::env::var("MODELOS_QWEN35_IMAGE").unwrap()).2}else{Vec::new()};let programs=modelos_core::image::Programs::Native(directory);let mut va=0x8000000000;
    for(i,source)in sources.iter().enumerate(){
        let p=modelos_core::image::ProgramPayload::new(h.programs(),&payload).unwrap();let c=modelos_core::gpu::Cubin::parse(p.module(*source).unwrap()).unwrap();let bank=if source.function_only{0}else{modelos_core::gpu::entry::requirements(c,std::str::from_utf8(source.entry).unwrap()).unwrap().constant0_bytes};banks.push(vec![0;bank]);
        let first=modelos_core::image::modules::upload::owner(&programs,i).unwrap();if first==i{let m=owner.map(va,c.image_bytes().unwrap() as u64);va+=(m.bytes()+(2<<20)-1)&!((2<<20)-1);slots.push(code.len());code.push(m);}else{slots.push(slots[first]);}
    }
    let refs:Vec<_>=slots.iter().map(|&i|&code[i]).collect();let uploaded=if record{Some(model_modules::upload(&mut owner,modelos_core::image::modules::upload::Modules::new(programs,modelos_core::image::ProgramPayload::new(h.programs(),&payload).unwrap(),&refs).unwrap()))}else{None};
    let templates=if record{Some(owner.map(0x6500000000,1<<20))}else{None};let windows=modelos_core::gpu::entry::DriverWindows{shared:0x5000000000,local:0x5800000000};
    let entries:Vec<_>=sources.iter().zip(banks.iter_mut()).enumerate().filter(|(_, (s,_))|!s.function_only).map(|(i,(_,b))|uploaded.as_ref().unwrap().entry(i,b,templates.as_ref().unwrap().virtual_address(),&windows).unwrap()).collect();
    let functions:Vec<_>=sources.iter().enumerate().filter(|(_,s)|s.function_only).map(|(i,_)|uploaded.as_ref().unwrap().function(i).unwrap()).collect();let registry=modelos_core::image::modules::Registry{entries:&entries,functions:&functions};
    let local_map=if record{Some(owner.map(0x6000000000,modelos_core::gpu::launch::LocalStorage::requirements(16,512).unwrap().1))}else{None};let local=modelos_core::gpu::launch::LocalStorage{address:local_map.as_ref().map_or(0,|m|m.virtual_address()),bytes:local_map.as_ref().map_or(0,|m|m.bytes()),bytes_per_thread:16,tpc_slots:512};
    for (tokens,requests)in [(125,1),(2048,16)]{
        let req:Vec<_>=(0..requests).map(|slot|Request{slot,tokens:if requests==1{tokens}else{tokens/requests},has_initial:requests!=1}).collect();let plan=Plan::new(&req,64,19,model.facts().rows).unwrap();let shape=plan.shape();
        let(mut ids,mut initial,mut indptr,mut chunk_indices,mut offsets)=(vec![0;requests as usize],vec![0;requests as usize],vec![0;requests as usize+1],vec![0;shape.chunks as usize*2],vec![0;requests as usize+1]);
        plan.write(Tables{indices:&mut ids,has_initial:&mut initial,indptr:&mut indptr,chunk_indices:&mut chunk_indices,chunk_offsets:&mut offsets}).unwrap();
        let rows=prompt_rows(tokens).unwrap();let layout=Layout::for_prompt(model.schema(),rows,requests,shape.chunks).unwrap();let scratch=Scratch::bind_prompt(&model,rows,requests,shape.chunks,MappedRange::new(&workspace,0,layout.bytes()).unwrap()).unwrap();
        let head=scratch.sample().unwrap();assert_eq!(head.rows(),if requests==1{1}else{16});assert_eq!(head.get(B::Hidden).unwrap().address(),scratch.get(B::HeadHidden).unwrap().address());assert_eq!(head.get(B::Logits).unwrap().bytes(),head.rows() as u64*model.facts().vocab as u64*2);
        assert_eq!(scratch.get(B::PromptG).unwrap().bytes(),rows as u64*48*4);assert_eq!(scratch.get(B::PromptH).unwrap().bytes(),shape.chunks as u64*48*128*128*2);
        let tables=prompt::Tables{indices:at(0,requests as u64*4),has_initial:at(64,requests as u64),indptr:at(128,(requests as u64+1)*4),chunk_indices:at(256,shape.chunks as u64*8),chunk_offsets:at(1024,(requests as u64+1)*8)};
        let (conv,recurrent)=state_layout.gdn(model.schema(),0,MappedRange::new(&state,0,state_layout.bytes()).unwrap()).unwrap();let recipe=prompt::Gdn{model:&model,scratch:&scratch,weights:w,state:[conv,recurrent],tables,shape};
        let staging=modelos_core::gpu::program::StagingLayout::for_launches(3200,32,32,16).unwrap();let descriptors=if record{Some(owner.map(0x7000000000,staging.descriptors as u64))}else{None};let mut stage=vec![0;if record{staging.descriptors}else{0}];let mut push=vec![0;if record{staging.push_words}else{0}];
        let mut sequence=descriptors.as_ref().map(|m|modelos_core::gpu::program::Sequence::new(&mut stage,m.virtual_address(),&mut push,&windows,&local,at(2048,4).address(),91,true).unwrap());let(mut ops,mut copies)=(Vec::new(),0);
        recipe.build(&mut |command|{
            if let Some(s)=sequence.as_mut(){command.record(directory,registry,s)?;}
            match command{Command::Kernel(k)=>{
                if k.op==Op::PrefillGating{assert_eq!(u64::from_le_bytes(k.parameters[24..32].try_into().unwrap()),scratch.get(B::GateBa).unwrap().address()+96);assert_eq!(u64::from_le_bytes(k.parameters[32..40].try_into().unwrap()),scratch.get(B::GateBa).unwrap().address());}
                if k.op==Op::PrefillNorm{assert_eq!(u64::from_le_bytes(k.parameters[24..32].try_into().unwrap()),scratch.get(B::Packed).unwrap().address()+20480);}
                ops.push(k.op);
            },Command::Copy{..}=>copies+=1}Ok(())
        }).unwrap();
        assert_eq!(ops,[Op::Fp8Quant,Op::Fp8Nvjet,Op::GateMatrix,Op::GateReduction,Op::PrefillConvolution,Op::PrefillQkv,Op::PrefillL2,Op::PrefillL2,Op::PrefillGating,Op::PrefillCumsum,Op::PrefillKkt,Op::PrefillRecompute,Op::PrefillState,Op::PrefillOutput,Op::PrefillNorm,Op::Fp8Quant,Op::Fp8Nvjet]);assert_eq!(copies,if tokens==125{5}else{0});
        if let Some(s)=sequence{let r=s.finish().unwrap();assert_eq!((r.kernels,r.copies),(17,copies));println!("tokens={tokens} requests={requests} original_GDN_parallel_common_sequence_bytes={} push_words={} roots={}; EMULATED upload/data/MMU/fences",r.bytes,r.words,r.roots);}
        let mut gathered=Vec::new();prompt::gather_head(&model,&scratch,&plan,&mut |c|{if let Command::Copy{source,destination,bytes}=c{gathered.push((source,destination,bytes));}else{panic!("head gather emits only original CE copies");}Ok(())}).unwrap();
        assert_eq!(gathered.len(),requests as usize);
        for (i,&(source,destination,bytes))in gathered.iter().enumerate(){assert_eq!((source,destination,bytes),(scratch.get(B::Hidden).unwrap().address()+plan.last_row(i as u32).unwrap() as u64*10240,head.get(B::Hidden).unwrap().address()+i as u64*10240,10240));}
        println!("parallel_GDN tokens={tokens} physical_rows={rows} live_requests={requests} chunks={} kernels=17 padding_copies={copies} scratch_bytes={} head_rows={}; same Model/Mapping, no GPU math",shape.chunks,layout.bytes(),head.rows());
        drop(recipe);drop(head);drop(scratch);if let Some(m)=descriptors{owner.retire(m);}
    }
    // Ragged live rows gather actual sequence tails and clear the thirteen
    // unused head lanes. No dummy Request or token-row logits allocation.
    let req=[Request{slot:2,tokens:65,has_initial:true},Request{slot:15,tokens:1,has_initial:false},Request{slot:3,tokens:127,has_initial:true}];
    let plan=Plan::new(&req,64,19,2048).unwrap();let scratch=Scratch::bind_prompt(&model,2048,3,5,MappedRange::new(&workspace,0,maximum.bytes()).unwrap()).unwrap();let head=scratch.sample().unwrap();assert_eq!(head.rows(),16);
    let mut copies=Vec::new();prompt::gather_head(&model,&scratch,&plan,&mut |c|{let Command::Copy{source,destination,bytes}=c else{unreachable!()};copies.push((source,destination,bytes));Ok(())}).unwrap();
    for (i,last)in [64u64,65,192].into_iter().enumerate(){assert_eq!(copies[i],(scratch.get(B::Hidden).unwrap().address()+last*10240,head.get(B::Hidden).unwrap().address()+i as u64*10240,10240));}
    let target=head.get(B::Hidden).unwrap().address()+3*10240;let zeros=scratch.get(B::Zeros).unwrap().address();let mut cleared=0u64;
    for &(source,destination,bytes)in &copies[3..]{assert_eq!(destination,target+cleared);assert_eq!(source,if cleared==0{zeros}else{target});assert!(bytes as u64<=if cleared==0{4096}else{cleared});cleared+=bytes as u64;}
    assert_eq!(cleared,13*10240);assert_eq!(head.get(B::Logits).unwrap().bytes(),16*model.facts().vocab as u64*2);
    println!("ragged_head rows=3/16 tails=64,65,192 cleared_bytes={cleared}; maximum_prompt_arena_bytes={}",maximum.bytes());
    drop(head);drop(scratch);drop(entries);drop(functions);drop(uploaded);drop(refs);if let Some(m)=local_map{owner.retire(m);}if let Some(m)=templates{owner.retire(m);}for m in code{owner.retire(m);}drop(model);owner.retire(workspace);owner.retire(metadata);owner.retire(state);owner.retire(weights);owner.retire(rotary);
}
#[test]
#[ignore="published original Image metadata; data/MMU visibility EMULATED"]
fn original_parallel_gdn_recipe_composes_both_prompt_shapes(){std::thread::Builder::new().stack_size(16<<20).spawn(||exercise(false)).unwrap().join().unwrap();}
#[test]
#[ignore="actual original Image/modules, EMULATED upload/data/MMU/fences"]
fn original_parallel_gdn_recipe_encodes_through_the_common_sequence(){std::thread::Builder::new().stack_size(16<<20).spawn(||exercise(true)).unwrap().join().unwrap();}
