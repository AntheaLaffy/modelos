// SPDX-License-Identifier: MIT
//! Real Memory reservations/Versions and MMU mappings; hardware is emulated.
use modelos_core::{image::NativeHeader,memory::state::transfer::{MappedRange,CopyPlan,Direction},memory::{state::kv::KvPool,Tier},resources::Handle};
use modelos_models::{qwen3::native::metadata::KvAssignment,qwen3_5::{image::Schema,state::Layout}};
#[path="support/gpu_program.rs"] mod support;
fn input()->(Vec<u8>,Vec<u8>,Vec<u8>) {
    let p=std::path::PathBuf::from(std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("original source Image preview"));
    (std::fs::read(p.join("header.bin")).unwrap(),std::fs::read(p.join("directory.bin")).unwrap(),std::fs::read(p.join("schema.bin")).unwrap())
}
#[test]
#[ignore="set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn sixteen_contexts_and_fixed_gdn_prefix_use_all_original_layer_kinds() {
    let (p,d,s)=input();let bytes=u64::from_le_bytes(p[16..24].try_into().unwrap());let h=NativeHeader::parse(&p,bytes).unwrap();
    let schema=Schema::parse(&s,h.bind(&d).unwrap()).unwrap();let full=Layout::for_image(&schema).unwrap();
    assert_eq!(full.layer_counts(),[48,16]);assert_eq!(full.state_slots(),19);assert_eq!(full.kv_tokens(),16*8192);
    assert_eq!(full.cell_bytes(),[61440,3145728]);assert_eq!(full.gdn_prefix_bytes(),2924937216);
    assert_eq!(full.kv_row_bytes(),1024);assert_eq!(full.kv_plane_bytes(),131073*1024);assert_eq!(full.bytes(),7219937280);
    let small=Layout::for_tokens(&schema,16).unwrap();let grown=Layout::for_tokens(&schema,32).unwrap();
    assert_eq!(small.gdn_prefix_bytes(),grown.gdn_prefix_bytes());
    let mut owner=support::Owner::new();let map=owner.map(0x400000000,grown.bytes());let range=MappedRange::new(&map,0,grown.bytes()).unwrap();
    for layer in [0,1,62] {let a=small.gdn(&schema,layer,range).unwrap();let b=grown.gdn(&schema,layer,range).unwrap();assert_eq!((a.0.address(),a.1.address()),(b.0.address(),b.1.address()));}
    assert!(grown.kv(&schema,0,range).is_err());assert!(grown.gdn(&schema,3,range).is_err());
    let (key,value)=grown.kv(&schema,3,range).unwrap();assert_eq!(key.address(),range.address()+grown.gdn_prefix_bytes());assert_eq!(value.address()-key.address(),grown.kv_plane_bytes());
    assert!(Layout::for_tokens(&schema,schema.facts().kv_slots).is_err());
}
#[test]
#[ignore="set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn checkpoint_uses_only_the_same_memory_committed_prefix_and_row_cell() {
    let (p,d,s)=input();let bytes=u64::from_le_bytes(p[16..24].try_into().unwrap());let h=NativeHeader::parse(&p,bytes).unwrap();
    let schema=Schema::parse(&s,h.bind(&d).unwrap()).unwrap();let layout=Layout::for_tokens(&schema,16).unwrap();
    let mut owner=support::Owner::new();let mut pool=KvPool::<4>::allocate(&mut owner.memory,Tier::Vram,layout.bytes(),4096,16,16).unwrap();
    let map=owner.map_object(pool.object(),0x400000000);let r=pool.reserve(&mut owner.memory,Handle{slot:0,generation:1},7,3,1).unwrap();
    // EMULATED initialization/data fences only; no hardware readiness claim.
    unsafe {r.initialize_after_fence()}.unwrap();r.begin_write(9,0,3).unwrap();unsafe {r.commit_after_fence(9,&[10,11,12],3)}.unwrap();
    let mut slots=vec![0;r.capacity() as usize];r.write_slots(&mut slots).unwrap();let assignment=KvAssignment::from_memory(&r,&slots,&map).unwrap();
    let empty=modelos_core::memory::Region {address:99,..Default::default()};let mut regions=vec![empty;128];
    let (count,payload)=layout.checkpoint_regions(&schema,1,&assignment,&mut regions).unwrap();
    assert_eq!((count,payload),(128,154042368));let [conv,ssm]=layout.cell_bytes();
    assert_eq!(regions[0].address,map.virtual_address()+conv);assert_eq!(regions[0].bytes,conv);assert_eq!(regions[1].bytes,ssm);
    let mut offset=0;for region in &regions {assert_eq!(region.offset,offset);offset+=region.bytes;if region.role>=2 {assert_eq!(region.bytes,3*1024);}}assert_eq!(offset,payload);
    let snapshot=owner.map(0x800000000,payload);let signal=owner.map(0x900000000,4096);let live=[&map];
    let copy=CopyPlan::new(&regions,&live,MappedRange::new(&snapshot,0,payload).unwrap(),Direction::Save).unwrap();
    assert_eq!(copy.payload_bytes(),payload);assert_eq!(copy.transfer_bytes(),payload);
    let mut copies:Vec<_>=(0..copy.copy_count()).map(|_|modelos_core::gpu::dma::DmaCopy {source:0,destination:0,release:0,bytes:0,value:0}).collect();let mut commands=vec![0;copy.word_count()];
    let encoded=copy.encode(&mut copies,&mut commands,MappedRange::new(&signal,0,4).unwrap(),42).unwrap();assert_eq!(encoded.payload_bytes,payload);
    let mut short=vec![empty;127];assert!(layout.checkpoint_regions(&schema,1,&assignment,&mut short).is_err());assert!(short.iter().all(|r|r.address==99));
    r.begin_write(10,3,1).unwrap();let mut unchanged=vec![empty;128];assert!(layout.checkpoint_regions(&schema,1,&assignment,&mut unchanged).is_err());assert!(unchanged.iter().all(|r|r.address==99));
    unsafe {r.commit_after_fence(10,&[13],0)}.unwrap();assert_eq!(r.version().position,3);
}

#[test]
#[ignore="set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn gdn_initialization_coalesces_only_fresh_rows_and_doubles_known_zero_prefixes() {
    use modelos_models::qwen3_5::{commands::Command,image::Layer};
    let (p,d,s)=input();let bytes=u64::from_le_bytes(p[16..24].try_into().unwrap());let h=NativeHeader::parse(&p,bytes).unwrap();
    let schema=Schema::parse(&s,h.bind(&d).unwrap()).unwrap();let layout=Layout::for_tokens(&schema,64).unwrap();
    let mut owner=support::Owner::new();let state=owner.map(0x400000000,layout.bytes());let zero=owner.map(0x800000000,4096);
    let state=MappedRange::new(&state,0,layout.bytes()).unwrap();let zeros=MappedRange::new(&zero,0,4096).unwrap();
    for rows in [vec![0],(0..16).collect(),vec![0,2,3,18]] {
        let mut expected=Vec::new();
        for layer in 0..schema.layers().unwrap() {if schema.layer(layer).unwrap()==Layer::GatedDelta {
            let (conv,recurrent)=layout.gdn(&schema,layer,state).unwrap();for (bank,cell) in [(conv,layout.cell_bytes()[0]),(recurrent,layout.cell_bytes()[1])] {
                for &row in &rows {expected.push((bank.address()+row as u64*cell,bank.address()+(row as u64+1)*cell));}
            }
        }}
        expected.sort();let mut merged:Vec<(u64,u64)>=Vec::new();for (a,b) in expected {if let Some(last)=merged.last_mut() {if last.1==a {last.1=b;continue;}}merged.push((a,b));}
        let mut known=vec![(zeros.address(),zeros.address()+zeros.bytes())];let mut bytes=0;let mut copies=0;
        layout.initialize_rows(&schema,&rows,state,zeros,|command|{
            let Command::Copy{source,destination,bytes:n}=command else {panic!("Only existing CE copies initialize state")};
            assert!(known.iter().any(|&(a,b)|a<=source && source+n as u64<=b),"Every source is already initialized zero");
            assert!(merged.iter().any(|&(a,b)|a<=destination && destination+n as u64<=b),"No other GDN row or FP8 KV plane is written");
            assert!(source+n as u64<=destination || destination+n as u64<=source);
            bytes+=n as u64;copies+=1;known.push((destination,destination+n as u64));known.sort();
            let mut union:Vec<(u64,u64)>=Vec::new();for (a,b) in known.drain(..) {if let Some(last)=union.last_mut() {if a<=last.1 {last.1=last.1.max(b);continue;}}union.push((a,b));}known=union;Ok(())
        }).unwrap();
        assert_eq!(bytes,rows.len() as u64*48*(61440+3145728));
        for &(a,b) in &merged {assert!(known.iter().any(|&(x,y)|x<=a && b<=y));}
        println!("fresh_gdn_rows={} zero_bytes={bytes} ordered_copies={copies}; source coverage only, EMULATED data/no DMA",rows.len());
    }
    let mut calls=0;assert!(layout.initialize_rows(&schema,&[0,0],state,zeros,|_|{calls+=1;Ok(())}).is_err());assert_eq!(calls,0);
    assert!(layout.initialize_rows(&schema,&[19],state,zeros,|_|{calls+=1;Ok(())}).is_err());assert_eq!(calls,0);
}
