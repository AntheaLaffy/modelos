// SPDX-License-Identifier: MIT
//! Original dense recording and COPY relocation; device arithmetic is emulated.
extern crate std;
use super::*;
use self::std::{mem::MaybeUninit, vec, vec::Vec};
use modelos_core::{
    gpu::{self, entry::DriverWindows, launch::LocalStorage, program::{CopyOperands, CopySlot}},
    image::{MappedPart, NativeBinding, ProgramPayload, modules::Entry},
    memory::{state::transfer::MappedRange, Tier}, Work, Handle,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
#[path = "../../../../tests/support/preparation.rs"]
mod charged;
mod paths {
    extern crate std;
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
}
fn whole(map: &gpu::page_tables::Mapping) -> MappedRange<'_> { MappedRange::new(map,0,map.bytes()) }

#[test]
fn unequal_prefill_rows_rebind_retained_shapes_in_both_slots() {
    let path = paths::present(paths::native_image("0.6b"));
    let (header, directory, payload) = support::current(&path);
    let directory = header.bind(&directory).unwrap();
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000,header.weights().bytes);
    let rotary = owner.map(0x1000000000,header.rotary().bytes);
    let parts = [MappedPart { more:&[],source:header.weights(),mapping:&weights },
        MappedPart { more:&[],source:header.rotary(),mapping:&rotary }];
    let model = Model::new(NativeBinding::new(directory,&parts), ()).unwrap();
    let payload = ProgramPayload::new(header.programs(),&payload).unwrap();
    let sources: Vec<_> = directory.programs().map(core::result::Result::unwrap).filter(|p| !p.function_only).collect();
    let windows = DriverWindows { shared:0x5000000000,local:0x5800000000 };
    let mut code = Vec::new();
    let mut templates = Vec::new();
    let mut max_local = 16;
    let mut address = 0x2000000000;
    for source in &sources {
        let module = gpu::Cubin::parse(payload.module(*source).unwrap()).unwrap();
        let r = gpu::entry::requirements(module,core::str::from_utf8(source.entry).unwrap()).unwrap();
        max_local = max_local.max(r.local_bytes.div_ceil(16)*16);
        templates.push(vec![0;r.constant0_bytes]);
        let map = owner.map(address,module.image_bytes().unwrap() as u64);
        address += map.bytes().next_multiple_of(2<<20);
        code.push(map);
    }
    let frame = owner.map_in(Tier::Ram,0x4000000000,4<<20);
    let entries:Vec<_> = sources.iter().zip(&code).zip(&mut templates).map(|((&source,map),template)| unsafe {
        Entry::after_module_upload(source,payload,map,template,frame.virtual_address(),&windows).unwrap()
    }).collect();
    let registry = Registry { entries:&entries,functions:&[] };
    let local_map = owner.map(0x6000000000,LocalStorage::requirements(max_local,512).unwrap().1);
    let local = LocalStorage { address:local_map.virtual_address(),bytes:local_map.bytes(),bytes_per_thread:max_local,tpc_slots:512 };
    let workspace_layout = crate::qwen3::native::workspace::WorkspaceLayout::for_model(&model).unwrap();
    let workspace = owner.map(0x7000000000,workspace_layout.bytes);
    let metadata = owner.map_in(Tier::Ram,0x8000000000,4096);
    let facts = directory.metadata();
    let layers:Vec<_> = (0..facts.layers).map(|i| {
        let l=model.layer(i).unwrap();
        model::Layer { input_norm:l.input_norm.address,qkv_weight:l.qkv.address,q_norm:l.query_norm.address,
            k_norm:l.key_norm.address,k:0x9000000000+i as u64*0x20000,v:0x9000010000+i as u64*0x20000,
            output_weight:l.output.address,post_norm:l.output_norm.address,gate_up_weight:l.gate_up.address,down_weight:l.down.address }
    }).collect();
    let step_bytes = crate::activation::preparation::StepStorage::new::<()>(1).bytes;
    let layout = crate::qwen3::execution::activation::preparation_layout(
        model.native_staging_layout_for_bank(registry.largest_constant_bank().unwrap()).unwrap(),4096,3,
        (step_bytes+4*core::mem::size_of::<CopyOperands>()) as u64).unwrap();
    let map = owner.map_in(Tier::Ram,0xf100000000,charged::capacity(layout));
    let alignment = charged::alignment(layout);
    let mut cpu = vec![0;map.bytes() as usize+alignment];
    let base = (cpu.as_mut_ptr() as usize+alignment-1)&!(alignment-1);
    let (handoff,_,_,_) = unsafe { charged::handoff(layout,&map,&mut cpu) };
    let preparation = Preparation::<Geometry>::new(map.object(),handoff).unwrap();
    let mut programs = Vec::new();
    let mut original = None;
    let mut last_program = 0;
    let retained = [([2,4,2],0),([4,8,4],1),([4,3,1],0),([8,6,2],0),([2,4,2],1)]
        .into_iter().map(|(rows,slot)| (rows,slot,true));
    // Fill the original charged arena with distinct shapes, then return to an
    // evicted shape and replay it in the other binding slot.
    let pressure = (3..=18).map(|rows| ([1,1,rows-2],0,false));
    for (counts,requested_slot,reuse) in retained.chain(pressure)
        .chain([([2,4,2],0,false),([4,3,1],1,true)]) {
        if !reuse { programs.clear(); }
        let held = (requested_slot==1).then(|| preparation.slots().reserve().unwrap());
        let slot=preparation.slots().reserve().unwrap();
        assert_eq!(slot.index(),requested_slot);
        let areas=slot.storage();
        let work:Vec<_> = counts.iter().enumerate().map(|(i,&count)| Work { handle:Handle { slot:i as u32 },request:i as u32+1,position:0,count,token:7 }).collect();
        let mut last=[0;3];
        let mut forward=workspace_layout.forward(&model,&layers,&work,workspace.virtual_address(),areas.readback.address(),0,0,64,11,1,&mut last).unwrap();
        for address in [&mut forward.config.ids,&mut forward.config.positions,&mut forward.config.slots,&mut forward.config.lengths,
            &mut forward.config.indptr,&mut forward.config.indices,&mut forward.config.qo,&mut forward.config.counter_zero] { *address=metadata.virtual_address(); }
        let upload=InputUpload { source:areas.rows,destination:whole(&metadata),bytes:512 };
        let mut ports=[MaybeUninit::<CopySlot>::uninit();4];
        // The owner prepares the predecessor's selected template before the
        // next shape is sealed, including a cache hit on an older geometry.
        unsafe { preparation.prepare_program_step(&slot, windows, local) }.unwrap();
        let program=unsafe { preparation.record_dense(&model,&forward,&last,registry,&slot,&upload,windows,local,true,&mut ports) }.unwrap();
        let mut copies=[CopyOperands { source:upload.source.address(),destination:upload.destination.address(),bytes:512 };4];
        let width=u64::from(facts.hidden)*2;
        for i in 0..3 { copies[i+1]=CopyOperands { source:forward.hidden+u64::from(last[i])*width,destination:forward.selected+i as u64*width,bytes:width as u32 }; }
        let bound=unsafe {
            let (storage, _) = preparation.slot_recording_storage(&slot,windows,local).unwrap();
            modelos_core::model::program::bind(program,slot,storage,(&copies, &[]),&[])
        }.unwrap();
        original.get_or_insert(bound.key().program);
        last_program = bound.key().program;
        let shape = forward.config.rows;
        if let Some((_, program)) = programs.iter().find(|(rows, _)| *rows == shape) {
            assert_eq!(*program,bound.key().program,"shape {shape} was re-recorded");
        } else {
            programs.push((shape,bound.key().program));
        }
        let words=unsafe { core::slice::from_raw_parts((base+(areas.push.address()-map.virtual_address()) as usize) as *const u32,areas.push.bytes() as usize/4) };
        for copy in copies {
            let expected=[(copy.source>>32) as u32,copy.source as u32,(copy.destination>>32) as u32,copy.destination as u32,copy.bytes];
            assert!(words.windows(6).any(|words| words[..4]==expected[..4] && words[5]==copy.bytes),"slot {requested_slot}, row COPY {copy:?}");
        }
        drop(bound);
        drop(held);
    }
    assert_ne!(original.unwrap(),last_program,"arena pressure must reclaim old shapes");
}
