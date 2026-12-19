// SPDX-License-Identifier: MIT
//! Original dense recording and COPY relocation; device arithmetic is emulated.
extern crate std;
use super::*;
use self::std::{vec, vec::Vec};
use modelos_core::{
    gpu::{self, entry::DriverWindows, launch::LocalStorage, program::{CopyOperands, CopySlot}},
    image::{MappedPart, NativeBinding, ProgramPayload, modules::Entry},
    memory::Tier, Work, Handle,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
#[path = "../../../../tests/support/preparation.rs"]
mod charged;
mod paths {
    extern crate std;
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
}

#[test]
fn unequal_prefill_rows_rebind_retained_shapes_in_both_slots() {
    for image in [paths::native_image("0.6b"), paths::native_image("8b"), paths::root("local_nvme").join("assets/qwen3guard-gen-0.6b-native-image-recipe-r3/image.bin"), paths::root("local_nvme").join("assets/qwen3guard-gen-8b-native-image-recipe-r3/image.bin")] {
    let _ram = modelos_core::platform::objects::HostPool::new(32 << 20);
    let path = paths::present(image);
    let (bytes, ranges, directory, payload) = support::current(&path);
    let directory = modelos_core::image::NativeDirectory::embedded(&directory, bytes).unwrap();
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000,ranges[0].bytes);
    let rotary = owner.map(0x1000000000,ranges[1].bytes);
    let parts = [MappedPart { more:&[],source:ranges[0],mapping:&weights },
        MappedPart { more:&[],source:ranges[1],mapping:&rotary }];
    let model = Model::bind_dense(NativeBinding::new(directory,&parts)).unwrap();
    let payload = ProgramPayload::new(ranges[2],&payload);
    let sources: Vec<_> = directory.programs().filter(|p| !p.function_only).collect();
    let windows = DriverWindows { shared:0x5000000000,local:0x5800000000 };
    let (mut code, mut templates) = (Vec::new(), Vec::new());
    let mut max_local = 16;
    let mut address = 0x2000000000;
    for source in &sources {
        let module = gpu::Cubin::parse(payload.module(*source)).unwrap();
        let r = gpu::entry::requirements(module, module.kernel(core::str::from_utf8(source.entry).unwrap()).unwrap(), module.image_bytes().unwrap()).unwrap();
        max_local = max_local.max(r.local_bytes.div_ceil(16)*16);
        templates.push(vec![0;r.constant0_bytes]);
        let map = owner.map(address,module.image_bytes().unwrap() as u64);
        address += map.bytes().next_multiple_of(2<<20);
        code.push(map);
    }
    let frame = owner.map_in(Tier::Ram,0x4000000000,4<<20);
    let entries:Vec<_> = sources.iter().zip(&code).zip(&mut templates).map(|((&source,map),template)| unsafe {
        Entry::after_module_upload(&support::module_info(source, payload), map, template, frame.virtual_address(), &windows).unwrap()
    }).collect();
    let registry = Registry { entries:&entries };
    let local_map = owner.map(0x6000000000,LocalStorage::requirements(max_local,512).unwrap().1);
    let local = LocalStorage { address:local_map.virtual_address(),bytes:local_map.bytes(),bytes_per_thread:max_local,tpc_slots:512 };
    let workspace_layout = crate::qwen3::native::workspace::WorkspaceLayout::for_model(&model);
    let workspace = owner.map(0x7000000000,workspace_layout.bytes);
    let metadata = owner.map_in(Tier::Ram,0x8000000000,4096);
    let facts = directory.metadata();
    let layers:Vec<_> = (0..facts.layers).map(|i| {
        let tensor = |suffix: &str| model.binding.tensor_named(std::format!("model.layers.{i}.{suffix}").as_bytes()).unwrap();
        model::Layer { input_norm:tensor("input_layernorm.weight").address,qkv_weight:tensor("self_attn.qkv_proj.weight").address,q_norm:tensor("self_attn.q_norm.weight").address,
            k_norm:tensor("self_attn.k_norm.weight").address,k:0x9000000000+i as u64*0x20000,v:0x9000010000+i as u64*0x20000,
            output_weight:tensor("self_attn.o_proj.weight").address,post_norm:tensor("post_attention_layernorm.weight").address,gate_up_weight:tensor("mlp.gate_up_proj.weight").address,down_weight:tensor("mlp.down_proj.weight").address }
    }).collect();
    let step_bytes = crate::activation::preparation::StepStorage::new::<model::ForwardConfig>().bytes;
    let mut staging = model.architecture().shape_classes().next().unwrap().staging_layout(registry.entries.iter().map(|entry| entry.resources().constant0_bytes).max().unwrap());
    staging.push_words += 3 * CopySlot::WORDS;
    let layout = crate::activation::preparation::preparation_layout(
        staging,4096+u64::from(facts.vocab)*3*4,3,
        (step_bytes+7*(core::mem::size_of::<CopyOperands>()+core::mem::size_of::<CopySlot>())) as u64,9).unwrap();
    unsafe { modelos_core::platform::objects::with_memory(|memory| memory.act_for(1)) };
    let map = owner.map_in(Tier::Ram,0xf100000000,charged::capacity(layout));
    let alignment = charged::alignment(layout);
    let mut cpu = vec![0;map.bytes() as usize+alignment];
    let (handoff,_,_,_) = unsafe { charged::handoff(layout,&map,&mut cpu) };
    let sources = handoff.template.clone();
    let mut programs = Vec::new();
    let retained = [([2,0,0],0),([1,0,0],1),([2,0,0],1),([1,0,0],0),([2,4,2],0),([4,8,4],1),([3,3,2],0),([8,6,2],0),([2,4,2],1),([1,1,1],0),([1,1,1],1),([3,3,3],0),([3,3,3],1),([2,1,2],0),([1,3,1],1),([2,1,2],1),([1,2,2],0),([2,1,2],0)]
        .into_iter();
    let pressure = (3..=18).map(|rows| ([1,1,rows-2],0)).chain([([512,256,256],0),([1022,1,1],1)]);
    let mut frames:Vec<_> = retained.clone().chain(pressure.clone()).chain([([2,4,2],0),([3,3,2],1)]).map(|_| vec![0;map.bytes() as usize+alignment]).collect();
    for ((counts,requested_slot),cpu) in retained.chain(pressure).chain([([2,4,2],0),([3,3,2],1)]).zip(&mut frames) {
        let base = (cpu.as_mut_ptr() as usize+alignment-1)&!(alignment-1);
        let (mut handoff,_,_,_) = unsafe { charged::handoff(layout,&map,cpu) };
        handoff.template = sources.clone();
        let preparation = handoff;
        unsafe { modelos_core::platform::objects::with_memory(|m| m.replace_ram_shares(vec![(1, m.owned(1, Tier::Ram).1)])) };
        let config = workspace_layout.bind(&model,workspace.virtual_address(),64,11,1).unwrap();
        let held = (requested_slot==1).then(|| preparation.slots.reserve().unwrap());
        let slot=preparation.slots.reserve().unwrap();
        let areas=slot.storage();
        let work:Vec<_> = counts.iter().enumerate().filter(|(_,count)| **count != 0).map(|(i,&count)| Work { handle:Handle { slot:i as u32 },request:i as u32+1,position:0,count,token:7 }).collect();
        let mut last=[0;3];
        let sampled=counts!=[3,3,3];
        let mut forward=model::Forward { layers:&layers, config };
        let f=&mut forward.config;
        for (i,w) in work.iter().enumerate() { f.rows+=w.count; last[i]=f.rows-1; }
        (f.outputs,f.max_extend,f.tokens,f.phase)=(work.len() as u32,*counts.iter().max().unwrap(),areas.readback.address(),u32::from(counts==[1,1,1]));
        if last[..work.len()].windows(2).all(|rows| rows[1]==rows[0]+1) { f.selected=f.hidden+u64::from(last[0])*u64::from(f.hidden_size)*2; }
        if f.phase==1 { f.decode_rows=requested_slot as u32; } f.counters += requested_slot as u64 * 512; let host_logits=areas.rows.address()+4096; let sampled_rows=if !sampled { 0 } else { (if counts==[1,1,1] { 7 } else if counts==[4,8,4] { 6 } else if counts==[1,3,1] { 3 } else if requested_slot==1 { 5 } else { 0 }) & ((1<<work.len())-1) };
        for address in [&mut forward.config.ids,&mut forward.config.positions,&mut forward.config.slots,&mut forward.config.lengths,
            &mut forward.config.indptr,&mut forward.config.indices,&mut forward.config.qo,&mut forward.config.counter_zero] { *address=metadata.virtual_address()+requested_slot as u64*512; }
        let upload=CopyOperands { source:areas.rows.address(),destination:forward.config.ids,bytes:512 }; let uploads=1+usize::from(counts==[2,1,2]);
        let reset:gpu::program::Launch = model.family.launch_frame(model.family.entry(b"argmax").unwrap(), &[forward.config.outputs.into(),forward.config.vocab_size.into(),1,512], &[0;4]).unwrap();
        let (program,copies)=unsafe { record_dense(&preparation,&model,&forward,&last[..work.len()],registry,&slot,core::iter::once(upload).chain((uploads==2).then_some(upload)),windows,local,sampled,(sampled_rows,host_logits)) }.unwrap();
        assert_eq!(copies.len(),uploads+if counts[1..].iter().all(|&n| n<=1) || !sampled { 0 } else { last[..work.len()].chunk_by(|a,b| *b==*a+1).count() });
        let bound=unsafe {
            let (storage, _) = slot.recording_storage(windows,local);
            modelos_core::model::program::bind(program,slot,storage,(copies, &|port| if port < forward.config.addresses().len() { forward.config.addresses()[port] } else if port == forward.config.addresses().len()+layers.len()*10 { host_logits } else { let port = port - forward.config.addresses().len(); layers[port / 10].addresses()[port % 10] }),&[])
        }.unwrap();
        let f = &forward.config;
        let shape = (f.rows, f.outputs, f.phase, if f.phase==1 { f.rows } else { f.decode_rows }, f.max_extend.div_ceil(64), sampled, uploads, copies.len(), sampled_rows);
        if let Some((_, cached)) = programs.iter().find(|(rows, _)| *rows == shape) {
            assert_eq!(*cached,(program.descriptors.as_ptr_range(), program.push_words.as_ptr_range()),"shape {shape:?} was re-recorded");
        } else {
            programs.push((shape,(program.descriptors.as_ptr_range(), program.push_words.as_ptr_range())));
        }
        let descriptors=unsafe { core::slice::from_raw_parts((base+(areas.descriptor_source.unwrap().address()-map.virtual_address()) as usize) as *const u8,areas.descriptors.bytes() as usize) };
        assert_eq!(u64::from_le_bytes(descriptors[0x380+432..0x380+440].try_into().unwrap()),f.ids);
        let words=unsafe { core::slice::from_raw_parts((base+(areas.push.address()-map.virtual_address()) as usize) as *const u32,areas.push.bytes() as usize/4) };
        let mut destination=f.selected; for (copy, rows) in copies.iter().skip(uploads).zip(last[..work.len()].chunk_by(|a,b| *b==*a+1)) { assert_eq!((copy.source,copy.destination,copy.bytes),(f.hidden+u64::from(rows[0])*u64::from(f.hidden_size)*2,destination,(rows.len() as u32)*f.hidden_size*2)); destination+=u64::from(copy.bytes); }
        let rows:Vec<_>=(0..f.outputs).filter(|row| sampled_rows>>row&1!=0).collect(); let runs=rows.chunk_by(|a,b| *b==*a+1); assert_eq!(program.recording.copies as usize,1+copies.len()+runs.clone().count()+usize::from(sampled && reset.semaphore_bytes!=0),"descriptor upload, operand copies, logits runs and counter reset");
        for copy in copies.iter().copied().chain(runs.map(|rows| CopyOperands { source:f.logits_f32+u64::from(rows[0])*u64::from(f.vocab_size)*4,destination:host_logits+u64::from(rows[0])*u64::from(f.vocab_size)*4,bytes:rows.len() as u32*f.vocab_size*4 })).chain((sampled && reset.semaphore_bytes!=0).then_some(CopyOperands { source:f.counter_zero,destination:f.counters,bytes:reset.semaphore_bytes as u32 })) { let expected=[(copy.source>>32) as u32,copy.source as u32,(copy.destination>>32) as u32,copy.destination as u32,copy.bytes];
            assert!(words.windows(6).any(|words| words[..4]==expected[..4] && words[5]==copy.bytes),"slot {requested_slot}, row COPY {copy:?}");
        }
        drop(bound);
        drop(held);
        assert_eq!(unsafe { &*preparation.template.cache.get() }.len(), programs.len());
    }
    unsafe { sources.retire() }.unwrap();
    }
}
