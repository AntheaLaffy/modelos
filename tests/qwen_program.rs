// SPDX-License-Identifier: MIT
//! Actual 8B Image/modules -> original calls -> QMD chain -> Step/Channel.
//! All GPU data/upload/MMU/releases are CPU-emulated; no GPU arithmetic claim.
use modelos_core::{image::{NativeHeader,NativeBinding,MappedPart,ProgramPayload},models::qwen3::{self,
    native::{self,vllm_forward as forward,vllm_output as output,vllm_embedding::EmbeddingRms,
        vllm_attention::{Attention,Buffers,Shape}},program::{Entry,Function,Registry,Storage}},gpu::{self,
    page_tables::{Hardware,Mapping,PageTables,Quiescent},channel::{Channel,Aliases,Pending},
    execution::{Key,GpuDevice,Flight},checkpoint::MappedRange,launch::{LocalStorage},entry::DriverWindows},
    memory::{self,ObjectMemory,Range,Tier,Location,Kind},Work,Handle,step::{Device,Status}};
use std::{cell::UnsafeCell,collections::BTreeMap,fs::File,io::{Read,Seek,SeekFrom}};
#[derive(Default)]struct Mmu{words:BTreeMap<u64,u64>,ready:bool}
impl Hardware for Mmu{
 type Fence=u64;
 fn read(&mut self,p:Location)->memory::Result<u64>{Ok(*self.words.get(&p.address).unwrap_or(&0))}
 fn write(&mut self,p:Location,v:u64)->memory::Result<()>{self.words.insert(p.address,v);Ok(())}
 fn flush(&mut self)->memory::Result<()>{Ok(())}
 fn invalidate(&mut self,_:Location)->memory::Result<u64>{Ok(1)}
 fn completed(&mut self,_:&u64)->memory::Result<bool>{Ok(self.ready)}
}
struct Owner{memory:ObjectMemory<1024,2048>,tables:PageTables<768>,hw:Mmu,q:Quiescent}
impl Owner{
 fn new()->Self{let mut memory=ObjectMemory::new(19);
  memory.add_range(Tier::Ram,Range{address:0x100000,bytes:128<<20}).unwrap();
  memory.add_range(Tier::Vram,Range{address:2<<20,bytes:40<<30}).unwrap();
  Self{memory,tables:PageTables::new_in(Location{tier:Tier::Ram,address:0x1000},Range{address:0x10000,bytes:(1<<47)-0x10000},Tier::Ram).unwrap(),hw:Mmu::default(),q:unsafe{Quiescent::after_work_fence()}}}
 fn map(&mut self,va:u64,bytes:u64)->Mapping{let bytes=(bytes+4095)&!4095;let id=self.memory.allocate(Kind::Program,Tier::Vram,bytes,2<<20).unwrap();
  self.hw.ready=false;let p=self.tables.map(&mut self.memory,&mut self.hw,id,va,&self.q).unwrap();
  let(e,p)=p.finish(&mut self.tables,&mut self.hw).err().unwrap();assert_eq!(e,memory::Error::Busy);self.hw.ready=true;
  p.finish(&mut self.tables,&mut self.hw).ok().unwrap()}
 fn retire(&mut self,m:Mapping){let id=m.object();let p=self.tables.unmap(&mut self.memory,&mut self.hw,m,&self.q).ok().unwrap();p.finish(&mut self.memory,&mut self.tables,&mut self.hw).ok().unwrap();self.memory.free(id).unwrap();}
}
fn current()->(NativeHeader,Vec<u8>,Vec<u8>){
 let mut f=File::open("/workspaces/modelos/assets/qwen3-8b-native-image-runtime-v3-r1/image.bin").unwrap();let size=f.metadata().unwrap().len();let mut h=[0;4096];f.read_exact(&mut h).unwrap();let h=NativeHeader::parse(&h,size).unwrap();
 let mut read=|r:modelos_core::image::FileRange|{let mut data=vec![0;r.bytes as usize];f.seek(SeekFrom::Start(r.offset)).unwrap();f.read_exact(&mut data).unwrap();data};
 (h,read(h.directory()),read(h.programs()))
}
fn storage<'a>(frame:&'a Mapping,stage:&'a mut[u8],push:&'a mut[u32],signal:&'a UnsafeCell<u32>,local:LocalStorage)->Storage<'a>{
 Storage{descriptors:MappedRange::new(frame,0,4<<20).unwrap(),descriptor_bytes:stage,
  push:MappedRange::new(frame,4<<20,4096).unwrap(),push_words:push,
  signal:MappedRange::new(frame,(4<<20)+4096,4).unwrap(),signal_cpu:signal,value:91,
  windows:DriverWindows{shared:0x5000000000,local:0x5800000000},local,initialize_context:true}
}
fn actual(){
 let(header,directory,data)=current();let d=header.bind(&directory).unwrap();let mut owner=Owner::new();
 let weights=owner.map(0x100000000,header.weights().bytes);let rotary=owner.map(0x1000000000,header.rotary().bytes);
 let parts=[MappedPart{source:header.weights(),mapping:&weights},MappedPart{source:header.rotary(),mapping:&rotary}];
 let model=qwen3::Model::bind(NativeBinding::new(d,&parts).unwrap()).unwrap();let dimensions=native::dimensions(&model).unwrap();
 let payload=ProgramPayload::new(header.programs(),&data).unwrap();payload.validate(&d).unwrap();
 let sources:Vec<_>=(0..d.metadata().program_count).map(|i|d.program(i).unwrap()).collect();
 let mut code=Vec::new();let mut templates=Vec::new();let mut base=0x2000000000u64;let mut max_local=16;
 for source in &sources{let module=gpu::Cubin::parse(payload.module(*source).unwrap()).unwrap();let name=std::str::from_utf8(source.entry).unwrap();
  let constant=if source.function_only{module.function_offset(name).unwrap();0}else{
   let p=gpu::entry::requirements(module,name).unwrap_or_else(|e|panic!("actual Image kernel {} / {}: {e:?}",String::from_utf8_lossy(source.role),name));
   max_local=max_local.max(p.local_bytes.div_ceil(16)*16);p.constant0_bytes};
  let m=owner.map(base,module.image_bytes().unwrap() as u64);base+=(m.bytes()+((2<<20)-1))&!((2<<20)-1);
  code.push(m);templates.push(vec![0;constant]);
 }
 // Execute the actual sole loader and all relocations on CPU storage. Only
 // uploads and GPU execution are emulated; external calls use actual symbol
 // offsets in the Image's original function modules, never guessed addresses.
 let targets:Vec<_>=sources.iter().zip(&code).filter(|(s,_)|s.function_only).map(|(s,m)|{
  let module=gpu::Cubin::parse(payload.module(*s).unwrap()).unwrap();
  (std::str::from_utf8(s.entry).unwrap(),m.virtual_address()+module.function_offset(std::str::from_utf8(s.entry).unwrap()).unwrap() as u64)
 }).collect();
 for (source,m) in sources.iter().zip(&code){let module=gpu::Cubin::parse(payload.module(*source).unwrap()).unwrap();let mut uploaded=vec![0;module.image_bytes().unwrap()];
  module.load_with(&mut uploaded,m.virtual_address(),|name|targets.iter().find(|(n,_)|*n==name).map(|(_,va)|*va)).unwrap_or_else(|e|panic!("actual full module {} relocation: {e:?}",String::from_utf8_lossy(source.role)));
 }
 let functions:Vec<_>=sources.iter().zip(&code).filter(|(s,_)|s.function_only).map(|(s,m)|unsafe{Function::after_module_upload(*s,payload,m)}.unwrap()).collect();
 let frame=owner.map(0x4000000000,(4<<20)+8192);
 let windows=DriverWindows{shared:0x5000000000,local:0x5800000000};
 let entries:Vec<_>=sources.iter().zip(code.iter()).zip(templates.iter_mut()).filter(|((s,_),_)|!s.function_only).map(|((source,code),template)|unsafe{
  Entry::after_module_upload(*source,payload,code,template,frame.virtual_address(),&windows)
 }.unwrap()).collect();
 let registry=Registry{entries:&entries,functions:&functions};
 let (_,local_bytes)=LocalStorage::requirements(max_local,512).unwrap();let local_map=owner.map(0x6000000000,local_bytes);
 let local=LocalStorage{address:local_map.virtual_address(),bytes:local_map.bytes(),bytes_per_thread:max_local,tpc_slots:512};
 let work_map=owner.map(0x9000000000,10<<30);let unit=2<<20;let pointer=|slot:u64|work_map.virtual_address()+slot*unit;
 let mut layers=Vec::new();for i in 0..model.facts().layers{let w=model.layer(i).unwrap();let n=32+i as u64*96;
  let workspace=forward::Workspace{qkv:pointer(n),query:pointer(n+1),key:pointer(n+2),attention:pointer(n+3),projected:pointer(n+4),mlp_normalized:pointer(n+5),gate_up:pointer(n+6),activated:pointer(n+7),down:pointer(n+8)};
  let buffers=Buffers{query:workspace.query,cache:pointer(n+16),cache_blocks:512,output:workspace.attention,lse:pointer(n+32),partial_output:pointer(n+33),partial_lse:pointer(n+34),query_cu_lengths:0,key_cu_lengths:pointer(3),used_key_lengths:pointer(4),block_table:pointer(5)};
  layers.push(forward::Layer{weights:forward::Weights{input_norm:w.input_norm.address,qkv:w.qkv.address,q_norm:w.query_norm.address,k_norm:w.key_norm.address,output:w.output.address,post_norm:w.output_norm.address,gate_up:w.gate_up.address,down:w.down.address},workspace,
   destination:if i+1==model.facts().layers{forward::Destination::Final}else{forward::Destination::Next(forward::State{normalized:pointer(n+40),residual:pointer(n+41)})},
   attention:Attention{shape:Shape::Decode{sequences:1},device_sms:170,buffers},slots:pointer(6),k_scale:pointer(7),v_scale:pointer(8)});
 }
 let forward=forward::Forward{dimensions,layer_count:model.facts().layers,embedding:EmbeddingRms{hidden:dimensions.hidden,vocabulary:dimensions.vocabulary,rows:1,token_ids_i32:pointer(0),embedding_weight:model.embedding().unwrap().address,norm_weight:model.layer(0).unwrap().input_norm.address,raw_embedding:pointer(10),normalized:pointer(11)},layers:&layers,positions_i64:pointer(1),cos_sin:model.rotary().unwrap().address,final_norm:model.final_norm().unwrap().address};
 let output=output::Greedy{dimensions,device_sms:170,selection:output::Selection{hidden:layers.last().unwrap().workspace.down,hidden_rows:1,first_row:0,outputs:1},head_weight:model.head().unwrap().address,logits_bf16:pointer(12),logits_f32:pointer(13),tokens_i64:pointer(14),reduction_workspace:pointer(15),counters:pointer(16),counter_zero:pointer(17)};
 let plan=output::Step{forward:&forward,output:&output};let work=[Work{handle:Handle{slot:0,generation:1},request:1,position:0,token:7,count:1}];let key=Key{program:19,segment:0,bindings:7};
 let mut stage=vec![0u8;4<<20];let mut push=[0u32;1024];let signal=UnsafeCell::new(0);
 assert!(model.compile_greedy(&plan,Registry{entries:&[],functions:&functions},storage(&frame,&mut stage,&mut push,&signal,local),key,&work).is_err());
 assert!(push.iter().all(|&v|v==0)); // no published root for an absent registry
 let mut wrong=work;wrong[0].count=2;
 assert!(model.compile_greedy(&plan,registry,storage(&frame,&mut stage,&mut push,&signal,local),key,&wrong).is_err());
 let compiled=model.compile_greedy(&plan,registry,storage(&frame,&mut stage,&mut push,&signal,local),key,&work).unwrap();
 let mut expected=0;plan.build(|_|{expected+=1;Ok(())}).unwrap();assert_eq!(compiled.kernel_count(),expected);assert!(expected>model.facts().layers*8);
 assert_eq!(compiled.tokens_address(),output.tokens_i64);assert_eq!(compiled.push_words().len(),21);
 let mut at=compiled.root();let mut traversed=0;
 loop{let offset=(at-frame.virtual_address()) as usize;let bytes=&compiled.descriptor_bytes()[offset..offset+384];let word=|n:usize|u32::from_le_bytes(bytes[n*4..n*4+4].try_into().unwrap());traversed+=1;
  if traversed==expected{assert_eq!(word(9)&1,1);assert_eq!(word(17),91);break;}
  assert_eq!(word(9)&1,0);assert_ne!(word(10)&(1<<16),0);at=(word(12) as u64)<<8;
 }
 assert_eq!(traversed,expected);
 let mut retained=vec![&weights,&rotary,&frame,&local_map,&work_map];retained.extend(code.iter());
 assert!(unsafe{compiled.submission(&[&frame])}.is_err());
 let submissions=[unsafe{compiled.submission(&retained)}.unwrap()];
 let mut fifo=[0u64;4];let mut userd=[0u32;36];let mut doorbell=[0u32;37];let mut pending=[Pending::FREE;3];
 let channel=unsafe{Channel::inherit_fenced(Aliases{fifo:fifo.as_mut_ptr(),entries:4,userd:userd.as_mut_ptr(),userd_bytes:144,doorbell:doorbell.as_mut_ptr(),doorbell_bytes:148,token:9},memory::table::Table::from_raw_parts(pending.as_mut_ptr(),3))}.unwrap();
 let mut flights=[Flight::FREE;3];let mut device=GpuDevice::new(channel,&submissions,&mut flights).ok().unwrap();
 let mut step=compiled.step(18,0).unwrap();assert_eq!(step.post_ready(&mut[&mut device]),Ok(1));assert_eq!(userd[35],1);assert_eq!(doorbell[36],9);assert_eq!(device.poll(),Ok(None));
 assert_eq!(owner.memory.free(frame.object()),Err(memory::Error::Busy));
 unsafe{std::ptr::write_volatile(signal.get(),91)};step.complete(0,device.poll().unwrap().unwrap()).unwrap();assert_eq!(step.status(),Status::Complete);assert!(device.into_channel().is_ok());
 println!("actual8B Image {} layers/{} original entries -> {} QMDs, one root/Step/doorbell; CPU metadata and emulated fences only",model.facts().layers,entries.len(),expected);
 drop(submissions);drop(compiled);drop(entries);drop(functions);drop(model);
 for m in code{owner.retire(m);}owner.retire(frame);owner.retire(local_map);owner.retire(work_map);owner.retire(weights);owner.retire(rotary);
}
#[test]fn actual_image_original_calls_form_one_retained_program(){std::thread::Builder::new().stack_size(16<<20).spawn(actual).unwrap().join().unwrap();}
