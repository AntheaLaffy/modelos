// SPDX-License-Identifier: MIT
//! Admit all existing native Flash recipe segments, without a device launch.
//! Native private graph is an opaque recipe implementation, never generator input.
use modelos_models::flash;
use modelos_core::{image::BankBinding,memory::{Tier,state::transfer::MappedRange},gpu::{program::Storage,launch::LocalStorage,entry::DriverWindows,execution::Key},model::graph::{Graph,Places},Work,Handle};
use serde_json::json;
use std::{fs,io::{Read,Seek,SeekFrom},cell::UnsafeCell};
#[allow(dead_code)] #[path="../../tests/support/gpu_program.rs"] mod support;
use support::Owner;
#[path="../../tests/support/flash_registry.rs"] mod flash_registry;
struct Live {base:u64,roles:u32,span:u64}
impl Places for Live {
 fn weight(&self,_:u32,_:u32)->modelos_core::Result<(u64,u64)>{Err(modelos_core::Error::Invalid)}
 fn state(&self,_:u32)->modelos_core::Result<(u64,u64)>{Err(modelos_core::Error::Invalid)}
 fn live(&self,layer:u32,role:u32)->modelos_core::Result<(u64,u64)>{if role>=self.roles{return Err(modelos_core::Error::Invalid)}Ok((self.base+((layer as u64)*self.roles as u64+role as u64)*self.span,self.span))}
}
pub fn run(parts: &str, output_path: &str, rows: u32){
 let a=vec![String::new(),parts.to_string(),output_path.to_string(),rows.to_string()];let output=std::path::Path::new(&a[2]);fs::create_dir_all(output).unwrap();let rows:u32=a[3].parse().unwrap();
 let mut disk=fs::File::open(&a[1]).unwrap();let mut h=[0;512];disk.read_exact(&mut h).unwrap();assert_eq!(&h[..8],b"MOSFLC01");let u=|i|u64::from_le_bytes(h[i..i+8].try_into().unwrap());let mut directory=vec![0;u(56) as usize];disk.seek(SeekFrom::Start(u(48))).unwrap();disk.read_exact(&mut directory).unwrap();
 let model=flash::Model::parse(&directory).unwrap();let mut owner=Owner::new();
 let modules=flash_registry::modules(&model,&mut owner);let mut templates=modules.templates;
 let windows=DriverWindows{shared:0x5000000000,local:0x5800000000};
 let (entries,functions)=flash_registry::register(&model,&modules.indices,&modules.modules,&modules.code,&mut templates,0x9000000000,&windows);
 let registry=flash::program::Registry{entries:&entries,functions:&functions};
 let mut raw=vec![0;flash::arch::GRAPH_BYTES];let used=flash::arch::prompt_pass(&model,&mut raw).unwrap();let graph=Graph::parse(&raw[..used]).unwrap();fs::write(output.join("native-private-recipe.bin"),&raw[..used]).unwrap();
 let mut offsets=[0;modelos_core::model::graph::MAX_BUFFERS];let arena_bytes=graph.layout(rows,&mut offsets).unwrap();let arena=owner.map(0x91000000000,arena_bytes);

 // Place each original immutable bank once, retaining directory-order aliases.
 // Emulated payload residency is not initialized data or a GPU execution claim.
 let ts=&model.image().tensors;let mut weights=Vec::new();let mut next_va=0xa0000000000u64;let mut first_alias:Vec<Option<usize>>=vec![None;ts.banks() as usize];
 for index in 0..ts.maps(){let alias=ts.alias(index).unwrap();let bank=ts.bank(alias.bank).unwrap();let va=if alias.va==0{let va=next_va;next_va+=(bank.bytes+(2<<20)-1)&!((2<<20)-1);va}else{alias.va};
  let mapping=if let Some(first)=first_alias[alias.bank as usize]{owner.alias(&weights[first],va)}else{let m=owner.map(va,bank.bytes);first_alias[alias.bank as usize]=Some(weights.len());m};weights.push(mapping);
 }
 let tensor_maps:Vec<_>=weights.iter().collect();let tensor_binding=unsafe{modelos_core::image::TensorBinding::after_residency(model.image().tensors,&tensor_maps)}.unwrap();unsafe{model.prompt().weights().bind(tensor_binding)}.unwrap();
 let state_layout=flash::state::allocation::StateLayout::for_model(&model).unwrap();
 let allocation=std::alloc::Layout::from_size_align((state_layout.metadata.size()+4095)&!4095,2<<20).unwrap();let cpu=unsafe{std::alloc::alloc_zeroed(allocation)};assert!(!cpu.is_null());
 let physical=modelos_core::memory::Range{address:cpu as u64,bytes:allocation.size() as u64};owner.memory.add_range(Tier::Ram,physical).unwrap();let object=owner.memory.import(modelos_core::memory::Kind::Program,Tier::Ram,physical).unwrap();let state_source=owner.map_object(object,0x96000000000);
 let state_metadata=owner.map(0x97000000000,state_layout.metadata.size() as u64);let state_kv=owner.map(0x98000000000,state_layout.device.size() as u64);
 let cpu_cells=unsafe{std::slice::from_raw_parts(cpu.cast::<UnsafeCell<u8>>(),state_layout.metadata.size())};
 let state_frame=unsafe{state_layout.bind_with_rotary(MappedRange::new(&state_source,0,state_layout.metadata.size() as u64).unwrap(),cpu_cells,MappedRange::new(&state_metadata,0,state_layout.metadata.size() as u64).unwrap(),MappedRange::new(&state_kv,0,state_layout.device.size() as u64).unwrap(),model.prompt().weights().rotary_table().unwrap_or(&[]))}.unwrap();
 // Uses the existing checked bind, once its tooling visibility is settled.
 // No new owner, placement shortcut, identity Bank or captured-state mutation.
 unsafe{model.bind_native_state(state_frame)}.unwrap();
 let schema=model.slot_schema(0).unwrap();let state_maps=[&state_metadata,&state_kv];let bank=unsafe{BankBinding::after_activation(schema,&state_maps)}.unwrap();
 let merged:Vec<_>=weights.iter().map(|m|(m.virtual_address(),m.virtual_address()+m.bytes())).collect();
 let local_bytes=LocalStorage::requirements(modules.max_local,512).unwrap().1;let local_map=owner.map(0x92000000000,local_bytes);let local=LocalStorage{address:local_map.virtual_address(),bytes:local_map.bytes(),bytes_per_thread:modules.max_local,tpc_slots:512};
 let frame=owner.map(0xf000000000,(16<<20)+4);let mut descriptor_bytes=vec![0;8<<20];let mut push_words=vec![0;2<<20];let signal=UnsafeCell::new(0);
 let g=model.prompt().weights().geometry().unwrap();
 let roles=(0..graph.stages()).flat_map(|i|{let s=graph.stage(i).unwrap();s.operands[..s.count as usize].to_vec()}).filter(|o|o.kind==modelos_core::model::graph::Operand::LIVE).map(|o|o.index).max().unwrap_or(0)+1;
 let span=(rows as u64*g.top_k as u64*g.n as u64*4).max(1<<20);let span=(span+4095)&!4095;
 let live_map=owner.map_in(Tier::Ram,0x94000000000,model.facts().layers as u64*roles as u64*span);let live=Live{base:live_map.virtual_address(),roles,span};
 let positions_map=owner.map_in(Tier::Ram,0x95000000000,rows as u64*16);let g=model.prompt().weights().geometry().unwrap();let mut position_words=vec![0i32;rows as usize*4];flash::qsa::PositionRows::write(&mut position_words,0,rows,g.idx_top_k,4).unwrap();let positions=unsafe{flash::qsa::PositionRows::after_upload(&position_words,MappedRange::new(&positions_map,0,rows as u64*16).unwrap())}.unwrap();
 let mut operands=vec![&arena,&local_map,&live_map,&positions_map,&state_metadata,&state_kv,&state_source];operands.extend(weights.iter());operands.extend(modules.code.iter());
 let tokens=vec![0u32;rows as usize];let mut attempts=Vec::new();
 let plan_range=|layer:u32,role:u32|{let(address,bytes)=live.live(layer,role).unwrap();MappedRange::new(&live_map,address-live_map.virtual_address(),bytes).unwrap()};
 let plans:Vec<_>=(0..model.facts().layers).map(|layer|flash::vocabulary::GroupPlan{layer,table:plan_range(layer,flash::vocabulary::GROUP_PLAN),routed:plan_range(layer,flash::vocabulary::ROUTED_OUTPUT),slots:plan_range(layer,flash::vocabulary::EXPERT_SLOTS),ops:&[],exchange:None,join:None}).collect();

 let maximum_segment=(0..graph.stages()).map(|i|graph.stage(i).unwrap().segment).max().unwrap();
 let names=["attention","route","shared","experts_combine","prelude","head_mixer","mtp_prompt","expert_groups","expert_input_readback","join","join_rows","join_collect"];
 let segments:Vec<_>=(0..=maximum_segment).map(|segment|(names.get(segment as usize).copied().unwrap_or("other"),segment)).collect();
 for layer in 0..model.facts().layers {for &(name,segment) in &segments {
  if (name=="prelude" && layer!=0)||(name=="head_mixer" && layer+1!=model.facts().layers){continue;}
  let work=[Work{handle:Handle{slot:0,generation:1},request:1,position:0,token:0,count:rows}];
  let storage=Storage{descriptors:MappedRange::new(&frame,0,8<<20).unwrap(),descriptor_source:None,descriptor_bytes:&mut descriptor_bytes,push:MappedRange::new(&frame,8<<20,8<<20).unwrap(),push_words:&mut push_words,signal:MappedRange::new(&frame,16<<20,4).unwrap(),signal_cpu:&signal,value:91,windows:DriverWindows{shared:windows.shared,local:windows.local},local,timing:None,initialize_context:true};
  let compiled=model.compile_graph(&graph,layer..layer+1,1<<segment,rows,arena.virtual_address(),&live,&plans,&tokens,&bank,Some(positions),registry,storage,Key{program:1,segment,bindings:1},&work,&operands);
  let attempt=match compiled {
   Err(error)=>json!({"layer":layer,"segment":name,"error":format!("{error:?}"),"source_cut_bound":false}),
   Ok(program)=>{let r=program.recording();let file=format!("layer-{layer}-{name}.descriptors.bin");fs::write(output.join(&file),program.descriptor_bytes()).unwrap();let push_file=format!("layer-{layer}-{name}.push.bin");let push_bytes:Vec<u8>=program.push_words().iter().flat_map(|w|w.to_le_bytes()).collect();fs::write(output.join(&push_file),push_bytes).unwrap();json!({"layer":layer,"segment":name,"error":null,"recording":{"kernels":r.kernels,"copies":r.copies,"roots":r.roots,"words":r.words,"first_root":r.first_root},"descriptor_file":file,"push_file":push_file,"source_cut_bound":false})},
  };attempts.push(attempt);
 }}
 let registry_entries:Vec<_>=modules.indices.iter().zip(&entries).map(|(&index,e)|{let r=e.resources();json!({"index":index,"program":r.program,"constant0_bytes":r.constant0_bytes,"parameter_base":r.parameter_base,"parameter_bytes":r.parameter_bytes,"name":model.prompt().kernel(index).unwrap().unwrap().name})}).collect();
 let head_weights:serde_json::Value=[("full",flash::native_head::Tensor::Full),("draft",flash::native_head::Tensor::Draft),("vocabulary",flash::native_head::Tensor::Vocabulary)].into_iter().filter_map(|(name,tensor)|{let weights=model.prompt().weights();let w=weights.head_tensor(tensor).ok()?;Some((name.to_string(),json!({"global_role":weights.head_global(tensor).ok()?,"weight":{"ne0":w.ne0,"ne1":w.ne1,"kind":w.kind},"scope":"Image metadata, not source checkpoint byte equality"})))}).collect::<serde_json::Map<String,serde_json::Value>>().into();
 let report=json!({"activation_fixture":{"state_context":state_layout.context,"state_banks":state_layout.banks,"state_device_bytes":state_layout.device.size(),"state_metadata_bytes":state_layout.metadata.size(),"reset_copies":state_frame.reset_copy_count(),"placed_tensor_aliases":tensor_maps.len(),"payload_and_reset_copies_executed":false},"head_weights":head_weights,"registry_entries":registry_entries,"frame_base":frame.virtual_address(),"plans":{"layers":plans.len(),"expert_ops":0,"exchange":false,"scope":"external routed/slot input views only; no fabricated Expert membership, transferred blobs, CPU result or ready flag"},"scope":"all existing native Flash recipe segments, CPU admission only; private native graph is not an export generator or a source-cut adapter","rows":rows,"attempts":attempts,"emulated_alias_spans":merged,"registered_entries":entries.len(),"original_programs":modules.indices,"source_cut_bound":false,"unresolved":["BF16 source versus native FP32 residual/epilogues requires real typed boundary conversion","External GroupPlan ranges retained; actual Expert membership/exchange/results and initialized payloads remain absent","fresh mapped addresses are emulation only; no real Request lease, upload, GPU execution or native result"]});
 fs::write(output.join("report.json"),serde_json::to_vec_pretty(&report).unwrap()).unwrap();
 unsafe{model.release_native_state();model.prompt().weights().release();std::alloc::dealloc(cpu,allocation);}let attempts=report["attempts"].as_array().unwrap();println!("Flash original native builder attempts={} constructed={} refused={} source-cut-bound=0",attempts.len(),attempts.iter().filter(|x|x["error"].is_null()).count(),attempts.iter().filter(|x|!x["error"].is_null()).count());
}
