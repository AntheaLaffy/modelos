// SPDX-License-Identifier: MIT
//! CPU construction of existing compound recipes at independently generated cuts.
use modelos_core::{image::{MappedPart,NativeBinding,NativeHeader},memory::state::transfer::MappedRange,model::graph::{self,Graph,Places,Resolved,Vocabulary}};
use modelos_models::qwen3_5::{self as q, binding::Mixing,commands::Command,layers::{Scratch,Activation},workspace::{Layout,Buffer as B}};
use serde_json::{Value,json};
use std::{fs,cell::RefCell};
#[path="../../tests/support/hybrid_input.rs"] mod hybrid_input;
#[path="../../tests/support/gpu_program.rs"] mod owner;
struct Ports;
impl Places for Ports {
 fn weight(&self,l:u32,r:u32)->modelos_core::Result<(u64,u64)>{Ok((0x100000000+l as u64*0x100000+r as u64*0x1000,4096))}
 fn state(&self,r:u32)->modelos_core::Result<(u64,u64)>{Ok((0x200000000+r as u64*0x1000,4096))}
 fn live(&self,l:u32,r:u32)->modelos_core::Result<(u64,u64)>{Ok((0x300000000+l as u64*0x100000+r as u64*0x1000,4096))}
}
struct Trace(RefCell<Vec<Value>>);
impl Vocabulary for Trace {
 fn emit(&self,op:&str,layer:u32,_rows:u32,operands:&[Resolved])->modelos_core::Result<()>{
  self.0.borrow_mut().push(json!({"desc":serde_json::from_str::<Value>(op).unwrap(),"layer":layer,"operands":operands.iter().map(|v|json!([v.kind,v.value,v.bytes])).collect::<Vec<_>>()}));Ok(())
 }
}
fn own(c:Command<'_>)->Value {match c {
 Command::Copy{source,destination,bytes}=>json!({"copy":[source,destination,bytes]}),
 Command::Kernel(k)=>json!({"program":k.program,"op":k.op as u32,"parameters":k.parameters,"grid":k.grid,"block":k.block,"shared":k.shared}),}}
pub fn run(graph_path: &str, rows: u32, output: &str){
 let a=vec![String::new(),graph_path.to_string(),rows.to_string(),output.to_string()];
 let raw=fs::read(&a[1]).unwrap();let graph=Graph::parse(&raw).unwrap();
 let manifest:Value=serde_json::from_slice(&fs::read(format!("{}.json",a[1])).unwrap()).unwrap();
 let (p,d,s)=hybrid_input::input();let header=NativeHeader::parse(&p,u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
 let mut owner=owner::Owner::new();let weights=owner.map(0x100000000,header.weights().bytes);let rotary=owner.map(0x1000000000,header.rotary().bytes);
 let parts=[MappedPart{source:header.weights(),mapping:&weights,more:&[]},MappedPart{source:header.rotary(),mapping:&rotary,more:&[]}];
 let model=q::Model::bind(NativeBinding::new(header.bind(&d).unwrap(),&parts).unwrap(),&s).unwrap();
 let layers=model.facts().layers;let base=0x40000000000u64;
 let trace=Trace(RefCell::new(Vec::new()));graph::compose(&graph,&trace,&Ports,0..layers,u32::MAX,rows,base).unwrap();let calls=trace.0.into_inner();
 let mut offsets=[0;graph::MAX_BUFFERS];let arena_bytes=graph.layout(rows,&mut offsets).unwrap();let arena=owner.map(base,arena_bytes);
 let chunk=model.compiled().unwrap().prefill(model.schema()).unwrap().1.chunk;
 let plan=q::prompt_tables::Plan::new(&[q::prompt_tables::Request{slot:0,tokens:rows,has_initial:false}],chunk,1,rows).unwrap();let shape=plan.shape();
 let layout=Layout::for_prompt(model.schema(),rows,1,shape.chunks).unwrap();let work=owner.map(0x60000000000,layout.bytes());
 let scratch=Scratch::bind_prompt(&model,rows,1,shape.chunks,MappedRange::new(&work,0,layout.bytes()).unwrap()).unwrap();
 let state_layout=q::state::Layout::for_tokens(model.schema(),rows).unwrap();let state=owner.map(0x70000000000,state_layout.bytes());
 let metadata=owner.map(0x80000000000,262144);let at=|off,n|MappedRange::new(&metadata,off,n).unwrap();
 let tables=q::prompt::Tables{indices:at(0,4),has_initial:at(64,1),indptr:at(128,8),chunk_indices:at(256,shape.chunks as u64*8),chunk_offsets:at(1024,16)};
 let(mut indices,mut initial,mut indptr,mut chunk_indices,mut chunk_offsets)=(vec![0i32;1],vec![0u8;1],vec![0i32;2],vec![0i32;shape.chunks as usize*2],vec![0i64;2]);
 plan.write(q::prompt_tables::Tables{indices:&mut indices,has_initial:&mut initial,indptr:&mut indptr,chunk_indices:&mut chunk_indices,chunk_offsets:&mut chunk_offsets}).unwrap();
 let mut initialize=Vec::new();let state_view=MappedRange::new(&state,0,state_layout.bytes()).unwrap();
 state_layout.initialize_rows(model.schema(),&[0],state_view,scratch.get(B::Zeros).unwrap(),|c|{initialize.push(own(c));Ok(())}).unwrap();
 let mut groups=Vec::new();
 for layer in 0..layers {
  let native=model.layer(layer).unwrap();
  for kind in ["gated_delta","mlp"] {
   if kind=="gated_delta" && !matches!(&native.mixing,Mixing::GatedDelta(_)){continue;}
   let mut selected:Vec<usize>=calls.iter().enumerate().filter(|(_,c)|c["layer"]==layer && c["desc"]["macro"]==if kind=="mlp"{"feed_forward"}else{"gated_delta"}).map(|(i,_)|i).collect();
   if kind=="mlp" {
    let start=selected.iter().position(|&i|calls[i]["desc"]["target"]=="aten.linear.default").unwrap();
    let end=selected.iter().rposition(|&i|calls[i]["desc"]["target"]=="modelos_trace.reference_gemm.default").unwrap();selected=selected[start..=end].to_vec();
   }
   let first=&calls[*selected.first().unwrap()];let last=&calls[*selected.last().unwrap()];
   let input=first["desc"]["args"][0]["operand"].as_u64().unwrap() as usize;let output=last["desc"]["outputs"]["operand"].as_u64().unwrap() as usize;
   let view=|c:&Value,index:usize|{let v=&c["operands"][index];assert_eq!(v[0],0);MappedRange::new(&arena,v[1].as_u64().unwrap()-base,v[2].as_u64().unwrap()).unwrap()};
   let input=view(first,input);let output=view(last,output);let hidden=scratch.get(B::Hidden).unwrap();
   let bytes=rows as u64*model.facts().hidden as u64*2;assert!(input.bytes()>=bytes && output.bytes()>=bytes && hidden.bytes()>=bytes);
   let mut commands=vec![json!({"copy":[input.address(),hidden.address(),bytes],"boundary":"source-cut-to-native-private-scratch"})];
   let mut sink=|c:Command<'_>|{commands.push(own(c));Ok(())};
   let built=if kind=="gated_delta" {
    let Mixing::GatedDelta(w)=&native.mixing else {unreachable!()};let(conv,recurrent)=state_layout.gdn(model.schema(),layer,state_view).unwrap();
    q::prompt::Gdn{model:&model,scratch:&scratch,weights:w,state:[conv,recurrent],tables,shape}.build(&mut sink)
   }else{q::layers::mlp(&model,&scratch,&native.gate_up,&native.down,Activation::MaterializedBf16,at(2048,4),&mut sink)};
   let error=built.err().map(|e|format!("{e:?}"));
   if error.is_none(){commands.push(json!({"copy":[hidden.address(),output.address(),bytes],"boundary":"native-private-scratch-to-source-cut"}));}
   let mut roles=Vec::new();
   for &index in &selected {
    let stage=graph.stage(index as u32).unwrap();
    for operand in &stage.operands[..stage.count as usize]{if operand.kind==graph::Operand::WEIGHT {
     let w=&manifest["roles"]["weights"][operand.index as usize];
     if !roles.iter().any(|v:&Value|v["index"]==operand.index){roles.push(w.clone());}
    }}
   }
   let programs:Vec<_>=commands.iter().filter_map(|c|c["program"].as_u64()).collect();
   let witness:Vec<_>=programs.iter().map(|&p|{let v=model.programs().nth(p as usize).unwrap().unwrap();json!({"program":p,"entry":String::from_utf8_lossy(v.entry),"offset":v.offset,"bytes":v.bytes,"origin":v.origin.map(String::from_utf8_lossy)})}).collect();
   groups.push(json!({"layer":layer,"kind":kind,"builder":if kind=="mlp"{"qwen3_5::layers::mlp"}else{"qwen3_5::prompt::Gdn::build"},"source_instances":selected,"source_roles":roles,"input":[input.address(),bytes],"output":[output.address(),bytes],"private_scratch":[hidden.address(),hidden.bytes()],"error":error,"commands":commands,"programs":witness,
    "differences":["logical BF16 export versus retained FP8/NVFP4 packed projections; native frame construction is not numerical equivalence","native private scratch and explicit copy bridge replace source interior buffers","fresh emulated state/table addresses and CPU table values; no real Request lease, upload, launch or publication"]}));
  }
 }
 let report=json!({"scope":"CPU-only existing native compound builders at generated BF16 input/output cuts; no runtime install or numerical equivalence","rows":rows,"source_operations":calls.len(),"groups":groups,"metadata":{"indices":indices,"initial":initial,"indptr":indptr,"chunk_indices":chunk_indices,"chunk_offsets":chunk_offsets,"dense_expert_mask_rows":rows},"initial_state_commands":initialize});
 fs::write(&a[3],serde_json::to_vec_pretty(&report).unwrap()).unwrap();
 println!("groups={} errors={} covered-source-operations={}",report["groups"].as_array().unwrap().len(),report["groups"].as_array().unwrap().iter().filter(|g|!g["error"].is_null()).count(),report["groups"].as_array().unwrap().iter().filter(|g|g["error"].is_null()).map(|g|g["source_instances"].as_array().unwrap().len()).sum::<usize>());
}
