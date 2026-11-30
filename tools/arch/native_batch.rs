// SPDX-License-Identifier: MIT
//! CPU construction of existing compound recipes at independently generated cuts.
use modelos_core::{image::{MappedPart,NativeBinding,NativeHeader},memory::state::transfer::MappedRange,model::graph::{self,Graph,Places,Resolved}};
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
impl Trace {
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
 let trace=Trace(RefCell::new(Vec::new()));graph::compose(
     &graph,
     &Ports,
     0..layers,
     u32::MAX,
     rows,
     base,
     core::convert::identity,
     |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
 ).unwrap();let calls=trace.0.into_inner();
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

 // Capture the EXISTING public full prompt recipe. Native norm calls delimit
 // each mixing/MLP interval, without reproducing its private stage builders.
 let native_layers:Vec<_>=(0..layers).map(|i|model.layer(i).unwrap()).collect();
 let pages:Vec<u32>=(0..rows).collect();let seq=[q::plan::Sequence{queries:rows,pages:&pages,last_page:1}];
 let(mut qi,mut ki,mut oi,mut mi,mut pi,mut lp,mut rq,mut qt,mut kt,mut valid)=(vec![0u32;2],vec![0u32;2],vec![0u32;2],vec![0u32;rows as usize+1],vec![0u32;rows as usize],vec![0u32;1],vec![0u32;rows as usize*2],vec![0u32;rows as usize*2],vec![0u32;rows as usize*2],vec![0u8;rows as usize*2]);let(mut cs,mut total)=(0u32,0u32);
 let summary=q::plan::Configuration{query_heads:model.facts().query_heads,kv_heads:model.facts().kv_heads,query_tile:model.compiled().unwrap().attention(true).unwrap().1,page_size:1,cache_pages:state_layout.kv_tokens(),kv_chunk:None}.stage(&seq,q::plan::Tables{query_indptr:&mut qi,kv_indptr:&mut ki,indices:&mut pi,last_page:&mut lp,requests:&mut rq,query_tiles:&mut qt,kv_tiles:&mut kt,output_indptr:&mut oi,merge_indptr:&mut mi,valid:&mut valid,chunk_size:&mut cs,total_rows:&mut total}).unwrap();
 let attention_tables=q::forward::Tables{query_indptr:at(131072,256),kv_indptr:at(131328,256),indices:at(132096,16384),last_page:at(148480,256),requests:at(149504,4096),query_tiles:at(153600,4096),kv_tiles:at(157696,4096),merge_indptr:at(162048,16384),output_indptr:at(178432,256),valid:at(179456,1024),chunk_size:at(180480,4),total_rows:at(180484,4)};
 let inputs=q::forward::Inputs{causal:true,requests:&[],verification:None,ids:at(4096,rows as u64*8),positions:at(32768,rows as u64*24),gdn_indices:tables.indices,store_indices:at(98304,rows as u64*8),expert_mask:at(180488,4),tables:attention_tables,summary};
 let full=q::prompt::Wave{wave:q::forward::Wave{model:&model,layers:&native_layers,scratch:Scratch::bind_prompt(&model,rows,1,shape.chunks,MappedRange::new(&work,0,layout.bytes()).unwrap()).unwrap(),state_layout,state:state_view,inputs,device:q::sampling::Device{compute_units:170,max_threads_per_sm:512},initialize_slots:&[0]},plan,tables};
 let mut wave_commands=Vec::new();let wave_error=full.build_reference(false,|c|{wave_commands.push(own(c));Ok(())}).err().map(|e|format!("{e:?}"));
 let norm_marks:Vec<_>=wave_commands.iter().enumerate().filter(|(_,c)|c["op"]==q::Op::RmsNorm as u32 || c["op"]==q::Op::ResidualNorm as u32).map(|(i,_)|i).collect();
 let wave_shape_error=if wave_error.is_none() && norm_marks.len()!=layers as usize*2+1 {Some(format!("expected {} norm boundaries, observed {}",layers*2+1,norm_marks.len()))}else{wave_error.clone()};
 let mut groups=Vec::new();

 for layer in 0..layers {
  let native=model.layer(layer).unwrap();
  for kind in ["gated_delta","mlp","attention"] {
   if kind=="attention" && !matches!(&native.mixing,Mixing::Attention(_)){continue;}
   if kind=="gated_delta" && !matches!(&native.mixing,Mixing::GatedDelta(_)){continue;}
   let mut selected:Vec<usize>=calls.iter().enumerate().filter(|(_,c)|c["layer"]==layer && c["desc"]["macro"]==if kind=="mlp"{"feed_forward"}else if kind=="attention"{"attention"}else{"gated_delta"}).map(|(i,_)|i).collect();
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
   let built=if kind=="attention" {Ok(())}else if kind=="gated_delta" {
    let Mixing::GatedDelta(w)=&native.mixing else {unreachable!()};let(conv,recurrent)=state_layout.gdn(model.schema(),layer,state_view).unwrap();
    q::prompt::Gdn{model:&model,scratch:&scratch,weights:w,state:[conv,recurrent],tables,shape}.build(&mut sink)
   }else{q::layers::mlp(&model,&scratch,&native.gate_up,&native.down,Activation::MaterializedBf16,at(2048,4),&mut sink)};
   drop(sink);
   let mut error=built.err().map(|e|format!("{e:?}"));
   if kind=="attention" {error=wave_shape_error.clone();if error.is_none(){commands.extend_from_slice(&wave_commands[norm_marks[layer as usize*2]+1..norm_marks[layer as usize*2+1]]);}}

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
   groups.push(json!({"layer":layer,"kind":kind,"builder":if kind=="mlp"{"qwen3_5::layers::mlp"}else if kind=="attention"{"original public prompt::Wave::build_reference mixing interval"}else{"qwen3_5::prompt::Gdn::build"},"source_instances":selected,"source_roles":roles,"input":[input.address(),bytes],"output":[output.address(),bytes],"private_scratch":[hidden.address(),hidden.bytes()],"error":error,"commands":commands,"programs":witness,
    "differences":["logical BF16 export versus retained FP8/NVFP4 packed projections; native frame construction is not numerical equivalence","native private scratch and explicit copy bridge replace source interior buffers","fresh emulated state/table addresses and CPU table values; no real Request lease, upload, launch or publication"]}));
  }
 }

 // Bind explicit source residual-add + Gemma norm boundaries to the original
 // residual norm frame and its two outputs. This does not claim same rounding.
 for (index,call) in calls.iter().enumerate(){
  let d=&call["desc"];if d["trace_vocabulary"]["definition"]!="rmsnorm_h5120"{continue;}
  let ii=d["args"][0]["operand"].as_u64().unwrap() as usize;let input_address=call["operands"][ii][1].as_u64().unwrap();
  let previous=(0..index).rev().find(|&j|{let out=&calls[j]["desc"]["outputs"];out["operand"].as_u64().is_some_and(|o|calls[j]["operands"][o as usize][1].as_u64()==Some(input_address))});
  let Some(add_index)=previous else{continue;};let add=&calls[add_index];if add["desc"]["target"]!="aten.add.Tensor"{continue;}
  let layer=call["layer"].as_u64().unwrap() as u32;let wi=d["args"][1]["operand"].as_u64().unwrap() as usize;
  let source_stage=graph.stage(index as u32).unwrap();let role=source_stage.operands[wi];let weight_role=&manifest["roles"]["weights"][role.index as usize];let target=weight_role["target"].as_str().unwrap();
  let mark=if d["source"]["fragment"]=="final_norm" {layers as usize*2}else{match target{"input_layernorm.weight"=>layer as usize*2,"post_attention_layernorm.weight"=>layer as usize*2+1,_=>continue}};
  let hidden=scratch.get(B::Hidden).unwrap();let residual=scratch.get(B::Residual).unwrap();let bytes=rows as u64*model.facts().hidden as u64*2;
  let av=|arg:usize|{let oi=add["desc"]["args"][arg]["operand"].as_u64().unwrap() as usize;let v=&add["operands"][oi];assert_eq!(v[0],0);MappedRange::new(&arena,v[1].as_u64().unwrap()-base,v[2].as_u64().unwrap()).unwrap()};
  let left=av(0);let right=av(1);assert!(left.bytes()>=bytes && right.bytes()>=bytes);
  let out=d["outputs"]["operand"].as_u64().unwrap() as usize;let normalized=call["operands"][out][1].as_u64().unwrap();
  let mut commands=vec![json!({"copy":[left.address(),hidden.address(),bytes]}),json!({"copy":[right.address(),residual.address(),bytes]})];
  if wave_shape_error.is_none(){commands.push(wave_commands[norm_marks[mark]].clone());commands.push(json!({"copy":[residual.address(),input_address,bytes]}));commands.push(json!({"copy":[hidden.address(),normalized,bytes]}));}
  groups.push(json!({"layer":layer,"kind":"residual_norm","builder":"original public prompt::Wave::build_reference residual norm frame","source_instances":[add_index,index],"source_roles":[weight_role],"input":[left.address(),right.address(),bytes],"output":[input_address,normalized,bytes],"error":wave_shape_error,"commands":commands,"differences":["source BF16 residual addition before FP32 norm versus original fused residual norm arithmetic remains numerically unmeasured","two explicit source outputs are bridged from original residual and normalized private buffers"]}));
 }

 // The source suffix is copied from original CausalLM(logits_to_keep=1).
 // Original prompt::gather_head supplies the same last-row demand; no own math.
 for (index,call) in calls.iter().enumerate(){if call["desc"]["macro"]!="logits" || call["desc"]["target"]!="aten.linear.default"{continue;}

  let output_shape=call["desc"]["output_meta"]["shape"].as_array().unwrap();
  let requested_rows=output_shape[..output_shape.len()-1].iter().map(|v|v.as_str().unwrap().parse::<u32>().unwrap()).product::<u32>();
  if requested_rows!=shape.sequences {
   let d=&call["desc"];let ii=d["args"][0]["operand"].as_u64().unwrap() as usize;let oi=d["outputs"]["operand"].as_u64().unwrap() as usize;
   let view=|i:usize|{let v=&call["operands"][i];MappedRange::new(&arena,v[1].as_u64().unwrap()-base,v[2].as_u64().unwrap()).unwrap()};let input=view(ii);let output=view(oi);
   let mut commands=Vec::new();let error=q::layers::fp4(&model,&scratch,&model.head().unwrap(),input,output,&mut |c:Command<'_>|{commands.push(own(c));Ok(())}).err().map(|e|format!("{e:?}"));
   groups.push(json!({"layer":call["layer"],"kind":"full_logits","builder":"original layers::fp4(Model::head) full rows","source_instances":[index],"error":error,"commands":commands,"requested_rows":requested_rows,"differences":["complete exported output demand preserved; no tail-only substitution"]}));continue;
  }
  let selected:Vec<_>=calls.iter().enumerate().filter(|(_,c)|c["desc"]["macro"]=="logits").map(|(i,_)|i).collect();let first=&calls[selected[0]];let fd=&first["desc"];

  if selected.len()!=2 || fd["target"]!="aten.slice.Tensor" || fd["args"][1]!=1 || !fd["args"][2].as_i64().is_some_and(|start|if start<0 {rows as i64+start==rows as i64-1}else{start==rows as i64-1}) {
   groups.push(json!({"layer":call["layer"],"kind":"generation_logits","builder":"original prompt::gather_head","source_instances":selected,"error":"Unsupported source head selection; original final-token slice required","commands":[]}));continue;
  }
  let ii=fd["args"][0]["operand"].as_u64().unwrap() as usize;let oi=call["desc"]["outputs"]["operand"].as_u64().unwrap() as usize;
  let input_address=first["operands"][ii][1].as_u64().unwrap();let output_address=call["operands"][oi][1].as_u64().unwrap();let output=MappedRange::new(&arena,output_address-base,call["operands"][oi][2].as_u64().unwrap()).unwrap();
  let hidden=scratch.get(B::Hidden).unwrap();let bytes=rows as u64*model.facts().hidden as u64*2;
  let head=model.head().unwrap();let head_scratch=scratch.sample().unwrap();let head_hidden=head_scratch.get(B::Hidden).unwrap();
  let mut commands=vec![json!({"copy":[input_address,hidden.address(),bytes]})];
  let result=q::prompt::gather_head(&model,&scratch,&plan,&mut |c:Command<'_>|{commands.push(own(c));Ok(())}).and_then(|()|q::layers::fp4(&model,&head_scratch,&head,head_hidden,output,&mut |c:Command<'_>|{commands.push(own(c));Ok(())}));
  let error=result.err().map(|e|format!("{e:?}"));let stage=graph.stage(index as u32).unwrap();let source_roles:Vec<_>=stage.operands[..stage.count as usize].iter().filter(|p|p.kind==graph::Operand::WEIGHT).map(|p|manifest["roles"]["weights"][p.index as usize].clone()).collect();
  groups.push(json!({"layer":call["layer"],"kind":"generation_logits","builder":"original prompt::gather_head + layers::fp4(Model::head)","source_instances":selected,"source_roles":source_roles,"input":[input_address,bytes],"output":[output_address,output.bytes()],"selected_source_row":plan.last_row(0).unwrap(),"rows":head_scratch.rows(),"error":error,"commands":commands,"differences":["original library logits_to_keep=1 generation contract, distinct from retained full128row logits export","source logical BF16 versus native NVFP4 head arithmetic remains unmeasured"]}));
 }
 let report=json!({"scope":"CPU-only existing native compound builders at generated BF16 input/output cuts; no runtime install or numerical equivalence","wave_capture":{"error":wave_shape_error,"norm_boundaries":norm_marks.len(),"commands":wave_commands.len()},"attention_metadata":{"pages":pages,"query_indptr":qi,"kv_indptr":ki,"indices":pi,"last_page":lp,"requests":rq,"query_tiles":qt,"kv_tiles":kt,"output_indptr":oi,"merge_indptr":mi,"valid":valid,"chunk_size":cs,"total_rows":total},"rows":rows,"source_operations":calls.len(),"groups":groups,"metadata":{"indices":indices,"initial":initial,"indptr":indptr,"chunk_indices":chunk_indices,"chunk_offsets":chunk_offsets,"dense_expert_mask_rows":rows},"initial_state_commands":initialize});
 fs::write(&a[3],serde_json::to_vec_pretty(&report).unwrap()).unwrap();
 println!("groups={} errors={} covered-source-operations={}",report["groups"].as_array().unwrap().len(),report["groups"].as_array().unwrap().iter().filter(|g|!g["error"].is_null()).count(),report["groups"].as_array().unwrap().iter().filter(|g|g["error"].is_null()).map(|g|g["source_instances"].as_array().unwrap().len()).sum::<usize>());
}
