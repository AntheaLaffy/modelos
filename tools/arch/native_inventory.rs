// SPDX-License-Identifier: MIT
//! Actual Flash native weight and public vocabulary inventory, metadata only.
use modelos_models::flash;
use serde_json::json;
use std::{fs,io::{Read,Seek,SeekFrom}};
macro_rules! weight { ($value:expr) => {{
 let w=$value;
 json!({"data":w.data,"native":w.native,"shape_ggml":[w.ne0,w.ne1],"kind":w.kind,"has_data":w.has_data(),"has_native":w.has_native()})
}}; }
pub fn run(parts: &str, output: &str){
 let a=vec![String::new(),parts.to_string(),output.to_string()];
 let mut disk=fs::File::open(&a[1]).unwrap();let mut h=[0;512];disk.read_exact(&mut h).unwrap();assert_eq!(&h[..8],b"MOSFLC01");
 let u=|i|u64::from_le_bytes(h[i..i+8].try_into().unwrap());let mut directory=vec![0;u(56) as usize];disk.seek(SeekFrom::Start(u(48))).unwrap();disk.read_exact(&mut directory).unwrap();
 let model=flash::Model::parse(&directory).unwrap();let weights=model.prompt().weights();let facts=model.facts();let geometry=weights.geometry().unwrap();
 let mut tensors=Vec::new();for layer in 0..facts.layers {for role in 0..weights.roles(){
  tensors.push(json!({"layer":layer,"role":role,"weight":weight!(weights.tensor(layer,role).unwrap())}));
 }}
 let globals:Vec<_>=(0..weights.globals()).map(|role|json!({"role":role,"weight":weight!(weights.global(role).unwrap())})).collect();
 let blocks:Vec<_>=(0..weights.blocks()).map(|i|{let b=weights.block(i).unwrap();json!({"kind":b.kind,"elements":b.elements,"bytes":b.bytes})}).collect();
 let state=weights.state().unwrap();let tensors_table=&model.image().tensors;
 let aliases:Vec<_>=(0..tensors_table.maps()).map(|i|{let a=tensors_table.alias(i).unwrap();let b=tensors_table.bank(a.bank).unwrap();json!({"bank":a.bank,"va":a.va,"bytes":b.bytes})}).collect();
 let mut kernels=Vec::new();for index in 0..model.prompt().kernels(){if let Some(k)=model.prompt().kernel(index).unwrap(){
  let binding=model.kernel_binding(index).unwrap();kernels.push(json!({"index":index,"name":k.name,"module":k.module,"binding":binding.map(|b|json!({"entry":String::from_utf8_lossy(b.program().entry),"offset":b.program().offset,"bytes":b.program().bytes}))}));
 }}
 let placement=json!({"unplaced_tensor_aliases":(0..tensors_table.maps()).filter(|&i|tensors_table.alias(i).unwrap().va==0).count(),"slot_schema_error":model.slot_schema(0).err().map(|e|format!("{e:?}")),"scope":"declaration metadata only; no admission or initialized-state claim"});
 let output=json!({"placement":placement,"scope":"actual native Flash Image metadata; no CPU or GPU kernel launch, no claim that a nominal address is an admitted Mapping","parts":a[1],"directory_extent":[u(48),u(56)],"layers":facts.layers,"vocabulary":flash::vocabulary::OPERATIONS.to_vec(),"geometry":{"hidden":geometry.n,"hc":geometry.hc,"experts":geometry.experts,"top_k":geometry.top_k,"intermediate":geometry.ff,"query_heads":geometry.heads,"kv_heads":geometry.kv_heads,"head_dim":geometry.head_dim},"weights":tensors,"globals":globals,"blocks":blocks,"aliases":aliases,"state":{"ple_conv":state.ple_conv,"gdn_conv_offset":state.gdn_conv_offset,"rotary":{"mrope":state.rotary.mrope,"cos":state.rotary.cos,"sin":state.rotary.sin}},"kernels":kernels});
 fs::write(&a[2],serde_json::to_vec_pretty(&output).unwrap()).unwrap();println!("Flash native metadata: {} layer weights, {} globals, {} kernels, {} vocabulary kinds",output["weights"].as_array().unwrap().len(),output["globals"].as_array().unwrap().len(),output["kernels"].as_array().unwrap().len(),output["vocabulary"].as_array().unwrap().len());
}
