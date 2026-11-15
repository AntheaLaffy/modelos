use modelos_core::models::qwen3::native as native;
#[path="support/native_dimensions.rs"]
mod dimensions;
// SPDX-License-Identifier: MIT
// CPU metadata only. No GPU execution, compiled device code or runtime replay.
use native::{vllm_embedding::*,Cubin,Error};
fn wide(p:&[u8],at:usize)->u64 {u64::from_le_bytes(p[at..at+8].try_into().unwrap())}
fn word(p:&[u8],at:usize)->u32 {u32::from_le_bytes(p[at..at+4].try_into().unwrap())}
fn raw(hex:&str)->Vec<u8> {hex.as_bytes().chunks_exact(2).map(|b|u8::from_str_radix(std::str::from_utf8(b).unwrap(),16).unwrap()).collect()}
fn descriptor(p:&[u8])->EmbeddingRms {EmbeddingRms{hidden:4096,vocabulary:151936,rows:word(p,40),token_ids_i32:wide(p,0),embedding_weight:wide(p,8),norm_weight:wide(p,16),raw_embedding:wide(p,24),normalized:wide(p,32)}}
// Original r8 cupti-326, module59/function1701068880/correlation217664.
const WITNESS:&str=concat!("0018bf374e7f0000000000ac497f00000098bf374e7f0000",
    "000000a8497f0000000000a4497f00000020000000100000",
    "00000000000000000000000000000000");
#[test]
fn observed_arguments_and_fresh_views_match_the_original_contract() {
    let expected=raw(WITNESS);assert_eq!(expected.len(),64);
    let mut c=descriptor(&expected);let l=c.build().unwrap();
    assert_eq!(l.parameters.as_slice(),expected);
    assert_eq!((l.grid,l.block,l.dynamic_shared),([8192,1,1],[256,1,1],32));
    for (i,[at,n])in RANGES.into_iter().enumerate() {assert_eq!(l.argument(i).unwrap(),&expected[at as usize..(at+n)as usize]);}
    assert_eq!(l.argument(9),Err(Error::Arguments));
    c.rows=3;c.token_ids_i32+=0x10000;c.embedding_weight+=0x20000;
    c.norm_weight+=0x30000;c.raw_embedding+=0x40000;c.normalized+=0x50000;
    let l=c.build().unwrap();assert_eq!(l.grid,[3,1,1]);assert_eq!(word(&l.parameters,40),3);
    for(i,p)in[c.token_ids_i32,c.embedding_weight,c.norm_weight,c.raw_embedding,c.normalized].into_iter().enumerate(){assert_eq!(wide(&l.parameters,i*8),p);}
    assert_eq!(&l.parameters[48..],&[0u8;16]);assert_eq!(word(&l.parameters,44),4096);
}
#[test]
fn invalid_extents_and_output_aliases_fail_without_any_emission() {
    let c=descriptor(&raw(WITNESS));
    for rows in [0,524288,u32::MAX] {assert!(EmbeddingRms{rows,..c}.build().is_err());}
    for field in 0..5 {
        for bad in [0,c.token_ids_i32+1,(1u64<<57)-16] {
            let mut x=c;
            match field {0=>x.token_ids_i32=bad,1=>x.embedding_weight=bad,2=>x.norm_weight=bad,3=>x.raw_embedding=bad,_=>x.normalized=bad}
            assert!(x.build().is_err());
        }
    }
    for bad in [EmbeddingRms{normalized:c.raw_embedding,..c},
        EmbeddingRms{raw_embedding:c.embedding_weight+16,..c},
        EmbeddingRms{normalized:c.norm_weight,..c},
        EmbeddingRms{raw_embedding:c.token_ids_i32,..c}] {assert!(bad.build().is_err());}
}
#[test]
fn retained_original_module_binding_launch_activity_and_elf_agree() {
    let job=std::path::Path::new("/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r8");
    if !job.join("kernel-capture/module-326-59.cubin").is_file(){eprintln!("SKIP retained r8 absent; portable witnesses still run");return;}
    let script=r#"import json,sys
from pathlib import Path
r=Path(sys.argv[1]);name='triton_red_fused__to_copy_embedding_rms_norm_0';found={}
for line in (r/'kernel-capture/cupti-326.jsonl').open('rb'):
 if not any(s in line for s in [name.encode(),b'"module_id":59',b'"correlation":217412',b'"correlation":217664']):continue
 d=json.loads(line);e=d['event']
 if e=='module' and d.get('module_id')==59:found['resource']=d
 if e=='module_bind' and d.get('module_id')==59:found['bind']=d
 if e=='function_bind' and d.get('module_id')==59 and d.get('name')==name:found['function']=d
 if e=='launch' and d.get('correlation')==217664:found['launch']=d
 if e=='gpu_kernel' and d.get('correlation')==217664:found['gpu']=d
 if e=='callback_api' and d.get('correlation')==217412 and d.get('domain')==1:found['api']=d
 if e=='module_unload' and d.get('module_id')==59 and 'launch'not in found:raise AssertionError('stale module binding')
 if len(found)==6:break
assert len(found)==6
assert found['resource']['saved']==1 and found['resource']['api_domain']==1
assert found['bind']['loaded_modules']==1 and found['bind']['correlation']==found['resource']['api_correlation']==217412
assert found['api']['return']==0
assert found['bind']['source_file'].endswith('/RKVE6DKV6BNZXUX5TMBGR4S3B3RTCHS5IV35UQRTVX5CJLRFDDLQ/'+name+'.cubin')
assert found['function']['function']==found['launch']['function']==1701068880
assert found['launch']['name']==found['gpu']['name']==name
assert found['launch']['grid']==found['gpu']['grid']==[8192,1,1]
assert found['launch']['block']==found['gpu']['block']==[256,1,1]
assert found['launch']['dynamic_shared']==found['gpu']['dynamic_shared']==32
p=bytearray(64)
for a in found['launch']['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
module=r/'kernel-capture/module-326-59.cubin'
print(module,'vllm032-r8/'+module.name,p.hex())
"#;
    let output=std::process::Command::new("python3").args(["-c",script,job.to_str().unwrap()]).output().unwrap();
    assert!(output.status.success(),"{}",String::from_utf8_lossy(&output.stderr));
    let text=std::str::from_utf8(&output.stdout).unwrap();let fields:Vec<_>=text.split_whitespace().collect();
    assert_eq!(fields.len(),3);assert_eq!(fields[1],CUBIN_ORIGIN);assert_eq!(fields[2],WITNESS);
    let bytes=std::fs::read(fields[0]).unwrap();let c=Cubin::parse(&bytes).unwrap();let kernel=c.kernel(ENTRY).unwrap();
    let mut layout:Vec<_>=kernel.parameters().map(|p|{let p=p.unwrap();(p.ordinal,[u32::from(p.offset),u32::from(p.bytes)])}).collect();layout.sort_by_key(|x|x.0);
    assert_eq!(layout.iter().map(|p|p.1).collect::<Vec<_>>(),RANGES);
    let l=descriptor(&raw(WITNESS)).build().unwrap();let args:Vec<_>=(0..9).map(|i|l.argument(i).unwrap()).collect();let mut cb=vec![0u8;4096];
    kernel.arguments(&mut cb,&args).unwrap();let base=kernel.parameter_base as usize;
    assert_eq!(&cb[base..base+64],&l.parameters);assert_eq!(kernel.shared_section_bytes,1024);
}

#[test]
fn selected_image_width_controls_arguments_and_the_complete_table_span() {
    let image=EmbeddingRms{rows:3,hidden:1024,vocabulary:151936,
        token_ids_i32:0x300000000,embedding_weight:0x100000000,norm_weight:0x200000000,
        raw_embedding:0x400000000,normalized:0x500000000};
    let launch=image.build().unwrap();
    assert_eq!((word(&launch.parameters,40),word(&launch.parameters,44)),(3,1024));
    // Original0.6B embedding tensor is311164928B; an adjacent private output
    // is valid, while even16B inside that source tensor would clobber weights.
    let adjacent=EmbeddingRms{raw_embedding:image.embedding_weight+311164928,..image};
    assert!(adjacent.build().is_ok());
    assert!(EmbeddingRms{raw_embedding:adjacent.raw_embedding-16,..image}.build().is_err());
}
