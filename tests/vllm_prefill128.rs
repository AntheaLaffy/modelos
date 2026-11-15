use modelos_core::models::qwen3::native as native;
#[path="support/native_dimensions.rs"]
mod dimensions;
// SPDX-License-Identifier: MIT
// Reuse retained production observations; no new capture, CUDA or GPU work.
use native::{vllm_attention::{Attention,Buffers,Shape,StorageLayout},
    vllm_linear::{Linear,Stage},Cubin,Error};
fn wide(p:&[u8],at:usize)->u64{u64::from_le_bytes(p[at..at+8].try_into().unwrap())}
fn raw(hex:&str)->Vec<u8>{hex.as_bytes().chunks_exact(2).map(|b|u8::from_str_radix(std::str::from_utf8(b).unwrap(),16).unwrap()).collect()}
#[test]
fn causal128_is_distinct_from_unsupported128_row_decode() {
    let p=Shape::Prefill{tokens:128}.plan(170).unwrap();
    assert_eq!(p.layout,StorageLayout::HeadMajor);assert_eq!(p.splits,0);
    assert_eq!(p.query_output_bytes,1048576);assert_eq!(p.lse_bytes,16384);
    assert_eq!((p.partial_output_bytes,p.partial_lse_bytes),(0,0));
    assert!(matches!(Shape::Decode{sequences:128}.plan(170),Err(Error::Unsupported)));
    assert_eq!(Shape::Prefill{tokens:64}.plan(170).unwrap().query_output_bytes,64*32*128*2);
    assert!(matches!(Linear{dimensions:dimensions::original(),rows:128,stage:Stage::Head,input:16,weight:32,output:48}.build(),Err(Error::Unsupported)));
}
#[test]
fn actual128_causal_attention_and_generic_qkv_match_full_original_abis() {
    let root=std::path::Path::new("/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r8/kernel-capture");
    if !root.join("module-326-89.cubin").is_file(){eprintln!("SKIP savedr8 absent; portable shape/graph checks remain");return;}
    let cwd=std::env::current_dir().unwrap();
    let repo=cwd.ancestors().find(|p|p.join("tools/capture_provenance.py").is_file()).unwrap();
    let script=r#"import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[2]);from tools.capture_provenance import Provenance,records
root=Path(sys.argv[1]);idx=Provenance();wanted={574100:('QKV',81),1826246:('ATTN',89)};gpu={};apis={}
for row in records(root):
 idx.observe(row)
 if row['event']=='callback_api' and row.get('domain')==1 and row['correlation'] in (349158,354396):apis[row['correlation']]=row
 if row['event']=='gpu_kernel' and row.get('pid')==326 and row.get('correlation') in wanted:gpu[row['correlation']]=row
 if len(gpu)==2:break
for correlation,(kind,module) in wanted.items():
 launch=idx.launches[326,correlation];g=gpu[correlation]
 assert sorted(idx.launch_modules[326,correlation])==[module]
 resource=idx.modules[326,module];assert resource['saved']==resource['api_domain']==1
 assert apis[resource['api_correlation']]['return']==0 and launch['api_interval']['return']==0
 assert all(launch[k]==g[k] for k in ('name','grid','block','dynamic_shared'))
 assert len(launch['parameters'])==1
 p=launch['parameters'][0];assert (p['offset'],p['size'])==(0,440 if kind=='QKV' else 472)
 data=bytes.fromhex(p['hex'])
 if kind=='ATTN':
  assert g['grid']==[2,1,32] and data[441]==1 and data[465]==0
  assert int.from_bytes(data[180:184],'little')==int.from_bytes(data[212:216],'little')==128
 else:assert data[:12]==bytes.fromhex('800000000018000000100000')
 path=root/f'module-326-{module}.cubin';origin='vllm032-r8/'+path.name
 print(kind,path,origin,launch['name'],*g['grid'],*g['block'],g['dynamic_shared'],p['hex'])
"#;
    let output=std::process::Command::new("python3").args(["-c",script,root.to_str().unwrap(),repo.to_str().unwrap()]).output().unwrap();
    assert!(output.status.success(),"{}",String::from_utf8_lossy(&output.stderr));
    let text=std::str::from_utf8(&output.stdout).unwrap();let lines=text.lines().collect::<Vec<_>>();assert_eq!(lines.len(),2);
    for line in lines {
        let f=line.split_whitespace().collect::<Vec<_>>();assert_eq!(f.len(),12);
        let mut expected=raw(f[11]);let dims=f[4..11].iter().map(|x|x.parse::<u32>().unwrap()).collect::<Vec<_>>();
        let(actual,identity,grid,block,shared)=if f[0]=="QKV" {
            let l=Linear{dimensions:dimensions::original(),rows:128,stage:Stage::Qkv,input:wide(&expected,344),weight:wide(&expected,352),output:wide(&expected,368)}.build().unwrap();
            (l.parameters().to_vec(),l.entry.identity(),l.grid,l.block,l.dynamic_shared)
        }else{
            let l=Attention{shape:Shape::Prefill{tokens:128},device_sms:170,
                buffers:Buffers{query:wide(&expected,0),cache:wide(&expected,8),cache_blocks:512,
                    output:wide(&expected,112),lse:wide(&expected,160),partial_output:wide(&expected,120),
                    partial_lse:wide(&expected,168),query_cu_lengths:wide(&expected,224),key_cu_lengths:wide(&expected,232),
                    used_key_lengths:wide(&expected,248),block_table:wide(&expected,352)}}.build().unwrap();
            assert!(l.combine.is_none());
            // Same original ELF/entry as the existing disassembly qualification;
            // exactly these13 bytes are unread aggregate padding, no fields.
            for at in [108,109,110,111,377,378,379,466,467,468,469,470,471]{expected[at]=0;}
            (l.parameters.to_vec(),l.forward.entry.identity(),l.forward.grid,l.forward.block,l.forward.dynamic_shared)
        };
        assert_eq!(identity,(f[2],f[3]));assert_eq!(actual,expected,"{}",f[0]);
        assert_eq!((grid,block,shared),([dims[0],dims[1],dims[2]],[dims[3],dims[4],dims[5]],dims[6]));
        let bytes=std::fs::read(f[1]).unwrap();let cubin=Cubin::parse(&bytes).unwrap();let kernel=cubin.kernel(f[3]).unwrap();
        let layout=kernel.parameters().map(|p|p.unwrap()).collect::<Vec<_>>();assert_eq!(layout.len(),1);
        assert_eq!((layout[0].offset as usize,layout[0].bytes as usize),(0,actual.len()));
        let mut cb=vec![0;4096];kernel.arguments(&mut cb,&[&actual]).unwrap();let base=kernel.parameter_base as usize;
        assert_eq!(&cb[base..base+actual.len()],actual.as_slice());
    }
}

#[test]
fn ragged43_uses_real_lengths_and_original_predicated_tiles() {
    let p=Shape::Prefill{tokens:43}.plan(170).unwrap();
    assert_eq!(p.query_output_bytes,43*32*128*2);assert_eq!(p.lse_bytes,43*32*4);
    assert_eq!(p.splits,0);
    for stage in [Stage::Qkv,Stage::Output,Stage::GateUp,Stage::Down] {
        let launch=Linear{dimensions:dimensions::original(),rows:43,stage,input:0x100000000,weight:0x200000000,output:0x300000000}.build().unwrap();
        assert_eq!(launch.entry,native::vllm_linear::Entry::TensorOther);
        assert_eq!(u32::from_le_bytes(launch.parameters()[0..4].try_into().unwrap()),43);
        assert_eq!(u32::from_le_bytes(launch.parameters()[12..16].try_into().unwrap()),1);
        assert_eq!(launch.entry.identity().0,"vllm032-r8/module-326-81.cubin");
    }
}
