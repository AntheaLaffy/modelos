use modelos_core::models::qwen3::native as native;
#[path="support/native_dimensions.rs"]
mod dimensions;
// SPDX-License-Identifier: MIT
use native::{copy::CounterCopy,tensor::{TensorKernel,CAST_LOGITS,ARGMAX},
    vllm_output::*,vllm_linear::{Linear,Stage},Cubin};
fn config(outputs:u32)->Greedy {
    Greedy{dimensions:dimensions::original(),device_sms:170,selection:Selection{hidden:0x100000000,hidden_rows:if outputs==1{2048}else{16},
        first_row:if outputs==1{2047}else{0},outputs},head_weight:0x200000000,
        logits_bf16:0x300000000,logits_f32:0x400000000,tokens_i64:0x500000000,
        reduction_workspace:0x600000000,counters:0x700000000,counter_zero:0x800000000}
}
fn word(p:&[u8],at:usize)->u32{u32::from_le_bytes(p[at..at+4].try_into().unwrap())}
fn wide(p:&[u8],at:usize)->u64{u64::from_le_bytes(p[at..at+8].try_into().unwrap())}
fn raw(hex:&str)->Vec<u8>{hex.as_bytes().chunks_exact(2).map(|b|u8::from_str_radix(std::str::from_utf8(b).unwrap(),16).unwrap()).collect()}
#[test]
fn original_head_cast_counter_reset_and_reduction_are_bound_in_order() {
    for rows in [1,16] {
        let c=config(rows);let mut calls=Vec::new();
        assert_eq!(c.build(|k|{calls.push((k.module_origin,k.entry,k.parameters.to_vec(),k.grid,k.block,k.dynamic_shared));Ok(())}).unwrap(),c.tokens_i64);
        assert_eq!(calls.len(),4);let input=if rows==1{c.selection.hidden+2047*8192}else{c.selection.hidden};
        let head=&calls[0].2;let at=if rows==1{16}else{280};assert_eq!(wide(head,at),input);
        assert_eq!(wide(head,if rows==1{32}else{304}),c.logits_bf16);
        assert_eq!(calls[1].0,RESET_ORIGIN);assert_eq!(calls[1].1,RESET_ENTRY);
        assert_eq!((wide(&calls[1].2,0),wide(&calls[1].2,24)),(c.counter_zero,c.counters));
        assert_eq!(word(&calls[1].2,48),rows); // original int64 copy owns8B/row
        assert_eq!(calls[2].0,CAST_ORIGIN);assert_eq!(calls[2].1,CAST_ENTRY);
        assert_eq!(calls[2].2.len(),44);assert_eq!(word(&calls[2].2,0),rows*151936);
        assert_eq!((wide(&calls[2].2,8),wide(&calls[2].2,16)),(c.logits_f32,c.logits_bf16));
        assert_eq!((calls[2].2[28],calls[2].2[36]),(15,6));
        let r=&calls[3];assert_eq!((r.0,r.1),(ARGMAX_ORIGIN,ARGMAX_ENTRY));assert_eq!(r.2.len(),1064);
        assert_eq!((wide(&r.2,1000),wide(&r.2,1008)),(c.logits_f32,c.tokens_i64));
        assert_eq!((wide(&r.2,1032),wide(&r.2,1040)),(c.reduction_workspace,c.counters));
        assert_eq!(word(&r.2,28),151936);assert_eq!(word(&r.2,32),rows);assert_eq!(word(&r.2,44),19);
        assert_eq!(r.3,[rows,19,1]);assert_eq!(r.4,if rows==1{[512,1,1]}else{[32,16,1]});assert_eq!(r.5,8192);
    }
    let mut c=config(1);c.selection.hidden_rows=128;c.selection.first_row=127;
    assert!(c.build(|_|Ok(())).is_ok());
}
#[test]
fn invalid_views_late_sampler_objects_and_aliases_expose_no_calls() {
    for kind in 0..13 {
        let mut c=config(1);
        match kind {
            0=>c.selection.outputs=0,1=>c.selection.outputs=2,2=>c.selection.first_row=2048,
            3=>c.selection.hidden=(1u64<<57)-16,4=>c.head_weight=0,
            5=>c.reduction_workspace=0,6=>c.counters=0,7=>c.counter_zero=c.counters,
            8=>c.tokens_i64=c.head_weight+16,9=>c.logits_bf16=c.selection.view(c.dimensions.hidden).unwrap(),
            10=>c.logits_f32=c.logits_bf16+16,11=>c.reduction_workspace=c.logits_f32,
            _=>c.counters=(1u64<<57)-16,
        }
        // kind12 has8 counter bytes and is valid, so use B16 to test128B extent.
        if kind==12{c=config(16);c.counters=(1u64<<57)-16;}
        let mut n=0;assert!(c.build(|_|{n+=1;Ok(())}).is_err(),"case{}",kind);assert_eq!(n,0);
    }
}
#[test]
fn original_production_sampler_binaries_abis_and_local_contract_match() {
    let root=std::path::Path::new("/workspaces/kernels/20261103T040556Z-compose-batch");
    if !root.join("schedule.json").is_file(){eprintln!("SKIP original sampler corpus absent");return;}
    let script=r#"import json,sys
from pathlib import Path
r=Path(sys.argv[1]);s=json.loads((r/'schedule.json').read_text())
for label in ('sampling/reset','sampling/cast','sampling/argmax'):
 n=next(n for n in s['nodes'] if n['label']==label);p=Path(n['module']['path']);origin='compose-20261103/'+p.name
 assert p.is_file();print(label,p,origin,n['entry'],n['local_bytes'])
"#;
    let output=std::process::Command::new("python3").args(["-c",script,root.to_str().unwrap()]).output().unwrap();
    assert!(output.status.success(),"{}",String::from_utf8_lossy(&output.stderr));
    let text=std::str::from_utf8(&output.stdout).unwrap();let lines=text.lines().collect::<Vec<_>>();assert_eq!(lines.len(),3);
    for line in lines {
        let f=line.split_whitespace().collect::<Vec<_>>();let bytes=std::fs::read(f[1]).unwrap();let cubin=Cubin::parse(&bytes).unwrap();let k=cubin.kernel(f[3]).unwrap();
        assert_eq!(k.local_bytes,f[4].parse::<u32>().unwrap());
        for rows in [1,16] {
            let c=config(rows);let mut cb=vec![0;4096];
            let(expected_sha,expected_entry,data,ranges)=if f[0]=="sampling/reset" {
                let l=CounterCopy{source:c.counter_zero,destination:c.counters,rows,reserved:0}.build().unwrap();
                (RESET_ORIGIN,RESET_ENTRY,l.data.to_vec(),l.ranges.to_vec())
            }else{
                let kind=if f[0]=="sampling/cast"{CAST_LOGITS}else{ARGMAX};
                let l=TensorKernel{kind,rows,device_cores:170,max_threads_per_sm:1536,
                    input:if kind==CAST_LOGITS{c.logits_bf16}else{c.logits_f32},
                    output:if kind==CAST_LOGITS{c.logits_f32}else{c.tokens_i64},weight:0,
                    workspace:c.reduction_workspace,semaphores:c.counters,hidden_size:4096,vocab_size:151936}.build().unwrap();
                (if kind==CAST_LOGITS{CAST_ORIGIN}else{ARGMAX_ORIGIN},if kind==CAST_LOGITS{CAST_ENTRY}else{ARGMAX_ENTRY},l.data.to_vec(),l.ranges[..l.count as usize].to_vec())
            };
            assert_eq!((f[2],f[3]),(expected_sha,expected_entry));
            let mut actual=k.parameters().map(|p|{let p=p.unwrap();(p.ordinal,[p.offset as u32,p.bytes as u32])}).collect::<Vec<_>>();actual.sort_by_key(|p|p.0);
            assert_eq!(actual.iter().map(|p|p.1).collect::<Vec<_>>(),ranges);
            let args=ranges.iter().map(|&[at,n]|&data[at as usize..(at+n)as usize]).collect::<Vec<_>>();k.arguments(&mut cb,&args).unwrap();
            let base=k.parameter_base as usize;for &[at,n]in &ranges{assert_eq!(&cb[base+at as usize..base+(at+n)as usize],&data[at as usize..(at+n)as usize]);}
            if f[0]=="sampling/argmax"{assert_eq!(k.local_bytes,0);assert_eq!(k.static_shared,16);}
        }
    }
}
#[test]
fn actual_b16_head_matches_original_full_wmma_contract() {
    let root=std::path::Path::new("/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r8/kernel-capture");
    if !root.join("module-326-92.cubin").is_file(){eprintln!("SKIP originalr8 absent");return;}
    let cwd=std::env::current_dir().unwrap();let repo=cwd.ancestors().find(|p|p.join("tools/capture_provenance.py").is_file()).unwrap();
    let script=r#"import sys
from pathlib import Path
sys.path.insert(0,sys.argv[2]);from tools.capture_provenance import Provenance,records
r=Path(sys.argv[1]);idx=Provenance();target=(326,3112408)
for row in records(r):
 idx.observe(row)
 if row['event']=='gpu_kernel' and (row.get('pid'),row.get('correlation'))==target:g=row;break
l=idx.launches[target];assert sorted(idx.launch_modules[target])==[92]
m=idx.modules[326,92];assert m['saved']==m['api_domain']==1 and l['api_interval']['return']==0
assert all(l[k]==g[k] for k in ('name','grid','block','dynamic_shared'))
assert len(l['parameters'])==1 and l['parameters'][0]['size']==360
p=r/'module-326-92.cubin';print(p,'vllm032-r8/'+p.name,l['name'],*l['grid'],*l['block'],l['dynamic_shared'],l['parameters'][0]['hex'])
"#;
    let o=std::process::Command::new("python3").args(["-c",script,root.to_str().unwrap(),repo.to_str().unwrap()]).output().unwrap();
    assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));let t=std::str::from_utf8(&o.stdout).unwrap();let f=t.split_whitespace().collect::<Vec<_>>();assert_eq!(f.len(),11);
    let mut p=raw(f[10]);let l=Linear{dimensions:dimensions::original(),stage:Stage::Head,rows:16,input:wide(&p,280),weight:wide(&p,288),output:wide(&p,304)}.build().unwrap();
    assert_eq!(l.entry.identity(),(f[1],f[2]));p[260..264].fill(0); // original unread C++ alignment padding
    assert_eq!(l.parameters(),p);let dims=f[3..10].iter().map(|x|x.parse::<u32>().unwrap()).collect::<Vec<_>>();
    assert_eq!((l.grid,l.block,l.dynamic_shared),([dims[0],dims[1],dims[2]],[dims[3],dims[4],dims[5]],dims[6]));
}
