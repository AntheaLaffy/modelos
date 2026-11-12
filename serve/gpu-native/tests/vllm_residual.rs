// SPDX-License-Identifier: MIT
// CPU metadata/argument checks only; no GPU execution or source compilation.
use modelos_gpu_native::{vllm_residual::*, Cubin, Error};

const VARIANTS:[Variant;4]=[Variant::Separate512,Variant::Separate256,Variant::Final512,Variant::Final256];
const SEPARATE:&str=concat!("00000094497f0000000000a8497f0000000000a4497f0000",
    "0018bf374e7f00000000006c497f000000000068497f0000",
    "002000000010000000000000000000000000000000000000");
const FINAL:&str=concat!("0000006c497f0000000000a8497f0000000000a4497f0000",
    "0018bf374e7f0000002000000010000000000000000000000000000000000000");
fn raw(hex:&str)->Vec<u8> {
    hex.as_bytes().chunks_exact(2).map(|b|u8::from_str_radix(std::str::from_utf8(b).unwrap(),16).unwrap()).collect()
}
fn wide(p:&[u8],at:usize)->u64 {u64::from_le_bytes(p[at..at+8].try_into().unwrap())}
fn is_separate(v:Variant)->bool {matches!(v,Variant::Separate512|Variant::Separate256)}
fn observed(v:Variant)->ResidualRms {
    let p=raw(if is_separate(v){SEPARATE}else{FINAL});
    ResidualRms {inputs:Inputs {rows:8192,mlp_down:wide(&p,0),attention_out:wide(&p,8),
        residual:wide(&p,16),weight:wide(&p,24)},
        outputs:if is_separate(v){Outputs::Separate{residual:wide(&p,32),normalized:wide(&p,40)}}else{Outputs::Final}}
}
#[test]
fn both_abis_match_actual_arguments_and_accept_fresh_views() {
    for v in VARIANTS {
        let expected=raw(if is_separate(v){SEPARATE}else{FINAL});
        let mut c=observed(v);let l=c.build(v).unwrap();
        assert_eq!(l.parameter_bytes,expected.len());
        assert_eq!(&l.parameters[..l.parameter_bytes],expected);
        assert_eq!(l.grid,[8192,1,1]);
        let threads=if matches!(v,Variant::Separate512|Variant::Final512){512}else{256};
        assert_eq!((l.block,l.dynamic_shared),([threads,1,1],threads/8));
        for(i,&[at,n])in v.ranges().iter().enumerate(){
            assert_eq!(l.argument(i).unwrap(),&expected[at as usize..(at+n) as usize]);
        }
        assert_eq!(l.argument(v.ranges().len()),Err(Error::Arguments));
        for rows in [1,16,128,2048] {
            c.inputs=Inputs{rows,mlp_down:0x10000000,attention_out:0x20000000,residual:0x30000000,weight:0x40000000};
            if is_separate(v){c.outputs=Outputs::Separate{residual:0x50000000,normalized:0x60000000};}
            let l=c.build(v).unwrap();assert_eq!(l.grid,[rows,1,1]);
            assert_eq!(wide(&l.parameters,0),c.inputs.mlp_down);
            assert_eq!(wide(&l.parameters,8),c.inputs.attention_out);
            assert_eq!(wide(&l.parameters,16),c.inputs.residual);
            assert_eq!(wide(&l.parameters,24),c.inputs.weight);
            let at=if is_separate(v){48}else{32};
            assert_eq!(&l.parameters[at..at+4],&rows.to_le_bytes());
            assert_eq!(&l.parameters[at+4..at+8],&4096u32.to_le_bytes());
            assert!(l.parameters[at+8..].iter().all(|&x|x==0));
        }
    }
}
#[test]
fn wrong_abi_unsafe_mutations_and_invalid_spans_reject() {
    for v in VARIANTS {
        let original=observed(v);
        for rows in [0,524288,u32::MAX] {
            let c=ResidualRms{inputs:Inputs{rows,..original.inputs},outputs:original.outputs};
            assert!(c.build(v).is_err());
        }
        for field in 0..4 {
            for bad in [0,17,(1u64<<57)-16,u64::MAX-15] {
                let mut c=observed(v);
                match field {0=>c.inputs.mlp_down=bad,1=>c.inputs.attention_out=bad,2=>c.inputs.residual=bad,_=>c.inputs.weight=bad}
                assert!(c.build(v).is_err());
            }
        }
        if is_separate(v) {
            for bad in [original.inputs.mlp_down,original.inputs.attention_out+16,
                original.inputs.residual,original.inputs.weight,0] {
                let c=ResidualRms{inputs:original.inputs,outputs:Outputs::Separate{residual:bad,normalized:0x10000000}};
                assert!(c.build(v).is_err());
            }
            let c=ResidualRms{inputs:original.inputs,outputs:Outputs::Separate{residual:0x10000000,normalized:0x10000010}};
            assert!(c.build(v).is_err());
            assert!(original.build(Variant::Final512).is_err());
        } else {
            for bad in [original.inputs.attention_out,original.inputs.residual+16,original.inputs.weight] {
                let c=ResidualRms{inputs:Inputs{mlp_down:bad,..original.inputs},outputs:Outputs::Final};
                assert!(c.build(v).is_err());
            }
            assert!(original.build(Variant::Separate512).is_err());
        }
    }
}
#[test]
fn four_runtime_resources_bind_to_original_source_activity_and_elf_abis() {
    let root=std::path::Path::new("/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r8");
    if !root.join("kernel-capture/module-326-70.cubin").is_file(){
        eprintln!("SKIP retained r8 absent; portable argument/alias witnesses still run");return;
    }
    let script=r#"import ast,hashlib,json,re,sys
from pathlib import Path
r=Path(sys.argv[1]);name='triton_red_fused_fused_add_rms_norm_2'
expected={70:(258756,1709882784,281177,'ZJU46DWV3ICKV4INQ5SXEBNGSZIMCVY7KSDJUU3LLJZFMLLSLBYA',6),71:(258762,1712134976,287374,'27UGDYUNLM2HEJ3NULCVAXJNK7CFFOUWJ7PF7KZGCDHSWYIUPXYA',6),78:(334389,1724729904,334754,'AU4CGWUEQTOUYS7MYHSWYDJT2KLJEOM4X552EMCJD2R74SBEI5UQ',4),79:(334395,1729925696,341287,'TMBZMRGXDGKYRZFRGBKARGVJJ5SSMHYLAOEIEDUEJ2H33Z7VSWIQ',4)}
found={m:{} for m in expected}
needles=[name.encode()]+[('"module_id":'+str(m)).encode() for m in expected]+[('"correlation":'+str(x[0])).encode() for x in expected.values()]
with (r/'kernel-capture/cupti-326.jsonl').open('rb') as stream:
 for line in stream:
  if not any(n in line for n in needles):continue
  d=json.loads(line);e=d['event']
  for m,(load,function,launch,cache,n) in expected.items():
   f=found[m]
   if e=='module' and d.get('module_id')==m:f['resource']=d
   if e=='module_bind' and d.get('module_id')==m:f['bind']=d
   if e=='function_bind' and d.get('module_id')==m and d.get('name')==name:f['function']=d
   if e=='callback_api' and d.get('correlation')==load and d.get('domain')==1:f['api']=d
   if e=='launch' and d.get('correlation')==launch:f['launch']=d
   if e=='gpu_kernel' and d.get('correlation')==launch:f['gpu']=d
   if e=='module_unload' and d.get('module_id')==m and 'launch' not in f:raise AssertionError('stale module')
  if all(len(f)==6 for f in found.values()):break
cache=r/'compiler-cache';manifest=[json.loads(l) for l in (cache/'manifest.jsonl').open()]
for m,(load,function,launch,key,n) in expected.items():
 f=found[m];assert len(f)==6
 assert f['resource']['saved']==f['resource']['api_domain']==1
 assert f['resource']['api_correlation']==f['bind']['correlation']==load and f['bind']['loaded_modules']==1
 assert f['api']['return']==0 and f['function']['function']==f['launch']['function']==function
 path=f['bind']['source_file'];assert path.endswith('/'+key+'/'+name+'.cubin')
 assert f['launch']['name']==f['gpu']['name']==name
 assert f['launch']['grid']==f['gpu']['grid']==[8192,1,1]
 threads=512 if m in (70,78) else 256
 assert f['launch']['block']==f['gpu']['block']==[threads,1,1]
 assert f['launch']['dynamic_shared']==f['gpu']['dynamic_shared']==threads//8
 src=next(x for x in manifest if x['source']==path[:-6]+'.source')
 source=(cache/src['object']).read_text();loc=re.search(r'loc\("([^"]+\.py)"',source).group(1)
 py=next(x for x in manifest if x['source']==loc);python=(cache/py['object']).read_text()
 assert py['sha256']==('4d8bbe928918773c4bf82ce64582a7c0d562ad874ec89ede8b85aceb32801856' if n==6 else '9f625e8a75cd6db9692964997a1ef53c1dda160460e8446d0f138473bd06cd3c')
 # Parse original declarations as CPU data; never import/execute/compile them.
 tree=ast.parse(python)
 fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
 signatures=[]
 for node in ast.walk(fn):
  if isinstance(node,ast.Dict):
   for a,b in zip(node.keys,node.values):
    if isinstance(a,ast.Constant) and a.value=='signature':signatures.append(ast.literal_eval(b))
 signature=signatures[0];assert list(signature.values())[:n]==['*bf16']*n
 assert list(signature.values())[n:n+2]==['i32','i32']
 original_cache=next(x for x in manifest if x['source']==path)
 module=r/f'kernel-capture/module-326-{m}.cubin';sha=hashlib.sha256(module.read_bytes()).hexdigest()
 assert original_cache['sha256']!=sha
 params=bytearray(72 if n==6 else 56)
 for a in f['launch']['parameters']:params[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
 print(module,sha,params.hex())
"#;
    let result=std::process::Command::new("python3").args(["-c",script,root.to_str().unwrap()]).output().unwrap();
    assert!(result.status.success(),"{}",String::from_utf8_lossy(&result.stderr));
    let lines=std::str::from_utf8(&result.stdout).unwrap().lines().collect::<Vec<_>>();
    assert_eq!(lines.len(),4);
    for(v,line)in VARIANTS.into_iter().zip(lines){
        let fields=line.split_whitespace().collect::<Vec<_>>();assert_eq!(fields.len(),3);
        assert_eq!(fields[1],v.sha256());assert_eq!(fields[2],if is_separate(v){SEPARATE}else{FINAL});
        let bytes=std::fs::read(fields[0]).unwrap();let cubin=Cubin::parse(&bytes).unwrap();let k=cubin.kernel(ENTRY).unwrap();
        let mut ranges=k.parameters().map(|p|{let p=p.unwrap();(p.ordinal,[u32::from(p.offset),u32::from(p.bytes)])}).collect::<Vec<_>>();
        ranges.sort_by_key(|p|p.0);assert_eq!(ranges.iter().map(|p|p.1).collect::<Vec<_>>(),v.ranges());
        let l=observed(v).build(v).unwrap();let args=(0..v.ranges().len()).map(|i|l.argument(i).unwrap()).collect::<Vec<_>>();
        let mut cb=vec![0u8;4096];k.arguments(&mut cb,&args).unwrap();let base=k.parameter_base as usize;
        assert_eq!(&cb[base..base+l.parameter_bytes],&l.parameters[..l.parameter_bytes]);
        assert_eq!(k.shared_section_bytes,1024);
    }
}
