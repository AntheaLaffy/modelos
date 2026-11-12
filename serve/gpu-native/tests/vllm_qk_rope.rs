// SPDX-License-Identifier: MIT
use modelos_gpu_native::{vllm_qk_rope::*,Cubin,Error};
const WITNESS:&str=concat!("0000009e497f0000005ea2374e7f00000000d1004a7f0000",
    "00308a4c4a7f000000fca2374e7f0000000000a8497f0000",
    "000040f6497f0000000004000000010000000000000000000000000000000000");
fn raw(hex:&str)->Vec<u8>{hex.as_bytes().chunks_exact(2).map(|b|u8::from_str_radix(std::str::from_utf8(b).unwrap(),16).unwrap()).collect()}
fn wide(p:&[u8],at:usize)->u64{u64::from_le_bytes(p[at..at+8].try_into().unwrap())}
fn observed()->QkRope {
    let p=raw(WITNESS);QkRope{rows:8192,qkv:wide(&p,0),q_weight:wide(&p,8),positions_i64:wide(&p,16),
        cos_sin:wide(&p,24),k_weight:wide(&p,32),query:wide(&p,40),key:wide(&p,48)}
}
#[test]
fn exact_original_arguments_and_independent_partial_tiles() {
    let c=observed();let l=c.build().unwrap();let expected=raw(WITNESS);
    assert_eq!(l.parameters.as_slice(),expected);assert_eq!(l.grid,[5120,1,1]);
    assert_eq!((l.block,l.dynamic_shared),([128,1,1],0));
    for(i,[at,n])in RANGES.into_iter().enumerate(){assert_eq!(l.argument(i).unwrap(),&expected[at as usize..(at+n)as usize]);}
    assert_eq!(l.argument(11),Err(Error::Arguments));
    for(rows,blocks)in[(1,2),(3,3),(16,10),(128,80),(2048,1280)] {
        let c=QkRope{rows,qkv:0x10000000,q_weight:0x20000000,positions_i64:0x30000000,
            cos_sin:0x40000000,k_weight:0x50000000,query:0x60000000,key:0x70000000};
        let l=c.build().unwrap();assert_eq!(l.grid,[blocks,1,1]);
        for(i,p)in[c.qkv,c.q_weight,c.positions_i64,c.cos_sin,c.k_weight,c.query,c.key].into_iter().enumerate(){assert_eq!(wide(&l.parameters,i*8),p);}
        assert_eq!(&l.parameters[56..60],&(rows*32).to_le_bytes());
        assert_eq!(&l.parameters[60..64],&(rows*8).to_le_bytes());
        assert_eq!(&l.parameters[64..],&[0u8;16]);
        assert_eq!((l.value,l.value_stride),(c.qkv+10240,6144));
    }
    // Shared read-only norm weights are safe; only writes require separation.
    assert!(QkRope{k_weight:c.q_weight,..c}.build().is_ok());
}
#[test]
fn invalid_index_extents_and_aliasing_writes_fail() {
    let c=observed();
    for rows in [0,349526,u32::MAX]{assert!(QkRope{rows,..c}.build().is_err());}
    for field in 0..7 {
        for bad in [0,17,(1u64<<57)-16,u64::MAX-15] {
            let mut x=c;
            match field {0=>x.qkv=bad,1=>x.q_weight=bad,2=>x.positions_i64=bad,
                3=>x.cos_sin=bad,4=>x.k_weight=bad,5=>x.query=bad,_=>x.key=bad}
            assert!(x.build().is_err());
        }
    }
    for bad in [c.qkv+16,c.q_weight,c.positions_i64,c.cos_sin,c.k_weight,c.key+16] {
        assert!(QkRope{query:bad,..c}.build().is_err());
    }
    assert!(QkRope{key:c.query+16,..c}.build().is_err());
}
#[test]
fn original_driver_resource_source_combo_grid_and_elf_agree() {
    let root=std::path::Path::new("/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r8");
    if !root.join("kernel-capture/module-326-61.cubin").is_file(){eprintln!("SKIP retained r8 absent; portable witnesses still run");return;}
    let script=r#"import ast,hashlib,json,re,sys
from pathlib import Path
r=Path(sys.argv[1]);name='triton_red_fused_1';found={}
for line in (r/'kernel-capture/cupti-326.jsonl').open('rb'):
 if not any(n in line for n in [name.encode(),b'"module_id":61',b'"correlation":217426',b'"correlation":224990']):continue
 d=json.loads(line);e=d['event']
 if e=='module' and d.get('module_id')==61:found['resource']=d
 if e=='module_bind' and d.get('module_id')==61:found['bind']=d
 if e=='function_bind' and d.get('module_id')==61 and d.get('name')==name:found['function']=d
 if e=='callback_api' and d.get('correlation')==217426 and d.get('domain')==1:found['api']=d
 if e=='launch' and d.get('correlation')==224990:found['launch']=d
 if e=='gpu_kernel' and d.get('correlation')==224990:found['gpu']=d
 if e=='module_unload' and d.get('module_id')==61 and 'launch' not in found:raise AssertionError('stale module')
 if len(found)==6:break
assert len(found)==6
assert found['resource']['saved']==found['resource']['api_domain']==1
assert found['resource']['api_correlation']==found['bind']['correlation']==217426
assert found['bind']['loaded_modules']==1 and found['api']['return']==0
assert found['function']['function']==found['launch']['function']==1691362032
path=found['bind']['source_file'];assert path.endswith('/KKC5KHXHSPN7IB4YDFHQOWGSC7I2CXSOOZKVTZNCHVJT3R4WE7WQ/'+name+'.cubin')
assert found['launch']['grid']==found['gpu']['grid']==[5120,1,1]
assert found['launch']['block']==found['gpu']['block']==[128,1,1]
assert found['launch']['dynamic_shared']==found['gpu']['dynamic_shared']==0
assert found['launch']['static_shared']==found['gpu']['static_shared']==0
assert found['launch']['name']==found['gpu']['name']==name
cache=r/'compiler-cache';manifest=[json.loads(l) for l in (cache/'manifest.jsonl').open()]
def artifact(suffix):
 row=next(x for x in manifest if x['source']==path[:-6]+suffix)
 data=(cache/row['object']).read_bytes();assert hashlib.sha256(data).hexdigest()==row['sha256']
 return data
metadata=json.loads(artifact('.json'));assert metadata['num_warps']==4 and metadata['shared']==0
assert metadata['global_scratch_size']==metadata['profile_scratch_size']==0
source=artifact('.source').decode();loc=re.search(r'loc\("([^"]+\.py)"',source).group(1)
row=next(x for x in manifest if x['source']==loc);python=(cache/row['object']).read_text()
assert hashlib.sha256(python.encode()).hexdigest()==row['sha256']=='a79f4f173f57875696d9b6020c1793ef95241d092d1c008c869fb59a82241dc8'
tree=ast.parse(python);fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
sig=[]
for node in ast.walk(fn):
 if isinstance(node,ast.Dict):
  for a,b in zip(node.keys,node.values):
   if isinstance(a,ast.Constant) and a.value=='signature':sig.append(ast.literal_eval(b))
assert list(sig[0].values())[:9]==['*bf16','*bf16','*i64','*bf16','*bf16','*bf16','*bf16','i32','i32']
# Original combo source and compiled tile extent qualify the separate ceilings.
assert 'num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)' in python
ir=artifact('.ttir').decode()
# This actual variant loops over 8 features at a time, not a full 128-feature
# head tile. Qualify the two 64-row grid divisions, independently of R0_BLOCK.
assert len(re.findall(r'arith.divsi %num_xblocks_[01], %c64_i32 : i32',ir))==2
assert ir.count('tt.make_range {end = 64 : i32, start = 0 : i32}')==2
module=r/'kernel-capture/module-326-61.cubin';sha=hashlib.sha256(module.read_bytes()).hexdigest()
assert hashlib.sha256(artifact('.cubin')).hexdigest()!=sha
p=bytearray(80)
for a in found['launch']['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
print(module,sha,p.hex())
"#;
    let output=std::process::Command::new("python3").args(["-c",script,root.to_str().unwrap()]).output().unwrap();
    assert!(output.status.success(),"{}",String::from_utf8_lossy(&output.stderr));
    let text=std::str::from_utf8(&output.stdout).unwrap();let f=text.split_whitespace().collect::<Vec<_>>();
    assert_eq!(f.len(),3);assert_eq!(f[1],CUBIN_SHA256);assert_eq!(f[2],WITNESS);
    let bytes=std::fs::read(f[0]).unwrap();let cubin=Cubin::parse(&bytes).unwrap();let k=cubin.kernel(ENTRY).unwrap();
    let mut ranges=k.parameters().map(|p|{let p=p.unwrap();(p.ordinal,[u32::from(p.offset),u32::from(p.bytes)])}).collect::<Vec<_>>();
    ranges.sort_by_key(|p|p.0);assert_eq!(ranges.iter().map(|p|p.1).collect::<Vec<_>>(),RANGES);
    let l=observed().build().unwrap();let args=(0..11).map(|i|l.argument(i).unwrap()).collect::<Vec<_>>();
    let mut cb=vec![0u8;4096];k.arguments(&mut cb,&args).unwrap();let base=k.parameter_base as usize;
    assert_eq!(&cb[base..base+80],&l.parameters);assert_eq!(k.shared_section_bytes,0);
}
