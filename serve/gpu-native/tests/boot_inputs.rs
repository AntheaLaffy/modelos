// SPDX-License-Identifier: MIT
//! Native bootstrap identity and core metadata are part of the product build.
#[test]
fn producer_pins_and_semantic_identity_admit_only_the_owned_native_pool() {
    let script = r#"
import hashlib,json,struct,tempfile,subprocess
from pathlib import Path
from unittest.mock import patch
from serve.image.native_boot import prepare,promote
from serve.image.native_image import HEADER,emit_core
from serve.image.native_numerics import from_command
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with tempfile.TemporaryDirectory() as t:
 root=Path(t);producer=root/'producer';producer.mkdir()
 tapes=[]
 for i in range(2):
  p=producer/f'tape-{i}';p.write_bytes(bytes([i]));tapes.append(p)
 context=dict(version=2,copy_class=0xcab5,channel=7)
 source=dict(pass_=True,captures=[dict(tape=str(p),sha256=digest(p),dropped=0,exhaustions=0) for p in tapes],plan=dict(native_context=context))
 receipt=producer/'done.json';receipt.write_text(json.dumps(source))
 asset=root/'asset';manifest=promote(producer,asset)
 tapes=[asset/row['file'] for row in json.loads(manifest.read_text())['captures']]
 cfg=dict(directory=str(asset),manifest_sha256=digest(manifest),plan_sha256=hashlib.sha256(b'bootstrap').hexdigest())
 owner=struct.pack('<8Q',1,0x600000,4<<30,0x4000000000,32<<30,11,12,7)
 def compile(a,out,**kw):
  assert a==tapes[0] and kw==dict(full=True,peer=tapes[1]);out.write_bytes(b'bootstrap');return dict(native_context=context)
 with patch('serve.image.native_boot.compile',side_effect=compile),patch('serve.image.native_boot.records',return_value=[(1,0,0,41,owner)]):
  plan,report=prepare(cfg,root/'build')
  assert plan.read_bytes()==b'bootstrap' and report['owner']['vram_bytes']==4<<30
  for changed in [dict(cfg,manifest_sha256='0'*64),dict(cfg,plan_sha256='0'*64)]:
   try:prepare(changed,root/'build')
   except ValueError:pass
   else:raise AssertionError('changed producer/plan pin accepted')
   assert not (root/'build/input.json').exists() and not (root/'build/plan.bin.next').exists()
  tapes[0].write_bytes(b'changed')
  try:prepare(cfg,root/'build')
  except ValueError:pass
  else:raise AssertionError('changed capture accepted')
 numerical=from_command(json.dumps(['worker','--attention-backend','triton','--triton-attention-num-kv-splits','2']))
 model=dict(numerical=numerical,layout=dict(weights_bytes=1192429568,rope_bytes=40960*128*4))
 header=HEADER.pack(b'MOSNAT01',2,4096,*([4096]*7),bytes([1])*32,bytes([3])*32,bytes([2])*32,228,29,1,2,bytes.fromhex(numerical['configuration_sha256']))
 emit_core(model,header,4<<30,root/'image.rs')
 for pool in [64<<20,1<<30,True,4.0*(1<<30)]:
  try:emit_core(model,header,pool,root/'bad.rs')
  except ValueError:pass
  else:raise AssertionError('unowned/insufficient native capacity admitted')
 code='''#![allow(dead_code)]
#[path="'''+str(Path('serve/core/src/objects.rs').resolve())+'''"]mod objects;use objects::*;
include!("image.rs");
struct E;impl Engine for E {
fn load(&mut self,_:&Image)->Result<()>{Ok(())}
fn reserve(&mut self,_:Work,_:&[u32],_:u32)->Result<()>{Ok(())}
fn run_batch(&mut self,_:Phase,_:&[Work],_:&mut[u32])->Result<()>{Err(Error::Engine)}
fn release(&mut self,_:Work)->Result<()>{Ok(())}
fn unload(&mut self)->Result<()>{Ok(())}
fn prefix(&mut self,_:PrefixOp,_:Work)->Result<()>{Err(Error::Engine)}
}
fn main(){assert_eq!(IMAGE_ID.weights,[1;32]);assert_eq!(IMAGE_ID.code,[2;32]);
let mut image=Image::candidate(IMAGE_ID,IMAGE_BOUNDS);image.validate(IMAGE_ID).unwrap();
let mut instance=Instance::load(image,E,Policy::RoundRobin).unwrap();assert_eq!(instance.admission_capacity(),64);
for i in 0..64 {instance.admit(Admission{session:1,sharing_scope:0,request:i+1,output:1,first_deadline:0,token_interval:0},&[1]).unwrap();}
assert_eq!(instance.available_admissions(),0);}
'''
 (root/'check.rs').write_text(code)
 subprocess.run(['rustc','--edition=2021','-O',str(root/'check.rs'),'-o',str(root/'check')],check=True)
 subprocess.run([str(root/'check')],check=True)
"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", script])
        .current_dir(root)
        .status()
        .unwrap()
        .success());
}
