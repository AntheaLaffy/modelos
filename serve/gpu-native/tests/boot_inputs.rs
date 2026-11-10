// SPDX-License-Identifier: MIT
//! Native bootstrap identity and core metadata are part of the product build.
#[test]
fn producer_paths_and_semantic_identity_admit_only_the_owned_native_pool() {
    let script = r#"
import json, struct, tempfile, subprocess
from pathlib import Path
from unittest.mock import patch
from serve.image.native_boot import prepare,promote
from serve.image.native_image import HEADER,emit_core
from serve.image.native_numerics import from_command
with tempfile.TemporaryDirectory() as t:
 root=Path(t);producer=root/'producer';producer.mkdir()
 tapes=[]
 for i in range(2):
  p=producer/f'tape-{i}';p.write_bytes(bytes([i]));tapes.append(p)
 context=dict(version=2,copy_class=0xcab5,channel=7)
 source=dict(pass_=True, captures=[dict(tape=str(p), dropped=0, exhaustions=0) for p in tapes], plan=dict(native_context=context))
 receipt=producer/'done.json';receipt.write_text(json.dumps(source))
 asset=root/'asset';manifest=promote(producer,asset)
 tapes=[Path(row['path']) for row in json.loads(manifest.read_text())['captures']]
 assert all(p.parent==producer for p in tapes)
 cfg=dict(directory=str(asset))
 owner=struct.pack('<8Q',1,0x600000,4<<30,0x4000000000,32<<30,11,12,7)
 def compile(a,out,**kw):
  assert a==tapes[0] and kw==dict(full=True,peer=tapes[1]);out.write_bytes(b'bootstrap');return dict(native_context=context)
 with patch('serve.image.native_boot.compile',side_effect=compile),patch('serve.image.native_boot.records',return_value=[(1,0,0,41,owner)]):
  plan,report=prepare(cfg,root/'build')
  assert plan.read_bytes()==b'bootstrap' and report['owner']['vram_bytes']==4<<30
  tapes[0].unlink()
  try:prepare(cfg,root/'build')
  except (ValueError,FileNotFoundError):pass
  else:raise AssertionError('missing capture accepted')
 numerical=from_command(json.dumps(['worker','--attention-backend','triton','--triton-attention-num-kv-splits','2']))
 configuration=dict(model_type='qwen3',num_hidden_layers=28,num_key_value_heads=8,head_dim=128,
  vocab_size=151936,max_position_embeddings=40960)
 # A catalog entry names the Image; its demand sizes KV inside the owned pool.
 model=dict(numerical=numerical,configuration=configuration,catalog=dict(name='Qwen3-0.6B',key=1),
  serving=dict(kv_tokens=8192),layout=dict(weights_bytes=1192429568,rope_bytes=40960*128*4))
 header=HEADER.pack(b'MOSNAT01',2,4096,*([4096]*7),bytes(32),bytes(32),bytes(32),228,29,1,2,bytes(32))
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
fn main(){assert_eq!(&IMAGE_ID.weights[..b"Qwen3-0.6B".len()],b"Qwen3-0.6B");
let mut image=Image::candidate(IMAGE_ID,IMAGE_BOUNDS);image.validate(IMAGE_ID).unwrap();
let mut backing=Box::<Instance<E>>::new_uninit();
let mut instance=unsafe{Instance::load_into(backing.as_mut_ptr(),image,E,Policy::RoundRobin).unwrap();backing.assume_init()};
assert_eq!(instance.admission_capacity(),SLOTS);
for i in 0..SLOTS {instance.admit(Admission{session:1,sharing_scope:0,request:i as u32+1,output:1,first_deadline:0,token_interval:0},&[1]).unwrap();}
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
