// SPDX-License-Identifier: MIT
#[test]
fn context_freeze_requires_the_exact_admitted_plan_and_owned_handoff() {
    let code = r#"
import importlib,json,tempfile,hashlib,struct
from pathlib import Path
m=importlib.import_module('serve.gpu-native.gpu')
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
op=lambda k,a=0,v=0,d=b'':struct.pack('<IIQQ',k,len(d),a,v)+d
with tempfile.TemporaryDirectory() as temp:
 root=Path(temp)
 keys=['version','client','device','subdevice','vas','channel','compute_class','token','arena_va','arena_bytes']
 context=dict(zip(keys,[2,1,2,3,4,5,0xcec0,0x40000002,0x40000000,65536]))
 context['arena_pages']=[0x400000000+i*4096 for i in range(16)]
 keys2=['fifo_offset','fifo_entries','userd_offset','error_va','error_bytes','error_physical','doorbell_physical','doorbell_bytes','copy_class','copy_handle']
 context.update(zip(keys2,[0,1024,8192,0x40010000,4096,0x400010000,0x80000000,65536,0xcab5,6]))
 raw=struct.pack('<36Q',*[context[k] for k in keys],*context['arena_pages'],*[context[k] for k in keys2])
 before=op(27,0x40000,1);after=op(28)+op(0)
 producer=dict(pass_=True,captures=[dict(dropped=0,exhaustions=0)]*2,
               plan=dict(native_context=context),plan_sha256=hashlib.sha256(before+after).hexdigest())
 receipt=root/'producer.json';receipt.write_text(json.dumps(producer))
 original=root/'original';original.write_bytes(b'immutable diagnostic input')
 disk=root/(digest(original)+'.raw');original.rename(disk)
 plan=root/'plan.bin';manifest=root/'context.json'
 good=before+op(30,d=raw)+after
 def settings(data):
  plan.write_bytes(data)
  meta=dict(format='modelos-native-context-replay-v1',disk=str(disk),disk_sha256=digest(disk),
            producer_receipt=str(receipt),producer_receipt_sha256=digest(receipt),
            plan=str(plan),plan_sha256=digest(plan))
  manifest.write_text(json.dumps(meta))
  return dict(manifest=str(manifest),sha256=digest(manifest))
 storage=root/'storage';storage.mkdir()
 frozen=m.freeze_context(settings(good),storage)
 target=Path(frozen['disk'])
 assert target.stat().st_ino==disk.stat().st_ino and digest(target)==digest(disk)
 target.unlink();assert disk.is_file() # Removing the owned snapshot preserves input.
 for data in [before+after,before+op(30,d=raw)+op(30,d=raw)+after,
              before+op(30,d=raw[:-1])+after,op(30,d=raw)+before+after,
              before+op(30,d=raw)+op(17)+after,
              op(27,0x50000,1)+op(30,d=raw)+after,
              before+op(30,d=raw)+after+b'bad',
              before+op(30,d=raw[:-8]+struct.pack('<Q',99))+after]:
  try:m.freeze_context(settings(data),storage)
  except ValueError:pass
  else:raise AssertionError('changed/unowned context admitted')
  assert not target.exists() and disk.is_file()
 # A model flag cannot upgrade the 8-byte component placeholder. Its exact
 # logical payload extent and all bytes must be present in the pinned disk.
 original_disk=disk
 payload=b'MOSNAT01'+bytes(8184)
 header=bytearray(512);header[:8]=b'MOSGPU01';struct.pack_into('<I',header,16,1)
 struct.pack_into('<IIQQQII',header,24,3,0,0x100000000,len(payload),1,0,0)
 data=bytes(header)+payload
 disk=root/(hashlib.sha256(data).hexdigest()+'.raw');disk.write_bytes(data)
 model=dict(format='modelos-native-image-v1',bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),manifest_sha256='0'*64)
 def model_settings(row):
  cfg=settings(good);meta=json.loads(manifest.read_text());meta['model']=row;manifest.write_text(json.dumps(meta))
  return dict(manifest=str(manifest),sha256=digest(manifest))
 frozen=m.freeze_context(model_settings(model),storage)
 assert frozen['model']==model
 target.unlink()
 for bad in [dict(model,bytes=4096),dict(model,sha256='1'*64),dict(model,manifest_sha256='bad')]:
  try:m.freeze_context(model_settings(bad),storage)
  except ValueError:pass
  else:raise AssertionError('unbacked native model admitted')
  assert not target.exists()
 disk=original_disk
 config=settings(good);disk.write_bytes(b'changed')
 try:m.freeze_context(config,storage)
 except ValueError:pass
 else:raise AssertionError('changed immutable input admitted')
"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", code])
        .current_dir(root)
        .status()
        .unwrap()
        .success());
}
