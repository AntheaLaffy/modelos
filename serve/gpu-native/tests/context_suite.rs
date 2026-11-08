// SPDX-License-Identifier: MIT
#[test]
fn context_freeze_bounds_records_and_preserves_context_and_owned_disk() {
    let code = r#"
import importlib, json, tempfile, struct
from pathlib import Path
m=importlib.import_module('serve.gpu-native.gpu')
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
 producer=dict(pass_=True, captures=[dict(dropped=0, exhaustions=0)] * 2, plan=dict(native_context=context))
 receipt=root/'producer.json';receipt.write_text(json.dumps(producer))
 original=root/'original';original.write_bytes(b'immutable diagnostic input')
 disk=root/'diagnostic.raw';original.rename(disk)
 plan=root/'plan.bin';manifest=root/'context.json'
 # Actual compiler order includes the private VA-domain record after root.
 domain=op(31,d=struct.pack('<9Q',1,1,4,0x40000,1,4096,(1<<47)-4096,1<<32,512<<20))
 good=before+domain+op(30,d=raw)+after
 def settings(data):
  plan.write_bytes(data)
  meta=dict(format='modelos-native-context-replay-v1', disk=str(disk), producer_receipt=str(receipt), plan=str(plan))
  manifest.write_text(json.dumps(meta))
  return dict(manifest=str(manifest))
 storage=root/'storage';storage.mkdir()
 frozen=m.freeze_context(settings(good),storage)
 target=Path(frozen['disk'])
 assert target.stat().st_ino == disk.stat().st_ino
 target.unlink();assert disk.is_file() # Removing the owned snapshot preserves input.
 for data in [before+after,before+op(30,d=raw)+op(30,d=raw)+after,
              before+op(30,d=raw[:-1])+after,
              before+op(30,d=raw)+after+b'bad',
              before+op(30,d=raw[:-8]+struct.pack('<Q',99))+after]:
  try:m.freeze_context(settings(data),storage)
  except ValueError:pass
  else:raise AssertionError('changed/unowned context admitted')
  assert not target.exists() and disk.is_file()
 # Compiler domain/ownership records can precede or follow the context;
 # their adjacency does not change the context ABI or snapshot ownership.
 frozen=m.freeze_context(settings(op(30,d=raw)+before+after),storage)
 assert Path(frozen['disk']).stat().st_ino == disk.stat().st_ino
 target.unlink();assert disk.is_file()
 # A model flag cannot upgrade the 8-byte component placeholder. Its exact
 # logical payload extent and all bytes must be present in the pinned disk.
 payload=b'MOSNAT01'+bytes(8184)
 header=bytearray(512);header[:8]=b'MOSGPU01';struct.pack_into('<I',header,16,1)
 struct.pack_into('<IIQQQII',header,24,3,0,0x100000000,len(payload),1,0,0)
 data=bytes(header)+payload
 disk=root/'model.raw';disk.write_bytes(data)
 model=dict(format='modelos-native-image-v1', bytes=len(payload))
 def model_settings(row):
  cfg=settings(good);meta=json.loads(manifest.read_text());meta['model']=row;manifest.write_text(json.dumps(meta))
  return dict(manifest=str(manifest))
 frozen=m.freeze_context(model_settings(model),storage)
 assert frozen['model']==model
 target.unlink()
 for bad in [dict(model, bytes=4096)]:
  try:m.freeze_context(model_settings(bad),storage)
  except ValueError:pass
  else:raise AssertionError('unbacked native model admitted')
  assert not target.exists()
"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", code])
        .current_dir(root)
        .status()
        .unwrap()
        .success());
}
