// SPDX-License-Identifier: MIT
#[test]
fn original_source_pack_uses_owned_boot_media_and_immutable_reference() {
    let code = r#"
import hashlib,importlib,json,tempfile
from pathlib import Path
from unittest.mock import patch
from serve.eval.artifacts import cleanup
m=importlib.import_module('serve.gpu-native.gpu')
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);source=root/'original.raw';source.write_bytes(b'original model source')
 metadata=root/'metadata.raw';metadata.write_bytes(b'historical diagnostic metadata')
 job=root/'job';job.mkdir();kernel=job/'bzImage';kernel.write_bytes(b'MZqueued canonical kernel')
 storage=root/'owned';storage.mkdir();(storage/'owner.json').write_text(json.dumps({'job':str(job)}))
 catalog=dict(disk_sha256=digest(source),disk_bytes=source.stat().st_size,sha256='7'*64)
 context=dict(source_catalog=catalog,disk=str(metadata),sha256=digest(metadata))
 config=dict(disk=str(source),sha256=digest(source),immutable=True)
 calls=[]
 def prepare(k,out,image):
  assert k==kernel and image==storage/'image.raw'
  calls.append((k,out,image));out.write_bytes(k.read_bytes()+image.read_bytes());return out
 for bad,c in [(dict(config,immutable=False),context),
               (dict(config,sha256='1'*64),context),
               (config,dict(context,source_catalog=dict(catalog,disk_bytes=1))),
               (config,dict(context,source_catalog=dict(catalog,sha256='invalid')))]:
  try:m.freeze_source_pack(bad,storage,c)
  except ValueError:pass
  else:raise AssertionError('unowned/changed pack admitted')
  assert not calls and list(storage.iterdir())==[storage/'owner.json']
 (storage/'image.raw').write_bytes(b'complete canonical Image with both GPU providers')
 with patch('serve.boot.disk.prepare',prepare):frozen=m.freeze_source_pack(config,storage,context)
 assert len(calls)==1 and frozen['profile']=='offload'
 target=Path(frozen['disk']);assert target.stat().st_ino==source.stat().st_ino
 assert frozen['firmware_sha256']==digest(Path(frozen['firmware_disk']))
 assert frozen['kernel_sha256']==digest(kernel) and digest(source)==config['sha256']
 assert Path(frozen['image_disk'])==storage/'image.raw'
 assert frozen['image_sha256']==digest(storage/'image.raw')
 # Replay rejects changes before creating/starting a guest; the real
 # immutable input verifier runs here, not a mock transport or GPU witness.
 source.write_bytes(b'changed source')
 config=dict(context=dict(context,source_pack=frozen))
 try:m.replay(job,config,{})
 except ValueError as error:assert 'changed' in str(error)
 else:raise AssertionError('mutated frozen source was replayed')
 assert not (job/'native-context').exists()
 exclusive=sum(p.stat().st_blocks*512 for p in [storage/'owner.json',storage/'image.raw',Path(frozen['firmware_disk'])])
 removed=cleanup(storage,job)
 assert not storage.exists() and source.read_bytes()==b'changed source' and metadata.is_file()
 assert removed['exclusive_allocated_bytes']==exclusive
print('SOURCE_PACK_FREEZE_PASS immutable hardlink, queued kernel, existing boot adapter, preboot mutation rejection, owned cleanup')
"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    assert!(std::process::Command::new("python3")
        .args(["-c", code])
        .current_dir(root)
        .status()
        .unwrap()
        .success());
}
