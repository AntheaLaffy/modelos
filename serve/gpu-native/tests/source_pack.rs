// SPDX-License-Identifier: MIT
#[test]
fn original_source_pack_uses_owned_boot_media_and_immutable_reference() {
    let code = r#"
import importlib, json, tempfile
from pathlib import Path
from serve.eval.artifacts import cleanup
m=importlib.import_module('serve.gpu-native.gpu')
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);source=root/'original.raw';source.write_bytes(b'original model source')
 metadata=root/'metadata.raw';metadata.write_bytes(b'historical diagnostic metadata')
 job=root/'job';job.mkdir();kernel=job/'bzImage';kernel.write_bytes(b'MZqueued canonical kernel')
 storage=root/'owned';storage.mkdir();(storage/'owner.json').write_text(json.dumps({'job':str(job)}))
 catalog=dict(disk_bytes=source.stat().st_size)
 context=dict(source_catalog=catalog, disk=str(metadata))
 config=dict(disk=str(source), immutable=True)
 for bad,c in [(dict(config,immutable=False),context),
               (config,dict(context,source_catalog=dict(catalog,disk_bytes=1)))]:
  try:m.freeze_source_pack(bad,storage,c)
  except ValueError:pass
  else:raise AssertionError('unowned/changed pack admitted')
  assert list(storage.iterdir())==[storage/'owner.json']
 image=root/'canonical.raw';image.write_bytes(b'complete canonical Image with both GPU providers')
 (storage/'uefi.raw').write_bytes(kernel.read_bytes()+image.read_bytes())
 (storage/'owner.json').write_text(json.dumps(dict(job=str(job),image=str(image),firmware=str(storage/'uefi.raw'))))
 frozen=m.freeze_source_pack(config,storage,context)
 assert frozen['profile']=='offload' and Path(frozen['firmware_disk'])==storage/'uefi.raw'
 target=Path(frozen['disk']);assert target.stat().st_ino==source.stat().st_ino
 m.verify_source_pack(frozen)
 alias=root/'alias.raw';alias.symlink_to(source)
 try:m.verify_source_pack(dict(frozen,disk=str(alias)))
 except ValueError:pass
 else:raise AssertionError('replacement symlink accepted as immutable source')
 assert Path(frozen['image_disk'])==image and not (storage/'image.raw').exists()
 # Size changes are rejected before any guest or boot adapter is created.
 source.write_bytes(b'changed source')
 try:m.verify_source_pack(frozen)
 except ValueError:pass
 else:raise AssertionError('changed replay geometry accepted')
 try:m.freeze_source_pack(config,storage,context)
 except ValueError:pass
 else:raise AssertionError('wrong-sized source admitted')
 exclusive=sum(p.stat().st_blocks*512 for p in [storage/'owner.json',Path(frozen['firmware_disk'])])
 removed=cleanup(storage,job)
 assert not storage.exists() and source.read_bytes()==b'changed source' and metadata.is_file() and image.is_file()
 assert removed['exclusive_allocated_bytes']==exclusive
print('SOURCE_PACK_FREEZE_PASS immutable reference, queued kernel, existing boot adapter, preboot size rejection, owned cleanup')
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
