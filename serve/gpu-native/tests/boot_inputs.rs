// SPDX-License-Identifier: MIT
//! Device bootstrap inputs are independent of the selected model.
#[test]
fn producer_paths_preserve_device_bootstrap_inputs() {
    let script = r#"
import json, struct, tempfile
from pathlib import Path
from unittest.mock import patch
from serve.image.native_boot import prepare,promote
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

"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", script])
        .current_dir(root)
        .status()
        .unwrap()
        .success());
}
