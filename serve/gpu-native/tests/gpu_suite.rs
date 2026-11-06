// SPDX-License-Identifier: MIT
#[test]
fn native_byte_gate_rejects_truncated_duplicate_wrong_and_unfenced_output() {
    let code = r#"
import importlib,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
m=importlib.import_module('serve.gpu-native.gpu')
with tempfile.TemporaryDirectory() as temporary:
 root=Path(temporary); expected=b'\x34\x12\x78\x56'; (root/'expected').write_bytes(expected)
 data=b'\xa5\xa5'+expected+b'\xa5\xa5'
 manifest=dict(cubin_sha256='a'*64,buffers=dict(output=dict(bytes=8)),grid=[3,16,1],output_payload=dict(offset=2,bytes=4,guard_byte=0xa5))
 validate=SimpleNamespace(validate=lambda root:manifest)
 prefix='M6_NATIVE_AFFINE_PASS words=1739 matched=1739 guards=1 release=1\nM6_NATIVE_STAGE2_BEGIN bytes=8 cubin='+('a'*64)+'\n'
 chunk='M6_NATIVE_BYTES offset=0 hex='+data.hex()+'\n'
 suffix='M6_NATIVE_STAGE2_END release=2 expected=2\n'
 with patch.object(m,'fixture_module',return_value=validate):
  assert m.compare(prefix+chunk+suffix,dict(bundle=str(root)),dict(output=str(root/'expected')))['exact_bytes']==4
  failures=[prefix+suffix,prefix+chunk+chunk+suffix,prefix+chunk+suffix.replace('release=2','release=1'),prefix+chunk.replace(data.hex(),(b'\x00'+data[1:]).hex())+suffix,prefix+chunk.replace(data.hex(),(data[:2]+b'\x00'+data[3:]).hex())+suffix]
  for log in failures:
   try:m.compare(log,dict(bundle=str(root)),dict(output=str(root/'expected')))
   except AssertionError:pass
   else:raise AssertionError('invalid byte/release evidence accepted')
  manifest['wmma']=dict(manifest,cubin_sha256='b'*64,shape=[5,256,1024])
  reference=dict(output=str(root/'expected'),wmma=dict(output=str(root/'expected'),cpu_exact=True))
  log=prefix+chunk+suffix
  try:m.compare(log,dict(bundle=str(root)),reference)
  except AssertionError:pass
  else:raise AssertionError('required WMMA case omitted')
  extra=('M6_NATIVE_WMMA_BEGIN bytes=8 cubin='+('b'*64)+'\n'
         +'M6_NATIVE_WMMA_BYTES offset=0 hex='+data.hex()+'\n'
         +'M6_NATIVE_WMMA_END release=3 expected=3\n')
  assert m.compare(log+extra,dict(bundle=str(root)),reference)['wmma']['exact_bytes']==4
  try:m.compare(log+extra.replace('release=3','release=2'),dict(bundle=str(root)),reference)
  except AssertionError:pass
  else:raise AssertionError('unfenced WMMA accepted')

"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let result = std::process::Command::new("python3")
        .args(["-c", code])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(result.success());
}
