// SPDX-License-Identifier: MIT
#[test]
fn native_byte_gate_rejects_truncated_duplicate_wrong_and_unfenced_output() {
    let code = r#"
import importlib,tempfile,hashlib,json,shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
m=importlib.import_module('serve.gpu-native.gpu')
with tempfile.TemporaryDirectory() as temporary:
 root=Path(temporary); expected=b'\x34\x12\x78\x56'; (root/'expected').write_bytes(expected)
 data=b'\xa5\xa5'+expected+b'\xa5\xa5'
 manifest=dict(cubin_sha256='a'*64,buffers=dict(output=dict(bytes=8)),grid=[3,16,1],output_payload=dict(offset=2,bytes=4,guard_byte=0xa5))
 validate=SimpleNamespace(validate=lambda root:manifest,digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest())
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
  # The same full-byte gate accepts RAM receipts obtained AFTER measurements,
  # not a guest-provided digest or an expected-output file substituted for it.
  ram=(prefix+'M6_NATIVE_RESULT kind=1 physical=100000 bytes=8 retained_ram=1\n'+suffix
       +extra.split('M6_NATIVE_WMMA_BYTES')[0]
       +'M6_NATIVE_RESULT kind=2 physical=200000 bytes=8 retained_ram=1\n'
       +'M6_NATIVE_WMMA_END release=3 expected=3\n')
  (root/'eval-boot.log').write_text(ram)
  calls=[]
  def qmp(command,arguments):
   assert command=='human-monitor-command'
   op,pa,size,path=shlex.split(arguments['command-line'])
   assert op=='pmemsave' and int(size)==8 and int(pa,16)in(0x100000,0x200000)
   calls.append(pa);Path(path).write_bytes(data);return ''
  vm=SimpleNamespace(run_dir=root,qmp=qmp)
  assert len(m.collect(vm))==2 and len(calls)==2
  assert m.compare(ram,dict(bundle=str(root)),reference,output_dir=root)['wmma']['exact_bytes']==4
  try:m.compare(ram,dict(bundle=str(root)),reference)
  except AssertionError:pass
  else:raise AssertionError('RAM receipt silently ignored')
  corrupted=data[:2]+b'\x00'+data[3:]
  (root/'native-output-1.bin').write_bytes(corrupted)
  receipt=json.loads((root/'native-output.json').read_text())
  receipt['outputs']['1']['sha256']=hashlib.sha256(corrupted).hexdigest()
  (root/'native-output.json').write_text(json.dumps(receipt))
  try:m.compare(ram,dict(bundle=str(root)),reference,output_dir=root)
  except AssertionError:pass
  else:raise AssertionError('matching hash bypassed the full CUDA byte comparison')
  for i,bad in enumerate([ram.replace('physical=100000','physical=80000000'),
                           ram.replace('physical=100000','physical=0'),
                           ram.replace('bytes=8 retained','bytes=65537 retained')]):
   bad_dir=root/str(i);bad_dir.mkdir();(bad_dir/'eval-boot.log').write_text(bad)
   forbidden=Mock(return_value='')
   try:m.collect(SimpleNamespace(run_dir=bad_dir,qmp=forbidden))
   except AssertionError:pass
   else:raise AssertionError('unsafe RAM range admitted')
   forbidden.assert_not_called()
  try:m.compare(log+extra.replace('release=3','release=2'),dict(bundle=str(root)),reference)
  except AssertionError:pass
  else:raise AssertionError('unfenced WMMA accepted')
  manifest['argmax']=dict(manifest,cubin_sha256='c'*64,shape=[9,151936])
  reference['argmax']=dict(output=str(root/'expected'),cpu_exact=True)
  try:m.compare(log+extra,dict(bundle=str(root)),reference)
  except AssertionError:pass
  else:raise AssertionError('required source argmax omitted')
  argmax=('M6_NATIVE_ARGMAX_BEGIN bytes=8 cubin='+('c'*64)+'\n'
          +'M6_NATIVE_ARGMAX_BYTES offset=0 hex='+data.hex()+'\n'
          +'M6_NATIVE_ARGMAX_END release=77 expected=77\n')
  assert m.compare(log+extra+argmax,dict(bundle=str(root)),reference)['argmax']['cpu_exact']
  try:m.compare(log+extra+argmax.replace('release=77','release=76'),dict(bundle=str(root)),reference)
  except AssertionError:pass
  else:raise AssertionError('unfenced source argmax accepted')
  reference['argmax']['cpu_exact']=False
  try:m.compare(log+extra+argmax,dict(bundle=str(root)),reference)
  except AssertionError:pass
  else:raise AssertionError('missing independent CPU argmax gate accepted')
  reference['argmax']['cpu_exact']=True
  # Distinct RAM receipts must resolve to the matching case, even when all
  # payload lengths coincide. Attention bytes cannot stand in for sampling.
  (root/'native-output-1.bin').write_bytes(data)
  receipt=json.loads((root/'native-output.json').read_text())
  receipt['outputs']['1']['sha256']=hashlib.sha256(data).hexdigest()
  argdata=b'\xa5\xa5\x99\x88\x77\x66\xa5\xa5'
  (root/'arg-reference').write_bytes(argdata[2:6])
  (root/'native-output-4.bin').write_bytes(argdata)
  receipt['outputs']['4']=dict(file='native-output-4.bin',physical=0x300000,bytes=8,
                             sha256=hashlib.sha256(argdata).hexdigest())
  (root/'native-output.json').write_text(json.dumps(receipt))
  reference['argmax']['output']=str(root/'arg-reference')
  arglog=('M6_NATIVE_ARGMAX_BEGIN bytes=8 cubin='+('c'*64)+'\n'
          +'M6_NATIVE_RESULT kind=4 physical=300000 bytes=8 retained_ram=1\n'
          +'M6_NATIVE_ARGMAX_END release=77 expected=77\n')
  assert m.compare(ram+arglog,dict(bundle=str(root)),reference,output_dir=root)['argmax']['exact_bytes']==4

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
