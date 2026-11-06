// SPDX-License-Identifier: MIT
#[test]
fn original_linear_inventory_freezes_source_tool_and_rejects_missing_evidence() {
    let code = r#"
import importlib,tempfile,json,pathlib
m=importlib.import_module('serve.gpu-native.matmul_inventory')
with tempfile.TemporaryDirectory() as t:
 root=pathlib.Path(t);tool=root/'tool';tool.mkdir()
 lib=tool/'capture.so';lib.write_bytes(b'host-only fake library; never executed')
 meta=dict(format='modelos-matmul-capture-tool-v1',pass_=True,
  library=dict(file='capture.so',sha256=m.digest(lib)),sources={str(p.relative_to(m.ROOT)):m.digest(p)
   for p in [m.ROOT/'serve/kernels/capture.c',m.ROOT/'serve/kernels/capture-elf.h']})
 manifest=tool/'capture.json';manifest.write_text(json.dumps(meta))
 config=dict(manifest=str(manifest),sha256=m.digest(manifest))
 storage=root/'storage';storage.mkdir();frozen=m.freeze(config,storage);m.admit(frozen)
 gpu=importlib.import_module('serve.gpu-native.gpu')
 oracle=root/'oracle';oracle.mkdir();data=oracle/'data';data.mkdir()
 gpu.oracle_script(oracle,data,dict(matmul_inventory=frozen))
 script=(oracle/'guest.sh').read_text()
 assert 'matmul_inventory.py produce' in script and 'LD_PRELOAD' not in script
 assert frozen['sha256'] in script and str(oracle/'worker-cache/tmp') in script
 assert (storage/'matmul-capture/capture.so').stat().st_ino==lib.stat().st_ino
 lib.write_bytes(b'changed')
 try:m.admit(frozen)
 except ValueError:pass
 else:raise AssertionError('mutable library accepted')
 out=root/'output';out.mkdir();records=[]
 for kind,n,k in m.LINEARS:
  for rows in ((1,3,5,16,64) if kind=='head' else m.ROWS):
   records.append(dict(event='launch',phase=f'{kind}:m{rows}:n{n}:k{k}',parameters=[dict(index=0,offset=0,size=8,hex='00'*8)]))
 log=out/'cupti-1.jsonl'
 log.write_text('\n'.join(map(json.dumps,records)))
 (out/'workload.json').write_text(json.dumps(dict(pass_=True,shapes=49)))
 result=m.summarize(out);assert result['pass_'] and len(result['launches'])==49
 (out/'inventory.json').unlink()
 log.write_text('\n'.join(map(json.dumps,records[:-1])))
 try:m.summarize(out)
 except ValueError:pass
 else:raise AssertionError('missing shape accepted')
 records[-1]['parameters'][0]['hex']=''
 log.write_text('\n'.join(map(json.dumps,records)))
 try:m.summarize(out)
 except ValueError:pass
 else:raise AssertionError('incomplete argument bytes accepted')
"#;
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", code])
        .current_dir(repo)
        .status()
        .unwrap()
        .success());
}
