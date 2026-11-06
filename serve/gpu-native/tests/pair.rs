// SPDX-License-Identifier: MIT
//! A partial or non-exact diagnostic pair must never count as completed.
#[test]
fn pair_requires_every_shape_and_both_cold_exact_responses() {
    let script = r#"
import copy,importlib
m=importlib.import_module('serve.gpu-native.gpu')
rows=[dict(batch=b,input=n,output=o,tokens=b*o,exact_tokens=True,exact_text=True,complete_ms=1)
      for b,n,o in [(1,128,128),(64,128,128),(1,64,1),(1,512,1)] for _ in range(2)]
a=dict(pass_=True,model_cases=rows);b=dict(pass_=True,cases=copy.deepcopy(rows))
first=dict(batch=1,input=128,output=128,tokens=128,exact_tokens=True,exact_text=True)
c=dict(pass_=True,cold=True,model_cases=[first],resume_to_first_token_s=2)
d=dict(pass_=True,cold=True,cases=[first],resume_to_first_token_s=1)
result=m.pair_summary(a,b,c,d)
assert result['pass_'] and result['diagnostic'] and len(result['warm_pairs'])==8
assert result['samples_per_shape']==2 and result['cold_pairs']==1
for key,value in [('pass_',False),('model_cases',rows[:-1]),('model_cases',[rows[0]]*8)]:
 bad=dict(a);bad[key]=value
 try:m.pair_summary(bad,b,c,d)
 except ValueError:pass
 else:raise AssertionError('incomplete pair accepted')
for key,value in [('exact_tokens',False),('exact_text',False),('tokens',127),('batch',2)]:
 bad=copy.deepcopy(b);bad['cases'][0][key]=value
 try:m.pair_summary(a,bad,c,d)
 except ValueError:pass
 else:raise AssertionError('non-exact or different warm pair accepted')
for bad in [dict(d,cold=False),dict(d,pass_=False),dict(d,cases=[]),dict(d,resume_to_first_token_s=0),
            dict(d,cases=[dict(first,exact_text=False)]),dict(d,cases=[dict(first,tokens=1)])]:
 try:m.pair_summary(a,b,c,bad)
 except ValueError:pass
 else:raise AssertionError('incomplete cold pair accepted')
import tempfile,json,hashlib
from pathlib import Path
with tempfile.TemporaryDirectory() as t:
 p=Path(t)/'cache.json'
 cache=dict(format='modelos-native-control-cache-v1',host_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            control_sha256={'kernel':'pin'},oracle_sha256='oracle',result=b)
 def write(value):
  p.write_text(json.dumps(value));return dict(manifest=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 assert m.cached_control(write(cache),{'kernel':'pin'},'oracle')==b
 for key,value in [('host_boot_id','another boot'),('control_sha256',{}),('oracle_sha256','different'),('result',dict(b,pass_=False))]:
  bad=dict(cache);bad[key]=value
  try:m.cached_control(write(bad),{'kernel':'pin'},'oracle')
  except ValueError:pass
  else:raise AssertionError('different control/session/corpus accepted')
 pin=write(cache);p.write_text('{}')
 try:m.cached_control(pin,{'kernel':'pin'},'oracle')
 except ValueError:pass
 else:raise AssertionError('changed control cache accepted')
"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", script])
        .current_dir(root)
        .status()
        .unwrap()
        .success());
}
