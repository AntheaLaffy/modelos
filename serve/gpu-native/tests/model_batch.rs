// SPDX-License-Identifier: MIT
//! Reject incomplete batch diagnostics and preserve the earliest divergence
//! across requests. This exercises protocol boundaries, not model arithmetic.
#[test]
fn batch_reference_selection_and_mismatch_boundaries() {
    let script = r#"
import importlib,copy
m=importlib.import_module('serve.gpu-native.model_check')
b1=dict(batch=1,input_length=128,outputs=128,input_ids=list(range(128)),output_ids=list(range(128,256)))
b64=dict(batch=64,input_length=128,outputs=128,input_ids=[[b*128+i for i in range(128)] for b in range(64)],output_ids=[[10000+b*128+i for i in range(128)] for b in range(64)])
ref=dict(cases=[b1,b64])
assert m.choose_case(ref)==(b1['input_ids'],b1['output_ids'])
assert m.choose_case(ref,64)==(b64['input_ids'],b64['output_ids'])
for field in ('input_ids','output_ids'):
 for mutate in (lambda x:x.pop(),lambda x:x[0].pop(),lambda x:x[0].__setitem__(0,True),lambda x:x[0].__setitem__(0,-1)):
  bad=copy.deepcopy(b64);mutate(bad[field])
  try:m.choose_case([bad],64)
  except ValueError:pass
  else:raise AssertionError('incomplete batch64 reference accepted')
for batch in (0,2,65):
 try:m.choose_case(ref,batch)
 except ValueError:pass
 else:raise AssertionError('unsupported batch accepted')
e=b64['output_ids'];a=copy.deepcopy(e);a[0][13]+=1;a[63][1]+=1
assert m.first_difference(a,e)==(1,63)
assert m.first_difference(e,e)==(None,None)
assert m.first_difference([x[:1] for x in a],e)==(None,None) # partial progress is not final acceptance
assert a!=e
"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", script])
        .current_dir(root)
        .status()
        .unwrap()
        .success());
}

#[test]
fn frozen_control_configuration_is_explicit_and_cannot_be_reinterpreted() {
    let script = r#"
import importlib,json
m=importlib.import_module('serve.gpu-native.linear_check')
from serve.image.native_numerics import from_command,validate,oracle_arguments
valid=['python','-m','sglang.launch_server','--attention-backend','triton','--triton-attention-num-kv-splits','2']
assert m.control_maximum(json.dumps(valid))==2
n=from_command(json.dumps(valid))
assert validate(n)==n and oracle_arguments(n)==valid[-4:]
assert validate(dict(n,original_command=json.dumps(valid)+'\n'))['max_kv_splits']==2
# Real legacy receipt freeze/verify preserves policy, retires obsolete fields.
import tempfile
from pathlib import Path
oracle=importlib.import_module('serve.gpu-native.model_oracle')
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);model=root/'model';model.mkdir();storage=root/'storage';storage.mkdir()
 files=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json']
 for name in files:(model/name).write_text('fixture')
 source=dict(format='modelos-native-uncaptured-inputs-v1',numerical=dict(n,configuration_sha256='retired'),model=dict(directory=str(model),files=files),cases=[dict(batch=1,input_length=1,outputs=1,text=['test'],input_ids=[[1]])])
 manifest=root/'oracle.json';manifest.write_text(json.dumps(source))
 frozen=oracle.freeze(dict(manifest=str(manifest)),storage)
 assert frozen['numerical']==n
 assert json.loads(Path(frozen['manifest']).read_text())['numerical']==n
 assert oracle.verify(frozen)==source['cases']
 assert json.loads(manifest.read_text())['numerical']==source['numerical']
for key,value in [('max_kv_splits', 8), ('backend', 'flashinfer')]:
 bad=dict(n);bad[key]=value
 try:validate(bad)
 except ValueError:pass
 else:raise AssertionError('changed numerical identity accepted')
# An Image carries its own worker's split count (1d331761); zero is no policy.
assert m.control_maximum(json.dumps(valid[:-1]+['8']))==8
for argv in [valid[:-1],valid+['--attention-backend','triton'],['python'],{},{'argv':valid},['python','--attention-backend','flashinfer','--triton-attention-num-kv-splits','2'],valid[:-1]+['0']]:
 try:m.control_maximum(json.dumps(argv))
 except ValueError:pass
 else:raise AssertionError('different/ambiguous original numerical policy accepted')
"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", script])
        .current_dir(root)
        .status()
        .unwrap()
        .success());
}
