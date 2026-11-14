// SPDX-License-Identifier: MIT
#[test]
fn original_linear_inventory_freezes_source_tool_and_rejects_missing_evidence() {
    let code = r#"
import importlib,tempfile,json,pathlib
m=importlib.import_module('serve.gpu-native.matmul_inventory')
with tempfile.TemporaryDirectory() as t:
 root=pathlib.Path(t);tool=root/'tool';tool.mkdir()
 lib=tool/'capture.so';lib.write_bytes(b'host-only fake library; never executed')
 meta=dict(format='modelos-matmul-capture-tool-v1', pass_=True, library=dict(file='capture.so'), sources={str(p.relative_to(m.ROOT)): str(p) for p in [m.ROOT / 'serve/kernels/capture.c', m.ROOT / 'serve/kernels/capture-elf.h']})
 manifest=tool/'capture.json';manifest.write_text(json.dumps(meta))
 config=dict(manifest=str(manifest))
 storage=root/'storage';storage.mkdir();frozen=m.freeze(config,storage);m.admit(frozen)
 gpu=importlib.import_module('serve.gpu-native.gpu')
 oracle=root/'oracle';oracle.mkdir();data=oracle/'data';data.mkdir()
 gpu.oracle_script(oracle,data,dict(matmul_inventory=frozen))
 script=(oracle/'guest.sh').read_text()
 assert 'matmul_inventory.py produce' in script and 'LD_PRELOAD' not in script
 assert str(oracle / 'worker-cache/tmp') in script
 assert (storage/'matmul-capture/capture.so').stat().st_ino==lib.stat().st_ino
 (storage/'matmul-capture/capture.so').unlink()
 try:m.admit(frozen)
 except ValueError:pass
 else:raise AssertionError('missing library accepted')
 out=root/'output';out.mkdir();records=[]
 for kind,n,k in m.LINEARS:
  for rows in ((1,3,4,5,16,32,64) if kind=='head' else m.ROWS):
   records.append(dict(event='launch',phase=f'{kind}:m{rows}:n{n}:k{k}',parameters=[dict(index=0,offset=0,size=8,hex='00'*8)]))
 log=out/'cupti-1.jsonl'
 log.write_text('\n'.join(map(json.dumps,records)))
 (out/'workload.json').write_text(json.dumps(dict(pass_=True,shapes=75)))
 result=m.summarize(out);assert result['pass_'] and len(result['launches'])==75
 assert {4,32,2048,4096}.issubset(m.ROWS) and {4,32}.issubset(m.HEAD_ROWS)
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

#[test]
fn actual_function_handles_disambiguate_same_named_module_entries() {
    let code = r#"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <assert.h>
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
#include "capture-elf.h"
int main(void) {
 unsigned a[]={0,8},b[]={0,16,16,8},c[]={0,4,8,8,16,8};
 assert(modelos_bind_function_layout((void*)1,"same",24,0,a,1)==0);
 assert(modelos_bind_function_layout((void*)2,"same",42,16,b,2)==0);
 assert(find_kernel((void*)1,"same")->count==1);
 assert(find_kernel((void*)2,"same")->count==2);
 assert(find_kernel((void*)3,"same")==NULL);
 assert(modelos_bind_function_layout((void*)3,"same",30,0,c,3)==0);
 assert(find_kernel((void*)3,"same")->params[1].offset==8);
 assert(find_kernel((void*)3,"same")->params[2].size==8);
 assert(modelos_bind_function_layout((void*)3,"same",30,0,c,0)!=0);
 unsigned bad[]={4096,8};
 assert(modelos_bind_function_layout((void*)3,"same",30,0,bad,1)!=0);
 assert(find_kernel((void*)3,"same")->count==3);
 find_kernel((void*)1,"same")->module_id=31;
 bind_module_abi((void*)20,31);
 assert(bind_function_abi((void*)4,(void*)20,"same"));
 assert(find_kernel((void*)4,"same")->count==1);
 bind_module_abi((void*)20,32);
 assert(find_kernel((void*)4,"same")==NULL);
 return 0;
}
"#;
    let dir = std::env::temp_dir().join(format!("modelos-function-schema-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let include = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../kernels");
    let src = dir.join("check.c");
    let binary = dir.join("check");
    std::fs::write(&src, code).unwrap();
    assert!(std::process::Command::new("cc")
        .args([
            "-std=gnu11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-pthread",
            "-I"
        ])
        .arg(include)
        .arg(src)
        .arg("-o")
        .arg(&binary)
        .status()
        .unwrap()
        .success());
    assert!(std::process::Command::new(binary)
        .status()
        .unwrap()
        .success());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cuda_library_kernel_handles_use_the_matching_metadata_api() {
    let code = r#"
import ctypes as c,importlib
m=importlib.import_module('serve.gpu-native.matmul_inventory')
class Fn:
 def __init__(self,body):self.body=body
 def __call__(self,*args):return self.body(*args)
class Driver:pass
d=Driver()
d.cuFuncGetParamInfo=Fn(lambda *args:400)
def kernel_param(handle,index,offset,size):
 assert handle==0x12345678
 if index: return 1
 c.cast(offset,c.POINTER(c.c_size_t))[0]=0
 c.cast(size,c.POINTER(c.c_size_t))[0]=152
 return 0
def attr(output,kind,handle,device):
 assert device==0 and handle==0x12345678
 c.cast(output,c.POINTER(c.c_int))[0]={4:164,1:1024}[kind]
 return 0
d.cuKernelGetParamInfo=Fn(kernel_param);d.cuKernelGetAttribute=Fn(attr)
assert m.driver_layout(d,0x12345678)==([0,152],164,1024,'cuKernel')
d.cuKernelGetParamInfo=Fn(lambda *args:400)
try:m.driver_layout(d,0x12345678)
except ValueError as e:assert '400' in str(e) and 'cuKernel' in str(e)
else:raise AssertionError('invalid handles accepted as a complete empty layout')
"#;
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(std::process::Command::new("python3")
        .args(["-c", code])
        .current_dir(repo)
        .status()
        .unwrap()
        .success());
}
