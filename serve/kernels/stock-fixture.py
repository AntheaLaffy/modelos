#!/usr/bin/env python3
"""Control: exact same production binary and arithmetic fixture under stock CUDA.

The driver recorder is builder-only. No part is linked into the kernel-only guest.
"""
import ctypes as c
import json
from pathlib import Path
import struct
import sys

run=Path(sys.argv[1]);repo=Path(__file__).resolve().parents[2]
binding=json.loads((repo/'docs/kernels/native-prefill-binding.json').read_text())
assert binding['entry']=='_fwd_kernel'
driver=c.CDLL('libcuda.so.1');ptr=c.c_void_p;u64=c.c_uint64

def call(name,args,*values):
    fn=getattr(driver,name);fn.argtypes=args;fn.restype=c.c_int
    status=fn(*values)
    if status:raise RuntimeError('%s: CUDA error %d'%(name,status))

checkpoint=c.CDLL(None).l1_checkpoint;checkpoint.argtypes=[c.c_char_p]
call('cuInit',[c.c_uint],0)
device=c.c_int();call('cuDeviceGet',[c.POINTER(c.c_int),c.c_int],c.byref(device),0)
ctx=ptr();call('cuCtxCreate_v2',[c.POINTER(ptr),c.c_uint,c.c_int],c.byref(ctx),0,device)
base=u64();n=binding['host_bytes']
call('cuMemAlloc_v2',[c.POINTER(u64),c.c_size_t],c.byref(base),n)
host=bytearray(n)
for name,b in binding['buffers'].items():
    start=b['offset'];size=b['bytes'];fill=b['fill_bf16']
    if fill:host[start:start+size]=struct.pack('<H',fill)*(size//2)
qo=binding['buffers']['qo_indptr']['offset'];struct.pack_into('<q',host,qo+8,128)
array=(c.c_ubyte*n).from_buffer(host)
call('cuMemcpyHtoD_v2',[u64,ptr,c.c_size_t],base,c.cast(array,ptr),n)
module=ptr();blob=Path(binding['cubin']).read_bytes();data=c.create_string_buffer(blob)
call('cuModuleLoadData',[c.POINTER(ptr),ptr],c.byref(module),c.cast(data,ptr))
fn=ptr();call('cuModuleGetFunction',[c.POINTER(ptr),ptr,c.c_char_p],c.byref(fn),module,binding['entry'].encode())
call('cuFuncSetAttribute',[ptr,c.c_int,c.c_int],fn,8,binding['source_launch']['shared'])
values=[(c.c_ubyte*size).from_buffer_copy((base.value+value if pointer else value).to_bytes(size,'little')) for offset,size,value,pointer,name in binding['bindings']]
params=(ptr*len(values))(*[c.cast(x,ptr) for x in values])
checkpoint(b'before_production_prefill')
row=binding['source_launch']
call('cuLaunchKernel',[ptr,*([c.c_uint]*7),ptr,c.POINTER(ptr),c.POINTER(ptr)],fn,*row['grid'],*row['block'],row['shared'],None,params,None)
call('cuCtxSynchronize',[])
checkpoint(b'after_production_prefill')
# Observe the actual driver ABI bank after completion, including the Blackwell
# generic global-memory descriptor referenced by cbuf0[0x358].
sys.path.insert(0,str(repo/'serve/gpu-l1'))
from decode import records
from normalize import find_qmd,bits
qmds=[]
for event in records(run/'events.bin'):
    if event['kind']==8:
        for offset,qmd,address in find_qmd(event['data'],True):
            if bits(qmd,1136,1128)==row['registers'] and bits(qmd,1279,1248)==1 and bits(qmd,1295,1280)==16:
                qmds.append(qmd)
assert qmds
qmd=qmds[-1];cb_gpu=(bits(qmd,1375,1344)<<6)|(bits(qmd,1394,1376)<<38)
# CUDA memcpy rejects driver-internal allocation pointers. Reuse the captured
# SGLang small-copy kernel (64-bit tuple specialization) to observe those bytes.
inv=json.loads((repo/'docs/kernels/inventory.json').read_text())
copy_source=next(r for r in inv['triton'] if r['name']=='_small_copy_kernel' and r['constants'].get('(6,)') in ('(64, 64, 64)',[64,64,64]))
copy_path=Path(inv['run'])/('module-%d-%d.cubin'%(copy_source['pid'],copy_source['module_id']))
copy_module=ptr();copy_data=c.create_string_buffer(copy_path.read_bytes())
call('cuModuleLoadData',[c.POINTER(ptr),ptr],c.byref(copy_module),c.cast(copy_data,ptr))
copy_fn=ptr();call('cuModuleGetFunction',[c.POINTER(ptr),ptr,c.c_char_p],c.byref(copy_fn),copy_module,b'_small_copy_kernel')
def observe_internal(address,destination,count):
    assert count%8==0 and count<=1024*1024
    args=[u64(address),u64(0),u64(0),u64(destination),u64(0),u64(0),
          c.c_uint(count//8),c.c_uint(0),c.c_uint(0),c.c_uint(count//8),c.c_uint(1),c.c_uint(1),
          *[c.c_uint(0) for _ in range(6)],u64(0),u64(0)]
    parameters=(ptr*len(args))(*[c.cast(c.pointer(a),ptr) for a in args])
    call('cuLaunchKernel',[ptr,*([c.c_uint]*7),ptr,c.POINTER(ptr),c.POINTER(ptr)],copy_fn,1,(count+2047)//2048,1,128,1,1,0,None,parameters,None)
    call('cuCtxSynchronize',[])
cb=(c.c_ubyte*2048)()
observe_internal(cb_gpu,base.value+0x80000,len(cb))
call('cuCtxSynchronize',[])
call('cuMemcpyDtoH_v2',[ptr,u64,c.c_size_t],c.cast(cb,ptr),base.value+0x80000,len(cb))
(run/'runtime-cbuf.bin').write_bytes(bytes(cb))
code_gpu=(bits(qmd,1055,1024)<<4)|(bits(qmd,1076,1056)<<36)
from inventory import elf_sections
text=elf_sections(Path(binding['cubin']))[0]['.text.'+binding['entry']]['data']
observe_internal(code_gpu-128,base.value+0x80000,len(text)+128)
code_with_prefix=(c.c_ubyte*(len(text)+128))()
call('cuMemcpyDtoH_v2',[ptr,u64,c.c_size_t],c.cast(code_with_prefix,ptr),base.value+0x80000,len(code_with_prefix))
prefix=bytes(code_with_prefix)[:128];code=bytes(code_with_prefix)[128:]
(run/'runtime-code-prefix.bin').write_bytes(prefix)
(run/'runtime-text.bin').write_bytes(bytes(code))
import hashlib
runtime_text={'prefix_hex':prefix.hex(),'gpu_address':code_gpu,'bytes':len(code),'cubin_text_sha256':hashlib.sha256(text).hexdigest(),
              'gpu_text_sha256':hashlib.sha256(bytes(code)).hexdigest(),'equal':bytes(code)==text,
              'different_byte_count':sum(a!=b for a,b in zip(bytes(code),text))}
(run/'runtime-abi.json').write_text(json.dumps({'runtime_text':runtime_text,'cbuf_gpu':cb_gpu,'qmd_hex':qmd.hex(),'fixture_base':base.value,'uniform_descriptor_0x358':struct.unpack_from('<Q',bytes(cb),0x358)[0]},indent=2)+'\n')
o=binding['buffers']['O_Extend'];out=(c.c_uint16*(o['bytes']//2))()
call('cuMemcpyDtoH_v2',[ptr,u64,c.c_size_t],c.cast(out,ptr),base.value+o['offset'],o['bytes'])
bad=[(i,x) for i,x in enumerate(out) if x!=0x3f80]
result={'pass':not bad,'words':len(out),'bad_count':len(bad),'bad_first':bad[:8],'binding':binding['cubin_sha256'],'boundary':'stock CUDA control; not ModelOS'}
(run/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
call('cuModuleUnload',[ptr],copy_module);call('cuModuleUnload',[ptr],module);call('cuMemFree_v2',[u64],base);call('cuCtxDestroy_v2',[ptr],ctx)
checkpoint(b'released')
raise SystemExit(0 if result['pass'] else 1)
