#!/usr/bin/env python3
"""Quiescent CUDA VMM: alias replacement, access update and data readback."""
import ctypes as C,json,os,statistics,time
from pathlib import Path
P=C.c_void_p;U=C.c_uint64;Z=C.c_size_t
class Location(C.Structure):_fields_=[('type',C.c_int),('id',C.c_int)]
class Prop(C.Structure):_fields_=[('type',C.c_int),('requestedHandleTypes',C.c_int),('location',Location),('win32HandleMetaData',P),('allocFlags',C.c_ubyte*8)]
class Access(C.Structure):_fields_=[('location',Location),('flags',C.c_uint64)]
lib=C.CDLL('libcuda.so.1')
def call(name,*args):
 r=getattr(lib,name)(*args)
 if r:raise RuntimeError((name,r))
 return r
out=Path(os.environ['HW_RUN']);result=dict(pass_=False,boundary='quiescent stock CUDA VMM; unmap+map+setAccess; CPU API-return latency; synchronization and copy readback outside timing; no model/TCP or new GPU kernels')
try:
 call('cuInit',0);ctx=P();call('cuCtxCreate_v2',C.byref(ctx),0,0)
 prop=Prop(type=1,location=Location(1,0));gran=Z();rec=Z()
 call('cuMemGetAllocationGranularity',C.byref(gran),C.byref(prop),0);call('cuMemGetAllocationGranularity',C.byref(rec),C.byref(prop),1)
 result.update(minimum_granularity=gran.value,recommended_granularity=rec.value)
 n=gran.value;handles=[U(),U()];va=U();call('cuMemAddressReserve',C.byref(va),Z(n),Z(n),U(0),U(0));access=Access(Location(1,0),3)
 for i,h in enumerate(handles):
  call('cuMemCreate',C.byref(h),Z(n),C.byref(prop),U(0));call('cuMemMap',va,Z(n),Z(0),h,U(0));call('cuMemSetAccess',va,Z(n),C.byref(access),Z(1))
  call('cuMemsetD8_v2',va,C.c_ubyte(0x11*(i+1)),Z(16));call('cuCtxSynchronize');call('cuMemUnmap',va,Z(n))
 result['subpage_map_status']={}
 for small in [4096,65536]:
  if small<n:
   status=lib.cuMemMap(va,Z(small),Z(0),handles[0],U(0));result['subpage_map_status'][str(small)]=status
   if status==0:call('cuMemUnmap',va,Z(small))
 call('cuMemMap',va,Z(n),Z(0),handles[0],U(0));call('cuMemSetAccess',va,Z(n),C.byref(access),Z(1))
 rows=[]
 for i in range(208):
  t=time.monotonic_ns();call('cuMemUnmap',va,Z(n));a=time.monotonic_ns();call('cuMemMap',va,Z(n),Z(0),handles[(i+1)%2],U(0));b=time.monotonic_ns();call('cuMemSetAccess',va,Z(n),C.byref(access),Z(1));end=time.monotonic_ns()
  if i>=8:rows.append(dict(total=end-t,unmap=a-t,map=b-a,access=end-b))
 call('cuCtxSynchronize');buf=(C.c_ubyte*16)();call('cuMemcpyDtoH_v2',buf,va,Z(16));assert bytes(buf)==b'\x11'*16,bytes(buf).hex()
 result.update(samples=len(rows),bytes=n,data_readback=True,median_ns={k:statistics.median(r[k]for r in rows)for k in rows[0]},p99_ns={k:sorted(r[k]for r in rows)[198]for k in rows[0]},pass_=True)
 call('cuMemUnmap',va,Z(n));call('cuMemAddressFree',va,Z(n))
 for h in handles:call('cuMemRelease',h)
 call('cuCtxDestroy_v2',ctx)
except BaseException as e:result['error']=repr(e)
finally:(out/'cuda-remap.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result));raise SystemExit(0 if result['pass_']else 1)
