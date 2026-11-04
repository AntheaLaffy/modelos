#!/usr/bin/env python3
"""Pinned CUDA transfers, in a disposable stock Linux guest; no global writes."""
import ctypes as C,json,os,time
from pathlib import Path
c=C.CDLL('libcuda.so.1');P=C.c_void_p;U=C.c_uint64

def call(name,*args):
    code=getattr(c,name)(*args)
    if code:raise RuntimeError((name,code))

out=Path(os.environ['HW_RUN']);result={'boundary':'stock Linux 6.12.113 guest, driver 615.78.08; pinned CUDA async copies + stream synchronize; decimal GB/s; 256 MiB x 16; no overlap','rows':[]}
call('cuInit',0);dev=C.c_int();call('cuDeviceGet',C.byref(dev),0);ctx=P();call('cuCtxCreate_v2',C.byref(ctx),0,dev)
d=U();h=P();stream=P();n=256<<20
call('cuMemAlloc_v2',C.byref(d),C.c_size_t(n));call('cuMemHostAlloc',C.byref(h),C.c_size_t(n),0);C.memset(h,0x5a,n);call('cuStreamCreate',C.byref(stream),1)
try:
    for mrrs in json.loads(os.environ.get('HW_MRRS','[256,512,1024,2048,4096]')):
        # QEMU's integrated vfio endpoint may omit the PCIe capability.
        # The lock-owning host runner changes the physical endpoint instead.
        request=out/'mrrs-request.json';ack=out/'mrrs-ack.json'
        ack.unlink(missing_ok=True)
        tmp=request.with_suffix('.next');tmp.write_text(json.dumps({'mrrs':mrrs}));tmp.replace(request)
        deadline=time.monotonic()+10
        while not ack.exists():
            if time.monotonic()>deadline:raise TimeoutError('Host MRRS response')
            time.sleep(.02)
        row=json.loads(ack.read_text());assert row['mrrs_requested']==mrrs and 'error'not in row,row
        for direction in ['H2D','D2H']:
            def copy():
                if direction=='H2D':call('cuMemcpyHtoDAsync_v2',d,h,C.c_size_t(n),stream)
                else:call('cuMemcpyDtoHAsync_v2',h,d,C.c_size_t(n),stream)
            copy();call('cuStreamSynchronize',stream);t=time.monotonic_ns()
            for _ in range(16):copy()
            call('cuStreamSynchronize',stream);row[direction+'_GB_s']=n*16/((time.monotonic_ns()-t)/1e9)/1e9
        assert C.string_at(h,4096)==b'\x5a'*4096
        result['rows'].append(row);(out/'dma.json').write_text(json.dumps(result,indent=2)+'\n')
    observer=C.CDLL(None)
    if hasattr(observer,'hw_bar_map'):
        bar=P();observer.hw_bar_map.argtypes=[U,C.c_size_t,C.POINTER(P)]
        status=observer.hw_bar_map(d,C.c_size_t(n),C.byref(bar))
        result['BAR']={'map_status':status,'boundary':'CPU libc memmove, scratch CUDA allocation only, 16 MiB x4, sfence plus readback after writes; no model/TCP'}
        if not status:
            length=16<<20
            try:
                for direction in ['read','write']:
                    t=time.monotonic_ns()
                    for _ in range(4):
                        if direction=='read':C.memmove(h,bar,length)
                        else:C.memmove(bar,h,length)
                    observer.hw_bar_flush()
                    result['BAR'][direction+'_GB_s']=length*4/((time.monotonic_ns()-t)/1e9)/1e9
                call('cuMemcpyDtoHAsync_v2',h,d,C.c_size_t(length),stream);call('cuStreamSynchronize',stream)
                assert C.string_at(h,4096)==b'\x5a'*4096
            finally:result['BAR']['unmap_status']=observer.hw_bar_unmap()
        (out/'dma.json').write_text(json.dumps(result,indent=2)+'\n')
    result['complete']=True
    (out/'dma.json').write_text(json.dumps(result,indent=2)+'\n')
finally:
    call('cuStreamDestroy_v2',stream);call('cuMemFreeHost',h);call('cuMemFree_v2',d);call('cuCtxDestroy_v2',ctx)
