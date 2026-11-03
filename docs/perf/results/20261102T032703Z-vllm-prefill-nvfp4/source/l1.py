#!/usr/bin/env python3
"""L1's one-warp arithmetic under Linux, with device phase timestamps."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import time

def run(args):
    import torch
    from bench import Meter, save, percentile
    torch.cuda.init()
    cuda=C.CDLL('libcuda.so.1')
    def call(name,*values):
        status=getattr(cuda,name)(*values)
        if status:raise RuntimeError(f'{name}: CUDA error {status}')
    queue=torch.zeros(64,dtype=torch.int32,pin_memory=True)
    q=(C.c_uint32*64).from_address(queue.data_ptr())
    stamps=(C.c_uint64*5).from_address(queue.data_ptr()+32)
    gpuq=C.c_uint64();call('cuMemHostGetDevicePointer_v2',C.byref(gpuq),C.c_void_p(queue.data_ptr()),C.c_uint(0))
    path=Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')
    weights=torch.from_file(str(path),size=path.stat().st_size,dtype=torch.uint8).cuda()
    state=torch.empty(64*1024*1024,dtype=torch.uint8,device='cuda')
    logits=torch.empty(151936,dtype=torch.float32,device='cuda')
    torch.cuda.synchronize()
    module=C.c_void_p();function=C.c_void_p()
    cubin=Path('/workspaces/build/perf/l1/qwen.cubin')
    call('cuModuleLoad',C.byref(module),str(cubin).encode())
    call('cuModuleGetFunction',C.byref(function),module,b'qwen_persistent')
    values=[gpuq,C.c_uint64(weights.data_ptr()),C.c_uint64(state.data_ptr()),C.c_uint64(logits.data_ptr())]
    params=(C.c_void_p*4)(*(C.cast(C.pointer(v),C.c_void_p) for v in values))
    call('cuLaunchKernel',function,1,1,1,32,1,1,0,C.c_void_p(torch.cuda.current_stream().cuda_stream),params,None)
    seq=0;rows=[];cpu=time.process_time();start=time.monotonic()
    def step(token,position):
        nonlocal seq
        seq+=1;q[2]=token;q[3]=position
        begin=time.monotonic();q[0]=seq
        while q[1]!=seq:
            if time.monotonic()-begin>30:raise RuntimeError('L1 command did not complete')
            time.sleep(.00005)
        end=time.monotonic()
        if q[5]:raise RuntimeError(f'L1 invalid token/position {token}/{position}')
        ts=list(stamps)
        rows.append({'position':position,'input_id':token,'output_id':q[4], 'host_step_seconds':end-begin,
                     'device_globaltimer_ns':ts,'embedding_ns':ts[1]-ts[0],'layers_ns':ts[2]-ts[1],
                     'norm_head_ns':ts[3]-ts[2],'sampling_ns':ts[4]-ts[3], 'device_step_ns':ts[4]-ts[0]})
        return q[4]
    golden=json.loads(Path('docs/minimal-serve/reference.json').read_text())['cases'][0]
    got=[]
    try:
        with Meter() as meter:
            for pos,tok in enumerate(golden['input_ids']): tok=step(tok,pos)
            got.append(tok)
            for n in range(1,32):
                tok=step(tok,len(golden['input_ids'])+n-1);got.append(tok)
    finally:
        q[0]=0xffffffff
        torch.cuda.synchronize()
        call('cuModuleUnload',module)
    elapsed=time.monotonic()-start
    decode=rows[len(golden['input_ids']):]
    save(args.out/'l1-steps.json',{'steps':rows,'output_ids':got,'expected':golden['output_ids'][:32],
        'match':got==golden['output_ids'][:32],'elapsed_seconds':elapsed,'cpu_seconds':time.process_time()-cpu,
        'energy':meter.summary(),'cubin_sha256':hashlib.sha256(cubin.read_bytes()).hexdigest(),
        'boundary':'L1 generated arithmetic and 1 CTA/32 threads, phase-instrumented owned cubin, Linux CUDA setup; not kernel-only replay',
        'mean_device_step_seconds':sum(x['device_step_ns'] for x in decode)/len(decode)/1e9,
        'mean_layers_seconds':sum(x['layers_ns'] for x in decode)/len(decode)/1e9,
        'mean_head_seconds':sum(x['norm_head_ns'] for x in decode)/len(decode)/1e9,
        'mean_sampling_seconds':sum(x['sampling_ns'] for x in decode)/len(decode)/1e9,
        'host_step_p50_seconds':percentile([x['host_step_seconds'] for x in decode],.5),
        'host_step_p99_seconds':percentile([x['host_step_seconds'] for x in decode],.99)})
    if got!=golden['output_ids'][:32]:raise RuntimeError('L1 timed outputs mismatch')
