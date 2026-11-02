#!/usr/bin/env python3
"""AOT compile pinned DPS with a whole-request resident queue; no math edits."""
from pathlib import Path
import hashlib,json,shutil,subprocess
r=Path(__file__).resolve().parents[3];out=Path('/workspaces/kexec/dps')
up=Path('/workspaces/megakernel/qwen5090/megakernel_dynamic/cuda')
assert subprocess.check_output(['git','-C',str(up),'rev-parse','HEAD'],text=True).strip()=='5bb05f54c1339a8d1ccc8968ca2278772f38b120'
source=(up/'qwen_dps_megakernel.cu').read_text();source=source[:source.index('struct DeviceCaps')]+'\n} // namespace qwen\n'
old='__global__ void __launch_bounds__(BLOCK_THREADS, 1) qwen_dps_kernel(const __grid_constant__ Params p)'
assert source.count(old)==1;source=source.replace(old,'__device__ __forceinline__ void qwen_dps_kernel(const Params &p)')
wrapper=subprocess.check_output(['git','-C',str(r),'show','f6c17b61a0afd60097dbff1b121c9bb0e530bbb9:serve/megakernel/dps-l1-wrapper.cuh'],text=True)
old='  dps_bridge_step(command, weights, scratch);'
assert wrapper.count(old)==1
wrapper=wrapper.replace('void qwen_dps_request(', 'void qwen_dps_resident(')
wrapper=wrapper.replace(old,'''  unsigned previous = 0;
  for (;;) {
    unsigned serial;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(serial) : "l"(command) : "memory");
    } while (serial == previous);
    if (serial == 0xffffffffU) return;
    dps_bridge_step(command, weights, scratch);
    previous = serial;
  }''')
cuda=Path('/workspaces/build/perf/cuda/nvidia/cu13')
for mode in ['tma','emulated']:
 d=out/mode;d.mkdir(parents=True,exist_ok=True)
 for name in ['dps_arch.cuh','dps_scheduler.cuh']:
  text=(up/name).read_text()
  if mode=='emulated' and name=='dps_arch.cuh':
   text=text.replace('(__CUDA_ARCH__ >= 900)','(__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1200)').replace('(__CUDA_ARCH__ >= 1000)','(__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)')
  (d/name).write_text(text)
 (d/'resident.cu').write_text(source+wrapper)
 header=Path('/workspaces/megakernel/dps-l1-native/qwen-gpu.h')
 assert hashlib.sha256(header.read_bytes()).hexdigest()=='e411153896fe4235b90f1e3b9a6ece5a01329b2424e6d35671004aab4b3993cb'
 shutil.copyfile(header,d/'qwen-gpu.h')
 cmd=[str(cuda/'bin/nvcc'),'--cubin','-arch=sm_120a','-std=c++20','-O3','--expt-relaxed-constexpr','--ptxas-options=-v','-DDPS_RING_BYTES=65536','-DDPS_SSTAGES=1','-DDPS_TRACE=0','-I'+str(up),str(d/'resident.cu'),'-o',str(d/'resident.cubin')]
 p=subprocess.run(cmd,capture_output=True,text=True);(d/'compiler.log').write_text(p.stdout+p.stderr);p.check_returncode()
 (d/'compiler.json').write_text(json.dumps(dict(command=cmd,cubin_sha256=hashlib.sha256((d/'resident.cubin').read_bytes()).hexdigest(),source_sha256=hashlib.sha256((d/'resident.cu').read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),geometry={'grid':170,'block':320,'shared':81920},scheduler='upstream atomic',copy=mode),indent=2)+'\n')
