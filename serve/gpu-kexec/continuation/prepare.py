#!/usr/bin/env python3
"""Reuse qualified DPS/TMA code; expose existing start_pos and arena selection."""
from pathlib import Path
import hashlib,json,shutil,subprocess
r=Path(__file__).resolve().parents[3];out=Path('/workspaces/kexec/continuation');out.mkdir(exist_ok=True)
s=Path('/workspaces/kexec/dps/tma/resident.cu').read_text()
assert hashlib.sha256(Path('/workspaces/kexec/dps/tma/resident.cubin').read_bytes()).hexdigest()=='ea02e753672298af991efe00d786f762876bdb1a673a9d2892b10ff75ce3fcb3'
assert s.count('    p.start_pos = 0;')==1
s=s.replace('    p.start_pos = 0;','    p.start_pos = command[4];')
a='    dps_bridge_step(command, weights, scratch);'
assert s.count(a)==1
s=s.replace(a,'''    if (command[6] == 1) {
      dps_bridge_barrier(reinterpret_cast<unsigned *>(scratch + 0x3b10000));
      if (!blockIdx.x && !threadIdx.x) {
        command[17] = serial;
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(command + 1), "r"(serial) : "memory");
      }
    } else {
      dps_bridge_step(command, weights, scratch + (unsigned long long)command[7] * (64ULL << 20));
    }''')
(out/'continuation.cu').write_text(s)
for name in ['dps_arch.cuh','dps_scheduler.cuh','qwen-gpu.h']:shutil.copyfile(Path('/workspaces/kexec/dps/tma')/name,out/name)
cuda=Path('/workspaces/build/perf/cuda/nvidia/cu13')
cmd=[str(cuda/'bin/nvcc'),'--cubin','-arch=sm_120a','-std=c++20','-O3','--expt-relaxed-constexpr','--ptxas-options=-v','-DDPS_RING_BYTES=65536','-DDPS_SSTAGES=1','-DDPS_TRACE=0','-I'+str(out),'-I/workspaces/megakernel/qwen5090/megakernel_dynamic/cuda',str(out/'continuation.cu'),'-o',str(out/'continuation.cubin')]
p=subprocess.run(cmd,capture_output=True,text=True);(out/'compiler.log').write_text(p.stdout+p.stderr);p.check_returncode()
(out/'compiler.json').write_text(json.dumps(dict(command=cmd,source_sha256=hashlib.sha256(s.encode()).hexdigest(),cubin_sha256=hashlib.sha256((out/'continuation.cubin').read_bytes()).hexdigest(),scope='queue adapter and native start_pos only; unchanged upstream math/scheduler'),indent=2)+'\n')
