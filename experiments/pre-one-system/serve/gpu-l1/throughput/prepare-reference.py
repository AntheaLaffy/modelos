#!/usr/bin/env python3
"""Package matched CUDA reference; trace checkpoints excluded from timed windows."""
import argparse,subprocess,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[3];B=Path('/workspaces/build/gpu-serve');p=argparse.ArgumentParser();p.add_argument('stage');a=p.parse_args();out=B/'throughput'/a.stage;out.mkdir(parents=True,exist_ok=True)
source=(R/'serve/gpu-l1/launch/reference.c').read_text().replace('#include "launch-golden.h"','#include "launch-golden.h"\n#include "perf-golden.h"\n#include <time.h>\nstatic uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000000000ULL+t.tv_nsec;}')
source=source.replace('unsigned matched=0,serial=0;volatile uint32_t *q=host;','unsigned matched=0,serial=0;volatile uint32_t *q=host;\n unsigned cases=sizeof(l1_cases)/sizeof(l1_cases[0]);')
source=source.replace('for(unsigned c=0;c<sizeof(l1_cases)/sizeof(l1_cases[0]);c++){','for(unsigned c=0;c<cases+1;c++){\n unsigned inputs=c<cases?l1_cases[c].inputs:128,outputs=c<cases?l1_cases[c].outputs:128;\n const unsigned *input=c<cases?l1_cases[c].input:l1_perf_cases[0].input,*output=c<cases?l1_cases[c].output:l1_perf_cases[0].output;')
source=source.replace('l1_cases[c].inputs+l1_cases[c].outputs-1','inputs+outputs-1').replace('position<l1_cases[c].inputs?l1_cases[c].input[position]','position<inputs?input[position]').replace('position+1>=l1_cases[c].inputs','position+1>=inputs').replace('position+1-l1_cases[c].inputs','position+1-inputs').replace('l1_cases[c].output[index]','output[index]')
old='''    if(device_graph){CHECK(p_cuGraphLaunch(parent_exec,stream));}else CHECK(p_cuGraphLaunch(executable,stream));char phase[64];snprintf(phase,sizeof(phase),"graph-launch-%u-issued",serial);point(phase);
    CHECK(p_cuStreamSynchronize(stream));snprintf(phase,sizeof(phase),"graph-launch-%u-complete",serial);point(phase);'''
new='''    uint64_t begin=now();int status=p_cuGraphLaunch(executable,stream);uint64_t submitted=now();if(status)return 20;
    if(serial<=2){char phase[64];snprintf(phase,sizeof(phase),"graph-launch-%u-issued",serial);point(phase);}
    if(p_cuStreamSynchronize(stream))return 21;uint64_t done=now();
    if(serial<=2){char phase[64];snprintf(phase,sizeof(phase),"graph-launch-%u-complete",serial);point(phase);}
    uint64_t gpu_ns=*(volatile uint64_t *)(q+14)-*(volatile uint64_t *)(q+12);
    printf("THROUGHPUT_CUDA_STEP case=%u position=%u inputs=%u output=%u cpu_ns=%llu submit_ns=%llu gpu_ns=%llu measured=%u\\n",c,position,inputs,outputs,(unsigned long long)(done-begin),(unsigned long long)(submitted-begin),(unsigned long long)gpu_ns,serial>2);'''
assert old in source;source=source.replace(old,new)
if a.stage in ('prefill','prefill-exact'):
 source=source.replace('p_cuMemAlloc_v2(&state,64UL<<20)','p_cuMemAlloc_v2(&state,512UL<<20)').replace('state+0x3b10000','state+0x1d100000').replace('logits=state+0x3c00000','logits=state+0x1e000000')
 old_submit='q[2]=position<inputs?input[position]:result;q[3]=position;q[0]=++serial;'
 new_submit=old_submit+'q[7]=0;q[8]=0;if(position<inputs){unsigned batch=inputs-position;if(batch>16)batch=16;q[7]=batch;q[8]=position+batch==inputs;for(unsigned t=0;t<batch;t++)q[2048+t]=input[position+t];position+=batch-1;}'
 assert old_submit in source;source=source.replace(old_submit,new_submit)

source=source.replace('printf("GRAPH_QWEN_PASS cases=5 tokens=%u steps=%u\\n",matched,serial);','printf("GRAPH_QWEN_PASS cases=6 tokens=%u steps=%u\\n",matched,serial);')
(out/'reference.c').write_text(source)
subprocess.run(['python3',str(R/'serve/gpu-l1/image.py'),'golden',str(R/'docs/gpu-serve/l1-parallel-128-reference.json'),str(out/'perf-golden.h')],check=True)
f=out/'perf-golden.h';f.write_text(f.read_text().replace('l1_','l1_perf_'))
shutil.copyfile(B/'launch/launch-golden.h',out/'launch-golden.h')
cuda=Path('/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13')
subprocess.run(['gcc','-O2','-Wall','-Wextra','-I'+str(cuda/'include'),'-I'+str(out),str(out/'reference.c'),'-ldl','-o',str(out/'launch-reference')],check=True)
root=B/'launch/root';shutil.copyfile(out/'launch-reference',root/'launch-reference');shutil.copyfile(out/'parallel.cubin',root/'parallel.cubin')
subprocess.run(['bash','-c','cd "$1"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(root),str(out/'init.cpio.gz')],check=True)
(out/'SHA256SUMS').write_text(subprocess.check_output(['sha256sum',str(out/'parallel.cubin'),str(out/'launch-reference'),str(out/'init.cpio.gz')],text=True))
print(out,flush=True)
