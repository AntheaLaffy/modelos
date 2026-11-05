#!/usr/bin/env python3
"""Package the witnessed L1 reference with DPS geometry and the converted image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

repo = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--native-copy', action='store_true')
parser.add_argument('--build',type=Path)
args = parser.parse_args()
base = args.build or Path('/workspaces/megakernel') / ('dps-l1-native' if args.native_copy else 'dps-l1')
cuda = Path('/workspaces/build/perf/cuda/nvidia/cu13')
root = base / 'root'
if not root.exists():
    def copy_input(src,dst):
        if Path(src).name in ('init','parallel.cubin','launch-reference'):return shutil.copyfile(src,dst)
        os.link(src,dst)
        return dst
    shutil.copytree('/workspaces/megakernel/dps-l1-native/root',root,symlinks=True,copy_function=copy_input)
golden = json.loads((repo / 'docs/minimal-serve/reference.json').read_text())
golden['cases'] += json.loads((repo / 'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases']
(base / 'golden.json').write_text(json.dumps(golden, indent=2) + '\n')
subprocess.run(['python3', str(repo / 'serve/gpu-l1/image.py'), 'golden', str(base / 'golden.json'), str(base / 'launch-golden.h')], check=True)
source = subprocess.check_output(['git','-C',str(repo),'show','43f1df1:serve/gpu-l1/launch/reference.c'],text=True)
source = source.replace('#include <unistd.h>', '''#include <unistd.h>
#include <time.h>
static int timing;
static uint64_t ticks(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec;}''')
source = source.replace('API(cuFuncGetAttribute);', 'API(cuFuncGetAttribute);API(cuFuncSetAttribute);')
source = source.replace('LOAD(cuFuncGetAttribute);', 'LOAD(cuFuncGetAttribute);LOAD(cuFuncSetAttribute);')
source = source.replace('printf("GRAPH_CALL %s status=%d\\n",#x,e);', 'if(!timing)printf("GRAPH_CALL %s status=%d\\n",#x,e);')
source = source.replace('static void point(const char *s){', 'static void point(const char *s){if(timing)return;')
source = source.replace('setbuf(stdout,NULL);', 'setbuf(stdout,NULL);timing=getenv("MEGA_TIMING")!=NULL;')
source = source.replace('names[0]="qwen_parallel"', 'names[0]="qwen_dps_request"')
source = source.replace('printf("GRAPH_KERNEL name=%s regs=%d smem=%d\\n",names[i],regs,smem);',
                        'CHECK(p_cuFuncSetAttribute(kernel[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,81920));printf("GRAPH_KERNEL name=%s regs=%d smem=%d\\n",names[i],regs,smem+81920);')
source = source.replace('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin', '/workspaces/megakernel/qwen3-fp16.bin')
source = source.replace('kernel[0],256,0', 'kernel[0],320,81920')
source = source.replace('grid=sms;block=256;', 'grid=sms;block=320;if(active<1)return 11;')
source = source.replace(',block,1,1,0,stream,args,NULL)', ',block,1,1,81920,stream,args,NULL)')
start = source.index(' if(qwen){\n  unsigned matched=0,serial=0;')
end = source.index('\n CHECK(p_cuGraphExecDestroy(executable))', start)
source = source[:start] + r'''
 if(qwen){
  struct sample {uint64_t cpu,gpu;uint32_t ids[128];} samples[4][6];
  unsigned matched=0,serial=0;volatile uint32_t *q=host;
  for(unsigned repeat=0;repeat<4;repeat++)for(unsigned c=0;c<6;c++){
   q[2]=l1_cases[c].inputs;q[3]=l1_cases[c].outputs;
   for(unsigned i=0;i<q[2];i++)q[128+i]=l1_cases[c].input[i];
   for(unsigned i=0;i<q[3];i++)q[512+i]=0xffffffffU;
   q[0]=++serial;__sync_synchronize();
   point("dps-request-ready");
   uint64_t begin=ticks();CHECK(p_cuGraphLaunch(executable,stream));CHECK(p_cuStreamSynchronize(stream));uint64_t end=ticks();
   point("dps-request-complete");
   samples[repeat][c].cpu=end-begin;
   samples[repeat][c].gpu=*(volatile uint64_t *)(q+14)-*(volatile uint64_t *)(q+12);
   for(unsigned i=0;i<q[3];i++){
    samples[repeat][c].ids[i]=q[512+i];
    if(q[512+i]!=l1_cases[c].output[i]){printf("DPS_BAD repeat=%u case=%u index=%u got=%u expected=%u\n",repeat,c,i,q[512+i],l1_cases[c].output[i]);return 7;}
    matched++;
   }
  }
  for(unsigned repeat=0;repeat<4;repeat++)for(unsigned c=0;c<6;c++){
   printf("FRAMEWORK_LINUX_CASE repeat=%u case=%u input=%u output=%u request_ns=%llu gpu_ns=%llu\n",repeat,c,l1_cases[c].inputs,l1_cases[c].outputs,(unsigned long long)samples[repeat][c].cpu,(unsigned long long)samples[repeat][c].gpu);
   printf("DPS_OUTPUT repeat=%u case=%u ids=",repeat,c);for(unsigned i=0;i<l1_cases[c].outputs;i++)printf("%s%u",i?",":"",samples[repeat][c].ids[i]);puts("");
  }
  printf("DPS_REFERENCE_PASS cases=6 repeats=4 tokens=%u requests=%u\n",matched,serial);
 }
''' + source[end:]
(base / 'reference.c').write_text(source)
subprocess.run(['gcc', '-O2', '-Wall', '-Wextra', '-I' + str(cuda / 'include'), '-I' + str(base),
                str(base / 'reference.c'), '-ldl', '-o', str(root / 'launch-reference')], check=True)
shutil.copyfile(base / 'parallel.cubin', root / 'parallel.cubin')
init = subprocess.check_output(['git','-C',str(repo),'show','43f1df1:serve/gpu-l1/launch/init.sh'],text=True)
old = 'L1_TRACE_DEVICE=/dev/vport0p1 L1_TRACE_DELTA=1 LD_PRELOAD=/recorder.so /launch-reference'
assert init.count(old) == 1
init = init.replace(old, '''case " $(cat /proc/cmdline) " in
 *" l1_reference_no_record=1 "*) MEGA_TIMING=1 /launch-reference ;;
 *) L1_TRACE_DEVICE=/dev/vport0p1 L1_TRACE_DELTA=1 LD_PRELOAD=/recorder.so /launch-reference ;;
esac''')
(root / 'init').write_text(init)
(root / 'init').chmod(0o755)
subprocess.run(['bash', '-c', 'find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > ../init.cpio.gz'], cwd=root, check=True)
paths = [base / 'parallel.cubin', root / 'launch-reference', root / 'recorder.so', base / 'init.cpio.gz']
(base / 'SHA256SUMS').write_text(''.join(hashlib.file_digest(p.open('rb'), 'sha256').hexdigest() + '  ' + str(p) + '\n' for p in paths))
print('DPS_L1_REFERENCE_READY', base)
