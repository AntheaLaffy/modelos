#!/usr/bin/env python3
"""Add phase timestamps to an owned copy of the L1 generator, not its lane files."""
import importlib.util
import subprocess
from pathlib import Path

repo=Path(__file__).resolve().parents[2]
out=Path('/workspaces/build/perf/l1')
out.mkdir(parents=True,exist_ok=True)
pin='c9dc6f8c6572ea453ef464835c96bcf2ff0ae7c0'
snapshot=out/'source'
for name in ['serve/gpu-l1/make-qwen.py','serve/qwen.h','serve/qwen_fp.c']:
    path=snapshot/name;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(subprocess.check_output(['git','show',f'{pin}:{name}'],cwd=repo))
spec=importlib.util.spec_from_file_location('l1_generator',snapshot/'serve/gpu-l1/make-qwen.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
header,source=m.generate(snapshot)
source=source.replace('extern "C" __attribute__((global))',
    'D void stamp(unsigned *q,unsigned i) {if(!lane()){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));((volatile unsigned long long *)(q+8))[i]=t;}}\nextern "C" __attribute__((global))')
source=source.replace('   q_begin(&model,state,token);','   stamp(queue,0);\n   q_begin(&model,state,token);\n   sync();stamp(queue,1);')
source=source.replace('   if(!lane())rms(state->xn', '   stamp(queue,2);\n   if(!lane())rms(state->xn')
source=source.replace('   if(!lane()) {\n    float best=', '   stamp(queue,3);\n   if(!lane()) {\n    float best=')
source=source.replace('  previous=current;', '  previous=current;')
source=source.replace('  if(!lane())asm volatile("st.release', '  stamp(queue,4);\n  if(!lane())asm volatile("st.release')
(out/'qwen-gpu.h').write_text(header);(out/'qwen-gpu.cu').write_text(source)
subprocess.run(['clang++','-x','cuda','--cuda-device-only','--cuda-gpu-arch=sm_90','-nocudainc','-nocudalib','-O2','-ffp-contract=off','-fno-math-errno','-ffreestanding','-S',str(out/'qwen-gpu.cu'),'-o',str(out/'qwen.ptx')],check=True)
subprocess.run(['/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13/bin/ptxas','-arch=sm_120','-v',str(out/'qwen.ptx'),'-o',str(out/'qwen.cubin')],check=True)
