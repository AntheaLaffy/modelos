#!/usr/bin/env python3
"""Create/build one isolated DPS variant from the pinned, untouched upstream."""
import argparse
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess

p=argparse.ArgumentParser()
p.add_argument('name')
p.add_argument('--parent')
p.add_argument('--sched',choices=('clc','atomic','static'),default='clc')
p.add_argument('--sms',type=int,default=170)
p.add_argument('--ring',type=int,default=65536)
p.add_argument('--threads',type=int,default=320)
p.add_argument('--generic-warps',action='store_true')
p.add_argument('--splits',type=int,default=8)
p.add_argument('--min-ctas',type=int,default=1)
p.add_argument('--profile',action='store_true')
p.add_argument('--chunk-divisor',type=int,default=1)
p.add_argument('--prefill-parallel',action='store_true')
p.add_argument('--sstages',type=int,default=1)
a=p.parse_args()
base=Path('/workspaces/megakernel')
up=base/'qwen5090/megakernel_dynamic'
out=base/'optimization'
(out/'configs').mkdir(parents=True,exist_ok=True)
assert subprocess.check_output(['git','-C',str(up),'rev-parse','HEAD'],text=True).strip()=='5bb05f54c1339a8d1ccc8968ca2278772f38b120'
subprocess.run(['git','-C',str(up),'diff','--quiet','HEAD','--'],check=True)
config=dict(name=a.name,parent=a.parent,sched=a.sched,sms=a.sms,threads=a.threads,generic=a.generic_warps,splits=a.splits,min_ctas=a.min_ctas,profile=a.profile,chunk_divisor=a.chunk_divisor,prefill_parallel=a.prefill_parallel,ring=a.ring,sstages=a.sstages,cluster=1)
if a.parent:
 parent=json.loads((out/'configs'/f'{a.parent}.json').read_text())
 axes=['sched','sms','threads','generic','splits','min_ctas','profile','chunk_divisor','prefill_parallel','ring','sstages','cluster']
 changed=[k for k in axes if config[k]!=parent.get(k,{'generic':False,'splits':8,'min_ctas':1,'profile':False,'chunk_divisor':1,'prefill_parallel':False}.get(k))]
 assert len(changed)==1,changed
 config['changed_axis']=changed[0]
else:config['changed_axis']='reference'
src=out/'sources'/a.name
src.mkdir(parents=True,exist_ok=True)
(src/'cuda').mkdir(exist_ok=True)
shutil.copyfile(up/'qwen_dps.py',src/'qwen_dps.py')
for f in (up/'cuda').iterdir():
 if f.suffix in ('.h','.cuh','.cpp','.cu','.py'):shutil.copyfile(f,src/'cuda'/f.name)
f=src/'cuda/qwen_dps_megakernel.cu';original=f.read_text();text=original
if a.sms!=170:
 assert a.sched in ('atomic','static'),'CLC does not expose an SM-count cap'
 old='(long long)caps.num_sms * caps.ctas_per_sm : total'
 assert text.count(old)==1
 text=text.replace(old,f'(long long)std::min(caps.num_sms, {a.sms}) * caps.ctas_per_sm : total')
 # Avoid adding a host standard-library dependency to the CUDA compilation.
 text=text.replace(f'std::min(caps.num_sms, {a.sms})',f'(caps.num_sms < {a.sms} ? caps.num_sms : {a.sms})')
if a.generic_warps:
 namespace={}
 exec((Path(__file__).parent/'dps-warps.py').read_text(),namespace)
 text=namespace['patch'](text,a.threads)
else:assert a.threads==320
if a.splits!=8:
 old='constexpr int ATTN_SPLITS     = 8;'
 assert text.count(old)==1
 text=text.replace(old,f'constexpr int ATTN_SPLITS     = {a.splits};')
if a.prefill_parallel:
 assert a.sched=='static' and not a.generic_warps
 namespace={}
 exec((Path(__file__).parent/'dps-prefill.py').read_text(),namespace)
 text=namespace['patch'](text)
if a.min_ctas!=1:
 old='__launch_bounds__(BLOCK_THREADS, 1)'
 assert text.count(old)==1
 text=text.replace(old,f'__launch_bounds__(BLOCK_THREADS, {a.min_ctas})')
if a.chunk_divisor!=1:
 assert a.generic_warps
 namespace={}
 exec((Path(__file__).parent/'dps-chunks.py').read_text(),namespace)
 text=namespace['patch'](text,a.chunk_divisor)
if a.profile:
 namespace={}
 exec((Path(__file__).parent/'dps-phases.py').read_text(),namespace)
 text=namespace['patch'](text)
f.write_text(text)
(out/'sources'/f'{a.name}.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='a/megakernel_dynamic/cuda/qwen_dps_megakernel.cu',tofile='b/megakernel_dynamic/cuda/qwen_dps_megakernel.cu')))
config['source']=str(src)
(out/'configs'/f'{a.name}.json').write_text(json.dumps(config,indent=2)+'\n')
if a.parent:
 parent_source=Path(parent['source'])
 same_code=(parent_source/'cuda/qwen_dps_megakernel.cu').read_text()==text
 same_compile=all(config[k]==parent.get(k,{'generic':False,'splits':8,'min_ctas':1,'profile':False,'chunk_divisor':1,'prefill_parallel':False}.get(k)) for k in ('ring','sstages','threads','generic','splits','min_ctas','profile'))
 if same_code and same_compile:
  for lib in (parent_source/'cuda').glob('qwen_dps_C*.so'):shutil.copyfile(lib,src/'cuda'/lib.name)
  print('DPS_VARIANT_REUSES_PARENT_BINARY',a.name,flush=True)
  raise SystemExit(0)
if a.sms==170 and a.ring==65536 and a.sstages==1 and not a.generic_warps and a.splits==8 and a.min_ctas==1 and not a.profile and a.chunk_divisor==1 and not a.prefill_parallel:
 for f in (up/'cuda').glob('qwen_dps_C*.so'):shutil.copyfile(f,src/'cuda'/f.name)
 print('DPS_VARIANT_REUSES_REFERENCE_BINARY',a.name,flush=True)
 raise SystemExit(0)
env=dict(os.environ,DPS_ARCH='120a',DPS_RING_BYTES=str(a.ring//a.chunk_divisor),DPS_SSTAGES=str(a.sstages),MAX_JOBS='4')
log=out/'sources'/f'{a.name}-build.log'
with log.open('w') as f:
 result=subprocess.run(['/workspaces/venvs/perf-vllm/bin/python','setup.py','build_ext','--inplace'],cwd=src/'cuda',env=env,stdout=f,stderr=subprocess.STDOUT)
assert result.returncode==0,log
# Object files are rebuildable and need not occupy the shared PVC after linking.
shutil.rmtree(src/'cuda/build',ignore_errors=True)
print('DPS_VARIANT_BUILT',a.name,config['changed_axis'],flush=True)
