#!/usr/bin/env python3
"""Bind the qualified FP32 AlpinDale decoder and frozen tensor prefill to L1."""
import argparse,copy,hashlib,importlib.util,json,re,shutil,subprocess,sys
from pathlib import Path
R=Path('/workspaces/repository');parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path('/workspaces/build/gpu-serve/throughput/alpin-hybrid'));parser.add_argument('--blocks',type=int,choices=[128,170],default=128);parser.add_argument('--barrier',choices=['atomic','tree'],default='atomic');a=parser.parse_args();B=a.out;B.mkdir(parents=True,exist_ok=True);tools=R/'serve/gpu-l1/throughput'
sha=lambda f:hashlib.file_digest(Path(f).open('rb'),'sha256').hexdigest()
qualified=json.loads((R/'docs/gpu-serve/l1-throughput-alpin-fp32-inputs-checked.json').read_text());assert qualified['qualified'] and qualified['complete_equal_cases']==53
source=Path(qualified['provenance']['source'])
for f,h in qualified['provenance']['files'].items():assert sha(f)==h
meta=json.loads((R/'docs/gpu-serve/l1-throughput-tcp-persistent-public-result.json').read_text())['build_metadata']
frozen=Path('/workspaces/build/gpu-serve/throughput/alpin-prefill')
if not (frozen/'parallel.cubin').exists() or sha(frozen/'parallel.cubin')!=meta['files']['parallel.cubin']:
 subprocess.run([sys.executable,str(tools/'fast.py'),'--stage','tree64-reduce','--upload','--batch','--bf16-prefill','--out',str(frozen)],check=True)
 subprocess.run([sys.executable,str(tools/'rebind.py'),str(frozen)],check=True)
for name in ['parallel.cubin','parallel.cu','qwen-gpu.h']:assert sha(frozen/name)==meta['files'][name], 'prefill source/toolchain changed: '+name

original=(source/'csrc/kernel.cu').read_text();prefix=original[:original.index('__global__ void ldg_lm_head_phase1')]
fused=original[original.index('__global__ void ldg_lm_head_fused'):original.index('// Persistent (non-cooperative) decode kernel')];fused=fused[:fused.rfind('// =============================================================================')]
begin=original.index('__global__ void __launch_bounds__(LDG_BLOCK_SIZE, 1) ldg_decode_kernel_direct');end=original.index('// Device-side step update',begin);direct=original[begin:end]
fused=fused.replace('__global__ void ldg_lm_head_fused','__device__ void ldg_lm_head_fused');direct=direct.replace('__global__ void __launch_bounds__(LDG_BLOCK_SIZE, 1) ldg_decode_kernel_direct','__device__ void ldg_decode_kernel_direct')

if a.barrier=='tree':
 start=prefix.index('  __device__ void sync() {');end=prefix.index('\n  }\n};',start)+len('\n  }')
 tree=(tools/'tree-barrier.cuh').read_text();tree=tree[tree.index('D void sync(){')+len('D void sync(){'):tree.index('\nD void sync_bootstrap')];tree=tree[:tree.rfind('}')]
 prefix=prefix[:start]+'  __device__ void sync() {unsigned *grid_queue=counter;'+tree+'\n  }'+prefix[end:]

body=prefix+fused+direct
# CUDA headers stay at global scope; model helpers remain in their namespace.
headers='\n'.join(line for line in body.splitlines() if line.startswith('#include'))
body='\n'.join(line for line in body.splitlines() if not line.startswith('#include'));body=body.replace('__device__ void','__device__ __forceinline__ void')
wrapper=(tools/'alpin-l1.cuh').read_text();code=headers+'\n#include <stddef.h>\n#include "qwen-gpu.h"\nnamespace alpin {\n'+body+'\n}\n'+wrapper
shutil.copyfile(source/'LICENSE',B/'ALPIN-LICENSE');
(B/'parallel.cu').write_text(code);(B/'upstream-kernel.cu').write_text(original);shutil.copyfile(tools/'alpin-l1.cuh',B/'alpin-l1.cuh');shutil.copyfile(frozen/'qwen-gpu.h',B/'qwen-gpu.h');shutil.copyfile(frozen/'parallel.cubin',B/'prefill.cubin');shutil.copyfile(frozen/'parallel.cu',B/'prefill.cu')
flags=qualified['provenance']['producer']['flags'];flags=[f.replace('-DLDG_NUM_BLOCKS=128','-DLDG_NUM_BLOCKS='+str(a.blocks)) for f in flags if not f.startswith('-I')];nvcc=Path('/workspaces/build/perf/cuda/nvidia/cu13/bin/nvcc');cmd=[str(nvcc),'--cubin',*flags,'--ptxas-options=-v',str(B/'parallel.cu'),'-o',str(B/'parallel.cubin')]
p=subprocess.run(cmd,capture_output=True,text=True);(B/'compiler.log').write_text(p.stdout+p.stderr);print(p.stderr);p.check_returncode()
sys.path.insert(0,str(R/'serve/gpu-l1/launch'));from image import sections;from variants import field
sec=sections(B/'parallel.cubin');assert not sec.get('.nv.constant4') and not sec.get('.nv.constant2'),'additional constant-bank support required'
template=json.loads((frozen/'graph.json').read_text());nodes=[]
for i,(entry,grid,block) in enumerate([('alpin_relayout',128,256),('alpin_layers',a.blocks,512),('alpin_head',1280,384)]):
 n=copy.deepcopy(template['nodes'][0]);chunk=re.search("Compiling entry function '"+entry+"'.*?(?=Compiling entry function|$)",p.stderr,re.S)[0];regs=int(re.search(r'Used (\d+) registers',chunk)[1]);smem=re.search(r'(\d+) bytes smem',chunk);smem=int(smem[1]) if smem else 0
 n.update(id=i,entry=entry,next=i+1 if i<2 else -1,code=sec['.text.'+entry].hex(),constant0=sec['.nv.constant0.'+entry].hex(),registers=regs,shared_bytes=smem,grid=[grid,1,1],block=[block,1,1],source_module='alpin')
 q=bytes.fromhex(n['qmd_template']);q=field(q,1136,1128,regs);q=field(q,1162,1152,(1024+smem+127)//128);q=field(q,1279,1248,grid);q=field(q,1103,1088,block)
 if 1024+smem>16384:
  policy=json.loads((tools/'shared-policies.json').read_text())['large']
  for hi,lo,key in [(1168,1163,'min'),(1174,1169,'max'),(1180,1175,'target')]:q=field(q,hi,lo,policy[key])
 n['qmd_template']=q.hex();nodes.append(n)
n=copy.deepcopy(template['nodes'][0]);n.update(id=3,next=-1,source_module='prefill');nodes.append(n)
n=copy.deepcopy(next(n for n in template['nodes'] if n['entry']=='modelos_upload'));n.update(id=4,next=-1,source_module='prefill');nodes.append(n)
j=copy.deepcopy(template);j.update(kind='Qwen parallel hybrid: qualified AlpinDale FP32 decode with frozen tensor prefill',nodes=nodes,edges=[[0,1],[1,2]],max_batch=1,prefill_tile=64,prefill_root=3,timed_nodes=3,cubin_sha256=sha(B/'parallel.cubin'),modules={'alpin':sha(B/'parallel.cubin'),'prefill':sha(B/'prefill.cubin')},compiler_binding={'source':'AlpinDale qualified FP32 mode, unchanged helpers; kernel entry wrappers and KV data-layout conversion only','source_sha256':sha(source/'csrc/kernel.cu'),'prefill_source_sha256':meta['files']['parallel.cu'],'scope':'build only; stock mixed-prefill/decode token gate must pass'})
(B/'graph.json').write_text(json.dumps(j,indent=2)+'\n')
report={'stage':'alpin-hybrid','command':cmd,'report':p.stderr,'source_sha256':sha(B/'parallel.cu'),'cubin_sha256':sha(B/'parallel.cubin'),'max_batch':1,'prefill_tile':64,'upload':True,'dependencies':{n:sha(B/n) for n in ['upstream-kernel.cu','alpin-l1.cuh','prefill.cubin','prefill.cu','ALPIN-LICENSE']},'producer':qualified['provenance'],'prefill_root':3,'blocks':a.blocks,'barrier':a.barrier,'roots':{'decode':0,'prefill':3,'upload':4},'copy':'in-place token-major to head-major KV, one plane scratch; all copies included in runtime'}
(B/'parallel-compiler.json').write_text(json.dumps(report,indent=2)+'\n');print('ALPIN_HYBRID_BUILT',j['modules'])
