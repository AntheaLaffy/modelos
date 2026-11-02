#!/usr/bin/env python3
"""Bind ordinary compiler output to the recorded SM120 launch ABI; no code edits."""
import argparse,copy,hashlib,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'launch'))
from image import sections,bits
from variants import field
p=argparse.ArgumentParser();p.add_argument('build',type=Path);p.add_argument('--grid-multiplier',type=int,choices=[1,2,3],default=1);p.add_argument('--block',type=int,choices=[128,256,512],default=256);p.add_argument('--template',type=Path,default=Path('/workspaces/repository/serve/gpu-l1/launch/graph-parallel.json'));a=p.parse_args();j=json.loads(a.template.read_text());sec=sections(a.build/'parallel.cubin');report=json.loads((a.build/'parallel-compiler.json').read_text());nodes=[]
assert a.block==256 or report.get('prefill_backend') not in ('tf32x3','bf16x3'), 'tensor prefill uses eight-warp CTAs'
entries=['qwen_parallel','qwen_parallel_resident']+(['modelos_upload'] if report.get('upload') else [])
for i,name in enumerate(entries):
 n=copy.deepcopy(j['nodes'][0]);n['id']=i;n['entry']=name;n['next']=-1;n['code']=sec['.text.'+name].hex();n['constant0']=sec['.nv.constant0.'+name].hex()
 chunk=re.search("Compiling entry function '"+name+"'.*?(?=Compiling entry function|$)",report['report'],re.S)[0]
 n['registers']=int(re.search(r'Used (\d+) registers',chunk)[1]);n['shared_bytes']=int(re.search(r'(\d+) bytes smem',chunk)[1]) if re.search(r'(\d+) bytes smem',chunk) else 0
 q=bytes.fromhex(n['qmd_template']);q=field(q,1136,1128,n['registers']);q=field(q,1162,1152,(1024+n['shared_bytes']+127)//128)
 if 1024+n['shared_bytes']>16384:
  policy=json.loads((Path(__file__).parent/'shared-policies.json').read_text())['large']
  for hi,lo,key in [(1168,1163,'min'),(1174,1169,'max'),(1180,1175,'target')]:q=field(q,hi,lo,policy[key])
 n['grid']=[j['nodes'][0]['grid'][0]*a.grid_multiplier,1,1];n['block']=[a.block,1,1]
 q=field(q,1279,1248,n['grid'][0]);q=field(q,1103,1088,a.block)
 n['qmd_template']=q.hex();nodes.append(n)
j['kind']='captured CUDA Qwen parallel graph and cooperative persistent wrapper; compiler-bound throughput variant';j['max_batch']=report.get('max_batch',1);j['prefill_tile']=report.get('prefill_tile',16);j['fused_qkv']=report.get('fused_qkv',False);j['nodes']=nodes;j['cubin_sha256']=hashlib.sha256((a.build/'parallel.cubin').read_bytes()).hexdigest();j['compiler_binding']={'sha256':hashlib.sha256((a.build/'parallel-compiler.json').read_bytes()).hexdigest(),'stage':report['stage'],'policy':'unchanged captured geometry/argument ABI; fresh compiler code, constants, register count and shared-memory allocation; no instruction patch','capture_template_sha256':hashlib.sha256(a.template.read_bytes()).hexdigest()};(a.build/'graph.json').write_text(json.dumps(j,indent=2)+'\n')
