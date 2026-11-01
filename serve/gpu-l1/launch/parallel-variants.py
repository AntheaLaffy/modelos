#!/usr/bin/env python3
"""Add a compiler-emitted resident wrapper to the witnessed cooperative geometry."""
import argparse,json,hashlib,re,sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));from image import sections,bits
from variants import field
p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('cubin',type=Path);p.add_argument('report',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
j=json.loads(a.manifest.read_text());sec=sections(a.cubin);r=json.loads(a.report.read_text())
assert j['cubin_sha256']==r['cubin_sha256']==hashlib.sha256(a.cubin.read_bytes()).hexdigest()
name='qwen_parallel_resident';n=copy.deepcopy(j['nodes'][0]);n['id']=1;n['entry']=name;n['next']=-1;n['code']=sec['.text.'+name].hex();n['constant0']=sec['.nv.constant0.'+name].hex()
m=re.search(r"Compiling entry function 'qwen_parallel_resident'.*?Used (\d+) registers",r['report'],re.S);assert m
# Rebind the actual register count; validate the witnessed shared-memory granule.
n['registers']=int(m[1]);n['shared_bytes']=int(re.search(r"Compiling entry function 'qwen_parallel_resident'.*?(\d+) bytes smem",r['report'],re.S)[1])
n['qmd_template']=field(bytes.fromhex(n['qmd_template']),1136,1128,n['registers']).hex()
assert bits(bytes.fromhex(n['qmd_template']),1162,1152)*128>=1024+n['shared_bytes'], 'new shared footprint requires a new QMD allocation'
j['kind']='captured CUDA Qwen parallel graph and cooperative persistent wrapper';j['nodes'].append(n)
j['adaptations']=['resident wrapper uses identical arithmetic and witnessed cooperative grid/block; shared memory differs by 8 bytes within the same allocated granule','global barrier counters live in private RM VRAM state arena']
a.output.write_text(json.dumps(j,indent=2)+'\n')
