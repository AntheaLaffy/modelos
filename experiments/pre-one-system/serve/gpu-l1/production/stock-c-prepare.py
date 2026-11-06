#!/usr/bin/env python3
"""Build-time only: emit driver-API tables from the qualified ModelOS snapshot."""
import hashlib,json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
b=json.loads((root/'binding.json').read_text());assert b['batch_size']==1
snap=Path(b['snapshot']);s=json.loads((snap/'schedule.json').read_text())
q=json.dumps
lines=[f'#define MEMORY_FILE {q(str(snap/"memory.bin"))}',f'#define METADATA_GPU {s["metadata_gpu"]}ULL',f'#define PREFILL_GPU {s["prefill_metadata_gpu"]}ULL']
lines+=['static struct allocation allocations[]={']
for a in s['allocations']:lines.append('{%dULL,%dULL,%dULL,0},'%(a['gpu'],a['bytes'],a['blob_offset']))
lines+=['};']
frames=[('decode',s['nodes']),*sorted(s['frames'].items())];functions={};verified=set()
for _,nodes in frames:
 for n in nodes:
  path=n['module']['path']
  if path not in verified:
   assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==n['module']['sha256'],path
   verified.add(path)
  key=(n['module']['path'],n['entry']);old=functions.setdefault(key,[len(functions),0]);old[1]=max(old[1],n['shared'])
lines+=['static struct function functions[]={']
for (path,entry),(_,shared) in functions.items():lines.append('{%s,%s,%d,0,0},'%(q(path),q(entry),shared))
lines+=['};']
for fi,(_,nodes) in enumerate(frames):
 for ni,n in enumerate(nodes):
  for pi,p in enumerate(n['parameters']):lines.append('static unsigned char args_%d_%d_%d[]={%s};'%(fi,ni,pi,','.join(str(x) for x in bytes.fromhex(p['hex']))))
  lines.append('static struct parameter params_%d_%d[]={%s};'%(fi,ni,','.join('{%d,args_%d_%d_%d}'%(p['size'],fi,ni,pi)for pi,p in enumerate(n['parameters']))))
 lines.append('static struct node nodes_%d[]={'%fi)
 for ni,n in enumerate(nodes):
  lines.append('{%d,{%s},{%s},%d,%d,params_%d_%d},'%(functions[(n['module']['path'],n['entry'])][0],','.join(map(str,n['grid'])),','.join(map(str,n['block'])),n['shared'],len(n['parameters']),fi,ni))
 lines.append('};')
lines+=['static struct frame frames[]={']
for fi,(name,nodes) in enumerate(frames):lines.append('{%s,%d,nodes_%d,0},'%(q(name),len(nodes),fi))
lines.append('};')
(out/'stock-c-plan.h').write_text('\n'.join(lines)+'\n')
subprocess.run(['cc','-O3','-pthread','-Wall','-Wextra','-I'+str(out),str(Path(__file__).with_name('stock-c-server.c')),'-ldl','-o',str(out/'stock-c-server')],check=True)
print(out/'stock-c-server')
