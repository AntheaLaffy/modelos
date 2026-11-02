"""Attribute the remaining named RM text for the frozen 2d20cb7 profile.
Requires that profile's compiled object pool; ambiguous basenames stay unknown.
"""
from pathlib import Path
import subprocess,collections,json,hashlib
repo=Path('/workspaces/repository');nv=Path('/workspaces/l2/reproduce/nvidia');build=Path('/workspaces/l2/reproduce/build')
paths=subprocess.check_output(['git','-C',str(nv),'ls-files','*.c','*.cpp','*.S'],text=True).splitlines();sources=collections.defaultdict(set)
for path in paths:
 q=Path(path);parts=q.parts
 if 'generated' in parts:group='generated NVOC'
 elif path.startswith('src/nvidia/src/kernel/gpu/'):
  group='gpu/'+parts[5]
 elif path.startswith('src/nvidia/src/libraries/'):group='libraries/'+parts[4]
 elif path.startswith('src/nvidia/src/kernel/'):group='kernel/'+parts[4]
 else:group='/'.join(parts[:4])
 sources[q.stem].add(group)
m=json.loads(Path('/workspaces/traces/l2/native/ga10x-fw/measurement.json').read_text())
if hashlib.sha256((nv/'kernel-open/nvidia/nv-kernel.o_binary').read_bytes()).hexdigest()!=m['artifacts']['nvidia-core.o']['sha256']:raise ValueError('object pool/core profile changed')
root=nv/'src/nvidia/_out/Linux_x86_64'
objects=[p for p in root.glob('*.o') if p.name!='nv-kernel.o'];byname=collections.defaultdict(set)
# One nm invocation avoids a process for each of the reused compilation products.
raw=subprocess.check_output(['nm','-A','-S','--defined-only',*[str(p) for p in objects]],text=True,stderr=subprocess.DEVNULL)
for line in raw.splitlines():
 left,sep,right=line.partition(':');q=right.split()
 if sep and len(q)==4 and q[2] in ('T','t'):byname[q[3]].update(sources.get(Path(left).stem,{'unmapped source object'}))
core=set()
for line in subprocess.check_output(['nm','-S','--defined-only',str(nv/'kernel-open/nvidia/nv-kernel.o_binary')],text=True).splitlines():
 q=line.split()
 if len(q)==4 and q[2] in ('T','t'):core.add(q[3])
intervals=collections.defaultdict(list);symbols=collections.Counter()
for line in subprocess.check_output(['nm','-S','--defined-only',str(build/'vmlinux')],text=True).splitlines():
 q=line.split()
 if len(q)!=4 or q[2] not in ('T','t') or q[3] not in core:continue
 groups=byname[q[3]];group=next(iter(groups)) if len(groups)==1 else 'ambiguous or unmapped'
 start=int(q[0],16);size=int(q[1],16);intervals[group].append((start,start+size));symbols[group]+=1
def union(v):
 end=total=0
 for x,y in sorted(v):
  if y>end:total+=y-max(x,end);end=y
 return total
rows=sorted([dict(group=k,text_bytes=union(v),function_symbols=symbols[k]) for k,v in intervals.items()],key=lambda x:-x['text_bytes'])
d=dict(driver='2d20cb7f8d79d0e1db750ccb6f830098330ed41c',method='Object symbol to unique source basename/group, then final linked RM-origin symbols; overlapping ranges counted once per group.',caveat='Lower-bound names only. Source basenames shared across groups are left ambiguous. Reused object-directory contents are not a count of retained objects. No baseline source attribution is claimed.',rows=rows,named_text_total=sum(x['text_bytes'] for x in rows),objects_read=len(objects))
p=Path('/workspaces/traces/l2/native/ga10x-fw/object-inventory.json');p.write_text(json.dumps(d,indent=2)+'\n');print(p, 'named_text_total',d['named_text_total'],'ambiguous',next((x['text_bytes'] for x in rows if x['group']=='ambiguous or unmapped'),0))
