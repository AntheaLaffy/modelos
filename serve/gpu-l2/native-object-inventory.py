"""Attribute named RM text using an accepted image and its exact compiled pool.
Requires the archived source pin, core and final image; ambiguities stay unknown.
"""
from pathlib import Path
import subprocess,collections,json,hashlib,argparse,re
p=argparse.ArgumentParser(description=__doc__);p.add_argument("--variant",default="ga10x-fw");a=p.parse_args();assert re.fullmatch("[a-z0-9-]+",a.variant)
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
archive=Path('/workspaces/traces/l2/native')/a.variant
m=json.loads((archive/'measurement.json').read_text());summary=json.loads((archive/'summary.json').read_text());assert summary['passed'] and summary['counts']['overflow']==0
assert subprocess.check_output(['git','-C',str(nv),'rev-parse','HEAD'],text=True).strip()==summary['driver_commit'],'wrong source pin'
for args in (['diff','--quiet'],['diff','--cached','--quiet']):subprocess.run(['git','-C',str(nv),*args],check=True)
assert hashlib.sha256((build/'vmlinux').read_bytes()).hexdigest()==m['artifacts']['vmlinux']['sha256'],'wrong linked image'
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
linked_output=subprocess.check_output(['nm','-S','--defined-only',str(build/'vmlinux')],text=True)
linked_names={line.split()[-1] for line in linked_output.splitlines() if line.split()}
for line in linked_output.splitlines():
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
d=dict(variant=a.variant,driver=summary['driver_commit'],core_sha256=m['artifacts']['nvidia-core.o']['sha256'],vmlinux_sha256=m['artifacts']['vmlinux']['sha256'],method='Object symbol to unique source basename/group, then final linked RM-origin symbols; overlapping ranges counted once per group.',caveat='Lower-bound names only. Source basenames shared across groups are left ambiguous. Reused object-directory contents are not a count of retained objects. No baseline source attribution is claimed.',rows=rows,named_text_total=sum(x['text_bytes'] for x in rows),objects_read=len(objects))
assert sum(x['text_bytes'] for x in rows)==json.loads((archive/'rm-inventory.json').read_text())['candidate']['linked_named_rm_text_bytes'],'group sum differs from linked interval inventory'
# Label the counted resource classes using this source catalog and SDK values.
# A miss remains unknown; per-class counters do not cover internal memdescs.
catalog=re.findall(r'/\* External Class\s*\*/\s*(\w+),\s*/\* Internal Class\s*\*/\s*(\w+)',(nv/'src/nvidia/src/kernel/rmapi/resource_list.h').read_text())
values={};wanted={x for x,_ in catalog}
for h in (nv/'src/common/sdk/nvidia/inc').rglob('*.h'):
 for name,value in re.findall(r'^#define\s+(\w+)\s+\(?\s*(0x[0-9a-fA-F]+)[uUlL]*\b',h.read_text(errors='replace'),re.M):
  if name in wanted:
   if name in values:assert values[name]==int(value,16)
   values[name]=int(value,16)
labels=collections.defaultdict(list)
for name,internal in catalog:
 if name in values:labels[values[name]].append(dict(external=name,internal=internal))
d['resource_classes']=[dict(x,catalog_names=labels[int(x['id'],16)]) for x in summary['resource_classes'] if x['cpu_created'] or x['alloc_rpc']]
d['resource_count_caveat']='CPU ResourceServer creations and GSP function-103 class allocations only; not total memory/channel/firmware objects. Unknown names remain empty.'
looked_up={x['class_id'] for x in summary['method_lookups']}
exports=[]
for src in (nv/'src/nvidia/generated').glob('*.c'):
 text=src.read_text()
 for cls,n in re.findall(r'const struct NVOC_EXPORT_INFO __nvoc_export_info__(\w+)\s*=\s*\{\s*\.numEntries=\s*(\d+)',text):
  if not int(n) or '__nvoc_export_info__'+cls not in linked_names:continue
  clsid=int(re.search(r'#define\s+__nvoc_class_id_'+cls+r'\s+(0x[0-9a-fA-F]+)',src.with_suffix('.h').read_text())[1],16)
  body=re.search(r'static const struct NVOC_EXPORTED_METHOD_DEF __nvoc_exported_method_def_'+cls+r'\[\]\s*=\s*\{(.*?)\n\};',text,re.S)[1]
  exports.append(dict(class_name=cls,class_id=clsid,entries=int(n),handler_export_references=len(re.findall(r'&\w+__EXPORT',body)),source=str(src.relative_to(nv)),metadata_lookup_observed=clsid in looked_up))
d['linked_nonempty_export_tables']=sorted(exports,key=lambda x:x['class_name'])
d['export_scope']='Only final-linked nonempty NVOC exported-method tables. Source handler references are potential entries, not observed executions; actual-call census is separate.'
p=archive/'object-inventory.json';p.write_text(json.dumps(d,indent=2)+'\n');print(p, 'named_text_total',d['named_text_total'],'ambiguous',next((x['text_bytes'] for x in rows if x['group']=='ambiguous or unmapped'),0))
