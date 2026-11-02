#!/usr/bin/env python3
"""Specialize NVOC exports from accepted metadata or actual-call censuses.

This specializes an isolated driver tree; it does not qualify other workloads.
Virtual tables and implementations referenced by internal callers are retained.
"""
import argparse,hashlib,json,re
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('class_name');p.add_argument('--tree',type=Path,required=True)
p.add_argument('--census',type=Path,required=True);p.add_argument('--source',required=True)
p.add_argument('--result',type=Path,required=True);p.add_argument('--handlers-only',action='store_true',help='retain queried metadata, remove unexecuted handler references');p.add_argument('--empty-unqueried',action='store_true',help='empty a table with no observed metadata query, preserving class/vtable');a=p.parse_args()
assert not(a.handlers_only and a.empty_unqueried)
assert re.fullmatch('[A-Za-z][A-Za-z0-9_]*',a.class_name)
root=a.tree.resolve();source=(root/a.source).resolve();assert source.is_relative_to(root/'src/nvidia/generated') and source.suffix=='.c'
c=json.loads(a.census.read_text());assert c['passed'] and c['counts']['overflow']==0
text=source.read_text();digest=lambda b:hashlib.sha256(b).hexdigest()
cls=int(re.search(r'#define\s+__nvoc_class_id_'+a.class_name+r'\s+(0x[0-9a-fA-F]+)',source.with_suffix('.h').read_text())[1],16)
lookups=[x for x in c['method_lookups'] if x['class_id']==cls]
assert lookups or a.empty_unqueried
if a.empty_unqueried:assert not lookups and not any(x['class_id']==cls for x in c.get('method_executions',[]))
needed={x['cmd'] for x in lookups};hits={x['cmd'] for x in lookups if x['hits']}
name='__nvoc_exported_method_def_'+a.class_name
start=text.index('static const struct NVOC_EXPORTED_METHOD_DEF '+name+'[]')
begin=text.index('\n{',start)+2;end=text.index('\n};',begin)
body=text[begin:end]
pattern=r'\n    \{\s*/\*\s*\[\d+\]\s*\*/.*?\n    \},?'
rows=list(re.finditer(pattern,body,re.S));assert rows and not re.sub(pattern,'',body,flags=re.S).strip()
ids=[int(re.search(r'/\*methodId=\*/\s*(0x[0-9a-fA-F]+)',x[0])[1],16) for x in rows]
assert ids==sorted(set(ids)) and hits<=set(ids)
if a.handlers_only or a.empty_unqueried:
 if not c.get('execution_census') or c['execution_census']['sites']!=3:raise ValueError('complete three-site invocation census required')
 if sum(x['calls'] for x in c['method_executions'])!=c['execution_census']['dispatches']:raise ValueError('incomplete invocation counts')
if a.handlers_only:
 needed={x['cmd'] for x in c['method_executions'] if x['class_id']==cls and x['calls']}
 if not needed<=set(ids):raise ValueError('executed command absent from export table')
 removed=[x[0] for x,cmd in zip(rows,ids) if cmd not in needed]
 if not removed:raise ValueError('no unused handlers to remove')
 keep=[]
 for row,cmd in zip(rows,ids):
  value=row[0]
  if cmd not in needed:
   value,n=re.subn(r'#if NVOC_EXPORTED_METHOD_DISABLED_BY_FLAG\([^\n]+\).*?#endif[^\n]*','        /*pFunc=*/      (void (*)(void)) NULL,',value,count=1,flags=re.S)
   if n!=1:raise ValueError('unexpected handler definition')
  keep.append(value)
else:
 keep=[x[0] for x,cmd in zip(rows,ids) if cmd in needed]
 assert (keep or a.empty_unqueried) and len(keep)<len(rows)
 removed=[x[0] for x,cmd in zip(rows,ids) if cmd not in needed]
new=text[:begin]+''.join(x.rstrip(',')+',' for x in keep)+text[end:]
info=re.search(r'(const struct NVOC_EXPORT_INFO __nvoc_export_info__'+a.class_name+r'\s*=\s*\{\s*\.numEntries=\s*)(\d+)',new)
assert info and int(info[2])==len(rows)
new=new[:info.start(2)]+str(len(keep))+new[info.end(2):]
wrappers=0
for row in removed:
 m=re.search(r'&([A-Za-z0-9_]+__EXPORT)',row)
 if not m or new.count(m[1])!=1:continue
 pattern=r'#if [^\n]+\nstatic NV_STATUS '+re.escape(m[1])+r'\([^\n]*\) \{\n.*?\n\}\n#endif[^\n]*\n'
 new,n=re.subn(pattern,'',new,flags=re.S);assert n==1,m[1];wrappers+=n
# Source and census hashes make the transformation auditable without raw tapes.
result=dict(class_name=a.class_name,nvoc_class_id=hex(cls),census_variant=c['variant'],census_driver=c['driver_commit'],census_sha256=digest(a.census.read_bytes()),source=str(source.relative_to(root)),before_sha256=digest(text.encode()),after_sha256=digest(new.encode()),before_entries=len(rows),after_entries=len(keep),removed_export_wrappers=wrappers,handlers_only=a.handlers_only,empty_unqueried=a.empty_unqueried,kept_handler_ids=[hex(x) for x in ids if x in needed],kept_ids=[hex(x) for x in ids if a.handlers_only or x in needed],before_lines=len(text.splitlines()),after_lines=len(new.splitlines()),scope=('Actual three-site CPU invocation census; preserve metadata rows and null unexecuted handlers. ' if a.handlers_only else 'No metadata queries observed for this table. ' if a.empty_unqueried else 'Observed metadata queries, including misses. ')+'Fixed init/cubin/2D/checked root cleanup only. Internal virtual tables and directly referenced implementations are unchanged.')
source.write_text(new);a.result.parent.mkdir(parents=True,exist_ok=True);a.result.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
