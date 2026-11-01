"""Specialize CPU resource registration from an actual descriptor-lookup census.

Unknown SDK expressions are retained. Hardware validation is still required.
Only the L2-owned source copies may be edited.
"""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('variant');p.add_argument('tree',type=Path);p.add_argument('--apply',action='store_true');a=p.parse_args()
assert re.fullmatch('[a-z0-9-]+',a.variant)
tree=a.tree.resolve();assert tree.is_relative_to(Path('/workspaces/l2'))
root=Path('/workspaces/traces/l2/native')/a.variant
m=json.loads((root/'summary.json').read_text());assert m['passed']
seen={int(x['id'],16) for x in m['resource_classes'] if x.get('info_lookups',0)}
assert seen,'descriptor lookup census required, not just successful allocations'
path=tree/'src/nvidia/src/kernel/rmapi/resource_list.h'
subprocess.run(['git','-C',str(tree),'diff','--exit-code','--',str(path)],check=True)
s=path.read_text();rows=list(re.finditer(r'RS_ENTRY\(.*?\n\)\n',s,re.S));names={}
for row in rows:
 x=re.search(r'External Class\s*\*/\s*(\w+)',row[0]);assert x
 names[x[1]]=row
values={};expressions={}
for folder in [tree/'src/common/sdk/nvidia/inc',tree/'src/nvidia/inc']:
 for h in folder.rglob('*.h'):
  for name,expr in re.findall(r'^[ \t]*#[ \t]*define[ \t]+(\w+)[ \t]+([^\n]+)',h.read_text(errors='replace'),re.M):
   expr=expr.split('/*',1)[0].split('//',1)[0].strip();expressions.setdefault(name,expr)
while True:
 changed=False
 for name,expr in expressions.items():
  if name in values:continue
  expr=expr.strip('() ')
  n=re.fullmatch(r'(0x[0-9a-fA-F]+|\d+)[uUlL]*',expr)
  if n:values[name]=int(n[1],16 if n[1].lower().startswith('0x') else (8 if len(n[1])>1 and n[1].startswith('0') else 10));changed=True
  elif expr in values:values[name]=values[expr];changed=True
 if not changed:break
kept=[];dropped=[];unknown=[]
for name,row in names.items():
 if name not in values:unknown.append(name);kept.append(name)
 elif values[name] in seen:kept.append(name)
 else:dropped.append(name)
assert dropped and kept
result=dict(variant=a.variant,source_commit=subprocess.check_output(['git','-C',str(tree),'rev-parse','HEAD'],text=True).strip(),
 source_sha256=hashlib.sha256(s.encode()).hexdigest(),lookup_ids=sorted(hex(x) for x in seen),
 rows_before=len(rows),rows_after=len(kept),kept=[dict(name=n,id=hex(values[n]) if n in values else None) for n in kept],
 dropped=[dict(name=n,id=hex(values[n])) for n in dropped],unknown_retained=unknown,
 scope='Observed boot and fixed cubin. Descriptor queries, not general GPU/API support or all firmware objects.')
if a.apply:
 spans={row.span() for n,row in names.items() if n in dropped}
 for start,end in sorted(spans,reverse=True):s=s[:start]+s[end:]
 path.write_text(s);result['specialized_sha256']=hashlib.sha256(s.encode()).hexdigest()
 (root/'catalog-specialization.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
