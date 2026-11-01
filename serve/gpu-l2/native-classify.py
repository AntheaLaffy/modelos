"""Compare accepted typed promotion contexts across fresh GPU guests."""
import hashlib,json,sys
from pathlib import Path
root=Path('/workspaces/traces/l2/native');tags=sys.argv[1:];assert len(tags)>=2
runs=[]
for tag in tags:
 d=json.loads((root/tag/'summary.json').read_text());assert d['passed'],tag
 c=json.loads((root/tag/'context.json').read_text());runs.append(c)
base=runs[0]['candidate_static']
assert all(r['candidate_static']==base for r in runs),'context shapes differ; classify variants separately'
changed=[]
for p,packet in enumerate(runs[0]['packets']):
 for i,e in enumerate(packet['entries']):
  for field in ('gpu_physical','gpu_virtual'):
   values=[r['packets'][p]['entries'][i][field] for r in runs]
   if len(set(values))>1:changed.append(dict(packet=p,buffer_id=e['id'],field=field,values=values))
changed_handles=[]
for p,packet in enumerate(runs[0]['packets']):
 for field in ('client','channel'):
  values=[r['packets'][p][field] for r in runs]
  if len(set(values))>1:changed_handles.append(dict(packet=p,field=field,values=values))
result=dict(runs=[dict(run=r['run'],log_sha256=r['log_sha256']) for r in runs],
 template_sha256=hashlib.sha256(json.dumps(base,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
 context_packets=len(base),entry_counts=[len(p['entries']) for p in base],candidate_static=base,changed_addresses=changed,changed_handles=changed_handles,
 classification=dict(template='engine, entry order, buffer roles, lengths, physical attributes, init/nonmapped flags for this GPU/firmware/workload',
 runtime='fresh PA/VA, client/subdevice/channel IDs, RPC sequence and replies; always reconstruct even when equal in these boots',
 bookkeeping='CPU ResourceServer graphics children are absent; channel/context ownership, mappings and shared teardown remain',
 unknown='FSP/GSP/WPR bootstrap, unrelated control commands and MMIO dependencies have not been replaced by these templates'),
 caveat='Equal observed values do not establish a static semantic field. This classifies three typed promotion packets, not the complete recorded initialization trace.')
out=root/tags[-1]/'classification.json';out.write_text(json.dumps(result,indent=2)+'\n')
print(out);print('SHAPE',result['entry_counts'],'CHANGED ADDRESS FIELDS',len(changed))
