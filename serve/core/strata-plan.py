#!/usr/bin/env python3
"""Admit a reference-backed same-VA restore plan with shared host backing.

Reuses the production recorder's RM descriptors and the native image compiler's
allocation rules. Extents and original page indices replace a second weight
payload. This is Image admission; GPU mapping and live execution are separate.
"""
import argparse,atexit,json,struct,subprocess
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,required=True)
p.add_argument('--disk',type=Path,required=True)
p.add_argument('--model-config',type=Path,required=True)
p.add_argument('--end-marker',type=Path,required=True)
p.add_argument('--checkpoint',help='explicit closed-window state; default is the first completed request')
args=p.parse_args();base=Path('/workspaces/build/core-strata');ok=False
assert args.run.resolve().is_relative_to(base/'runs')
assert args.end_marker.resolve().is_relative_to(base/'jobs') and not args.end_marker.exists()
def finish():
 tmp=args.end_marker.with_suffix('.new');tmp.write_text(json.dumps(dict(returncode=0 if ok else 1,run=str(args.run)))+'\n');tmp.replace(args.end_marker)
atexit.register(finish)
root=args.run/'capture';image=json.loads((root/'image.json').read_text())
assert image['format']=='modelos-strata-state-v1' and not image['gaps']
snapshot=next(s for s in image['checkpoints'] if (s['label']==args.checkpoint if args.checkpoint else s['label'].startswith('strata-done-')))
files=image['files'];extents=root/'file-extents.json'
command=['python3',str(Path(__file__).with_name('strata-extents.py')),'--disk',str(args.disk),
         '--model-config',str(args.model_config),'--out',str(extents)]
for f in files.values():
 assert f['path'].startswith('/model/')
 command+=['--file','/'+f['path'][len('/model/'):]]
subprocess.run(command,check=True)
registry=json.loads(extents.read_text())
for f in files.values():assert registry['files']['/'+f['path'][len('/model/'):]]['bytes']==f['bytes']
clients={m['client'] for m in snapshot['gpu_mappings']}
assert len(clients)==1,'native RM address spaces must be separate'
client=next(iter(clients));coverage={c['mapping']:c for c in snapshot['coverage']}
views={int(k):v for k,v in image['cpu_mappings'].items()}
allocations={(a['client'],a['memory']):a for a in snapshot['allocations']}
imports={(a['client'],a['memory']):a for a in snapshot['imports']}
template=next(a for a in allocations.values() if a['client']==client and a['cls']==0x3e)
selected=[];identities={};mappings=[]
def append(key,descriptor,mapping,size):
 if key in identities:return identities[key]
 assert mapping in coverage and coverage[mapping]['missing']==0,('uncovered backing',key,mapping)
 assert views[mapping]['bytes']==size
 index=len(selected);identities[key]=index
 selected.append(dict(descriptor,mapping=mapping,size=size,cpu=views[mapping]['cpu'],
                      old_memory=key[1] if isinstance(key[0],int) else 0,index=coverage[mapping]['index']))
 return index
def sysmem(size):
 params=bytearray.fromhex(template['params']);struct.pack_into('<Q',params,64,size)
 return dict(template,params=params.hex())
def backing(key):
 if key in identities:return identities[key]
 if key in allocations:
  item=allocations[key];size=struct.unpack_from('<Q',bytes.fromhex(item['params']),64)[0]
  candidates=[i for i,v in views.items() if v.get('memory')==key[1] and v['bytes']==size and i in coverage]
  assert candidates,('no recorded allocation image',key)
  return append(key,item,candidates[-1],size)
 assert key in imports,('no recorded backing',key)
 item=imports[key];size=struct.unpack_from('<Q',bytes.fromhex(item['params']),32)[0]+1
 return append(key,sysmem(size),item['mapping'],size)
for mapping in snapshot['gpu_mappings']:
 index=backing((mapping['client'],mapping['memory']))
 assert mapping['offset']<=selected[index]['size'] and mapping['bytes']<=selected[index]['size']-mapping['offset']
 mappings.append(dict(mapping,allocation=index))
for key,item in allocations.items():
 if item['client']==client and item['cls'] in (0x3e,0x40):backing(key)
for pool in snapshot['semaphore_pools']:
 index=append(('semaphore',pool['va']),sysmem(pool['bytes']),pool['mapping'],pool['bytes'])
 mappings.append(dict(allocation=index,va=pool['va'],bytes=pool['bytes'],offset=0))
# Imported objects may overlap. One canonical host bank must back every such
# alias; allocating independent copies would break GPU/CPU coherence.
banks=[]
for lo,hi in sorted((x['cpu'],x['cpu']+x['size']) for x in selected if x['cls']==0x3e):
 if banks and lo<=banks[-1]['cpu']+banks[-1]['bytes']:
  banks[-1]['bytes']=max(hi,banks[-1]['cpu']+banks[-1]['bytes'])-banks[-1]['cpu']
 else:banks.append(dict(cpu=lo,bytes=hi-lo))
for item in selected:
 if item['cls']==0x3e:
  candidates=[(i,b) for i,b in enumerate(banks) if b['cpu']<=item['cpu'] and item['cpu']+item['size']<=b['cpu']+b['bytes']]
  assert len(candidates)==1
  index,bank=candidates[0];item.update(host_bank=index,bank_offset=item['cpu']-bank['cpu'])
plan=dict(format='modelos-strata-restore-plan-v1',checkpoint=snapshot['label'],raw=image['raw'],
          file_reference_tag=image['file_reference_tag'],files=files,file_extents=str(extents),
          allocations=selected,mappings=mappings,host_banks=banks,host_roles=image['host_roles'],
          production_graphs=image['production_graphs'],host_bank_bytes=sum(b['bytes'] for b in banks),
          gpu_allocation_bytes=sum(x['size'] for x in selected if x['cls']!=0x3e),
          capture_bytes=Path(image['raw']).stat().st_size,
          boundary='reference-backed Image metadata, shared host-bank alias admission; no GPU mapping, native replay, TCP or token result')
# Keep the engine's authoritative resident identity. Image stores initial
# bindings; a live Instance owns any later admission/eviction table changes.
latest={t['layer']:t for t in image.get('tier_maps',[]) if t['seq']<snapshot['seq']}
if latest:
 assert sorted(latest)==list(range(48)),'missing production layer placement'
 tier_map=[]
 for layer in range(48):
  record=latest[layer];shape=record['shape'];size=shape[11]
  assert len(shape)==20 and shape[:2]==[2560,640] and size>0
  experts=[]
  for expert,row in enumerate(record['experts']):
   entry=dict(slot=row['slot'],gpu_va=row['gpu'],ram=None,gpu=None,ram_gpu_va=0)
   if row['ram']:
    matches=[(i,a) for i,a in enumerate(selected) if a['cls']==0x3e and a['cpu']<=row['ram'] and row['ram']+size<=a['cpu']+a['size']]
    assert len(matches)==1,('RAM expert backing absent or ambiguous',layer,expert,hex(row['ram']))
    i,backing_item=matches[0];entry['ram']=dict(allocation=i,offset=row['ram']-backing_item['cpu'])
    off=entry['ram']['offset']
    aliases={m['va']+off-m['offset'] for m in mappings if m['allocation']==i and m['offset']<=off and off+size<=m['offset']+m['bytes']}
    if row['ram'] in aliases:entry['ram_gpu_va']=row['ram']
    elif aliases:
     assert len(aliases)==1,('ambiguous pinned host GPU alias',layer,expert,aliases)
     entry['ram_gpu_va']=aliases.pop()
   if row['gpu']:
    matches=[m for m in mappings if m['va']<=row['gpu'] and row['gpu']+size<=m['va']+m['bytes']]
    assert len(matches)==1,('GPU expert backing absent or ambiguous',layer,expert,hex(row['gpu']))
    m=matches[0];entry['gpu']=dict(allocation=m['allocation'],offset=m['offset']+row['gpu']-m['va'])
   assert entry['ram'] or entry['gpu'],('disk/unknown expert rejected',layer,expert)
   assert (entry['gpu'] is not None)==(row['slot']>=0),('slot/VA mismatch',layer,expert)
   experts.append(entry)
  tier_map.append(dict(layer=layer,shape=shape,experts=experts))
 plan['tier_map']=tier_map
 plan['tier_account']=dict(ram=sum(e['ram'] is not None for l in tier_map for e in l['experts']),
   gpu=sum(e['gpu'] is not None for l in tier_map for e in l['experts']),
   mirrors=sum(e['ram'] is not None and e['gpu'] is not None for l in tier_map for e in l['experts']),disk=0)
(root/'native-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print('STRATA_RESTORE_PLAN',len(selected),'objects,',len(mappings),'GPU aliases,',len(banks),'shared host banks; metadata only',flush=True)
ok=True
