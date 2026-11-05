#!/usr/bin/env python3
"""Overlay initialized engine-owned data while preserving captured driver heaps.

Only exact CUDA/VMM allocation ranges exported by the engine are eligible.
Original immutable file references and raw payloads are reused without copying
model bytes. Later scratch allocations remain at the selected graph snapshot;
no invented zero initializer is applied to them.
"""
import argparse,importlib.util,json,mmap,struct
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
base=Path('/workspaces/build/core-strata');assert a.run.resolve().is_relative_to(base/'runs') and a.out.resolve().is_relative_to(base)
image=json.loads((a.run/'capture/image.json').read_text());plan=json.loads((a.run/'capture/native-plan.json').read_text())
initial=next(c for c in image['checkpoints'] if c['label'].startswith('strata-model-initial-'))
window=next((w for w in image['windows'] if w['phase']==0 and w['info'][1]==1),image['windows'][0])
before=next(c for c in image['checkpoints'] if c['label']==window['checkpoint'])
objects=image['model_memory'];first={(r['host'],r['address']):r for r in objects[initial['label']]};selected={(r['host'],r['address']):r for r in objects[before['label']]}
assert first and all(k in selected and selected[k]['bytes']==v['bytes'] and selected[k]['seq']==v['seq'] for k,v in first.items()),'model object lifetime changed'
# Resident expert weights are immutable; initializing activations must never
# replace the accepted placement with a different expert cache epoch.
def tiers(seq):
 result={}
 for t in image['tier_maps']:
  if t['seq']<seq:result[t['layer']]=t
 return {k:(v['shape'],v['experts']) for k,v in result.items()}
assert len(tiers(initial['seq']))==48 and tiers(initial['seq'])==tiers(before['seq'])
spec=importlib.util.spec_from_file_location('image_reader',Path(__file__).with_name('strata-image-reader.py'));reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
coverage={c['mapping']:c for c in initial['coverage']};chunks={};eligible=0;unchanged=0
with reader.ImageReader(a.run,before['label']) as pre:
 initial_indices={}
 def index(allocation):
  if allocation not in initial_indices:
   al=plan['allocations'][allocation];c=coverage[al['mapping']];assert not c['missing']
   initial_indices[allocation]=pre.mapping(Path(c['index']))
  return initial_indices[allocation]
 def reference(position):
  if position>>63:
   at=position&((1<<63)-1)
   return pre.raw[at-16:at-8]+pre.raw[at:at+16]
  return None
 def equal(one,two,inside,n):
  if one==two:return True
  if one>>63 and two>>63:return reference(one)==reference(two)
  if one>>63 or two>>63:return False
  x=pre.raw[one+inside:one+inside+n] if one else bytes(n)
  y=pre.raw[two+inside:two+inside+n] if two else bytes(n)
  return x==y
 def bindings(host,address,size):
  while size:
   if host:
    candidates=[(i,x) for i,x in enumerate(plan['allocations']) if x['cls']==0x3e and x['cpu']<=address<x['cpu']+x['size']]
    assert candidates,('host model object unmapped',hex(address),size)
    al,x=max(candidates,key=lambda pair:pair[1]['cpu']+pair[1]['size']);off=address-x['cpu'];n=min(size,x['size']-off)
   else:
    maps=[m for m in plan['mappings'] if m['va']<=address<m['va']+m['bytes']]
    assert maps,('GPU model object unmapped',hex(address),size)
    m=max(maps,key=lambda m:m['va']+m['bytes']);al=m['allocation'];off=m['offset']+address-m['va'];n=min(size,m['va']+m['bytes']-address)
   yield al,off,n
   address+=n;size-=n
 for (host,address),obj in sorted(first.items()):
  eligible+=obj['bytes']
  for al,off,size in bindings(host,address,obj['bytes']):
   if al not in pre.indices:pre.indices[al]=pre.mapping(Path(pre.plan['allocations'][al]['index']))
   old=index(al);current=pre.indices[al]
   while size:
    page,inside=divmod(off,4096);n=min(size,4096-inside);one=struct.unpack_from('<Q',old,page*8)[0];two=struct.unpack_from('<Q',current,page*8)[0]
    assert one!=(1<<64)-1 and two!=(1<<64)-1
    if equal(one,two,inside,n):unchanged+=n
    else:
     key=(al,off,n);assert key not in chunks or chunks[key]==(one,inside)
     chunks[key]=(one,inside)
    off+=n;size-=n
 rows=sorted((al,off,n,pos,inside) for (al,off,n),(pos,inside) in chunks.items())
 # Guard exact partial-page boundaries: adjacent driver objects sharing a page
 # are never reset merely because an engine allocation touched that page.
 for one,two in zip(rows,rows[1:]):assert one[0]!=two[0] or one[1]+one[2]<=two[1],('overlapping overlay',one,two)
 a.out.mkdir(exist_ok=True,parents=True)
 with (a.out/'initial-overlay.bin').open('wb') as f:
  for row in rows:f.write(struct.pack('<5Q',*row))
 summary=dict(initial=initial['label'],before=before['label'],model_objects=len(first),late_objects=[v for k,v in selected.items() if k not in first],eligible_bytes=eligible,unchanged_bytes=unchanged,chunks=len(rows),overlay_bytes=sum(r[2] for r in rows),boundary='typed initialized engine CUDA/VMM data only; original captured graph/driver heaps preserved; no native token result')
 (a.out/'initial-component.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('STRATA_INITIAL_OVERLAY',json.dumps(summary),flush=True)
