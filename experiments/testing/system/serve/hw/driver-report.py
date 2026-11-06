#!/usr/bin/env python3
"""Decode only this lane's metadata-only RM audit; never scan evidence trees."""
import argparse,collections,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);a=p.parse_args();run=a.job.resolve();assert run.is_relative_to('/workspaces/hw')
 executable=run/'layout'
 subprocess.run(['cc','-O2',str(HERE/'layout.c'),*['-I/workspaces/src/nvidia-stock/'+p for p in ['src/common/sdk/nvidia/inc','kernel-open/common/inc','kernel-open/nvidia-uvm']],'-o',str(executable)],check=True)
 layout=json.loads(subprocess.check_output([str(executable)]))
 def decode(raw,name):
  assert len(raw)>=layout[name]['__size'],(name,len(raw))
  return {k:int.from_bytes(raw[v[0]:v[0]+v[1]],'little')for k,v in layout[name].items()if k!='__size'}
 def memory(raw):
  d=decode(raw,'memory');d['bytes']=d.pop('size');return d
 program=next(run.glob('programs-*.json'));pid=program.stem.split('-')[-1]
 rows=[json.loads(x)for x in(run/f'rm-{pid}.jsonl').read_text().splitlines()]
 allocations={};maps=[];channels=[];groups=[];preemption=[];timeslices=[]
 for row in rows:
  if row.get('status',0) or row['result']:continue
  cls=row.get('class',0)
  if cls in [0x40,0x3e,0x50a0]and row.get('before'):
   allocations[row['handle']]=dict(cls=hex(cls),before=memory(bytes.fromhex(row['before'])),after=memory(bytes.fromhex(row['after'])))
  if cls==0xc96f and row.get('before'):channels.append(dict(handle=row['handle'],parent=row['parent'],before=decode(bytes.fromhex(row['before']),'channel'),after=decode(bytes.fromhex(row['after']),'channel')))
  if cls==0xa06c and row.get('before'):groups.append(dict(handle=row['handle'],parent=row['parent'],before=decode(bytes.fromhex(row['before']),'group')))
  if 'uvm'in row:
   raw=bytes.fromhex(row['uvm']);m=decode(raw,'uvm')
   if m['rmStatus']:continue
   start,width=layout['uvm']['perGpuAttributes'];m.pop('perGpuAttributes')
   m['attributes']=[decode(raw[start+i*layout['attributes']['__size']:],'attributes')for i in range(m['gpuAttributesCount'])];maps.append(m)
  if row.get('control')==0xa06c0103:timeslices.append(dict(handle=row.get('handle'),us=int.from_bytes(bytes.fromhex(row['before']),'little')))
  if row.get('control')==0x20801210:
   raw=bytes.fromhex(row['before']);preemption.append(dict(flags=int.from_bytes(raw[:4],'little'),channel=int.from_bytes(raw[4:8],'little'),graphics_mode=int.from_bytes(raw[8:12],'little'),compute_mode=int.from_bytes(raw[12:16],'little')))
 roles=json.loads((run/'tensor-roles.json').read_text());result=dict(boundary='original production SGLang worker on stock Linux 6.12.113/615.78.08; observed libcuda RM requests/returns and UVM mappings, not hardware PTE readback',roles={},channels=channels,groups=groups,preemption=preemption,timeslices=timeslices)
 for role,tensors in roles.items():
  summaries=[];missing=[];handles=set()
  for name,tensor in tensors.items():
   va=tensor['va'];n=tensor['bytes'];matches=[m for m in maps if m['base']<=va and va+n<=m['base']+m['length']]
   if not matches:missing.append(name);continue
   m=matches[-1];h=m['hMemory'];a=allocations.get(h)
   if a is None:missing.append(name);continue
   handles.add(h)
   summaries.append(dict(name=name,bytes=n,memory=h,request=a['before'],returned=a['after'],attributes=m['attributes']))
  result['roles'][role]=dict(tensors=len(tensors),tensor_bytes=sum(t['bytes']for t in tensors.values()),matched=len(summaries),missing=missing,backing_handles=len(handles),details=summaries)
 (run/'driver-summary.json').write_text(json.dumps(result,indent=2)+'\n')
 print('channels',len(channels),'groups',len(groups),'timeslices',timeslices,'preemption',preemption)
 for role,data in result['roles'].items():
  print(role,{k:v for k,v in data.items()if k!='details'})
  for side in ['request','returned']:
   print(side,collections.Counter((hex(d[side]['attr']),hex(d[side]['attr2']),hex(d[side]['format']),d[side]['alignment'],d[side]['rangeLo'],d[side]['rangeHi'])for d in data['details']))
  print('UVM attributes',collections.Counter(json.dumps(d['attributes'],sort_keys=True)for d in data['details']))
if __name__=='__main__':main()
