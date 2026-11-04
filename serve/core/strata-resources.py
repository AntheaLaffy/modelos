#!/usr/bin/env python3
"""Recover active production RM objects for native channel reconstruction.

Only typed RM allocation/control frames are decoded. Command buffers, QMDs and
kernel programs remain opaque. Stop at the selected complete checkpoint; frees
and handle reuse are applied before exporting the live object graph.
"""
import argparse,importlib.util,json,mmap,struct
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
base=Path('/workspaces/build/core-strata');assert a.run.resolve().is_relative_to(base/'runs') and a.out.resolve().is_relative_to(base)
image=json.loads((a.run/'capture/image.json').read_text());raw=Path(image['raw'])
plan=json.loads((a.run/'capture/native-plan.json').read_text())
target=next(c['seq'] for c in image['checkpoints'] if c['label']==plan['checkpoint'])
calls={};objects={};controls=[];frame=struct.Struct('<IIQQQQqII');checkpoint=0
with raw.open('rb') as source,mmap.mmap(source.fileno(),0,access=mmap.ACCESS_READ) as data:
 at=0
 while at<len(data):
  magic,kind,seq,x,y,z,result,error,size=frame.unpack_from(data,at);start=at+frame.size;at=start+size
  assert magic==0x31544c4d and at<=len(data)
  if kind==1:calls[seq]=dict(command=y&255,input={},output={})
  elif kind in (11,12):calls[seq]['input' if kind==11 else 'output'][z]=data[start:at]
  elif kind==2:
   call=calls.pop(seq,None)
   if not call or result:continue
   top=call['output'].get(0,b'')
   if call['command']==0x2b and len(top)==48 and struct.unpack_from('<I',top,40)[0]==0:
    client,parent,handle,cls=struct.unpack_from('<4I',top);params=call['input'].get(1,b'')
    objects[(client,handle)]=dict(seq=seq,client=client,parent=parent,handle=handle,cls=cls,params=params.hex())
   elif call['command']==0x2a and len(top)==32 and struct.unpack_from('<I',top,28)[0]==0:
    client,obj,command=struct.unpack_from('<3I',top)
    controls.append(dict(seq=seq,client=client,object=obj,command=command,params=call['input'].get(3,b'').hex()))
  elif kind==25:objects.pop((x,y),None)
  elif kind==27:
   checkpoint+=1
   if seq==target:break
assert seq==target and objects
resources=sorted(objects.values(),key=lambda x:x['seq'])
# Reuse the existing native RM compiler's class selection and typed parent/
# address-space bindings. This does not replay scheduling-policy experiments.
a.out.mkdir(parents=True,exist_ok=True)
(a.out/'streams.json').write_text(json.dumps(dict(resources=resources,controls=controls))+'\n')
root=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('native_image',root/'serve/kernels/image-native.py')
native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
lines=native.resource_data(a.out,image)
assert lines[0]=='#define STATE_HAS_CHANNELS 1'
(a.out/'channels-data.h').write_text('\n'.join(lines)+'\n')
print('STRATA_CHANNEL_METADATA',len(resources),'live RM objects;',len(controls),'observed controls; native bootstrap bindings compiled',flush=True)
