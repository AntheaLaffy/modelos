#!/usr/bin/env python3
"""Bounded CPU reads of admitted Image spans; no full bank/weight shadow."""
import bisect,json,mmap,os,struct
from contextlib import ExitStack
from pathlib import Path
class ImageReader:
 def __init__(self,run,checkpoint=None,allow_late=False,disk=None):
  self.run=Path(run);assert self.run.resolve().is_relative_to('/workspaces/build/core-strata/runs')
  self.plan=json.loads((self.run/'capture/native-plan.json').read_text());self.stack=ExitStack();self.indices={};self.unavailable=set()
  if checkpoint:
   image=json.loads((self.run/'capture/image.json').read_text());state=next(c for c in image['checkpoints'] if c['label']==checkpoint)
   coverage={c['mapping']:c for c in state['coverage']}
   for index,a in enumerate(self.plan['allocations']):
    if a['mapping'] not in coverage:
     assert allow_late,('allocation did not exist at checkpoint',index,checkpoint)
     self.unavailable.add(index)
     continue
    assert not coverage[a['mapping']]['missing']
    a['index']=coverage[a['mapping']]['index']
   self.plan['checkpoint']=checkpoint
  self.raw=self.mapping(Path(self.plan['raw']))
  catalog=json.loads(Path(self.plan['file_extents']).read_text())
  # Retained extents name the original pack's old path. The caller may name
  # its current immutable path explicitly; never silently choose another pack.
  self.disk_path=Path(catalog['disk'] if disk is None else disk).resolve(strict=True)
  self.disk=self.stack.enter_context(self.disk_path.open('rb',buffering=0))
  capacity=os.fstat(self.disk.fileno()).st_size
  for file in catalog['files'].values():
   for extent in file['extents']:
    if extent['sector']!=(1<<64)-1:
     assert extent['sector']>=0 and extent['bytes']>0 and extent['sector']*512+extent['bytes']<=capacity,'source extent outside the explicit pack'
  self.files={int(k):catalog['files']['/'+v['path'][len('/model/'):]] for k,v in self.plan['files'].items()}
  self.file_starts={k:[e['offset'] for e in f['extents']] for k,f in self.files.items()}
 def mapping(self,path):
  file=self.stack.enter_context(path.open('rb'));return self.stack.enter_context(mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ))
 def file_read(self,fid,offset,size):
  f=self.files[fid];assert 0<=offset<=f['bytes'] and size<=f['bytes']-offset
  output=bytearray();at=bisect.bisect_right(self.file_starts[fid],offset)-1
  while size:
   e=f['extents'][at];n=min(size,e['offset']+e['bytes']-offset);assert n>0
   if e['sector']==(1<<64)-1:data=bytes(n)
   else:data=os.pread(self.disk.fileno(),n,e['sector']*512+offset-e['offset'])
   assert len(data)==n;output.extend(data);offset+=n;size-=n;at+=1
  return bytes(output)
 def read(self,allocation,offset,size):
  assert allocation not in self.unavailable,('read of allocation created after checkpoint',allocation,self.plan['checkpoint'])
  a=self.plan['allocations'][allocation];assert 0<=offset<=a['size'] and size<=a['size']-offset
  if allocation not in self.indices:self.indices[allocation]=self.mapping(Path(a['index']))
  index=self.indices[allocation];output=bytearray()
  while size:
   page,inside=divmod(offset,4096);n=min(size,4096-inside);pos=struct.unpack_from('<Q',index,page*8)[0]
   assert pos!=(1<<64)-1
   if pos>>63:
    at=pos&((1<<63)-1);fid=struct.unpack_from('<Q',self.raw,at-16)[0];fo=struct.unpack_from('<Q',self.raw,at)[0]
    data=self.file_read(fid,fo+inside,n)
   elif pos:data=self.raw[pos+inside:pos+inside+n]
   else:data=bytes(n)
   assert len(data)==n;output.extend(data);offset+=n;size-=n
  return bytes(output)
 def binding(self,address,size):
  matches=[(i,address-a['cpu']) for i,a in enumerate(self.plan['allocations']) if a['cls']==0x3e and a['cpu']<=address and address+size<=a['cpu']+a['size']]
  assert len(matches)==1,('CPU span outside one WB Image allocation',hex(address),size)
  return matches[0]
 def cpu(self,address,size):return self.read(*self.binding(address,size),size)
 def gpu_binding(self,address,size):
  m=next(m for m in self.plan['mappings'] if m['va']<=address and address+size<=m['va']+m['bytes'])
  return m['allocation'],m['offset']+address-m['va']
 def gpu(self,address,size):return self.read(*self.gpu_binding(address,size),size)
 def last_dispatch(self):
  image=json.loads((self.run/'capture/image.json').read_text());checkpoint=next(c for c in image['checkpoints'] if c['label']==self.plan['checkpoint'])
  marker=struct.pack('<II',0x31544c4d,45);frame=struct.Struct('<IIQQQQqII');at=0;latest=None
  inputs={r['cpu'] for r in self.plan['host_roles'] if r['name'] in ('x_f','src/core/verify.cpp:h_x_')}
  while (at:=self.raw.find(marker,at))>=0:
   if at+frame.size+32<=len(self.raw):
    _,_,seq,layer,tokens,top,phase,error,size=frame.unpack_from(self.raw,at)
    if phase==1 and not error and size==32 and seq<checkpoint['seq'] and layer<48 and 1<=tokens<=8 and top==10:
     x,ids,output,width=struct.unpack_from('<4Q',self.raw,at+frame.size)
     if x in inputs and width==2560 and (latest is None or seq>latest['seq']):latest=dict(seq=seq,layer=layer,tokens=tokens,top=top,input=x,ids=ids,output=output,width=width)
   at+=8
  assert latest,'no complete production dispatch binding before checkpoint'
  return latest
 def close(self):self.stack.close()
 def __enter__(self):return self
 def __exit__(self,*args):self.close()
