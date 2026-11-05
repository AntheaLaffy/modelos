#!/usr/bin/env python3
"""Recover a closed production graph's commands with page references only.

No host-bank byte shadow and no QMD/program rewriting. Model-owned host spans
are removed from driver writes: live GPU routing and CPU contributions own them.
"""
import argparse,importlib.util,json,mmap,struct,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--template',choices=('decode','prefill','spec','mtp-prefill','mtp-draft'),default='decode');p.add_argument('--rows',type=int,choices=range(1,9));a=p.parse_args()
code=Path(__file__).resolve().parent;root=code.parents[1]
assert a.run.resolve().is_relative_to('/workspaces/build/core-strata/runs')
capture=a.run/'capture';image=json.loads((capture/'image.json').read_text());plan=json.loads((capture/'native-plan.json').read_text())
if a.template.startswith('mtp-'):
 kind=int(a.template=='mtp-draft');transactions=image['mtp_transactions']
 pair=next(i for i,w in enumerate(transactions) if w['phase']==0 and w['info'][1]==kind and (a.rows is None or w['info'][2]==a.rows))
 before,after=transactions[pair:pair+2]
else:
 pair=next((i for i,w in enumerate(image['windows']) if w['phase']==0 and (w['info'][1]>1 and w['info'][5]>=64 if a.template=='spec' else w['info'][1]==(8 if a.template=='prefill' else 1))),None)
 assert pair is not None,('template not observed',a.template)
 before,after=image['windows'][pair:pair+2]
assert before['phase']==0 and after['phase']==1
pre=next(c for c in image['checkpoints'] if c['label']==before['checkpoint'])
post=next(c for c in image['checkpoints'] if c['label']==after['checkpoint'])
assert pre['allocations']==post['allocations'] and pre['gpu_mappings']==post['gpu_mappings'],'window changes allocation topology'
sys.path.insert(0,str(root/'serve/gpu-l1'))
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
decoder=module('store_decoder',root/'serve/gpu-l1/normalize.py')
packets=module('method_packets',root/'serve/kernels/image-stream.py')
views={int(k):v for k,v in image['cpu_mappings'].items()}
host={x['old_memory'] for x in plan['allocations'] if x['old_memory']}
pages={};calls={};channels={};tokens={};last_put={};bindings={};pending=[];launches=[];setups=[]
phase='setup';auxiliary=False;frame=struct.Struct('<IIQQQQqII')
roles=[]
for r in image['host_roles']:
 if r['seq']<=post['seq']:roles.append((r['cpu'],r['cpu']+r['bytes']))
# Exact public engine allocation ownership also covers GPU model buffers with
# CPU-visible RM aliases. These bytes are initialized by the Image and then
# owned by live compute, never injected from a later driver journal.
for obj in image.get('model_memory',{}).get(pre['label'],[]):
 if obj['host']:
  roles.append((obj['address'],obj['address']+obj['bytes']))
 else:
  lo=obj['address'];end=lo+obj['bytes']
  for m in pre['gpu_mappings']:
   start=max(lo,m['va']);stop=min(end,m['va']+m['bytes'])
   if start>=stop:continue
   offset=m['offset']+start-m['va']
   for v in views.values():
    if v.get('memory')==m['memory'] and offset+stop-start<=v['bytes']:
     roles.append((v['cpu']+offset,v['cpu']+offset+stop-start))
merged=[]
for lo,hi in sorted(roles):
 if merged and lo<=merged[-1][1]:merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
 else:merged.append((lo,hi))
def unowned(lo,size):
 end=lo+size
 for a,b in merged:
  if b<=lo:continue
  if a>=end:break
  if lo<a:yield lo,min(a,end)-lo
  lo=max(lo,b)
  if lo>=end:return
 if lo<end:yield lo,end-lo
with Path(image['raw']).open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
 def memory_bytes(memory,offset,size):
  ids=[i for i,v in views.items() if v.get('memory')==memory and offset+size<=v['bytes'] and i in pages]
  assert ids,('command memory unobserved',memory,offset,size)
  for identity in ids:
   at=offset;out=bytearray()
   while len(out)<size:
    page,within=divmod(at,4096);ref=pages[identity].get(page)
    if ref is None:break
    pos,length,zero=ref;n=min(size-len(out),length-within);assert n>0
    out.extend(bytes(n) if zero else raw[pos+within:pos+within+n]);at+=n
   if len(out)==size:return bytes(out)
  raise AssertionError(('unobserved command pages',memory,offset,size))
 def gpu_bytes(va,size):
  m=next(m for m in pre['gpu_mappings'] if m['va']<=va and va+size<=m['va']+m['bytes'])
  return memory_bytes(m['memory'],m['offset']+va-m['va'],size)
 at=0
 while at<len(raw):
  magic,kind,seq,x,y,z,result,error,size=frame.unpack_from(raw,at);source=at+56;at=source+size
  assert magic==0x31544c4d and at<=len(raw)
  if seq>post['seq']:break
  if kind in (8,19,23) and views[y].get('memory') in host:
   assert z%4096==0 and (result if kind==19 else size)<=4096
   pages.setdefault(y,{})[z//4096]=(source,result if kind==19 else size,kind==19)
   if kind==23 and not auxiliary:
    lo=views[y]['cpu']+z
    for address,n in unowned(lo,size):pending.append(dict(memory=views[y]['memory'],offset=z+address-lo,source=source+address-lo,bytes=n))
  elif kind==1:calls[seq]=dict(command=y&255,input={},output={})
  elif kind in (11,12):calls[seq]['input' if kind==11 else 'output'][z]=raw[source:at]
  elif kind==2:
   call=calls.pop(seq,None)
   if not call or result:continue
   top=call['output'].get(0,b'')
   if call['command']==0x2b and len(top)==48 and not struct.unpack_from('<I',top,40)[0]:
    client,parent,handle,cls=struct.unpack_from('<4I',top);params=call['input'].get(1,b'')
    if cls==0xc96f:
     assert len(params)==376
     channels[handle]=dict(handle=handle,parent=parent,context_share=struct.unpack_from('<I',params,24)[0],fifo=struct.unpack_from('<Q',params,8)[0],entries=struct.unpack_from('<I',params,16)[0],userd_memory=struct.unpack_from('<I',params,36)[0],userd_offset=struct.unpack_from('<Q',params,72)[0]);last_put[handle]=0
   elif call['command']==0x2a and len(top)==32 and not struct.unpack_from('<I',top,28)[0]:
    client,obj,command=struct.unpack_from('<3I',top);output=call['output'].get(3,b'')
    if command==0xc36f0108 and len(output)==4:tokens[obj]=struct.unpack('<I',output)[0]
  elif kind==39:auxiliary=bool(x)
  elif kind==14 and not auxiliary:
   offset=x-views[y]['cpu'];memory=views[y].get('memory')
   channel=next((c for c in channels.values() if c['userd_memory']==memory and c['userd_offset']+0x8c==offset),None)
   if channel is None:continue
   width,put=decoder.store_value(raw[source:at]);assert width==4
   handle=channel['handle'];previous=last_put[handle];count=(put-previous)%channel['entries'];last_put[handle]=put
   if not count:pending.clear();continue
   entries=[]
   for n in range(count):
    data=gpu_bytes(channel['fifo']+((previous+n)%channel['entries'])*8,8);bits=struct.unpack('<Q',data)[0]
    address=bits&((1<<40)-1)&~3;words=(bits>>42)&((1<<21)-1)
    push=gpu_bytes(address,words*4);entries.append(dict(entry=data.hex(),address=address,bytes=push.hex()))
   launch=dict(seq=seq,channel=handle,token=tokens[handle],previous=previous,put=put,entries=entries,writes=list(pending));pending.clear()
   trailer=bytes.fromhex(entries[-1]['bytes'])[-20:]
   if len(trailer)==20:
    header,hi,lo,expected,flags=struct.unpack('<5I',trailer)
    if header==0x200426c0 and not flags&11:
     address=((hi&0x1ffffff)<<32)|lo
     launch['completion']=dict(va=address,expected=expected,before=gpu_bytes(address,16).hex())
   bound=bindings.setdefault(handle,{});configuration=False;work=False
   for e in entries:
    for sub,method,value in packets.method_packets(bytes.fromhex(e['bytes'])):
     if method==0:bound[sub]=value
     if bound.get(sub)==0xcec0:
      configuration|=method in (0x2a0,0x2a4,0x2e4,0x2e8,0x2ec,0x790,0x794,0x7b0,0x7b4,0x25f8,0x25fc)
      work|=method in (0x2b4,0x2c0,0x318)
   launch.update(configuration=configuration,work=work)
   if phase=='window':launches.append(launch)
   elif phase=='setup' and configuration:setups.append(launch)
  elif kind==7:
   if phase=='window' and raw[source:at]==post['label'].rsplit('-',1)[0].encode():phase='checkpoint';pending.clear()
  elif kind==27:
   label=raw[source:at]
   for handle,c in channels.items():
    try:last_put[handle]=struct.unpack('<I',memory_bytes(c['userd_memory'],c['userd_offset']+0x8c,4))[0]
    except AssertionError:pass
   pending.clear()
   if seq==pre['seq']:phase='window'
used={s['channel'] for s in launches};shared={channels[h]['context_share'] for h in used if channels[h]['context_share']}
# The CUDA context is shared across streams. Its backing/local-memory setup
# can be published on a different channel from the selected graph's channel.
setups=[s for s in setups if s['channel'] in used or channels[s['channel']]['context_share'] in shared]
used.update(s['channel'] for s in setups)
assert launches and used
output=dict(format='modelos-strata-stream-v1',source=image['raw'],before=pre['label'],after=post['label'],channels=[c for c in channels.values() if c['handle'] in used],setups=setups,launches=launches,excluded_host_spans=merged,boundary='opaque production command capture; all model host buffers excluded from replay writes; no native GPU execution claim')
(capture/('strata-stream.json' if a.template=='decode' else 'strata-stream-'+a.template+('-'+str(a.rows) if a.rows else '')+'.json')).write_text(json.dumps(output)+'\n')
print('STRATA_WINDOW_STREAM',len(launches),'publications',sum(len(s['entries']) for s in launches),'entries',len(setups),'context updates',sum(s['work'] for s in setups),'mixed; metadata only',flush=True)
