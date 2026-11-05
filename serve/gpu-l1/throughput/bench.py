#!/usr/bin/env python3
"""Host-side baseline HTTP/SSE contract plus binary lifecycle acceptance."""
import argparse,asyncio,json,time,struct,sys
from pathlib import Path
import aiohttp
from aiohttp import web
import protocol
from gateway import application,HEADER,MAGIC
ROOT=Path('/workspaces/repository')
async def binary(port,ids,budget,rid,cancel=0,host='127.0.0.1'):
 r,w=await asyncio.open_connection(host,port);w.write(HEADER.pack(MAGIC,1,rid,len(ids))+struct.pack('<I',budget)+struct.pack('<%dI'%len(ids),*ids));await w.drain();tokens=[];terminal=False
 try:
  while True:
   magic,op,reply,arg=HEADER.unpack(await r.readexactly(16));assert magic==MAGIC and reply==rid
   if op==16:
    tokens.append(arg)
    if cancel and len(tokens)==cancel:w.write(HEADER.pack(MAGIC,2,rid,0));await w.drain()
   elif op==17:
    terminal=True;return {'id':rid,'output_ids':tokens,'reason':arg}
   else:raise RuntimeError((op,arg))
 finally:
  w.close()
  try:await w.wait_closed()
  except ConnectionResetError:
   # The response is framed by op 17. A subsequent TCP teardown reset must
   # not discard it; resets before the terminal frame still fail the gate.
   if not terminal:raise
async def persistent_reuse(port,gold):
 r,w=await asyncio.open_connection('127.0.0.1',port);runs=[]
 try:
  w.write(HEADER.pack(MAGIC,5,0,0));await w.drain();assert HEADER.unpack(await r.readexactly(16))==(MAGIC,17,0,0)
  for i,case in enumerate(gold[:2]):
   rid=100400+i;ids=case['input_ids'];tokens=[]
   w.write(HEADER.pack(MAGIC,1,rid,len(ids))+struct.pack('<I',64)+struct.pack('<%dI'%len(ids),*ids));await w.drain()
   while True:
    magic,op,reply,value=HEADER.unpack(await r.readexactly(16));assert magic==MAGIC and reply==rid
    if op==16:
     tokens.append(value)
     if i==0 and len(tokens)==4:w.write(HEADER.pack(MAGIC,2,rid,0));await w.drain()
    elif op==17:
     assert value==(1 if i==0 else 0)
     assert tokens==case['output_ids'][:len(tokens)]
     assert (4<=len(tokens)<64) if i==0 else len(tokens)==64
     runs.append({'id':rid,'output_ids':tokens,'reason':value});break
    else:raise RuntimeError((op,value))
  return runs
 finally:w.close();await w.wait_closed()
async def stats(port):
 r,w=await asyncio.open_connection('127.0.0.1',port);w.write(HEADER.pack(MAGIC,3,900000,0));await w.drain();h=HEADER.unpack(await r.readexactly(16));data=struct.unpack('<10Q',await r.readexactly(80));w.close();await w.wait_closed();return {'active':h[3],'live':data[0],'arena_bytes':data[1],'admitted':data[2],'released':data[3],'peak':data[4],'userspace_tasks':data[5],'workers':data[6:]}
async def idle(port):
 for _ in range(100):
  s=await stats(port)
  if s['active']==s['live']==s['arena_bytes']==0:return s
  await asyncio.sleep(.01)
 raise AssertionError(s)
async def main(a):
 ref=json.loads((ROOT/'docs/gpu-serve/l1-throughput-reference.json').read_text());gold=json.loads((ROOT/'docs/minimal-serve/reference.json').read_text())['cases'];out={'metric_contract':protocol.CONTRACT,'boundary':'host aiohttp JSON send through final SSE receive; external token-ID gateway, QEMU user-network TCP forwarding, in-guest TCP; tokenizer excluded on both sides','gateway':'no inference; forwards IDs and streamed IDs only','protocol_source':json.loads((Path(__file__).parent/'protocol-source.json').read_text()),'pass':False,'rows':[]};dest=Path(a.out)
 def save():dest.write_text(json.dumps(out,indent=2)+'\n')
 try:
  out['golden']=[]
  for c,case in enumerate(gold):
   run=await binary(a.port,case['input_ids'],64,100000+c);assert run['reason']==0 and run['output_ids']==case['output_ids'];out['golden'].append(run)
  out['concurrency_cancel']=await asyncio.gather(*(binary(a.port,case['input_ids'],64,100100+c,4 if c==4 else 0) for c,case in enumerate(gold)))
  for c,run in enumerate(out['concurrency_cancel']):
   assert run['output_ids']==gold[c]['output_ids'][:len(run['output_ids'])]
   assert run['reason']==(1 if c==4 else 0)
   assert (4<=len(run['output_ids'])<64) if c==4 else len(run['output_ids'])==64
  out['after_cancel']=await idle(a.port)
  for i in range(100):
   case=gold[i%5];run=await binary(a.port,case['input_ids'],1,100200+i);assert run['reason']==0 and run['output_ids']==case['output_ids'][:1]
  out['after_100']=await idle(a.port);assert out['after_100']['userspace_tasks']==0
  out['persistent_cancel_reuse']=await persistent_reuse(a.port,gold);out['after_persistent']=await idle(a.port)
  api=application('127.0.0.1',a.port);app=web.AppRunner(api);await app.setup();site=web.TCPSite(app,'127.0.0.1',0);await site.start();httpport=site._server.sockets[0].getsockname()[1];protocol.BASE_URL='http://127.0.0.1:'+str(httpport)
  async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1200)) as session:
   for shape,batch in [((128,128),1),((64,1),1),((1024,16),1),((128,128),4)]:
    cases=[c for c in ref['cases'] if tuple(c['shape'])==shape];assert len(cases)==16
    if not a.full_matrix:cases=cases[:batch]
    for repeat in range(3 if a.full_matrix else 1):
     records=[];checks=[];start=time.monotonic()
     for offset in range(0,len(cases),batch):
      due=time.monotonic();runs=await asyncio.gather(*(protocol.request(session,c['input_ids'],shape[1],'modelos',due) for c in cases[offset:offset+batch]))
      checks.extend(zip(cases[offset:offset+batch],runs))
      records+=runs
     elapsed=time.monotonic()-start
     for c,r in checks:assert not r['error'] and r['output_ids']==c['output_ids'],(shape,c['case'],r)
     row=protocol.contract_metrics(records,elapsed,shape[1]);row.update(shape=shape,batch=batch,repeat=repeat,requests=records,output_tokens=sum(r['output_tokens'] for r in records),tokens_per_second=sum(r['output_tokens'] for r in records)/elapsed)
     out['rows'].append(row);save();print('THROUGHPUT_TCP_ROW',shape,batch,repeat,row['tokens_per_second'],flush=True)
  await app.cleanup();out['gateway_connect_records']=api['connect_records'];out['final']=await idle(a.port);assert out['final']['admitted']==out['final']['released'] and out['final']['userspace_tasks']==0
  r,w=await asyncio.open_connection('127.0.0.1',a.port);w.write(HEADER.pack(MAGIC,4,900001,0));await w.drain();h=HEADER.unpack(await r.readexactly(16));assert h==(MAGIC,17,900001,0);w.close();await w.wait_closed();out['pass']=True;save();print('THROUGHPUT_TCP_PASS golden=320 streams=4 cancel=1 reuse=100',flush=True)
 except BaseException as e:out['error']=repr(e);save();raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--full-matrix',action='store_true');p.add_argument('--port',type=int,required=True);p.add_argument('--out',required=True);a=p.parse_args();asyncio.run(main(a))
