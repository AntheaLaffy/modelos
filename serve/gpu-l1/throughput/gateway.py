#!/usr/bin/env python3
"""External token-ID HTTP/SSE gateway; four warm persistent binary sessions."""
import asyncio,json,struct,itertools,time
from aiohttp import web
MAGIC=0x31534f4d;HEADER=struct.Struct('<4I');identifiers=itertools.count(1)
def application(host,port):
 connects=[];pool=asyncio.Queue(maxsize=4)
 async def connection(rid,phase):
  begin=time.monotonic_ns();r,w=await asyncio.open_connection(host,port)
  elapsed=time.monotonic_ns()-begin
  try:
   w.write(HEADER.pack(MAGIC,5,0,0));await w.drain()
   assert HEADER.unpack(await r.readexactly(16))==(MAGIC,17,0,0)
   connects.append({'id':rid,'phase':phase,'connect_ns':elapsed,'handshake_total_ns':time.monotonic_ns()-begin})
   return r,w
  except BaseException:w.close();await w.wait_closed();raise
 async def startup(app):
  try:
   for _ in range(4):pool.put_nowait(await connection(0,'startup'))
  except BaseException:
   await cleanup(app);raise
 async def cleanup(app):
  while not pool.empty():
   entry=pool.get_nowait()
   if entry:
    entry[1].close();await entry[1].wait_closed()
 async def completion(request):
  body=await request.json();ids=body['prompt'];budget=int(body['max_tokens']);rid=next(identifiers)
  if not isinstance(ids,list) or not all(isinstance(x,int) for x in ids):raise web.HTTPBadRequest(text='pretokenized IDs required')
  begin=time.monotonic_ns();entry=await pool.get();reader=writer=None;success=False
  connects.append({'id':rid,'phase':'acquire','connect_ns':0,'pool_wait_ns':time.monotonic_ns()-begin})
  try:
   if entry is None:entry=await connection(rid,'replacement')
   reader,writer=entry
   writer.write(HEADER.pack(MAGIC,1,rid,len(ids))+struct.pack('<I',budget)+struct.pack('<%dI'%len(ids),*ids));await writer.drain()
   response=web.StreamResponse(headers={'Content-Type':'text/event-stream'});await response.prepare(request);n=0
   while True:
    magic,op,reply,value=HEADER.unpack(await reader.readexactly(16));assert magic==MAGIC and reply==rid
    if op==16:
     n+=1;await response.write(('data: '+json.dumps({'choices':[{'token_ids':[value]}]})+'\n\n').encode())
    elif op==17:
     if value:raise RuntimeError('request ended reason='+str(value))
     await response.write(('data: '+json.dumps({'choices':[],'usage':{'prompt_tokens':len(ids),'completion_tokens':n}})+'\n\ndata: [DONE]\n\n').encode());break
    else:raise RuntimeError('binary error='+str((op,value)))
   success=True;return response
  finally:
   pool.put_nowait(entry if success else None)
   if not success and writer:writer.close();await writer.wait_closed()
 app=web.Application();app['connect_records']=connects
 app.router.add_post('/v1/completions',completion);app.on_startup.append(startup);app.on_cleanup.append(cleanup)
 return app
