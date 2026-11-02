#!/usr/bin/env python3
"""External token-ID gateway, HTTP/SSE to the unchanged in-guest binary TCP API."""
import asyncio,json,struct,itertools
from aiohttp import web
MAGIC=0x31534f4d;HEADER=struct.Struct('<4I');identifiers=itertools.count(1)
def application(host,port):
 async def completion(request):
  body=await request.json();ids=body['prompt'];budget=int(body['max_tokens']);rid=next(identifiers)
  if not isinstance(ids,list) or not all(isinstance(x,int) for x in ids):raise web.HTTPBadRequest(text='pretokenized IDs required')
  reader,writer=await asyncio.open_connection(host,port);writer.transport.set_write_buffer_limits(0)
  writer.write(HEADER.pack(MAGIC,1,rid,len(ids))+struct.pack('<I',budget)+struct.pack('<%dI'%len(ids),*ids));await writer.drain()
  response=web.StreamResponse(headers={'Content-Type':'text/event-stream'});await response.prepare(request);n=0
  try:
   while True:
    magic,op,reply,value=HEADER.unpack(await reader.readexactly(16));assert magic==MAGIC and reply==rid
    if op==16:
     n+=1;await response.write(('data: '+json.dumps({'choices':[{'token_ids':[value]}]})+'\n\n').encode())
    elif op==17:
     if value:raise RuntimeError('request ended reason='+str(value))
     await response.write(('data: '+json.dumps({'choices':[],'usage':{'prompt_tokens':len(ids),'completion_tokens':n}})+'\n\ndata: [DONE]\n\n').encode());break
    else:raise RuntimeError('binary error='+str((op,value)))
  finally:
   writer.close();await writer.wait_closed()
  return response
 app=web.Application();app.router.add_post('/v1/completions',completion);return app
