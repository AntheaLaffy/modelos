#!/usr/bin/env python3
"""SGLang-native HTTP/SSE envelope; tokenization and inference stay separate.

Only translates framing. The existing in-guest TCP path owns all model work.
"""
import asyncio,itertools,json,struct,time
from aiohttp import web
MAGIC=0x31534f4d;HEADER=struct.Struct('<4I')
def application(host,port,capacity,continuous=False,tokenizer=None,atomic_batch=False):
 pool=asyncio.Queue(maxsize=capacity);serial=itertools.count(1);completed=[]
 admission=asyncio.Lock()
 accounting=dict(tokenize_ns=0,detokenize_ns=0,envelope_ns=0,requests=0)
 detokenizer=None
 if tokenizer is not None:
  from boundary import Detokenizer
  detokenizer=Detokenizer(tokenizer,accounting)
 async def connect():
  r,w=await asyncio.open_connection(host,port);w.write(HEADER.pack(MAGIC,5,0,0));await w.drain()
  assert HEADER.unpack(await r.readexactly(16))==(MAGIC,17,0,0)
  return r,w
 async def startup(app):
  for _ in range(capacity):pool.put_nowait(await connect())
 async def cleanup(app):
  while not pool.empty():
   item=pool.get_nowait()
   if item:item[1].close();await item[1].wait_closed()
 async def generate(request):
  body=await request.json();params=body['sampling_params'];budget=params['max_new_tokens']
  if 'text' in body:
   if tokenizer is None:raise web.HTTPBadRequest(reason='Text tokenizer is not loaded')
   texts=body['text'];texts=[texts]if isinstance(texts,str)else texts
   start=time.perf_counter_ns();prompts=tokenizer(texts)['input_ids'];accounting['tokenize_ns']+=time.perf_counter_ns()-start
  else:prompts=body['input_ids']
  if prompts and isinstance(prompts[0],int):prompts=[prompts]
  if (not 1<=len(prompts)<=capacity or (not continuous and len(prompts)!=capacity)) or not body.get('stream') or params.get('temperature',0)!=0:raise web.HTTPBadRequest()
  response=web.StreamResponse(headers={'Content-Type':'text/event-stream'});await response.prepare(request);lock=asyncio.Lock()
  async def send(data):
   start=time.perf_counter_ns();encoded=('data: '+json.dumps(data)+'\n\n').encode();accounting['envelope_ns']+=time.perf_counter_ns()-start
   async with lock:await response.write(encoded)
  def output(index,tokens,finished,text):
   data={'index':index,'output_ids':tokens,'meta_info':{'completion_tokens':len(tokens),'finish_reason':{'type':'length','length':len(tokens)}if finished else None}}
   if tokenizer is not None:data['text']=text
   return data
  async def row(index,ids):
   entry=await pool.get();success=False;rid=next(serial)
   try:
    if entry is None:entry=await connect()
    r,w=entry;tokens=[];text='';w.write(HEADER.pack(MAGIC,1,rid,len(ids))+struct.pack('<I',budget)+struct.pack('<%dI'%len(ids),*ids));await w.drain()
    while True:
     magic,op,reply,value=HEADER.unpack(await r.readexactly(16));assert magic==MAGIC and reply==rid
     if op==16:
      tokens.append(value)
      if detokenizer is not None:text+=await detokenizer.decode(rid,ids,value,len(tokens)==1,len(tokens)==budget)
      await send(output(index,tokens,False,text))
     elif op==17:
      if value:raise RuntimeError(('request ended',value))
      await send(output(index,tokens,True,text));accounting['requests']+=1
      completed.append(dict(id=rid,index=index,input_ids=ids,output_ids=tokens));success=True;break
     else:raise RuntimeError(('binary error',op,value))
   finally:
    if detokenizer is not None:detokenizer.manager.decode_status.pop(rid,None)
    pool.put_nowait(entry if success else None)
    if not success and entry:entry[1].close();await entry[1].wait_closed()
  async def batch():
   # Reserve the existing per-Request transport capacity as one transaction.
   # The wire carries separate Request IDs on one stream, never a fixed GPU
   # cohort: independent HTTP arrivals can still join the running Instance.
   async with admission:entries=[await pool.get()for _ in prompts]
   entry=entries[0];success=False;count=len(prompts);ids=[next(serial)for _ in prompts]
   indices={rid:index for index,rid in enumerate(ids)};tokens=[[]for _ in prompts];texts=['']*count;tasks=[None]*count;errors=[];ended=set()
   def done(task):
    if not task.cancelled()and task.exception()is not None:errors.append(task.exception())
   async def emit(index,value,snapshot,previous):
    if previous is not None:await previous
    if detokenizer is not None:texts[index]+=await detokenizer.decode(ids[index],prompts[index],value,len(snapshot)==1,len(snapshot)==budget)
    await send(output(index,snapshot,False,texts[index]))
   async def finish(index,previous):
    if previous is not None:await previous
    await send(output(index,tokens[index],True,texts[index]));accounting['requests']+=1
    completed.append(dict(id=ids[index],index=index,input_ids=prompts[index],output_ids=tokens[index]))
   try:
    if entry is None:entry=await connect()
    r,w=entry
    payload=b''.join(struct.pack('<3I',rid,len(prompt),budget)+struct.pack('<%dI'%len(prompt),*prompt)for rid,prompt in zip(ids,prompts))
    w.write(HEADER.pack(MAGIC,9,len(payload),count)+payload);await w.drain()
    while len(ended)<count:
     if errors:raise errors[0]
     magic,op,rid,value=HEADER.unpack(await r.readexactly(16));assert magic==MAGIC and rid in indices,(magic,op,rid,value)
     index=indices[rid];assert index not in ended
     if op==16:
      tokens[index].append(value);task=asyncio.create_task(emit(index,value,list(tokens[index]),tasks[index]))
     elif op==17:
      if value:raise RuntimeError(('batch Request ended',rid,value))
      ended.add(index);task=asyncio.create_task(finish(index,tasks[index]))
     else:raise RuntimeError(('batch protocol error',op,value))
     task.add_done_callback(done);tasks[index]=task
    await asyncio.gather(*tasks);success=True
   finally:
    if not success:
     for task in tasks:
      if task is not None and not task.done():task.cancel()
     await asyncio.gather(*(task for task in tasks if task is not None),return_exceptions=True)
    if detokenizer is not None:
     for rid in ids:detokenizer.manager.decode_status.pop(rid,None)
    for index,item in enumerate(entries):pool.put_nowait((entry if success else None)if index==0 else item)
    if not success and entry:entry[1].close();await entry[1].wait_closed()
  try:
   if atomic_batch and len(prompts)>1:await batch()
   else:await asyncio.gather(*(row(i,ids) for i,ids in enumerate(prompts)))
   await response.write(b'data: [DONE]\n\n')
  except Exception as e:
   await send({'error':str(e)});raise
  return response
 async def flush(request):
  # The measured 128-token profile always executes full prefill: there is
  # no eligible 128-token prefix plan. The separate three-token prefix is
  # used only by the five-short-stream qualification profiles.
  if pool.qsize()!=capacity:raise web.HTTPConflict()
  return web.json_response({'measured_128_prefix_reuse':'disabled'})
 async def info(request):return web.json_response({'internal_states':[]})
 async def metrics(request):return web.Response(text='')
 app=web.Application();app['completed']=completed;app['accounting']=accounting
 app.router.add_post('/generate',generate);app.router.add_route('*','/flush_cache',flush);app.router.add_get('/server_info',info);app.router.add_get('/metrics',metrics)
 app.on_startup.append(startup);app.on_cleanup.append(cleanup);return app
