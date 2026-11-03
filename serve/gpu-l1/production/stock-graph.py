#!/usr/bin/env python3
"""Exact snapshot/cubins under ordinary CUDA Graph; reference guest only."""
import ctypes as C,json,mmap,statistics,struct,sys,time
from pathlib import Path
run=Path(sys.argv[1]);bundle=Path(sys.argv[2]);run.mkdir(parents=True,exist_ok=True)
binding=json.loads((bundle/'binding.json').read_text());snapshot=Path(binding['snapshot']);schedule=json.loads((snapshot/'schedule.json').read_text());batch=binding['batch_size'];carveout=int(sys.argv[3]) if len(sys.argv)>3 else None
lib=C.CDLL('libcuda.so.1');keep=[];alloc=[]
def api(name,types,*args):
 fn=getattr(lib,name);fn.argtypes=types;fn.restype=C.c_int;code=fn(*args)
 if code:raise RuntimeError((name,code,globals().get('active_node',{}).get('label')))
ptr=C.c_void_p;u64=C.c_uint64;u32=C.c_uint
api('cuInit',[u32],0);device=C.c_int();api('cuDeviceGet',[C.POINTER(C.c_int),C.c_int],C.byref(device),0);context=ptr();api('cuCtxCreate_v2',[C.POINTER(ptr),u32,C.c_int],C.byref(context),8,device)
with (snapshot/'memory.bin').open('rb') as f:
 memory=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
 for a in schedule['allocations']:
  address=u64();api('cuMemAlloc_v2',[C.POINTER(u64),C.c_size_t],C.byref(address),a['bytes']);alloc.append((a,address.value))
  view=(C.c_ubyte*a['bytes']).from_buffer(memory,a['blob_offset']);api('cuMemcpyHtoD_v2',[u64,ptr,C.c_size_t],address,C.cast(view,ptr),a['bytes']);del view
 # Keep the private mmap alive until ctypes launch buffers are retired.
def relocate(v):
 for a,new in alloc:
  if a['gpu']<=v<a['gpu']+a['bytes']:return new+v-a['gpu']
 return v
def upload(address,data):
 v=C.create_string_buffer(bytes(data));api('cuMemcpyHtoD_v2',[u64,ptr,C.c_size_t],relocate(address),v,len(data));api('cuCtxSynchronize',[])
def download_tokens():
 values=(u64*batch)();api('cuMemcpyDtoH_v2',[ptr,u64,C.c_size_t],values,relocate(schedule['metadata_gpu']),batch*8);return list(values)
modules={};functions={};graphs={};stream=ptr();api('cuStreamCreate',[C.POINTER(ptr),u32],C.byref(stream),1)
all_nodes=schedule['nodes']+[n for frame in schedule['frames'].values() for n in frame]
for n in all_nodes:
 path=n['module']['path'];key=(path,n['entry'])
 if path not in modules:
  module=ptr();api('cuModuleLoad',[C.POINTER(ptr),C.c_char_p],C.byref(module),path.encode());modules[path]=module
 if key not in functions:
  fn=ptr();api('cuModuleGetFunction',[C.POINTER(ptr),ptr,C.c_char_p],C.byref(fn),modules[path],n['entry'].encode());functions[key]=fn
  maximum=max(x['shared'] for x in all_nodes if (x['module']['path'],x['entry'])==key)
  if maximum:api('cuFuncSetAttribute',[ptr,C.c_int,C.c_int],fn,8,maximum)
  if carveout is not None:api('cuFuncSetAttribute',[ptr,C.c_int,C.c_int],fn,9,carveout)
def make_graph(name,nodes):
 api('cuStreamBeginCapture_v2',[ptr,C.c_int],stream,1)
 for n in nodes:
  active_node=n
  args=[]
  for p in n['parameters']:
   b=bytearray.fromhex(p['hex']);original=bytes(b);fixes=[]
   for at in range(0,len(b)-7,4):
    v=struct.unpack_from('<Q',original,at)[0]
    if relocate(v)!=v:fixes.append((at,relocate(v)))
   assert all(y[0]-x[0]>=8 for x,y in zip(fixes,fixes[1:]))
   for at,v in fixes:struct.pack_into('<Q',b,at,v)
   args.append((C.c_ubyte*len(b)).from_buffer_copy(b))
  pointers=(ptr*len(args))(*[C.cast(v,ptr) for v in args]);keep.append((args,pointers))
  api('cuLaunchKernel',[ptr,*([u32]*7),ptr,C.POINTER(ptr),C.POINTER(ptr)],functions[(n['module']['path'],n['entry'])],*n['grid'],*n['block'],n['shared'],stream,pointers,None)
 graph=ptr();api('cuStreamEndCapture',[ptr,C.POINTER(ptr)],stream,C.byref(graph));executable=ptr();api('cuGraphInstantiateWithFlags',[C.POINTER(ptr),ptr,u64],C.byref(executable),graph,0);graphs[name]=executable
 api('cuGraphUpload',[ptr,ptr],executable,stream)
for name,nodes in [('decode',schedule['nodes']),*sorted(schedule['frames'].items())]:make_graph(name,nodes)
api('cuStreamSynchronize',[ptr],stream)
events=[]
for _ in range(2):
 event=ptr();api('cuEventCreate',[C.POINTER(ptr),u32],C.byref(event),0);events.append(event)
def launch(name):
 api('cuEventRecord',[ptr,ptr],events[0],stream);start=time.perf_counter_ns();api('cuGraphLaunch',[ptr,ptr],graphs[name],stream);submitted=time.perf_counter_ns();api('cuEventRecord',[ptr,ptr],events[1],stream);api('cuEventSynchronize',[ptr],events[1]);done=time.perf_counter_ns();duration=C.c_float();api('cuEventElapsedTime',[C.POINTER(C.c_float),ptr,ptr],C.byref(duration),*events)
 return dict(gpu_ms=duration.value,submit_ns=submitted-start,host_ns=done-start)
cases=json.loads((snapshot/'result.json').read_text())['cases']
# One-token prefill comes before the streams; leave the final long decode's KV
# intact for its checked CUPTI sample. The first short stream resets its prefix.
cases=sorted(cases,key=lambda c:len(c['output_ids'])!=1)
result={'boundary':'identical snapshot/cubins; stock CUDA Graph; BF16; no TCP','batch':batch,'carveout_percent':carveout,'cases':[]};last=None
layout=schedule.get('metadata_layout',{'ids':0,'position':8,'slot':16,'indptr':24})
prefill_layout=schedule.get('prefill_layout',{'ids':0,'position':1024,'slot':2048,'qo':3072,'kv':3088})
def write(data,offset,values,fmt='q'):
 struct.pack_into('<%d%s'%(len(values),fmt),data,offset,*values)
for index,c in enumerate(cases):
 count=len(c['input_ids'])//batch;prefix=c.get('prefix_tokens',0);new_tokens=len(c['output_ids'])//batch
 metadata=bytearray(schedule['prefill_metadata_bytes'])
 if batch==1:
  ids=c['input_ids'][prefix:];positions=list(range(prefix,count));slots=list(range(prefix+1,count+1));qo=[0,count-prefix];kv=[0,prefix]
 else:
  assert count==128 and prefix==0
  ids=c['input_ids'];positions=list(range(count))*batch;slots=list(range(1,count*batch+1));qo=[row*count for row in range(batch+1)];kv=[0]*(batch+1)
 for name,values in [('ids',ids),('position',positions),('slot',slots),('qo',qo)]:write(metadata,prefill_layout[name],values)
 write(metadata,prefill_layout['kv'],kv,'i');upload(schedule['prefill_metadata_gpu'],metadata);launch(f'prefill_{count*batch}_p{prefix}')
 tokens=download_tokens();output=[[t] for t in tokens];timings=[]
 for step in range(1,new_tokens):
  position=count+step-1
  if batch==1:data=struct.pack('<QQQII',tokens[0],position,position+1,0,position+1)
  else:
   data=bytearray(schedule['metadata_bytes']);indices=[]
   for row in range(batch):
    indices.extend(range(row*count+1,(row+1)*count+1))
    indices.extend(batch*count+t*batch+row+1 for t in range(step))
   for name,values,fmt in [('ids',tokens,'q'),('position',[position]*batch,'q'),('slot',[batch*count+(step-1)*batch+row+1 for row in range(batch)],'q'),('indptr',[row*(position+1) for row in range(batch+1)],'i'),('lengths',[position+1]*batch,'i'),('indices',indices,'q')]:write(data,layout[name],values,fmt)
  upload(schedule['metadata_gpu'],data);timings.append(launch('decode'));tokens=download_tokens()
  for row,t in zip(output,tokens):row.append(t)
  last=(data,[c['output_ids'][(row+1)*new_tokens-1] for row in range(batch)])
 flattened=sum(output,[]);assert flattened==c['output_ids'],('tokens',index)
 result['cases'].append(dict(case=index,tokens=len(flattened),gpu_ms=statistics.median(x['gpu_ms'] for x in timings) if timings else None,submit_ns=statistics.median(x['submit_ns'] for x in timings) if timings else None))
 print('STOCK_GRAPH_CASE',result['cases'][-1],flush=True)
# Kineto initializes CUPTI before constructing the profiled graph. The clean
# CUDA-event control above has no profiler attached. No model arithmetic changes.
import torch
torch.cuda.init()
api('cuCtxSetCurrent',[ptr],context)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
 api('cuCtxSetCurrent',[ptr],context)
 make_graph('profile',schedule['nodes']);upload(schedule['metadata_gpu'],last[0]);launch('profile');assert download_tokens()==last[1]
profile.export_chrome_trace(str(run/'activity.json'))
rows=[r for r in json.loads((run/'activity.json').read_text())['traceEvents'] if r.get('cat')=='kernel']
assert len(rows)==len(schedule['nodes']),len(rows)
ordered=sorted(rows,key=lambda r:r['ts']);pairs=list(zip(schedule['nodes'],ordered))
fixed_ms=sum(r['dur'] for n,r in pairs if not n['label'].endswith(('/decode1','/decode2','/attention')))/1000
matmul_ms=sum(r['dur'] for n,r in pairs if n['label']=='lm_head' or n['label'].endswith(('/qkv','/attn_out','/gate_up','/down')))/1000
result.update(pass_=True,gate_tokens=sum(c['tokens'] for c in result['cases']),profile=dict(kernels=len(rows),sm_ms=sum(x['dur'] for x in rows)/1000,fixed_ms=fixed_ms,matmul_ms=matmul_ms,span_ms=(max(x['ts']+x['dur'] for x in rows)-min(x['ts'] for x in rows))/1000))

(run/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('STOCK_GRAPH_RESULT',result,flush=True)
