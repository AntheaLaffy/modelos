#!/usr/bin/env python3
"""Exact snapshot/cubins under ordinary CUDA Graph; reference guest only."""
import ctypes as C,json,mmap,statistics,struct,sys,time
from pathlib import Path
run=Path(sys.argv[1]);bundle=Path(sys.argv[2]);run.mkdir(parents=True,exist_ok=True)
binding=json.loads((bundle/'binding.json').read_text());snapshot=Path(binding['snapshot']);schedule=json.loads((snapshot/'schedule.json').read_text())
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
 v=C.create_string_buffer(bytes(data));api('cuMemcpyHtoD_v2',[u64,ptr,C.c_size_t],relocate(address),v,len(data))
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
for name,nodes in [('decode',schedule['nodes']),*sorted(schedule['frames'].items())]:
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
api('cuStreamSynchronize',[ptr],stream)
# Reuse the service lane exact-snapshot CUDA Graph control, with batched warm repeats.
batch = binding['batch_size']
case = json.loads((snapshot / 'result.json').read_text())['cases'][-1]
assert len(case['input_ids']) == batch * 128
layout = schedule.get('metadata_layout', {'ids': 0, 'position': 8, 'slot': 16, 'indptr': 24})
prefill_layout = schedule.get('prefill_layout', {'ids': 0, 'position': 1024, 'slot': 2048, 'qo': 3072, 'kv': 3088})

def write(data, offset, values, fmt='q'):
 struct.pack_into('<%d%s' % (len(values), fmt), data, offset, *values)

def read_tokens():
 values = (u64 * batch)()
 api('cuMemcpyDtoH_v2', [ptr, u64, C.c_size_t], values, relocate(schedule['metadata_gpu']), batch * 8)
 return list(values)

def replay(name):
 api('cuGraphLaunch', [ptr, ptr], graphs[name], stream)
 api('cuStreamSynchronize', [ptr], stream)

result = {'boundary': 'same composed cubins; CUDA Graph; no TCP; BF16; one warmup and three warm repeats', 'batch': batch, 'repeats': []}
for repeat in range(4):
 metadata = bytearray(schedule['prefill_metadata_bytes'])
 for field, values in [('ids', case['input_ids']), ('position', list(range(128)) * batch), ('slot', list(range(1, batch * 128 + 1))), ('qo', [s * 128 for s in range(batch + 1)])]:
  write(metadata, prefill_layout[field], values)
 # Prefix length is zero; kv_indptr remains zero.
 started = time.perf_counter_ns()
 upload(schedule['prefill_metadata_gpu'], metadata)
 replay('prefill_%d_p0' % (batch * 128))
 tokens = read_tokens(); output = [[t] for t in tokens]
 prefill_ns = time.perf_counter_ns() - started
 decode_started = time.perf_counter_ns()
 for index in range(1, 128):
  position = 127 + index
  data = bytearray(schedule.get('metadata_bytes', 32))
  if batch == 1:
   data[:] = struct.pack('<QQQII', tokens[0], position, position + 1, 0, position + 1)
  else:
   indices = []
   for s in range(batch):
    indices.extend(range(s * 128 + 1, (s + 1) * 128 + 1))
    indices.extend(batch * 128 + t * batch + s + 1 for t in range(index))
   for field, values, fmt in [('ids', tokens, 'q'), ('position', [position] * batch, 'q'), ('slot', [batch * 128 + (index - 1) * batch + s + 1 for s in range(batch)], 'q'), ('indptr', [s * (position + 1) for s in range(batch + 1)], 'i'), ('lengths', [position + 1] * batch, 'i'), ('indices', indices, 'q')]:
    write(data, layout[field], values, fmt)
  upload(schedule['metadata_gpu'], data); replay('decode'); tokens = read_tokens()
  for s, token in enumerate(tokens): output[s].append(token)
 decode_ns = time.perf_counter_ns() - decode_started
 total_ns = time.perf_counter_ns() - started
 assert sum(output, []) == case['output_ids'], ('token gate', repeat)
 row = {'repeat': repeat, 'prefill_ms': prefill_ns / 1e6, 'decode_ms_per_step': decode_ns / 127e6, 'tok_s': batch * 128e9 / total_ns, 'decode_tok_s': batch * 127e9 / decode_ns, 'tokens': batch * 128}
 if repeat: result['repeats'].append(row)
 print('GRAPH_REPEAT', row, flush=True)
result.update(pass_=True, tok_s=statistics.median(r['tok_s'] for r in result['repeats']), decode_ms_per_step=statistics.median(r['decode_ms_per_step'] for r in result['repeats']))
(run / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print('GRAPH_RESULT', result, flush=True)
