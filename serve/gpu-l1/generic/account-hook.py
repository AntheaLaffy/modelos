"""Optional counters around production stages and the production forward stream.

Only the dedicated accounting request uses this hook. It adds no kernels and
does not generate an activity trace. Counter files stay in the caller's PVC
directory; the guest endpoint reads its own coherent mmap page cache.
"""
import builtins,ctypes,functools,mmap,os,struct,sys,time
from pathlib import Path
root=Path(os.environ['MODELOS_ACCOUNT_DIR']);root.mkdir(exist_ok=True)
cuda_library=None
file=(root/('%d.cpu'%os.getpid())).open('w+b');file.truncate(8*16);counts=mmap.mmap(file.fileno(),8*16)
def add(index,value):struct.pack_into('<Q',counts,index*8,struct.unpack_from('<Q',counts,index*8)[0]+int(value))
def tokenizer(cls):
 original=cls._tokenize_texts
 @functools.wraps(original)
 async def wrapped(self,*args,**kwargs):
  start=time.thread_time_ns()
  try:return await original(self,*args,**kwargs)
  finally:add(0,time.thread_time_ns()-start)
 cls._tokenize_texts=wrapped
 generate=cls.generate_request
 async def request(self,*args,**kwargs):
  start=time.thread_time_ns()
  try:
   async for output in generate(self,*args,**kwargs):yield output
  finally:add(7,time.thread_time_ns()-start)
 cls.generate_request=request
def detokenizer(cls):
 original=cls._decode_batch_token_id_output
 @functools.wraps(original)
 def wrapped(self,*args,**kwargs):
  start=time.thread_time_ns()
  try:return original(self,*args,**kwargs)
  finally:add(1,time.thread_time_ns()-start)
 cls._decode_batch_token_id_output=wrapped
def scheduler(cls):
 import collections,torch
 pending=collections.deque()
 def report():
  while pending and pending[0][1].query():
   begin,end,prefill=pending.popleft();add(3 if prefill else 4,round(begin.elapsed_time(end)*1e6));add(5 if prefill else 6,1)
 original=cls.run_batch
 def run(self,batch,*args,**kwargs):
  begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
  begin.record(self.forward_stream);cpu=time.thread_time_ns()
  try:return original(self,batch,*args,**kwargs)
  finally:
   add(2,time.thread_time_ns()-cpu);end.record(self.forward_stream);pending.append((begin,end,batch.forward_mode.is_extend()))
 cls.run_batch=run
 original_result=cls.process_batch_result
 def result(self,batch,*args,**kwargs):
  requests=tuple(batch.reqs)if batch is not None else()
  cpu=time.thread_time_ns()
  try:return original_result(self,batch,*args,**kwargs)
  finally:
   add(2,time.thread_time_ns()-cpu);report()
   if cuda_library is not None and requests and all(req.finished()for req in requests):
    add(8,1);assert cuda_library.modelos_account_flush()==0,'CUPTI copy interval flush'
 cls.process_batch_result=result
 original_next=cls.get_next_batch_to_run
 def next_batch(self,*args,**kwargs):
  report();cpu=time.thread_time_ns();batch=original_next(self,*args,**kwargs)
  if batch is not None:add(2,time.thread_time_ns()-cpu)
  return batch
 cls.get_next_batch_to_run=next_batch
 original_input=cls.process_input_requests
 def admission(self,requests,*args,**kwargs):
  if not requests:return original_input(self,requests,*args,**kwargs)
  cpu=time.thread_time_ns()
  try:return original_input(self,requests,*args,**kwargs)
  finally:add(2,time.thread_time_ns()-cpu)
 cls.process_input_requests=admission
def runner(cls):
 original=cls._forward_raw;library=None
 def forward(self,*args,**kwargs):
  global cuda_library
  nonlocal library
  if library is None:
   library=ctypes.CDLL(os.environ['MODELOS_ACCOUNT_LIBRARY']);library.modelos_account_cuda.argtypes=[ctypes.c_char_p]
   status=library.modelos_account_cuda(os.fsencode(root/('%d.cuda'%os.getpid())));assert status==0,('CUPTI CPU counter',status);cuda_library=library
  return original(self,*args,**kwargs)
 cls._forward_raw=forward
def endpoint(module):
 @module.app.get('/modelos_accounting')
 async def snapshot(reset:bool=False,stop:bool=False):
  import asyncio
  await asyncio.sleep(.02)
  result={'cpu':[0]*16,'cuda':[0]*10}
  library=ctypes.CDLL(os.environ['MODELOS_ACCOUNT_LIBRARY'])
  if reset:result['net_status']=library.modelos_account_net_start()
  if stop:
   elapsed=ctypes.c_uint64();events=ctypes.c_uint64();library.modelos_account_net_read.argtypes=[ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_uint64)]
   result.update(net_status=library.modelos_account_net_read(ctypes.byref(elapsed),ctypes.byref(events)),nic_ns=elapsed.value,nic_events=events.value)
  for kind,length in [('cpu',16),('cuda',10)]:
   for path in root.glob('*.'+kind):
    data=path.read_bytes()
    if len(data)==length*8:
     for i,value in enumerate(struct.unpack('<%dQ'%length,data)):result[kind][i]+=value
  return result
original_import=builtins.__import__;patched=set()
targets=[('sglang.srt.managers.tokenizer_manager','TokenizerManager',tokenizer),('sglang.srt.managers.detokenizer_manager','DetokenizerManager',detokenizer),('sglang.srt.managers.scheduler','Scheduler',scheduler),('sglang.srt.model_executor.model_runner','ModelRunner',runner),('sglang.srt.entrypoints.http_server','app',endpoint)]
def importing(name,*args,**kwargs):
 result=original_import(name,*args,**kwargs)
 for module_name,attribute,patch in targets:
  if module_name in patched:continue
  module=sys.modules.get(module_name)
  if module is not None and hasattr(module,attribute):patched.add(module_name);patch(module if attribute=='app'else getattr(module,attribute))
 if len(patched)==len(targets):builtins.__import__=original_import
 return result
builtins.__import__=importing
