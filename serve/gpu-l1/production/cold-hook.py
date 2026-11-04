"""Cheap existing-method wall timers; no compute or submission changes."""
import builtins,functools,json,os,sys,time
original_import=builtins.__import__;patched=False
def importing(name,*args,**kwargs):
 global patched
 result=original_import(name,*args,**kwargs)
 module=sys.modules.get('sglang.srt.model_executor.model_runner')
 if not patched and module is not None and hasattr(module,'ModelRunner'):
  patched=True
  for method in ['init_torch_distributed','load_model','init_cuda_graphs']:
   original=getattr(module.ModelRunner,method)
   def wrap(function,label):
    @functools.wraps(function)
    def timed(*a,**kw):
     start=time.monotonic_ns();print('COLD_PHASE',json.dumps(dict(phase=label,event='begin',ns=start,pid=os.getpid())),flush=True)
     try:return function(*a,**kw)
     finally:print('COLD_PHASE',json.dumps(dict(phase=label,event='end',ns=time.monotonic_ns(),elapsed_ns=time.monotonic_ns()-start,pid=os.getpid())),flush=True)
    return timed
   setattr(module.ModelRunner,method,wrap(original,method))
 return result
builtins.__import__=importing
