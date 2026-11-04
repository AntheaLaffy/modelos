"""Builder only: retain stock engine graphs and their named input slots.

The stock CUDA stack compiles the existing eager prefill call. Decode uses the
engine's existing graphs. No GPU instruction, QMD or parameter is rewritten.
"""
import builtins,ctypes,functools,json,os,sys
from pathlib import Path
import torch

root=Path(os.environ['MODELOS_FAMILY_CAPTURE']);observer=ctypes.CDLL(None)
observer.l1_checkpoint.argtypes=[ctypes.c_char_p]
original_replay=torch.cuda.CUDAGraph.replay
active=None;pending=None;cache={};programs={};seen=set();patched=set()

def tensors(value,name,depth,seen=None,result=None):
    seen=set()if seen is None else seen;result={}if result is None else result
    if id(value)in seen:return result
    seen.add(id(value))
    if isinstance(value,torch.Tensor):
        if value.device.type=='cuda':result[name]=dict(va=value.data_ptr(),bytes=value.numel()*value.element_size(),shape=list(value.shape),stride=list(value.stride()),dtype=str(value.dtype))
    elif depth>0:
        fields=value.items()if isinstance(value,dict)else enumerate(value)if isinstance(value,(tuple,list))else vars(value).items()if hasattr(value,'__dict__')else []
        for key,item in fields:
            if not str(key).startswith('__'):tensors(item,name+'.'+str(key),depth-1,seen,result)
    return result

def integer_refs(value,name,depth,result=None):
    result={}if result is None else result
    if isinstance(value,torch.Tensor):
        if value.device.type=='cuda'and not value.is_floating_point():result[name]=value
    elif depth>0:
        fields=value.items()if isinstance(value,dict)else enumerate(value)if isinstance(value,(tuple,list))else vars(value).items()if hasattr(value,'__dict__')else []
        for key,item in fields:
            if not str(key).startswith('__'):integer_refs(item,name+'.'+str(key),depth-1,result)
    return result

def save():
    (root/('programs-%d.json'%os.getpid())).write_text(json.dumps(programs,indent=2)+'\n')

def replay(graph):
    global pending
    phase=(root/'phase').read_text().strip()
    if active is None or not phase.startswith('case-'):return original_replay(graph)
    runner,batch,kind=active
    bucket=batch.batch_size
    names=tensors(batch,'batch',3)
    names.update(tensors(runner,'runner',3))
    if kind=='decode':
        cg=runner.decode_cuda_graph_runner;bucket=cg.bs
        if bucket!=batch.batch_size:return original_replay(graph)
        names.update(tensors(cg.buffers,'buffers',2))
        names.update(tensors(runner.attn_backend,'attention',2))
    key=('%s-%d'%(kind,bucket))+('-%d'%batch.input_ids.numel()if kind=='prefill'else'')
    if (phase,key)in seen or len(programs.get(key,{}).get('captures',[]))>=2:return original_replay(graph)
    seen.add((phase,key));label=phase+'-g%x'%id(graph)
    torch.cuda.synchronize();observer.l1_checkpoint((label+'-before').encode())
    result=original_replay(graph)
    torch.cuda.synchronize();observer.l1_checkpoint((label+'-after').encode())
    pending=(phase,key,label)
    p=programs.setdefault(key,dict(kind=kind,batch=bucket,tokens=batch.input_ids.numel(),graph=id(graph),slots=names,captures=[]))
    backend=runner.attn_backend
    p['attention_config']=dict(max_splits=backend.max_kv_splits,static_splits=backend.static_kv_splits,
      cores=backend.device_core_count,heads=backend.num_head,kv_heads=backend.num_kv_head)
    assert p['graph']==id(graph),(key,p['graph'],id(graph))
    p['captures'].append(dict(phase=phase,label=label));save()
    return result

torch.cuda.CUDAGraph.replay=replay

def patch_runner(cls):
    original=cls._forward_raw
    @functools.wraps(original)
    def forward(self,forward_batch,*args,**kwargs):
        global active
        if not (root/'phase').read_text().strip().startswith('case-'):
            return original(self,forward_batch,*args,**kwargs)
        batch=forward_batch;kind='prefill'if batch.forward_mode.is_extend()else'decode'
        previous=active;active=(self,batch,kind)
        try:
            if kind!='prefill':return original(self,batch,*args,**kwargs)
            key=(batch.batch_size,batch.input_ids.numel())
            if key not in cache:
                torch.cuda.synchronize();graph=torch.cuda.CUDAGraph();stream=torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    original(self,batch,*args,**kwargs);torch.cuda.synchronize()
                    with torch.cuda.graph(graph,stream=stream):result=original(self,batch,*args,**kwargs)
                torch.cuda.synchronize()
                cache[key]=(batch,graph,result,integer_refs(batch,'batch',2))
            old,graph,result,refs=cache[key]
            if old is not batch:
                current=integer_refs(batch,'batch',2)
                for name,target in refs.items():
                    source=current[name];assert source.shape==target.shape and source.dtype==target.dtype,(name,source.shape,target.shape)
                    if source.data_ptr()!=target.data_ptr():target.copy_(source)
            active=(self,old,kind);graph.replay();return result
        finally:active=previous
    cls._forward_raw=forward

def patch_sampler(cls):
    original=cls.forward
    @functools.wraps(original)
    def sample(self,*args,**kwargs):
        global pending
        result=original(self,*args,**kwargs)
        if pending is not None:
            phase,key,label=pending;pending=None
            torch.cuda.synchronize();observer.l1_checkpoint((label+'-sampled').encode())
            output=tensors(result,'output',2)
            assert 'output'in output,output.keys()
            programs[key]['captures'][-1]['output']=output['output'];save()
        return result
    cls.forward=sample

original_import=builtins.__import__
def importing(name,*args,**kwargs):
    result=original_import(name,*args,**kwargs)
    for module_name,class_name,patch in [('sglang.srt.model_executor.model_runner','ModelRunner',patch_runner),('sglang.srt.layers.sampler','Sampler',patch_sampler)]:
        if class_name in patched:continue
        module=sys.modules.get(module_name)
        if module is not None and hasattr(module,class_name):patched.add(class_name);patch(getattr(module,class_name))
    if len(patched)==2:builtins.__import__=original_import
    return result
builtins.__import__=importing
