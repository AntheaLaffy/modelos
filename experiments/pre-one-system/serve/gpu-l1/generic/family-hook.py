"""Builder only: retain stock engine graphs and their named input slots.

The stock CUDA stack compiles the existing eager prefill call. Decode uses the
engine's existing graphs. No GPU instruction, QMD or parameter is rewritten.
"""
import builtins,ctypes,functools,json,os,sys,threading,time
from pathlib import Path
import torch

root=Path(os.environ['MODELOS_FAMILY_CAPTURE']);linux_service=os.environ.get('MODELOS_LINUX_SERVICE')=='1';observer=ctypes.CDLL(None)
output_dma=os.environ.get('MODELOS_FAMILY_OUTPUT_DMA')=='1'
joined_graph=os.environ.get('MODELOS_FAMILY_JOINED_GRAPH')=='1'
completion_events=os.environ.get('MODELOS_FAMILY_COMPLETION_EVENTS')=='1'
assert not(output_dma and joined_graph),'Measure launch and DMA changes separately'
assert not(completion_events and joined_graph),'Completion events require the separate model/sampler capture boundary'
dma_samplers={}
model_graphs={};whole_graphs={};model_events={}
linux_models={}
if linux_service or joined_graph:
    def retain_model(graph):
        # Clone before PyTorch destroys its template. Leave the production
        # graph's ordinary instantiation and replay behaviour unchanged.
        driver=ctypes.CDLL('libcuda.so.1');clone=ctypes.c_void_p()
        driver.cuGraphClone.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p]
        assert driver.cuGraphClone(ctypes.byref(clone),graph.raw_cuda_graph())==0
        linux_models[id(graph)]=clone.value
    torch.cuda.graphs.register_graph_capture_end_hook(retain_model)
observer.l1_checkpoint.argtypes=[ctypes.c_char_p]
original_replay=torch.cuda.CUDAGraph.replay
active=None;pending=None;cache={};programs={};seen=set();patched=set()
linux_samplers={};linux_started=False
linux_done=threading.Event()

def linux_wait(context):
    try:
        while(root/'phase').read_text().strip()not in('linux-reference','linux-idle'):time.sleep(.1)
        driver=ctypes.CDLL('libcuda.so.1');assert driver.cuCtxSetCurrent(context)==0
        torch.cuda.synchronize();assert observer.l1_image_detach()==0
        (root/'linux-detached.json').write_text(json.dumps(dict(recorder_detached=True)))
        while not(root/'linux-start.json').exists():time.sleep(.1)
        command=json.loads((root/'linux-start.json').read_text())
        library=ctypes.CDLL(command['library']);library.modelos_linux_serve.argtypes=[ctypes.c_void_p]
        if command.get('bind_live'):
            import importlib.util
            spec=importlib.util.spec_from_file_location('cold_linux_bind',Path(__file__).with_name('linux-prepare.py'));binding=importlib.util.module_from_spec(spec);spec.loader.exec_module(binding)
            binding.bind_live(library,root)
        status=library.modelos_linux_serve(context)
        (root/'linux-stopped.json').write_text(json.dumps(dict(status=status)))
    except BaseException as error:(root/'linux-stopped.json').write_text(json.dumps(dict(error=repr(error))))
    finally:linux_done.set()

def patch_scheduler(cls):
    original=cls.ingest_requests
    @functools.wraps(original)
    def ingest(self,*args,**kwargs):
        if(root/'phase').read_text().strip()=='linux-idle':linux_done.wait()
        return original(self,*args,**kwargs)
    cls.ingest_requests=ingest
    if os.environ.get('MODELOS_FAMILY_ROUND_POLICY')=='1':
        prefill=cls.get_new_batch_prefill
        @functools.wraps(prefill)
        def budgeted(self,*args,**kwargs):
            # Builder-only policy at idle request boundaries, read immediately
            # before scheduling (an ingest may have begun before HTTP arrived).
            # Reuse production chunking/forwards, not a new kernel provider.
            policy=json.loads((root/'round-policy.json').read_text())
            self.chunked_prefill_size=policy['prefill_tokens']
            return prefill(self,*args,**kwargs)
        cls.get_new_batch_prefill=budgeted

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
    prefix=list(batch.extend_prefix_lens_cpu or [])if kind=='prefill'else[]
    extend=list(batch.extend_seq_lens_cpu or [])if kind=='prefill'else[]
    key=('%s-%d'%(kind,bucket))+('-%d'%batch.input_ids.numel()if kind=='prefill'else'')
    if any(prefix):key+='-p'+','.join(map(str,prefix))+'-e'+','.join(map(str,extend))
    if (phase,key)in seen or len(programs.get(key,{}).get('captures',[]))>=2:return original_replay(graph)
    seen.add((phase,key));label=phase+'-g%x'%id(graph)
    model_graphs[key]=graph
    result=None
    if not joined_graph:
        if completion_events and key not in model_events:
            # Materialize CUDA's own event resources outside the program's
            # observed replay. Keep the event alive with its retained graph.
            assert observer.l1_image_auxiliary(1)==0
            try:
                # A disable-timing event may only reference the existing
                # stream completion without a new GPU publication. A timed
                # event requires an observed hardware timestamp operation.
                event=torch.cuda.Event(enable_timing=True)
                event.record(torch.cuda.current_stream());event.synchronize()
                model_events[key]=event
            finally:assert observer.l1_image_auxiliary(0)==0
        torch.cuda.synchronize();observer.l1_checkpoint((label+'-before').encode())
        result=original_replay(graph)
        if completion_events:
            # Record what the stock driver submits for a true stream-order
            # completion after this exact graph. No semaphore or QMD is built
            # here; the image compiler retains CUDA's original commands.
            model_events[key].record(torch.cuda.current_stream())
            model_events[key].synchronize()
        torch.cuda.synchronize()
        if not output_dma:observer.l1_checkpoint((label+'-after').encode())
    pending=(phase,key,label)
    p=programs.setdefault(key,dict(kind=kind,batch=bucket,tokens=batch.input_ids.numel(),graph=id(graph),slots=names,captures=[]))
    p['model_completion_event']='timestamped'if completion_events else None
    if kind=='prefill':p.update(prefix_lengths=prefix,extend_lengths=extend)
    if linux_service:p['linux_model_graph']=linux_models[id(graph)]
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
            # Prefix metadata changes both tensor capacity and production
            # launch specialization. It is not interchangeable with prefix=0.
            key=(batch.batch_size,batch.input_ids.numel(),
                 tuple(batch.extend_prefix_lens_cpu or []),tuple(batch.extend_seq_lens_cpu or []))
            if key not in cache:
                # Production warmup/autotuning can itself replay CUDA graphs.
                # They are not the forward's entry point. Retain their RM
                # resources, but let only the prepared outer graph below
                # define a serving program and its named input bindings.
                preparing=active;active=None
                assert observer.l1_image_auxiliary(1)==0
                try:
                    torch.cuda.synchronize();graph=torch.cuda.CUDAGraph();stream=torch.cuda.Stream()
                    with torch.cuda.stream(stream):
                        original(self,batch,*args,**kwargs);torch.cuda.synchronize()
                        with torch.cuda.graph(graph,stream=stream):result=original(self,batch,*args,**kwargs)
                    torch.cuda.synchronize()
                    # First replay may lazily upload descriptors; it remains
                    # builder work, outside the captured production replay.
                    original_replay(graph);torch.cuda.synchronize()
                    cache[key]=(batch,graph,result,integer_refs(batch,'batch',2))
                finally:
                    assert observer.l1_image_auxiliary(0)==0
                    active=preparing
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
        global pending,linux_started
        if pending is not None and joined_graph:
            phase,key,label=pending;pending=None
            driver=ctypes.CDLL('libcuda.so.1')
            driver.cuGraphLaunch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
            if key not in whole_graphs:
                assert observer.l1_image_auxiliary(1)==0
                try:
                    original_replay(model_graphs[key]);expected=original(self,*args,**kwargs);torch.cuda.synchronize()
                    child=torch.cuda.CUDAGraph(keep_graph=True);stream=torch.cuda.Stream()
                    with torch.cuda.stream(stream):
                        with torch.cuda.graph(child,stream=stream):sampled=original(self,*args,**kwargs)
                    original_replay(child);torch.cuda.synchronize()
                    graph=ctypes.c_void_p();model=ctypes.c_void_p();sample=ctypes.c_void_p();executable=ctypes.c_void_p()
                    driver.cuGraphCreate.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_uint]
                    driver.cuGraphAddChildGraphNode.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t,ctypes.c_void_p]
                    driver.cuGraphInstantiateWithFlags.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p,ctypes.c_uint64]
                    driver.cuGraphUpload.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
                    assert driver.cuGraphCreate(ctypes.byref(graph),0)==0
                    assert driver.cuGraphAddChildGraphNode(ctypes.byref(model),graph,None,0,ctypes.c_void_p(linux_models[id(model_graphs[key])]))==0
                    assert driver.cuGraphAddChildGraphNode(ctypes.byref(sample),graph,ctypes.byref(model),1,ctypes.c_void_p(child.raw_cuda_graph()))==0
                    assert driver.cuGraphInstantiateWithFlags(ctypes.byref(executable),graph,0)==0
                    assert driver.cuGraphUpload(executable,ctypes.c_void_p(stream.cuda_stream))==0
                    assert driver.cuGraphLaunch(executable,ctypes.c_void_p(stream.cuda_stream))==0
                    torch.cuda.synchronize();assert torch.equal(sampled,expected),'Joined production graph differs'
                    whole_graphs[key]=(graph,executable,stream,child,sampled)
                finally:assert observer.l1_image_auxiliary(0)==0
            graph,executable,stream,child,result=whole_graphs[key]
            torch.cuda.synchronize();observer.l1_checkpoint((label+'-before').encode())
            assert driver.cuGraphLaunch(executable,ctypes.c_void_p(stream.cuda_stream))==0
            torch.cuda.synchronize();observer.l1_checkpoint((label+'-after').encode())
            observer.l1_checkpoint((label+'-sampled').encode())
            output=tensors(result,'output',2)['output'];program=programs[key]
            program.update(joined_graph=True,linux_model_graph=graph.value,linux_sampler_graph=0,linux_output=output)
            program['captures'][-1]['output']=output;save()
            if linux_service and not linux_started:
                context=ctypes.c_void_p();assert driver.cuCtxGetCurrent(ctypes.byref(context))==0 and context.value
                (root/'linux-context.json').write_text(json.dumps(dict(context=context.value)))
                threading.Thread(target=linux_wait,args=(context,),daemon=True).start();linux_started=True
            return result
        if pending is not None and output_dma:
            phase,key,label=pending;pending=None
            if key not in dma_samplers:
                # CUDA captures the production sampler and its asynchronous
                # pinned-host readback. No CE packet or GPU kernel is authored.
                assert observer.l1_image_auxiliary(1)==0
                try:
                    expected=original(self,*args,**kwargs)
                    host=torch.empty_like(expected,device='cpu',pin_memory=True)
                    graph=torch.cuda.CUDAGraph(keep_graph=True);stream=torch.cuda.Stream()
                    with torch.cuda.stream(stream):
                        with torch.cuda.graph(graph,stream=stream):
                            sampled=original(self,*args,**kwargs)
                            host.copy_(sampled,non_blocking=True)
                    original_replay(graph);torch.cuda.synchronize()
                    assert torch.equal(sampled,expected),'Production DMA sampler differs'
                    driver=ctypes.CDLL('libcuda.so.1');address=ctypes.c_uint64()
                    get=driver.cuMemHostGetDevicePointer_v2
                    get.argtypes=[ctypes.POINTER(ctypes.c_uint64),ctypes.c_void_p,ctypes.c_uint]
                    assert get(ctypes.byref(address),ctypes.c_void_p(host.data_ptr()),0)==0
                    slot=dict(va=address.value,cpu=host.data_ptr(),bytes=host.numel()*host.element_size(),shape=list(host.shape),stride=list(host.stride()),dtype=str(host.dtype),host_pinned=True)
                    dma_samplers[key]=(graph,sampled,host,slot)
                finally:assert observer.l1_image_auxiliary(0)==0
            graph,result,host,slot=dma_samplers[key]
            torch.cuda.synchronize();observer.l1_checkpoint((label+'-after').encode())
            original_replay(graph);torch.cuda.synchronize()
            observer.l1_checkpoint((label+'-sampled').encode())
            program=programs[key];program['output_dma']=True
            program['device_output']=tensors(result,'output',2)['output']
            program['captures'][-1]['output']=slot
            if linux_service:
                linux_samplers[key]=(graph,result)
                program['linux_sampler_graph']=graph.raw_cuda_graph()
                program['linux_output']=slot
                if not linux_started:
                    context=ctypes.c_void_p();driver=ctypes.CDLL('libcuda.so.1')
                    assert driver.cuCtxGetCurrent(ctypes.byref(context))==0 and context.value
                    (root/'linux-context.json').write_text(json.dumps(dict(context=context.value)))
                    threading.Thread(target=linux_wait,args=(context,),daemon=True).start();linux_started=True
            save();return result
        result=original(self,*args,**kwargs)
        if pending is not None:
            phase,key,label=pending;pending=None
            torch.cuda.synchronize();observer.l1_checkpoint((label+'-sampled').encode())
            output=tensors(result,'output',2)
            assert 'output'in output,output.keys()
            if linux_service and key not in linux_samplers:
                # Capture the existing production sampler. CUDA joins this
                # child to the retained original model graph in the control;
                # Python and SGLang's scheduler are outside its request path.
                graph=torch.cuda.CUDAGraph(keep_graph=True);stream=torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    with torch.cuda.graph(graph,stream=stream):sampled=original(self,*args,**kwargs)
                torch.cuda.synchronize();graph.replay();torch.cuda.synchronize()
                assert torch.equal(sampled,result),'Captured production sampler differs'
                linux_samplers[key]=(graph,sampled)
                programs[key]['linux_sampler_graph']=graph.raw_cuda_graph()
                programs[key]['linux_output']=tensors(sampled,'output',2)['output']
                if not linux_started:
                    context=ctypes.c_void_p();driver=ctypes.CDLL('libcuda.so.1')
                    assert driver.cuCtxGetCurrent(ctypes.byref(context))==0
                    assert context.value,'Production worker has no current CUDA context'
                    (root/'linux-context.json').write_text(json.dumps(dict(context=context.value)))
                    threading.Thread(target=linux_wait,args=(context,),daemon=True).start();linux_started=True
            programs[key]['captures'][-1]['output']=output['output'];save()
        return result
    cls.forward=sample

original_import=builtins.__import__
def importing(name,*args,**kwargs):
    result=original_import(name,*args,**kwargs)
    targets=[('sglang.srt.model_executor.model_runner','ModelRunner',patch_runner),('sglang.srt.layers.sampler','Sampler',patch_sampler)]
    if linux_service or os.environ.get('MODELOS_FAMILY_ROUND_POLICY')=='1':targets.append(('sglang.srt.managers.scheduler','Scheduler',patch_scheduler))
    for module_name,class_name,patch in targets:
        if class_name in patched:continue
        module=sys.modules.get(module_name)
        if module is not None and hasattr(module,class_name):patched.add(class_name);patch(getattr(module,class_name))
    if len(patched)==len(targets):builtins.__import__=original_import
    return result
builtins.__import__=importing
