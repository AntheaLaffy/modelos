"""Engine-independent Torch graph observation; no kernel or parameter rewriting."""
import ctypes
import inspect
import json
import os
from pathlib import Path
import threading
import sys


def install():
    import torch
    root = Path(os.environ['MODELOS_IMAGE_CAPTURE'])
    observer = ctypes.CDLL(None)
    observer.l1_checkpoint.argtypes = [ctypes.c_char_p]
    original = torch.cuda.CUDAGraph.replay
    captured = set()
    lock = threading.Lock()
    armed = set()
    input_records = {}
    observer_stream = None
    output_method = os.environ.get('MODELOS_IMAGE_OUTPUT_METHOD', '')

    def arm_output(phase):
        if not output_method or phase in armed:
            return
        armed.add(phase)
        previous = sys.getprofile()

        def observe(frame, event, value):
            owner = frame.f_locals.get('self')
            method = frame.f_globals.get('__name__', '') + '.' + type(owner).__name__ + '.' + frame.f_code.co_name
            if event == 'return' and method == output_method:
                sys.setprofile(previous)
                names = {}
                output=value
                for key in os.environ.get('MODELOS_IMAGE_RETURN_TENSOR', '').split('.'):
                    if key:output=output[key] if isinstance(output,dict) else getattr(output,key)
                tensors(output, 'output', 3, set(), names)
                torch.cuda.synchronize()
                observer.l1_checkpoint((phase + '-sampled').encode())
                (root / ('output-%d-%s.json' % (os.getpid(), phase))).write_text(json.dumps(names, indent=2) + '\n')
            elif previous:
                previous(frame, event, value)

        sys.setprofile(observe)

    def tensors(value, name, depth, seen, result):
        if name.endswith('.forward_mode') and hasattr(value, 'name'):
            result[name]=dict(device='cpu',dtype='enum',shape=[],values=value.name)
            return
        scalar_fields={'device_core_count','static_kv_splits','max_kv_splits','num_head','num_kv_head',
                       'page_size','enable_deterministic','split_tile_size','dcp_size','sliding_window_size'}
        if name.rsplit('.',1)[-1] in scalar_fields and (value is None or isinstance(value,(int,bool,float))):
            result[name]=dict(device='cpu',dtype='scalar',shape=[],values=value)
            return
        if name.endswith('.origin_input_ids') and isinstance(value,list) and all(isinstance(v,int) for v in value):
            result[name]=dict(device='cpu',dtype='integer_list',shape=[len(value)],values=value)
            return
        if hasattr(value,'__dict__'):
            for index,req in enumerate(vars(value).get('reqs') or []):
                original=getattr(req,'origin_input_ids',None)
                if isinstance(original,list) and all(isinstance(v,int) for v in original):
                    result[name+'.reqs.%d.origin_input_ids'%index]=dict(device='cpu',dtype='integer_list',shape=[len(original)],values=original)
            original=vars(value).get('origin_input_ids')
            if isinstance(original,list) and all(isinstance(v,int) for v in original):
                result[name+'.origin_input_ids']=dict(device='cpu',dtype='integer_list',shape=[len(original)],values=original)
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            result[name] = dict(va=value.data_ptr(), bytes=value.numel()*value.element_size(),
                                shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype), device=str(value.device))
            if value.device.type == 'cpu' and value.numel() <= 64:
                result[name]['values'] = value.tolist()
            return
        if depth <= 0:
            return
        if isinstance(value, dict):
            fields = value.items()
        elif isinstance(value, (tuple, list)):
            fields = enumerate(value)
        elif hasattr(value, '__dict__'):
            fields = vars(value).items()
        else:
            return
        for key, child in fields:
            if not str(key).startswith('__'):
                tensors(child, name + '.' + str(key), depth-1, seen, result)

    def record_input_slots(graph,phase):
        nonlocal observer_stream
        if phase!='prompt-a' or os.environ.get('MODELOS_IMAGE_RECORD_INPUTS')!='1':return
        selection=json.loads(os.environ.get('MODELOS_IMAGE_INPUT_SLOTS','{}'))
        def resolve(value,path):
            for key in path.split('.'):
                value=value[key] if isinstance(value,dict) else getattr(value,key)
            return value
        frame=inspect.currentframe().f_back; runner=None; ids_tensor=None; selected=[]
        visited=[]
        for _ in range(7):
            if frame is None:break
            if selection:
                try:
                    candidate_ids=resolve(frame.f_locals,selection['input_ids'])
                    candidate_slots=[(path,resolve(frame.f_locals,path)) for path in selection['metadata']]
                    ids_tensor=candidate_ids;selected=candidate_slots;break
                except (KeyError,AttributeError):
                    # This frame is not the named owner; keep the ones tried.
                    visited.append(frame.f_code.co_name)
            else:
                owner=frame.f_locals.get('self')
                candidate=getattr(owner,'_cuda_graph_runner',None)
                if candidate is not None and hasattr(candidate,'buffers'):
                    runner=candidate;ids_tensor=runner.buffers.input_ids;break
            frame=frame.f_back
        del frame
        assert ids_tensor is not None, ('No production input-buffer owner was named',
                                         selection, visited)
        label=phase+'-g%x'%id(graph)
        if label not in input_records:
            path=root/('input-slots-%d-%s'%(os.getpid(),label))
            input_records[label]=dict(previous={},document=dict(input_ids_va=ids_tensor.data_ptr(),
                input_ids_bytes=ids_tensor.numel()*ids_tensor.element_size(),
                data=str(path.with_suffix('.bin')),frames=[]),path=path)
        state=input_records[label];pending={}
        integer_types=(torch.int8,torch.uint8,torch.int16,torch.int32,torch.int64,torch.bool)
        def add(name,value):
            if not isinstance(value,torch.Tensor) or value.device.type!='cuda' or value.dtype not in integer_types:return
            if value.data_ptr()==ids_tensor.data_ptr():return
            assert value.is_contiguous(), ('Noncontiguous input slot',name)
            va=value.data_ptr();size=value.numel()*value.element_size()
            if va and size and (va not in pending or pending[va][1].numel()*pending[va][1].element_size()<size):pending[va]=(name,value)
        if selection:
            def collect(name,value,depth):
                if isinstance(value,torch.Tensor):add(name,value);return
                if depth<=0:return
                fields=(value.items() if isinstance(value,dict) else enumerate(value) if isinstance(value,(tuple,list)) else vars(value).items() if hasattr(value,'__dict__') else ())
                for key,child in fields:collect(name+'.'+str(key),child,depth-1)
            for name,value in selected:collect(name,value,4)
        else:
            for name,value in vars(runner.buffers).items():add('buffers.'+name,value)
            backend=runner.model_runner.attn_backend
            for name,value in vars(backend).items():add('metadata.'+name,value)
            metadata=getattr(backend,'forward_metadata',None)
            if metadata is not None:
                for name,value in vars(metadata).items():add('forward_metadata.'+name,value)
        torch.cuda.synchronize()
        if observer_stream is None:observer_stream=torch.cuda.Stream()
        observer_context=torch.cuda.stream(observer_stream);observer_context.__enter__()
        ids=ids_tensor.detach().cpu().tolist()
        row=dict(input_ids=ids,updates=[])
        with Path(state['document']['data']).open('ab') as output:
            for va,(name,value) in sorted(pending.items()):
                data=value.detach().cpu().numpy().tobytes();old=state['previous'].get(va)
                if old==data:continue
                if old is None or len(old)!=len(data):ranges=[(0,len(data))]
                else:
                    ranges=[];start=None
                    for offset in range(0,len(data),8):
                        different=data[offset:offset+8]!=old[offset:offset+8]
                        if different and start is None:start=offset
                        if not different and start is not None:ranges.append((start,offset));start=None
                    if start is not None:ranges.append((start,len(data)))
                for start,end in ranges:
                    row['updates'].append(dict(name=name,va=va+start,source=output.tell(),bytes=end-start))
                    output.write(data[start:end])
                state['previous'][va]=data
        observer_context.__exit__(None,None,None)
        state['document']['frames'].append(row)
        state['path'].with_suffix('.json').write_text(json.dumps(state['document'])+'\n')

    def replay(graph):
        if os.environ.get('MODELOS_IMAGE_INPUT_METHOD'):
            return original(graph)
        phase = (root / 'phase').read_text().strip()
        record_input_slots(graph,phase)
        identity = (phase, id(graph))
        if phase not in ('prompt-a', 'prompt-b') or identity in captured:
            return original(graph)
        with lock:
            if identity in captured:
                return original(graph)
            captured.add(identity)
            label = phase + '-g%x' % id(graph)
            names = {}
            # The call stack supplies names from the engine's own Python objects.
            # This includes its static input buffers, graph runner and ForwardBatch.
            frame = inspect.currentframe().f_back
            for level in range(6):
                if frame is None:
                    break
                for key, value in frame.f_locals.items():
                    tensors(value, frame.f_code.co_name + '.' + key, 3, set(), names)
                frame = frame.f_back
            del frame
            (root / ('slots-%d-%s.json' % (os.getpid(), label))).write_text(json.dumps(names, indent=2) + '\n')
            torch.cuda.synchronize()
            observer.l1_checkpoint((label + '-before').encode())
            result = original(graph)
            torch.cuda.synchronize()
            observer.l1_checkpoint((label + '-after').encode())
            arm_output(phase)
            print('MODELOS_IMAGE_GRAPH_CAPTURE', os.getpid(), phase, len(names), flush=True)
            return result

    torch.cuda.CUDAGraph.replay = replay

    input_method=os.environ.get('MODELOS_IMAGE_INPUT_METHOD','')
    if input_method:
        previous=sys.getprofile(); active={}; compiled=[]

        def observe_input(frame,event,value):
            if frame.f_code.co_name != input_method.rsplit('.',1)[-1]:
                if previous:previous(frame,event,value)
                return
            owner=frame.f_locals.get('self')
            method=frame.f_globals.get('__name__','')+'.'+type(owner).__name__+'.'+frame.f_code.co_name
            if method==input_method:
                phase=(root/'phase').read_text().strip()
                batch=frame.f_locals.get('forward_batch'); mode=os.environ.get('MODELOS_IMAGE_INPUT_MODE','')
                selected=not mode or getattr(getattr(batch,'forward_mode',None),'name',None)==mode
                if event=='call' and selected and phase in ('prompt-a','prompt-b') and (phase,'eager') not in captured:
                    captured.add((phase,'eager'))
                    label=phase+'-g%x'%id(frame.f_code); names={'capture.entry_method':dict(device='cpu',dtype='method',shape=[],values=input_method)}; current=frame
                    for _ in range(6):
                        if current is None:break
                        for key,item in current.f_locals.items():tensors(item,current.f_code.co_name+'.'+key,3,set(),names)
                        current=current.f_back
                    del current
                    graph=None; context=None
                    torch.cuda.synchronize()
                    if os.environ.get('MODELOS_IMAGE_COMPILE_INPUT')=='1':
                        # The stock CUDA stack compiles the existing engine call.
                        # No kernel, QMD, parameter block or dependency is authored.
                        graph=torch.cuda.CUDAGraph();compiled.append(graph)
                        label=phase+'-g%x'%id(graph)
                        context=torch.cuda.stream(torch.cuda.Stream());context.__enter__()
                        method=getattr(owner,frame.f_code.co_name)
                        arguments={name:frame.f_locals[name] for name in inspect.signature(method).parameters if name in frame.f_locals}
                        method(**arguments)
                        torch.cuda.synchronize()
                        graph.capture_begin()
                    else:
                        observer.l1_checkpoint((label+'-before').encode())
                    (root/('slots-%d-%s.json'%(os.getpid(),label))).write_text(json.dumps(names,indent=2)+'\n')
                    active[id(frame)]=(phase,label,graph,context)
                elif event=='return' and id(frame) in active:
                    phase,label,graph,context=active.pop(id(frame))
                    if graph is not None:
                        graph.capture_end();context.__exit__(None,None,None)
                        original(graph);torch.cuda.synchronize()
                        torch.cuda.synchronize();observer.l1_checkpoint((label+'-before').encode())
                        original(graph)
                    torch.cuda.synchronize();observer.l1_checkpoint((label+'-after').encode())
                    output_path=os.environ.get('MODELOS_IMAGE_RETURN_TENSOR','')
                    if output_path:
                        output=value
                        for key in output_path.split('.'):
                            output=output[key] if isinstance(output,dict) else getattr(output,key)
                        names={};tensors(output,'output',3,set(),names)
                        observer.l1_checkpoint((phase+'-sampled').encode())
                        (root/('output-%d-%s.json'%(os.getpid(),phase))).write_text(json.dumps(names,indent=2)+'\n')
                    else:arm_output(phase)
                    print('MODELOS_IMAGE_EAGER_CAPTURE',os.getpid(),phase,flush=True)
            if previous:previous(frame,event,value)

        sys.setprofile(observe_input)
