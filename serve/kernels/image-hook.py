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
                tensors(value, 'output', 3, set(), names)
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

    def replay(graph):
        if os.environ.get('MODELOS_IMAGE_INPUT_METHOD'):
            return original(graph)
        phase = (root / 'phase').read_text().strip()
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
                        torch.cuda.synchronize();observer.l1_checkpoint((label+'-before').encode())
                        original(graph)
                    torch.cuda.synchronize();observer.l1_checkpoint((label+'-after').encode())
                    arm_output(phase)
                    print('MODELOS_IMAGE_EAGER_CAPTURE',os.getpid(),phase,flush=True)
            if previous:previous(frame,event,value)

        sys.setprofile(observe_input)
