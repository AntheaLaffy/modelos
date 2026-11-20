"""Inspect live graph templates through PyTorch's post-instantiate hook.

These are ordinary framework hooks after CUDA APIs return, not CUPTI callbacks.
No graph, node, execution parameter or server option is modified.
"""
import ctypes as c
import json
import os

class KernelParams(c.Structure):
    _fields_=[('func',c.c_void_p),('gx',c.c_uint),('gy',c.c_uint),('gz',c.c_uint),
              ('bx',c.c_uint),('by',c.c_uint),('bz',c.c_uint),('shared',c.c_uint),
              ('params',c.POINTER(c.c_void_p)),('extra',c.POINTER(c.c_void_p)),
              ('kernel',c.c_void_p),('context',c.c_void_p)]

class MemsetParams(c.Structure):
    # CUDA_MEMSET_NODE_PARAMS_v1 from the matching installed driver header.
    _fields_=[('dst',c.c_uint64),('pitch',c.c_size_t),('value',c.c_uint),
              ('elementSize',c.c_uint),('width',c.c_size_t),('height',c.c_size_t)]

def install(root,compiled_functions):
    import torch.cuda.graphs as graphs
    driver=c.CDLL('libcuda.so.1')
    def api(name,args):
        fn=getattr(driver,name);fn.argtypes=args;fn.restype=c.c_int;return fn
    ptr=c.c_void_p;size=c.c_size_t
    get_nodes=api('cuGraphGetNodes',[ptr,c.POINTER(ptr),c.POINTER(size)])
    get_type=api('cuGraphNodeGetType',[ptr,c.POINTER(c.c_int)])
    get_params=api('cuGraphKernelNodeGetParams_v2' if hasattr(driver,'cuGraphKernelNodeGetParams_v2') else 'cuGraphKernelNodeGetParams',[ptr,c.POINTER(KernelParams)])
    get_name=api('cuFuncGetName',[c.POINTER(c.c_char_p),ptr])
    get_attr=api('cuFuncGetAttribute',[c.POINTER(c.c_int),c.c_int,ptr])
    get_info=api('cuFuncGetParamInfo',[ptr,size,c.POINTER(size),c.POINTER(size)])
    get_child=api('cuGraphChildGraphNodeGetGraph',[ptr,c.POINTER(ptr)])
    get_memset=api('cuGraphMemsetNodeGetParams',[ptr,c.POINTER(MemsetParams)])
    get_range=api('cuMemGetAddressRange_v2',[c.POINTER(c.c_uint64),c.POINTER(size),c.c_uint64])
    kernel_function=api('cuKernelGetFunction',[c.POINTER(ptr),ptr])
    path=root/('graphs-%d.jsonl'%os.getpid())
    def write(row):
        row['pid']=os.getpid()
        with path.open('a') as f:
            f.write(json.dumps(row)+'\n')
    def check(status,label):
        if status:
            raise RuntimeError('%s CUDA status=%d'%(label,status))
    def walk(graph):
        count=size();check(get_nodes(graph,None,c.byref(count)),'cuGraphGetNodes/count')
        nodes=(ptr*count.value)();check(get_nodes(graph,nodes,c.byref(count)),'cuGraphGetNodes')
        rows=[]
        for index,node in enumerate(nodes):
            kind=c.c_int();check(get_type(node,c.byref(kind)),'cuGraphNodeGetType')
            row={'index':index,'handle':hex(node),'type':kind.value}
            if kind.value==0:
                p=KernelParams();check(get_params(node,c.byref(p)),'cuGraphKernelNodeGetParams')
                fn=p.func
                if not fn and p.kernel:
                    converted=ptr();check(kernel_function(c.byref(converted),p.kernel),'cuKernelGetFunction');fn=converted.value
                name=c.c_char_p();check(get_name(c.byref(name),fn),'cuFuncGetName')
                row.update(name=name.value.decode(),function=fn,grid=[p.gx,p.gy,p.gz],
                           block=[p.bx,p.by,p.bz],dynamic_shared=p.shared,
                           triton=compiled_functions.get(fn),parameters=[])
                for key,attribute in [('registers',4),('static_shared',1),('local_bytes',3)]:
                    value=c.c_int();status=get_attr(c.byref(value),attribute,fn)
                    row[key]=value.value if status==0 else None
                packed=None;packed_bytes=0
                if p.extra:
                    for i in range(0,32,2):
                        key=p.extra[i]
                        if not key:break
                        if key==1:packed=p.extra[i+1]
                        elif key==2:packed_bytes=c.cast(p.extra[i+1],c.POINTER(size))[0]
                        else:raise RuntimeError('Unknown CUDA extra launch parameter')
                for arg in range(256):
                    off=size();width=size();status=get_info(fn,arg,c.byref(off),c.byref(width))
                    if status==1:break  # CUDA_ERROR_INVALID_VALUE: end of argument list
                    check(status,'cuFuncGetParamInfo')
                    address=p.params[arg] if p.params else packed+off.value if packed and off.value+width.value<=packed_bytes else None
                    row['parameters'].append({'index':arg,'offset':off.value,'size':width.value,
                        'hex':c.string_at(address,width.value).hex() if address and width.value<=4096 else None})
            elif kind.value==2:
                p=MemsetParams();check(get_memset(node,c.byref(p)),'cuGraphMemsetNodeGetParams')
                row_bytes=p.width*p.elementSize
                row['memset']=dict(destination=p.dst,pitch=p.pitch,value=p.value,element_bytes=p.elementSize,
                    width=p.width,height=p.height,payload_bytes=row_bytes*p.height,
                    span_bytes=(p.height-1)*p.pitch+row_bytes if p.height else 0)
                base=c.c_uint64();count=size();status=get_range(c.byref(base),c.byref(count),p.dst)
                row['memset']['allocation']=dict(api='cuMemGetAddressRange_v2',status=status,base=base.value,bytes=count.value)
            elif kind.value==4:
                child=ptr();check(get_child(node,c.byref(child)),'cuGraphChildGraphNodeGetGraph')
                row['children']=walk(child.value)
            rows.append(row)
        return rows
    def instantiated(graph):
        try:
            executable=hex(graph.raw_cuda_graph_exec())
            nodes=walk(graph.raw_cuda_graph())
            graph._modelos_snapshot=executable
            write({'event':'graph_nodes','phase':(root/'phase').read_text().strip(),
                   'executable':executable,'nodes':nodes})
        except Exception as exc:
            write({'event':'graph_error','error':repr(exc)})
    seen=set()
    def replay(graph):
        phase=(root/'phase').read_text().strip()
        executable=getattr(graph,'_modelos_snapshot',None)
        key=(executable,phase)
        if key not in seen:
            seen.add(key);write({'event':'graph_replay','phase':phase,'executable':executable})
    # Keep handles alive: removal is owned by this extraction process's lifetime.
    if callable(getattr(graphs,'register_graph_instantiate_hook',None)) and callable(getattr(graphs,'register_graph_replay_start_hook',None)):
        return (graphs.register_graph_instantiate_hook(instantiated),graphs.register_graph_replay_start_hook(replay))
    # Older PyTorch exposes CUDAGraph methods, but no notification hooks.
    # Retain its raw graph for observation. For default keep_graph=False,
    # instantiate at the original capture_end boundary; explicit keep_graph=True
    # retains its original deferred instantiation. No node/parameter is edited.
    # The extra raw-graph lifetime is extraction overhead, never baseline timing.
    graph_type=graphs.CUDAGraph
    original_new=graph_type.__new__;original_init=graph_type.__init__;original_end=graph_type.capture_end
    original_instantiate=graph_type.instantiate;original_replay=graph_type.replay
    original_reset=graph_type.reset
    def create(cls,keep_graph=False):
        graph=original_new(cls,keep_graph=True)
        graph._modelos_keep_graph=keep_graph
        graph._modelos_instantiated=False
        return graph
    def initialize(graph,keep_graph=False):
        # Pybind's initializer receives the constructor argument independently
        # of Python __new__; both must retain the same raw graph.
        original_init(graph,True)
    def instantiate(graph):
        result=original_instantiate(graph)
        graph._modelos_instantiated=True
        instantiated(graph)
        return result
    def capture_end(graph):
        result=original_end(graph)
        graph._modelos_instantiated=False
        graph._modelos_snapshot=None
        if not graph._modelos_keep_graph:graph.instantiate()
        return result
    def replay_original(graph):
        if not graph._modelos_instantiated:graph.instantiate()
        replay(graph)
        return original_replay(graph)
    def reset(graph):
        result=original_reset(graph)
        graph._modelos_instantiated=False;graph._modelos_snapshot=None
        return result
    graph_type.__new__=staticmethod(create);graph_type.__init__=initialize
    graph_type.capture_end=capture_end;graph_type.instantiate=instantiate
    graph_type.replay=replay_original;graph_type.reset=reset
    return (original_new,original_init,original_end,original_instantiate,original_replay,original_reset)
