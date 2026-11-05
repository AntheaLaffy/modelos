"""Modify captured graphs with production ATen no-op dispatches or empty nodes.

No CUDA kernel source/ABI is written. The no-op is the existing ATen async
assert on a retained true GPU scalar: one cached scalar read, no model writes.
Original kernel nodes, arguments and dependencies are cloned by CUDA itself.
"""
from collections import Counter, defaultdict
import torch
from cuda.bindings import driver as d

def call(function,*args):
    result=function(*args)
    if result[0]!=d.CUresult.CUDA_SUCCESS:
        raise RuntimeError((function.__name__,str(result[0])))
    values=result[1:]
    return values[0]if len(values)==1 else values

def nodes(graph):
    count=call(d.cuGraphGetNodes,graph,0)[-1]
    return list(call(d.cuGraphGetNodes,graph,count)[0])[:count]if count else[]

def edges(graph):
    count=call(d.cuGraphGetEdges,graph,0)[-1]
    if not count:return[]
    sources,targets,data,_=call(d.cuGraphGetEdges,graph,count)
    return list(zip(sources,targets,data))[:count]

class Boundaries:
    def __init__(self):
        self.original=torch.cuda.CUDAGraph.replay
        self.retained={};self.variants={};self.active=None;self.samples=[]
        self.last_graph=None;self.noop_graph=None;self.noop_true=None;self.noop_params=None
        def retain(graph):
            self.retained[id(graph)]=call(d.cuGraphClone,d.CUgraph(graph.raw_cuda_graph()))
        self.hook=torch.cuda.graphs.register_graph_capture_end_hook(retain)
        def replay(graph):
            if self.active is None:return self.original(graph)
            self.last_graph=graph
            key=(id(graph),*self.active)
            if key not in self.variants:self.variants[key]=self.build(graph,*self.active)
            executable,_,_=self.variants[key]
            start,end=(torch.cuda.Event(enable_timing=True)for _ in range(2))
            start.record()
            call(d.cuGraphLaunch,executable,d.CUstream(torch.cuda.current_stream().cuda_stream))
            end.record();self.samples.append((start,end))
        torch.cuda.CUDAGraph.replay=replay

    def make_noop(self):
        if self.noop_graph is not None:return
        self.noop_true=torch.ones((),dtype=torch.bool,device='cuda')
        torch._assert_async(self.noop_true);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):torch._assert_async(self.noop_true)
        ns=nodes(d.CUgraph(graph.raw_cuda_graph()))
        assert len(ns)==1 and call(d.cuGraphNodeGetType,ns[0])==d.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
        self.noop_params=call(d.cuGraphKernelNodeGetParams,ns[0]);self.noop_graph=graph

    def build(self,source,kind,placement,count):
        self.make_noop()
        graph=call(d.cuGraphClone,self.retained[id(source)])
        ns=nodes(graph);es=edges(graph)
        before=Counter(str(call(d.cuGraphNodeGetType,n))for n in ns)
        def add(dependencies):
            if kind=='empty':return call(d.cuGraphAddEmptyNode,graph,dependencies,len(dependencies))
            return call(d.cuGraphAddKernelNode,graph,dependencies,len(dependencies),self.noop_params)
        if count and placement=='tail':
            outgoing={int(s)for s,_,_ in es}
            dependencies=[n for n in ns if int(n)not in outgoing]
            for _ in range(count):dependencies=[add(dependencies)]
        elif count:
            # Only ordinary full-completion edges; retain PDL/port-specific
            # edges unchanged. Split edges without introducing global barriers.
            plain=[]
            for source_node,target_node,data in es:
                if int(data.type)!=0 or data.from_port!=0 or data.to_port!=0:continue
                if call(d.cuGraphNodeGetType,source_node)!=d.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:continue
                if call(d.cuGraphNodeGetType,target_node)!=d.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:continue
                plain.append((source_node,target_node,data))
            assert plain,'No ordinary kernel-to-kernel edges to subdivide'
            allocation=Counter(i%len(plain)for i in range(count))
            for i,number in allocation.items():
                source_node,target_node,data=plain[i]
                call(d.cuGraphRemoveDependencies,graph,[source_node],[target_node],[data],1)
                last=source_node
                for _ in range(number):last=add([last])
                call(d.cuGraphAddDependencies,graph,[last],[target_node],None,1)
        after=Counter(str(call(d.cuGraphNodeGetType,n))for n in nodes(graph))
        assert sum(after.values())==sum(before.values())+count
        executable=call(d.cuGraphInstantiate,graph,0)
        return executable,graph,dict(before=dict(before),after=dict(after),inserted=count,kind=kind,placement=placement,
            noop='Existing ATen _assert_async(true): one cached bool read, no model writes; not a handwritten RET kernel')

    def timings(self):
        return [start.elapsed_time(end)for start,end in self.samples]

    def describe(self):
        return [dict(graph_id=key[0],**value[2])for key,value in self.variants.items()]
