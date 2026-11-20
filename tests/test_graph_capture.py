# SPDX-License-Identifier: MIT
"""Original driver node ABI through a stub driver; no CUDA initialization."""
import ctypes as c
import importlib.util
import json
import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class Function:
    def __init__(self,body=lambda *args:0):self.body=body
    def __call__(self,*args):return self.body(*args)


class GraphCapture(unittest.TestCase):
    def test_memset_records_original_value_pitch_width_and_exact_span(self):
        import torch.cuda.graphs as graphs
        spec=importlib.util.spec_from_file_location('original_graph_capture',Path(__file__).resolve().parents[1]/'kernels/capture/recording/graph-capture.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertEqual(c.sizeof(module.MemsetParams),40)
        class Driver:
            def __getattr__(self,name):return Function()
        driver=Driver()
        def nodes(graph,out,count):
            self.assertEqual(graph,0x200);c.cast(count,c.POINTER(c.c_size_t))[0]=1
            if out is not None:c.cast(out,c.POINTER(c.c_void_p))[0]=0x300
            return 0
        def kind(node,out):c.cast(out,c.POINTER(c.c_int))[0]=2;return 0
        def memset(node,out):
            self.assertEqual(node,0x300)
            raw=struct.pack('<QQIIQQ',0x7f0040004000,512,0xABCD,4,32,2)
            c.memmove(out,raw,len(raw))
            return 0
        def address_range(base,size,address):
            self.assertEqual(address,0x7f0040004000)
            c.cast(base,c.POINTER(c.c_uint64))[0]=0x7f0040000000
            c.cast(size,c.POINTER(c.c_size_t))[0]=1<<20
            return 0
        driver.cuGraphGetNodes=Function(nodes);driver.cuGraphNodeGetType=Function(kind);driver.cuGraphMemsetNodeGetParams=Function(memset)
        driver.cuMemGetAddressRange_v2=Function(address_range)
        hooks=[]
        def hook(callback):hooks.append(callback);return object()
        class Graph:
            def raw_cuda_graph(self):return 0x200
            def raw_cuda_graph_exec(self):return 0x100
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'phase').write_text('source-phase')
            with patch('ctypes.CDLL',return_value=driver),patch.object(graphs,'register_graph_instantiate_hook',side_effect=hook,create=True),patch.object(graphs,'register_graph_replay_start_hook',side_effect=hook,create=True):
                module.install(root,{})
            graph=Graph();hooks[0](graph);hooks[1](graph)
            rows=[json.loads(line) for line in next(root.glob('graphs-*.jsonl')).read_text().splitlines()]
            self.assertEqual(rows[0]['event'],'graph_nodes')
            self.assertEqual(rows[0]['nodes'][0]['memset'],dict(destination=0x7f0040004000,pitch=512,value=0xABCD,element_bytes=4,width=32,height=2,payload_bytes=256,span_bytes=640,
                allocation=dict(api='cuMemGetAddressRange_v2',status=0,base=0x7f0040000000,bytes=1<<20)))
            self.assertEqual(rows[1]['event'],'graph_replay')
        import torch
        self.assertFalse(torch.cuda.is_initialized())

    def test_older_torch_keeps_instantiation_boundary_and_original_replay(self):
        import torch.cuda.graphs as graphs
        spec=importlib.util.spec_from_file_location('old_graph_capture',Path(__file__).resolve().parents[1]/'kernels/capture/recording/graph-capture.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        sentinel=object()
        class Driver:
            def __getattr__(self,name):return Function()
        class Graph:
            def __new__(cls,keep_graph=False):
                obj=object.__new__(cls);obj.keep=keep_graph;obj.instantiations=0;obj.replays=0;return obj
            # Pybind has its own initializer after Python __new__, and it
            # receives the caller's flag again. The original shim missed it.
            def __init__(self,keep_graph=False):self.keep=keep_graph
            def capture_end(self):return sentinel
            def instantiate(self):
                if not self.keep:raise RuntimeError('instantiate requires keep_graph=true')
                self.instantiations+=1;return sentinel
            def replay(self):self.replays+=1;return sentinel
            def reset(self):return sentinel
            def raw_cuda_graph(self):
                if not self.keep:raise RuntimeError('destroyed raw graph')
                return 0x200
            def raw_cuda_graph_exec(self):return 0x100
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'phase').write_text('source-phase')
            with patch('ctypes.CDLL',return_value=Driver()),patch.object(graphs,'CUDAGraph',Graph),patch.object(graphs,'register_graph_instantiate_hook',None,create=True),patch.object(graphs,'register_graph_replay_start_hook',None,create=True):
                module.install(root,{})
                default=graphs.CUDAGraph();self.assertIs(default.capture_end(),sentinel)
                self.assertEqual(default.instantiations,1)
                self.assertIs(default.replay(),sentinel);self.assertEqual(default.instantiations,1)
                deferred=graphs.CUDAGraph(keep_graph=True);self.assertIs(deferred.capture_end(),sentinel)
                self.assertEqual(deferred.instantiations,0)
                self.assertIs(deferred.replay(),sentinel);self.assertEqual(deferred.instantiations,1)
                self.assertIs(deferred.replay(),sentinel);self.assertEqual(deferred.instantiations,1)
                self.assertIs(deferred.reset(),sentinel);deferred.capture_end();deferred.replay()
                self.assertEqual(deferred.instantiations,2)
            rows=[json.loads(line)for line in next(root.glob('graphs-*.jsonl')).read_text().splitlines()]
            self.assertEqual(sum(row['event']=='graph_nodes'for row in rows),3)
            self.assertFalse(any(row['event']=='graph_error'for row in rows))
        import torch
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
