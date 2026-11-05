"""Capture existing ATen pinned-H2D copies before the production model graph.

CUDA builds the copy graph. This adapter authors no CE packet, GPU kernel,
QMD, shader parameters or device-side scheduling dependency.
"""
import ctypes
import inspect
import json
import os
from pathlib import Path


def install():
    import torch
    root = Path(os.environ['MODELOS_IMAGE_CAPTURE'])
    observer = ctypes.CDLL(None)
    original = torch.cuda.CUDAGraph.replay
    copies = {}

    def owner_model():
        frame = inspect.currentframe().f_back
        try:
            for _ in range(12):
                if frame is None:
                    return None
                owner = frame.f_locals.get('self')
                runner = owner if hasattr(owner, 'buffers') and hasattr(owner, 'model_runner') else getattr(owner, '_cuda_graph_runner', None)
                if runner is not None and getattr(runner, 'model_runner', None) is not None:
                    model = getattr(runner.model_runner, 'model', None)
                    if model is not None:
                        return model
                frame = frame.f_back
        finally:
            del frame
        return None

    def replay(graph):
        model = owner_model()
        if model is None:
            return original(graph)
        key = id(model)
        if key not in copies:
            # Same production Tensor.copy_ path as normal asynchronous CUDA
            # weight loading, with long-lived pinned host source allocations.
            assert observer.l1_image_auxiliary(1) == 0
            try:
                weights = []
                for name, parameter in model.named_parameters():
                    if parameter.device.type != 'cuda' or not parameter.numel():
                        continue
                    assert parameter.is_contiguous(), ('Noncontiguous production weight', name)
                    host = torch.empty_like(parameter, device='cpu', pin_memory=True)
                    host.copy_(parameter)
                    weights.append((name, parameter, host))
                torch.cuda.synchronize()
                copy_graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    with torch.cuda.graph(copy_graph, stream=stream):
                        for _, parameter, host in weights:
                            parameter.copy_(host, non_blocking=True)
                original(copy_graph)
                torch.cuda.synchronize()
                cuda = ctypes.CDLL('libcuda.so.1')
                get = cuda.cuMemHostGetDevicePointer_v2
                get.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
                rows = []
                for name, parameter, host in weights:
                    source = ctypes.c_uint64()
                    assert get(ctypes.byref(source), ctypes.c_void_p(host.data_ptr()), 0) == 0
                    rows.append(dict(name=name, destination_gpu=parameter.data_ptr(), source_cpu=host.data_ptr(),
                                     source_gpu=source.value, bytes=host.numel()*host.element_size(),
                                     dtype=str(parameter.dtype), shape=list(parameter.shape)))
                copies[key] = (copy_graph, weights)
                (root / f'weights-h2d-{os.getpid()}.json').write_text(json.dumps(dict(
                    weight_bytes=sum(r['bytes'] for r in rows), weights=rows,
                    boundary='CUDA-captured existing Tensor.copy_ from retained pinned host allocations to production model parameters; no authored device commands'), indent=2))
            finally:
                assert observer.l1_image_auxiliary(0) == 0
        phase = (root / 'phase').read_text().strip()
        if phase in ('prompt-a', 'prompt-b'):
            # Direct calls to the saved implementation avoid a nested Image
            # observer: one outer checkpoint covers CUDA H2D + model execution.
            original(copies[key][0])
        return original(graph)

    torch.cuda.CUDAGraph.replay = replay
