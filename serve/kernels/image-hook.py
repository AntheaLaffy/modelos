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
