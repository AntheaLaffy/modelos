"""Builder-only instrumentation of Triton's actual launcher, without source edits."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paths import paths


import os

if os.getenv('MODELOS_KERNEL_CAPTURE'):
    
    import ctypes
    import json
    from triton.compiler.compiler import CompiledKernel

    root = Path(os.environ['MODELOS_KERNEL_CAPTURE'])
    original = CompiledKernel._init_handles
    seen = set()
    compiled_functions = {}
    observer = ctypes.CDLL(os.environ.get('MODELOS_CAPTURE_LIBRARY', str(paths['kernels']/'capture.so')))
    observer.modelos_bind_function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    observer.modelos_bind_function.restype = None
    observer.modelos_begin_module_load.restype = None
    observer.modelos_module_load_count.restype = ctypes.c_uint
    observer.modelos_last_loaded_module.restype = ctypes.c_uint

    def initialize(self):
        observer.modelos_begin_module_load()
        original(self)
        if getattr(self, '_modelos_captured', False):
            return
        self._modelos_captured = True
        blob = ctypes.create_string_buffer(self.asm['cubin'])
        observer.modelos_bind_function(self.function, blob, len(self.asm['cubin']), self.name.encode())
        event_count=observer.modelos_module_load_count()
        module_id=observer.modelos_last_loaded_module() if event_count==1 else None
        compiled_functions[int(self.function)]={'module_id':module_id,'load_events':event_count}
        identity = len(compiled_functions)
        run = self._run

        def launch(*args, **kwargs):
            phase = (root/'phase').read_text().strip()
            key = (int(self.function), phase, tuple(args[:3]))
            if key not in seen:
                seen.add(key)
                fn = self.src.fn
                target = root/'triton'/('%d-%d' % (os.getpid(), identity))
                target.mkdir(parents=True, exist_ok=True)
                for ext in ('cubin', 'ptx'):
                    value = self.asm[ext]
                    (target/(self.name+'.'+ext)).write_bytes(value if isinstance(value, bytes) else value.encode())
                runtime = args[9:]
                def describe(value):
                    if hasattr(value, 'data_ptr'):
                        return {'pointer': value.data_ptr(), 'shape': list(value.shape),
                                'stride': list(value.stride()), 'dtype': str(value.dtype)}
                    if isinstance(value,(tuple,list)):
                        return [describe(item) for item in value]
                    if isinstance(value,dict):
                        return {str(k):describe(v) for k,v in value.items()}
                    if isinstance(value, (int, float, bool, str)) or value is None:
                        return value
                    return repr(value)
                row = {'name': self.name, 'artifact': str(target), 'phase': phase, 'function': int(self.function), 'module_id': module_id, 'module_load_events': event_count, 'source': fn.fn.__code__.co_filename, 'line': fn.fn.__code__.co_firstlineno, 'grid': list(args[:3]), 'block': [self.metadata.num_warps * 32, 1, 1], 'registers': self.n_regs, 'shared': self.metadata.shared, 'signature': {str(k): v for k, v in self.src.signature.items()}, 'constants': {str(k): describe(v) for k, v in self.src.constants.items()}, 'arguments': {name: describe(v) for name, v in zip(fn.arg_names, runtime)}}
                (target/'metadata.json').write_text(json.dumps(self.metadata._asdict(), default=str, indent=2)+'\n')
                with (root/('triton-%s.jsonl'%os.getpid())).open('a') as f:
                    f.write(json.dumps(row)+'\n')
            return run(*args, **kwargs)

        self._run = launch

    CompiledKernel._init_handles = initialize
    if os.getenv('MODELOS_TENSOR_CAPTURE_CONFIG'):
        from kernels.capture.recording.tensors import install as install_tensor_capture
        tensor_observer = install_tensor_capture(root, json.loads(os.environ['MODELOS_TENSOR_CAPTURE_CONFIG']))

    if os.getenv('MODELOS_GRAPH_CAPTURE')=='1':
        import importlib.util
        spec=importlib.util.spec_from_file_location('modelos_graph_capture',Path(__file__).with_name('graph-capture.py'))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        graph_handles=module.install(root,compiled_functions)

