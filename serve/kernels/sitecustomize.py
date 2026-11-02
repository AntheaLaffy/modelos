"""Builder-only instrumentation of Triton's actual launcher, without source edits."""
import os

if os.getenv('MODELOS_KERNEL_CAPTURE'):
    import hashlib
    import ctypes
    import json
    from pathlib import Path
    from triton.compiler.compiler import CompiledKernel

    root = Path(os.environ['MODELOS_KERNEL_CAPTURE'])
    original = CompiledKernel._init_handles
    seen = set()
    observer = ctypes.CDLL('/workspaces/kernels/capture.so')
    observer.modelos_bind_function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    observer.modelos_bind_function.restype = None

    def initialize(self):
        original(self)
        if getattr(self, '_modelos_captured', False):
            return
        self._modelos_captured = True
        blob = ctypes.create_string_buffer(self.asm['cubin'])
        observer.modelos_bind_function(self.function, blob, len(self.asm['cubin']), self.name.encode())
        run = self._run

        def launch(*args, **kwargs):
            phase = (root/'phase').read_text().strip()
            key = (self.hash, phase, tuple(args[:3]))
            if key not in seen:
                seen.add(key)
                fn = self.src.fn
                target = root/'triton'/self.hash
                target.mkdir(parents=True, exist_ok=True)
                for ext in ('cubin', 'ptx'):
                    value = self.asm[ext]
                    (target/(self.name+'.'+ext)).write_bytes(value if isinstance(value, bytes) else value.encode())
                runtime = args[9:]
                def describe(value):
                    if hasattr(value, 'data_ptr'):
                        return {'pointer': value.data_ptr(), 'shape': list(value.shape),
                                'stride': list(value.stride()), 'dtype': str(value.dtype)}
                    if isinstance(value, (int, float, bool, str)) or value is None:
                        return value
                    return repr(value)
                row = {'name': self.name, 'hash': self.hash, 'phase': phase,
                       'source': fn.fn.__code__.co_filename, 'line': fn.fn.__code__.co_firstlineno,
                       'grid': list(args[:3]), 'block': [self.metadata.num_warps*32, 1, 1],
                       'registers': self.n_regs, 'shared': self.metadata.shared,
                       'cubin_sha256': hashlib.sha256(self.asm['cubin']).hexdigest(),
                       'signature': {str(k): v for k, v in self.src.signature.items()},
                       'constants': {str(k): describe(v) for k, v in self.src.constants.items()},
                       'arguments': {name: describe(v) for name, v in zip(fn.arg_names, runtime)}}
                (target/'metadata.json').write_text(json.dumps(self.metadata._asdict(), default=str, indent=2)+'\n')
                with (root/('triton-%s.jsonl'%os.getpid())).open('a') as f:
                    f.write(json.dumps(row)+'\n')
            return run(*args, **kwargs)

        self._run = launch

    CompiledKernel._init_handles = initialize
