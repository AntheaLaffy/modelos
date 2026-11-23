"""Read original native Expert geometry from Strata's existing CPU library.

The offline tool calls native_fmt; it executes no dot product, quantizer,
CUDA initialization or device launch. Compiled output has one canonical path.
"""
import fcntl
from pathlib import Path
import subprocess
from tools.paths import paths


def formats(shapes):
    shapes=list(shapes)
    parent=paths['build']/'capture'
    parent.mkdir(parents=True,exist_ok=True)
    with (parent/'expert-format.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        output=parent/'expert-format';output.mkdir(exist_ok=True)
        build=paths['offload_legacy_state']/'annotated-build'
        source=paths['offload_legacy_state']/'annotated-source'
        tool=output/'expert-format'
        subprocess.run(['c++','-std=c++20','-O2','-I'+str(source/'include'),
            str(Path(__file__).with_suffix('.cpp')),'-o',str(tool),
            '-Wl,--start-group',str(build/'libstrata_kernels_cpu.a'),
            str(build/'ggml/src/libggml-cpu.a'),str(build/'ggml/src/libggml-base.a'),
            '-Wl,--end-group','-fopenmp','-pthread','-ldl','-lm'],check=True)
        rows=subprocess.check_output([str(tool)],input=''.join(' '.join(map(str,s))+'\n' for s in shapes),text=True)
    return [tuple(map(int,row.split())) for row in rows.splitlines()]
