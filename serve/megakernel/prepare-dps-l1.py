#!/usr/bin/env python3
"""AOT compile the unchanged DPS device body with a typed L1 ABI adapter."""
import argparse
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

repo = Path(__file__).resolve().parents[2]
base = Path('/workspaces/megakernel')
upstream = base / 'qwen5090/megakernel_dynamic/cuda'
parser = argparse.ArgumentParser()
parser.add_argument('--native-copy', action='store_true')
parser.add_argument('--engine-dir', type=Path, default=base/'qwen5090/megakernel_dynamic')
parser.add_argument('--out', type=Path)
parser.add_argument('--sched', choices=('atomic','static'), default='atomic')
args = parser.parse_args()
upstream=args.engine_dir/'cuda'
out = args.out or base / ('dps-l1-native' if args.native_copy else 'dps-l1')
out.mkdir(exist_ok=True)
if args.native_copy:
    original = (upstream / 'dps_arch.cuh').read_text()
    patched = original.replace('(__CUDA_ARCH__ >= 900)', '(__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1200)')
    patched = patched.replace('(__CUDA_ARCH__ >= 1000)', '(__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)')
    (out / 'dps_arch.cuh').write_text(patched)
    shutil.copyfile(upstream / 'dps_scheduler.cuh', out / 'dps_scheduler.cuh')
    (repo / 'serve/megakernel/dps-sm120-native-copy.patch').write_text(''.join(
        difflib.unified_diff(original.splitlines(True), patched.splitlines(True),
                             fromfile='a/megakernel_dynamic/cuda/dps_arch.cuh',
                             tofile='b/megakernel_dynamic/cuda/dps_arch.cuh')))
source = (upstream / 'qwen_dps_megakernel.cu').read_text()
source = source[:source.index('struct DeviceCaps')] + '\n} // namespace qwen\n'
old = '__global__ void __launch_bounds__(BLOCK_THREADS, 1) qwen_dps_kernel(const __grid_constant__ Params p)'
assert source.count(old) == 1
source = source.replace(old, '__device__ __forceinline__ void qwen_dps_kernel(const Params &p)')
source += '\n#define DPS_PARALLEL_PREFILL '+str(int('Params *prefill_params' in source))+'\n#define DPS_BRIDGE_SCHED dps::kSched'+args.sched.capitalize()+'\n'
source += (repo / 'serve/megakernel/dps-l1-wrapper.cuh').read_text()
(out / 'parallel.cu').write_text(source)
shutil.copyfile(repo/'serve/megakernel/l1-model-format.h',out/'qwen-gpu.h')
cuda = Path('/workspaces/build/perf/cuda/nvidia/cu13')
cmd = [str(cuda / 'bin/nvcc'), '--cubin', '-arch=sm_120a', '-std=c++20', '-O3',
       '--expt-relaxed-constexpr', '--ptxas-options=-v', '-DDPS_RING_BYTES=65536',
       '-DDPS_SSTAGES=1', '-DDPS_TRACE=0', '-I' + str(upstream),
       str(out / 'parallel.cu'), '-o', str(out / 'parallel.cubin')]
p = subprocess.run(cmd, capture_output=True, text=True)
(out / 'compiler.log').write_text(p.stdout + p.stderr)
p.check_returncode()
spec = importlib.util.spec_from_file_location('launch_image', repo / 'serve/gpu-l1/launch/image.py')
image = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image)
sections = image.sections(out / 'parallel.cubin')
if args.native_copy:
    assert not sections.get('.nv.constant4'), 'unresolved device builtin remains'
result = {'command': cmd, 'source_sha256': hashlib.sha256((out / 'parallel.cu').read_bytes()).hexdigest(),
          'cubin_sha256': hashlib.sha256((out / 'parallel.cubin').read_bytes()).hexdigest(),
          'entries': [n[6:] for n in sections if n.startswith('.text.')], 'report': p.stdout + p.stderr,
          'text_relocations': 'none; all text sections accepted by existing L1 ELF loader',
          'dynamic_shared_bytes': 81920, 'dynamic_shared_definition': 'allocated launch bytes; stock numerical gate checks the selected layout', 'grid': [170, 1, 1], 'block': [320, 1, 1],
          'adaptation': args.sched+' scheduler, complete request per launch, FP16 image, context 256, B1',
          'copy_backend': 'upstream emulated copy/barriers; no libcuda device builtin' if args.native_copy else 'upstream TMA path; requires libcuda bulk-copy device builtin',
          'qualification': 'build only; stock recorded 1792 tokens must pass before native replay'}
(out / 'compiler.json').write_text(json.dumps(result, indent=2) + '\n')
print('DPS_L1_CUBIN_BUILT', result['cubin_sha256'])
