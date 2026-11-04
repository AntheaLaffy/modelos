#!/usr/bin/env python3
"""Link unmodified Strata NVFP4/IQ AVX2, ggml and musl expf for ring 0.

No compute source is generated or edited. The same relocatable object is also
linked into the Linux CPU component control; this is not yet an LLM Engine.
"""
import fcntl
import os
from pathlib import Path
import subprocess

repo = Path(__file__).resolve().parents[2]
state = Path('/workspaces/build/core-strata')
source = state/'source'
ggml = state/'dependencies/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml'
musl = state/'dependencies/musl-1.2.5'
out = state/'cpu-production'
out.mkdir(exist_ok=True)
env = dict(os.environ, TMPDIR=str(state/'tmp'))
flags = ['-O3', '-DNDEBUG', '-mavx2', '-mfma', '-mf16c', '-mbmi2',
         '-mno-red-zone', '-mcmodel=kernel', '-fno-pic', '-fno-pie',
         '-ffunction-sections', '-fdata-sections', '-fno-stack-protector',
         '-fno-asynchronous-unwind-tables', '-fno-unwind-tables', '-fno-omit-frame-pointer']
includes = [source/'include', source/'third_party/ggml', ggml/'include', ggml/'src', ggml/'src/ggml-cpu', repo/'serve/core']
objects = []


def compile(path, name, cpp=False, extra=()):
    target = out/(name+'.o')
    command = ['g++' if cpp else 'gcc', *flags, *('-I'+str(x) for x in includes), *extra]
    if cpp:
        command += ['-std=c++20', '-fno-exceptions', '-fno-rtti']
    command += ['-c', str(path), '-o', str(target)]
    subprocess.run(command, check=True, env=env)
    objects.append(target)


with (state/'cpu-build.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    assert subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip() == \
        '586dc5e4611bee21b695098921807b71bb4785b3'
    compile(repo/'serve/core/strata-cpu.cpp', 'bridge', True)
    compile(source/'src/kernels/cpu/nvfp4_avx2.cpp', 'strata-nvfp4', True)
    compile(source/'src/kernels/cpu/iq_avx2.cpp', 'strata-iq', True, ('-DSTRATA_AVXVNNI=0',))
    compile(source/'src/kernels/cpu/q2_avx2.cpp', 'strata-q2', True, ('-DSTRATA_AVXVNNI=0',))
    compile(ggml/'src/ggml-cpu/arch/x86/quants.c', 'ggml-x86')
    math_out = out/'musl'
    math_out.mkdir(exist_ok=True)
    math_env = dict(env, CC='gcc', CFLAGS=' '.join(flags))
    # Use musl's own generated/public/internal headers, not glibc's mutually
    # incompatible internal libm declarations. Build only these production units.
    if not (math_out/'config.mak').exists():
        subprocess.run([str(musl/'configure'), '--disable-shared',
            '--prefix='+str(out/'musl-prefix')], cwd=math_out, env=math_env, check=True)
    names = ('expf', 'exp2f_data', '__math_oflowf', '__math_uflowf', '__math_xflowf')
    targets = ['obj/src/math/'+name+'.o' for name in names]
    subprocess.run(['make', '-C', str(math_out), '-j2', *targets], env=math_env, check=True)
    objects.extend(math_out/name for name in targets)
    linked = out/'production.o'
    subprocess.run(['/workspaces/serve/toolchain/usr/lib/llvm-19/bin/ld.lld', '-r',
        '--gc-sections', '-u', 'mos_strata_expert_nvfp4', '-u', 'mos_strata_expert_iq', '-u', 'mos_strata_iq_hidden_bytes',
        *(str(x) for x in objects),
        '-o', str(linked)], check=True, env=env)
    names = ['getenv', 'atoi', 'strtol', '__cxa_guard_acquire', '__cxa_guard_release', '__cxa_guard_abort',
             'ggml_abort', 'quantize_row_q8_0', 'expf', '__exp2f_data',
             '__math_oflowf', '__math_uflowf', '__math_xflowf']
    symbols = {line.split()[0] for line in subprocess.check_output(['nm', '-P', str(linked)], text=True).splitlines() if line.split()}
    command = ['objcopy']
    for name in names:
        if name not in symbols:
            continue
        command += ['--redefine-sym', name+'=mos_strata_'+name.lstrip('_')]
    command += ['--redefine-sym', '__isoc23_strtol=mos_strata_strtol']
    subprocess.run([*command, str(linked)], check=True, env=env)
    undefined = subprocess.check_output(['nm', '-u', str(linked)], text=True)
    allowed = {'memcpy', 'memset', 'mos_strata_getenv', 'mos_strata_atoi', 'mos_strata_strtol',
        'mos_strata_cxa_guard_acquire', 'mos_strata_cxa_guard_release', 'mos_strata_cxa_guard_abort',
        'mos_strata_ggml_abort'}
    assert set(line.split()[-1] for line in undefined.splitlines()) <= allowed, undefined
    print('STRATA_PRODUCTION_CPU', linked, '\n'+undefined, flush=True)
