#!/usr/bin/env python3
"""Link unmodified Strata NVFP4/IQ AVX2, ggml and musl expf for ring 0.

No compute source is generated or edited. The same relocatable object is also
linked into the Linux CPU component control; this is not yet an LLM Engine.
"""
import fcntl
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths
import subprocess

repo = Path(__file__).resolve().parents[2]
state = paths['offload_build']
source = paths['offload_source']
ggml = paths['llama_source']/'ggml'
musl = paths['math_source']
out = state/'cpu-production'
out.mkdir(parents=True,exist_ok=True)
(state/'tmp').mkdir(exist_ok=True)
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
    print('STRATA_SOURCE_COMMIT', subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(), flush=True)
    # Compile the production packed-head and epoch-CAS methods verbatim with
    # an atomic_ref adapter; kernel threads replace std::thread/condition_variable.
    pool_source=(source/'src/kernels/cpu/pool.cpp').read_text()
    def function(signature):
        start=pool_source.index(signature);begin=pool_source.index('{',start)
        depth=1;end=begin+1
        while depth:
            depth+=(pool_source[end]=='{')-(pool_source[end]=='}');end+=1
        return pool_source[start:end]
    pool=out/'pool-claim.cpp'
    pool.write_text('#include <atomic>\n#include <cstdint>\n'+
        function('constexpr uint64_t pack_head(')+'\n'+
        'class ExpertPool { public: std::atomic_ref<uint64_t> head_; '+
        'explicit ExpertPool(uint64_t &head):head_(head){} int claim(uint32_t epoch); };\n'+
        function('int ExpertPool::claim(')+'\n'+
        'extern "C" int mos_strata_pool_claim(uint64_t *head,uint32_t epoch) { return ExpertPool(*head).claim(epoch); }\n'+
        'extern "C" void mos_strata_pool_publish(uint64_t *head,uint32_t epoch,uint32_t count) { std::atomic_ref<uint64_t>(*head).store(pack_head(epoch,count,0),std::memory_order_release); }\n')
    compile(pool,'strata-pool',True)
    compile(repo/'serve/core/strata-cpu.cpp', 'bridge', True)
    compile(source/'src/kernels/cpu/nvfp4_avx2.cpp', 'strata-nvfp4', True)
    compile(source/'src/kernels/cpu/iq_avx2.cpp', 'strata-iq', True, ('-DSTRATA_AVXVNNI=0',))
    compile(source/'src/kernels/cpu/q2_avx2.cpp', 'strata-q2', True, ('-DSTRATA_AVXVNNI=0',))
    compile(ggml/'src/ggml-cpu/arch/x86/quants.c', 'ggml-x86')
    math_out = out/'musl'
    math_out.mkdir(parents=True,exist_ok=True)
    math_env = dict(env, CC='gcc', CFLAGS=' '.join(flags))
    # Use musl's own generated/public/internal headers, not glibc's mutually
    # incompatible internal libm declarations. Build only these production units.
    if not (math_out/'config.mak').exists() or not (math_out/'Makefile').exists():
        subprocess.run([str(musl/'configure'), '--disable-shared',
            '--prefix='+str(out/'musl-prefix')], cwd=math_out, env=math_env, check=True)
    names = ('expf', 'exp2f_data', '__math_oflowf', '__math_uflowf', '__math_xflowf')
    targets = ['obj/src/math/'+name+'.o' for name in names]
    subprocess.run(['make', '-C', str(math_out), '-j2', *targets], env=math_env, check=True)
    objects.extend(math_out/name for name in targets)
    linked = out/'production.o'
    subprocess.run([str(paths['toolchain']/'usr/lib/llvm-19/bin/ld.lld'), '-r',
        '--gc-sections', '-u', 'mos_strata_expert_nvfp4', '-u', 'mos_strata_expert_iq', '-u', 'mos_strata_expert_iq_quantized', '-u', 'mos_strata_iq_hidden_bytes', '-u', 'mos_strata_pool_claim', '-u', 'mos_strata_pool_publish', '-u', 'mos_strata_iq_gate_rows', '-u', 'mos_strata_iq_down_rows', '-u', 'mos_strata_iq_quant_hidden', '-u', 'mos_strata_q2_down_rows',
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
    print("CPU_LINK_OBSERVATION", sorted(set(line.split()[-1] for line in undefined.splitlines())-allowed), flush=True)
    print('STRATA_PRODUCTION_CPU', linked, '\n'+undefined, flush=True)
