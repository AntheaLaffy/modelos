#!/usr/bin/env python3
"""Link unmodified Strata NVFP4/IQ AVX2, ggml and musl expf for ring 0.

No compute source is generated or edited. The same relocatable object is also
linked into the Linux CPU component control; this is not yet an LLM Engine.
"""
import argparse
import fcntl
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths
import subprocess

repo = Path(__file__).resolve().parents[2]
# Compiled vendor objects belong to the one canonical build, never a cache.
state = paths['build']/'offload'
source = paths['offload_source']
ggml = paths['llama_source']/'ggml'
musl = paths['math_source']
out = state/'cpu-production'
env = dict(os.environ)
flags = ['-O3', '-DNDEBUG', '-mavx2', '-mfma', '-mf16c', '-mbmi2',
         '-mno-red-zone', '-mcmodel=kernel', '-fno-pic', '-fno-pie',
         '-ffunction-sections', '-fdata-sections', '-fno-stack-protector',
         '-fno-asynchronous-unwind-tables', '-fno-unwind-tables', '-fno-omit-frame-pointer']
includes = [source/'include', source/'third_party/ggml', ggml/'include', ggml/'src', ggml/'src/ggml-cpu']
objects = []


def compile(path, name, cpp=False, extra=()):
    print('cargo:rerun-if-changed='+str(path), flush=True)
    target = out/(name+'.o')
    command = ['g++' if cpp else 'gcc', *flags, *('-I'+str(x) for x in includes), *extra]
    if cpp:
        command += ['-std=c++20', '-fno-exceptions', '-fno-rtti']
    command += ['-c', str(path), '-o', str(target)]
    subprocess.run(command, check=True, env=env)
    objects.append(target)


def original_tables():
    # ggml's singleton dot reads this initialized table. Capture it from the
    # original baseline libraries with their own initializer, not a conversion
    # reimplementation or a second runtime initialization mechanism.
    libraries = paths['offload_legacy_state']/'annotated-build/ggml/src'
    helper = out/'tables'
    table = out/'f16-table.bin'
    subprocess.run(['rustc', '--edition=2021', '-Copt-level=1',
        '-Clink-arg=-no-pie', str(repo/'kernels/capture/cpu_tables.rs'),
        '-Clink-arg=-Wl,--start-group',
        *('-Clink-arg='+str(libraries/name) for name in ('libggml-cpu.a', 'libggml-base.a')),
        '-Clink-arg=-Wl,--end-group', '-Clink-arg=-lstdc++', '-Clink-arg=-lgomp',
        '-o', str(helper)], check=True, env=env)
    subprocess.run([str(helper), str(table)], check=True, env=env)
    if table.stat().st_size != (1 << 16)*4:
        raise RuntimeError('original ggml FP16 table has the wrong extent')
    target = out/'ggml-table.o'
    subprocess.run(['objcopy', '-I', 'binary', '-O', 'elf64-x86-64', '-B', 'i386:x86-64',
        '--rename-section', '.data=.rodata.mos_strata_f16,alloc,load,readonly,data,contents',
        '--redefine-sym', '_binary_f16_table_bin_start=ggml_table_f32_f16',
        '--strip-symbol', '_binary_f16_table_bin_end',
        '--strip-symbol', '_binary_f16_table_bin_size', table.name, str(target)],
        cwd=out, check=True, env=env)
    objects.append(target)
    print('STRATA_ORIGINAL_FP16_TABLE', libraries, table.stat().st_size, flush=True)


def emit_abi(destination):
    # Compile-only header introspection. Array symbol sizes encode the vendor
    # ABI without executing target code or creating a runtime C adapter.
    expressions = {
        'Q2_BYTES': 'sizeof(strata::kernels::cpu::ActQ)',
        'Q2_ALIGN': 'alignof(strata::kernels::cpu::ActQ)',
        'Q2_CAPACITY': 'strata::kernels::cpu::H',
        'Q2_BLOCK': 'strata::kernels::cpu::QK',
        'Q2_BLOCK_BYTES': 'strata::kernels::cpu::BB',
        'Q8_0_BLOCK': 'QK8_0', 'Q8_0_BYTES': 'sizeof(block_q8_0)',
        'Q8_0_ALIGN': 'alignof(block_q8_0)',
        'Q8_K_BLOCK': 'QK_K', 'Q8_K_BYTES': 'sizeof(block_q8_K)',
        'Q8_K_ALIGN': 'alignof(block_q8_K)',
        'Q4_K_BYTES': 'sizeof(block_q4_K)',
        'NVFP4_BLOCK': 'QK_NVFP4', 'NVFP4_BYTES': 'sizeof(block_nvfp4)',
        'IQ4_NL_BLOCK': 'QK4_NL', 'IQ4_NL_BYTES': 'sizeof(block_iq4_nl)',
    }
    for name in ('iq2_xxs', 'iq2_xs', 'iq3_xxs', 'iq3_s', 'iq2_s', 'iq4_xs'):
        expressions[name.upper() + '_BYTES'] = 'sizeof(block_' + name + ')'
    unit = '#include "strata/kernels/cpu/expert.hpp"\n#define GGML_COMMON_DECL_CPP\n#include "ggml-common.h"\n'
    unit += 'extern "C" {\n' + ''.join('char abi_' + k + '[' + v + '];\n' for k, v in expressions.items()) + '}\n'
    for header in (source/"include/strata/kernels/cpu/expert.hpp", source/"include/strata/core/geometry.hpp",
                   source/"third_party/ggml/ggml-common.h", ggml/"src/ggml-common.h"):
        print("cargo:rerun-if-changed="+str(header), flush=True)
    obj = destination.with_suffix('.o')
    subprocess.run(['g++', '-std=c++20', *('-I'+str(x) for x in includes),
                    '-x', 'c++', '-c', '-', '-o', str(obj)], input=unit, text=True, check=True, env=env)
    sizes = {row.split()[-1]: int(row.split()[1], 16) for row in
             subprocess.check_output(['nm', '-S', '--defined-only', str(obj)], text=True).splitlines()
             if row.split()[-1].startswith('abi_')}
    destination.write_text('// Generated from unchanged production headers.\n' + ''.join(
        'pub const '+k+': usize = '+str(sizes['abi_'+k])+';\n' for k in expressions))
    obj.unlink()  # Compile-only ABI metadata, never a kernel or raw result.


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--abi-only', type=Path)
parser.add_argument('--linux', action='store_true')
args = parser.parse_args()
if args.linux or (args.abi_only and os.environ.get('CARGO_CFG_TARGET_OS') != 'none'):
    flags = [f for f in flags if f not in ('-mcmodel=kernel', '-fno-pic', '-fno-pie')] + ['-fPIC']
if args.abi_only:
    emit_abi(args.abi_only)
    if os.environ.get('CARGO_CFG_TARGET_OS') != 'none' and not os.environ.get('CARGO_FEATURE_LINUX_VENDOR'):
        out = args.abi_only.parent
        compile(ggml/'src/ggml-quants.c', 'ggml-quants')
        subprocess.run(['ld', '-r', '--gc-sections', '-u', 'dequantize_row_iq4_nl',
                        str(objects[0]), '-o', str(out/'ple.o')], check=True)
        subprocess.run(['ar', 'crs', str(out/'libmos_ple.a'), str(out/'ple.o')], check=True)
        print('cargo:rustc-link-search=native='+str(out))
        print('cargo:rustc-link-lib=static=mos_ple')
    sys.exit(0)

if args.linux:
    out = state/'cpu-linux'
out.mkdir(parents=True, exist_ok=True)
(state/'tmp').mkdir(exist_ok=True)
env['TMPDIR'] = str(state/'tmp')
with (state/'cpu-build.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    compile(source/'src/kernels/cpu/nvfp4_avx2.cpp', 'strata-nvfp4', True)
    compile(source/'src/kernels/cpu/iq_avx2.cpp', 'strata-iq', True, ('-DSTRATA_AVXVNNI=0',))
    compile(source/'src/kernels/cpu/q2_avx2.cpp', 'strata-q2', True, ('-DSTRATA_AVXVNNI=0',))
    compile(ggml/'src/ggml-cpu/arch/x86/quants.c', 'ggml-x86')
    compile(ggml/'src/ggml-quants.c', 'ggml-quants')
    original_tables()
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
        '--gc-sections',
        *[part for symbol in (
            '_ZN6strata7kernels3cpu14nvfp4_256_fitsEi',
            '_ZN6strata7kernels3cpu14nvfp4_256_rowsEPKhmiPKPKviPKPfiif',
            '_ZN6strata7kernels3cpu14q8k_quant_avx2EPKfPvl',
            '_ZN6strata7kernels3cpu15iq256_gu_rows_vEiiPKhmmiPKPKviPKPfii',
            '_ZN6strata7kernels3cpu17nvfp4_256_gu_rowsEPKhmmiPKPKviPKPfiiff',
            '_ZN6strata7kernels3cpu19act_quant_q8_1_avx2EPKfiRNS1_4ActQE',
            '_ZN6strata7kernels3cpu20iq4nl256_down_rows_vEiPKhmiPKPKviPKPfii',
            '_ZN6strata7kernels3cpu23iq256_gu_rows_exact_oneEiPKhmmiPKvPfii',
            '_ZN6strata7kernels3cpu27q2_0_gguf_rows_multi_avx2_vEbPKhmiPKPKNS1_4ActQEiPKPfii',
            'ggml_vec_dot_iq4_nl_q8_0',
            'ggml_vec_dot_q4_K_q8_K',
            'dequantize_row_iq4_nl',
            'quantize_row_q8_0') for part in ('-u', symbol)],
        *(str(x) for x in objects),
        '-o', str(linked)], check=True, env=env)
    names = ['getenv', 'atoi', 'strtol', '__cxa_guard_acquire', '__cxa_guard_release', '__cxa_guard_abort',
             'ggml_abort', 'quantize_row_q8_0', 'ggml_vec_dot_iq4_nl_q8_0', 'ggml_vec_dot_q4_K_q8_K', 'ggml_table_f32_f16', 'expf', '__exp2f_data',
             '__math_oflowf', '__math_uflowf', '__math_xflowf']
    symbols = {line.split()[0] for line in subprocess.check_output(['nm', '-P', str(linked)], text=True).splitlines() if line.split()}
    command = ['objcopy']
    for name in names:
        if name not in symbols:
            continue
        command += ['--redefine-sym', name+'=mos_cpu_'+name.lstrip('_')]
    command += ['--redefine-sym', '__isoc23_strtol=mos_cpu_strtol']
    subprocess.run([*command, str(linked)], check=True, env=env)
    undefined = subprocess.check_output(['nm', '-u', str(linked)], text=True)
    allowed = {'memcpy', 'memset', 'mos_cpu_getenv', 'mos_cpu_atoi', 'mos_cpu_strtol',
        'mos_cpu_cxa_guard_acquire', 'mos_cpu_cxa_guard_release', 'mos_cpu_cxa_guard_abort',
        'mos_cpu_ggml_abort'}
    print("CPU_LINK_OBSERVATION", sorted(set(line.split()[-1] for line in undefined.splitlines())-allowed), flush=True)
    print('STRATA_PRODUCTION_CPU', linked, '\n'+undefined, flush=True)
