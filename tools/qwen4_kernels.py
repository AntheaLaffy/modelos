"""Build the Qwen4-35B-A3B decode kernels that no retained Strata module holds.

The sources stay untouched under baselines/strata. Three small cubins are built
for the Blackwell device (sm_120) from wrappers written next to the output:

* ``qwen4_decode.cubin``: ``native_down_multi_kernel<12, sub16>`` (Q4_K down)
  from iq_kernels.cu, and ``combine_k8_vec4`` (the top_k=8 form of native_moe.cu's
  ``combine_k10_vec4``).
* ``qwen4_ple.cubin``: native_ple_postops.cu with its compiled n_embd of 2560
  replaced by 2048 (its ``constexpr int N`` and the geometry headers), plus
  ``history_advance_kernel`` taken verbatim from ple.cu, whose geometry
  (``NG_HC_DIM``) then follows the patched ngram.hpp.

* ``qwen4_mmq.cubin``: the Q4_K (type 12) prompt MMQ kernels, ``mul_mat_q`` and
  ``mul_mat_q_stream_k_fixup``. Strata keeps its K-quant MMQ instances in the separate
  library mmq_kq_lib.cu, so no retained module holds them. The instance is the one
  Strata's own library builds (``mul_mat_q_case<GGML_TYPE_Q4_K>``), from the same
  headers the MMQ configuration table reads.

* ``qwen4_prefill.cubin``: prefill/kernels.cu (the prompt path's gated-residual, GDN,
  MoE and attention kernels) compiled for N=2048, LR=256, HV=32, C=8192, top_k=8,
  n_ff=512 and 16 query heads. ``route_kernel<8>`` is the 256-expert, top-8 router.
* ``qwen4_fused_gr.cubin``: fused_gr.cu's ``gr_down_v4_kernel`` and ``gr_up_v4_kernel`` (the
  decode hyper-connection pair, 1-6 and 8 rows) for N=2048, LR=256. The staged tile is
  half a stream (1024 columns) and the geometry checks of kernels the decode roles never launch (sm_75's ``gr_up75_kernel``) follow LR.
* ``qwen4_qsa_prompt.cubin`` and ``qwen4_qsa_decode.cubin``: the prompt and decode QSA
  attention with 8 query heads per KV head.
* ``qwen4_router.cubin``: native_router.cu with ``route_topk<256, 8>`` instantiated.

native_gr_postops.cu and native_gr_norm.cu take n at run time, so the retained
modules serve n=2048 for them.
"""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from tools.paths import paths

NAMES = ('qwen4_decode', 'qwen4_ple', 'qwen4_mmq', 'qwen4_prefill', 'qwen4_fused_gr', 'qwen4_qsa_prompt', 'qwen4_qsa_decode', 'qwen4_router')

DECODE = '''#include "iq_kernels.cu"
namespace strata::kernels { namespace {
template __global__ void native_down_multi_kernel<12, false>(const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const block_q8_1*, NativeExpertLayout, float*);
template __global__ void native_down_multi_kernel<12, true>(const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const block_q8_1*, NativeExpertLayout, float*);
__global__ void combine_k8_vec4(const float4* __restrict__ parts4, const float* __restrict__ weights,
                                const float4* __restrict__ shared4, float4* __restrict__ output4, int64_t n4) {
    const int64_t tk = blockIdx.y;
    parts4 += tk * 8 * n4;
    weights += tk * 8;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = __ldg(weights);
    const float4 p0 = parts4[c4];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < 8; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    output4[c4] = make_float4(sum.x + sh.x, sum.y + sh.y, sum.z + sh.z, sum.w + sh.w);
}
} }
'''


def build_mmq(nvcc, tmp, out):
    """Compile the Q4_K MMQ instance for sm_120 with the flags the configuration table uses."""
    overlay = paths['offload_legacy_state'] / 'annotated-build/ggml-tq-overlay'
    ggml = paths['llama_source'] / 'ggml'
    source = tmp / 'qwen4_mmq.cu'
    source.write_text('#include "mmq.cuh"\nDECL_MMQ_CASE(GGML_TYPE_Q4_K);\n')
    includes = [overlay, overlay / 'include', ggml / 'include', ggml / 'src', ggml / 'src/ggml-cuda',
                paths['offload_legacy_state'] / 'annotated-source/include']
    subprocess.run([str(nvcc), '-cubin', '-arch=sm_120', '-std=c++20', '-w', '-DSTRATA_MMQ_TQ=1', '-DSTRATA_Q6K_EXPERTS=1',
                    '--extended-lambda', '-use_fast_math', *['-I' + str(i) for i in includes],
                    '-o', str(out / 'qwen4_mmq.cubin'), str(source)], check=True)


# Qwen4-35B-A3B's value for each compiled-geometry field that differs from Flash-Next's.
GEOMETRY = dict(n_embd=2048, n_layers=40, ssm_v_heads=32, ssm_conv_channels=8192, ssm_value_dim=4096,
                n_head=16, hc_lr=256, n_expert=256, n_expert_used=8, n_ff=512, n_ff_shexp=512)


def patched(text, start, end, old, new):
    """`text` with `old` replaced by `new` between the markers `start` and `end`."""
    a, b = text.index(start), text.index(end)
    if a > b or not re.search(old, text[a:b]):
        raise ValueError(f'{start} no longer holds {old}')
    return text[:a] + re.sub(old, new, text[a:b]) + text[b:]


def prefill_source(text):
    """prefill/kernels.cu with its Flash-Next constants replaced by Qwen4-35B-A3B's."""
    old = 'constexpr int N = 2560, HC = 4, D = N * HC, LR = 320;\nconstexpr int S = 128, HK = 16, HV = 48, C = 10240;'
    if old not in text:
        raise ValueError('kernels.cu no longer fixes its geometry')
    text = text.replace(old, 'constexpr int N = 2048, HC = 4, D = N * HC, LR = 256;\nconstexpr int S = 128, HK = 16, HV = 32, C = 8192;')
    text = patched(text, 'template <int REG>\n__global__ void route_kernel', '// Strata blob', r'\b10\b', '8')
    text = patched(text, '__global__ void swiglu_pair_kernel', '__global__ void gather_rows16_kernel', r'\b640\b', '512')
    text = patched(text, '__global__ void moe_combine_kernel', '__global__ void rms_rows_kernel', r'\b10\b', '8')
    return patched(text, '__global__ void split_q_kernel', '__global__ void kv_append_kernel', r'\b24\b', '16')


FUSED_GR_ROWS = (1, 2, 3, 4, 5, 6, 8)


def fused_gr_source(text):
    """fused_gr.cu for N=2048, LR=256 with the v4 down and up kernels the decode roles launch instantiated."""
    for old, new in (('constexpr int N = 2560; ', 'constexpr int N = 2048; '), ('constexpr int LR = 320; ', 'constexpr int LR = 256; '),
                     ('constexpr int H_TILE = 1280;', 'constexpr int H_TILE = 1024;'), (' && LR / 8 - 32 == 8', ''),
                     ('LR == 40 * 8 &&', 'LR == 32 * 8 &&')):
        if text.count(old) != 1:
            raise ValueError(f'fused_gr.cu no longer holds {old!r}')
        text = text.replace(old, new)
    instances = ''.join(f'template __global__ void gr_down_v4_kernel<{r}, {str(r <= 6).lower()}, false, 2>(GrMulti, float*, float*);\n'
                        f'template __global__ void gr_up_v4_kernel<{r}, {str(r <= 6).lower()}, false>(GrMulti, const float*, const float*);\n'
                        for r in FUSED_GR_ROWS)
    return text + '\nnamespace strata::kernels { namespace {\n' + instances + '} }\n'


def build(out):
    """Write every Qwen4 cubin (NAMES) into the directory `out`."""
    strata = paths['baselines'] / 'strata'
    nvcc = paths['state'] / 'assets/cuda-13.5.0/bin/nvcc'
    kernels = strata / 'src/kernels/cuda'
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for relative in ('strata/core/geometry.hpp', 'strata/kernels/ngram.hpp'):
            (tmp / 'inc' / relative).parent.mkdir(parents=True, exist_ok=True)
            (tmp / 'inc' / relative).write_text((strata / 'include' / relative).read_text().replace('2560', '2048'))
        postops = (kernels / 'native_ple_postops.cu').read_text()
        if 'N = 2560' not in postops:
            raise ValueError('native_ple_postops.cu no longer fixes N = 2560')
        history = re.search(r'__global__ void history_advance_kernel\(.*?\n}\n', (kernels / 'ple.cu').read_text(), re.S)
        if history is None:
            raise ValueError('ple.cu no longer defines history_advance_kernel')
        (tmp / 'qwen4_ple.cu').write_text(postops.replace('N = 2560', 'N = 2048')
                                          + '\nnamespace strata::kernels { namespace {\n' + history.group() + '} }\n')
        (tmp / 'qwen4_decode.cu').write_text(DECODE)
        # Geometry for the sources that assert core/geometry.hpp: a header found before Strata's own.
        geometry = (strata / 'include/strata/core/geometry.hpp').read_text()
        for field, value in GEOMETRY.items():
            geometry, count = re.subn(rf'(int64_t {field} = )\d+;', rf'\g<1>{value};', geometry)
            if count != 1:
                raise ValueError(f'geometry.hpp no longer declares {field}')
        (tmp / 'geometry/strata/core').mkdir(parents=True)
        (tmp / 'geometry/strata/core/geometry.hpp').write_text(geometry)
        (tmp / 'qwen4_prefill.cu').write_text(prefill_source((strata / 'src/prefill/kernels.cu').read_text()))
        (tmp / 'qwen4_fused_gr.cu').write_text(fused_gr_source((kernels / 'fused_gr.cu').read_text()))
        for name, source in (('qsa_prompt', 'qsa_prompt_attn'), ('qsa_decode', 'qsa_decode_attn')):
            text = (kernels / f'{source}.cu').read_text()
            if 'constexpr int G = 12;' not in text:
                raise ValueError(f'{source}.cu no longer fixes G = 12')
            text = text.replace('constexpr int G = 12;', 'constexpr int G = 8;')
            if name == 'qsa_decode':
                # The gfx906 attn_chunk_kernel_v3 reads a cell's twelve probabilities as three float4; with eight
                # it must still compile (no role launches it).
                text = patched(text, 'const float4 p2 = *reinterpret_cast', 'for (int h = 0; h < G; ++h) acc[h] = fmaf(pr[h]',
                               r'const float4 p2 = [^\n]*\n|, p2\.x, p2\.y, p2\.z, p2\.w', '')
            (tmp / f'qwen4_{name}.cu').write_text(text)
        (tmp / 'qwen4_router.cu').write_text('#include "native_router.cu"\nnamespace strata::kernels { namespace {\n'
            'template __global__ void route_topk<256, 8>(const float*, int32_t*, float*, int);\n} }\n')
        flags = [str(nvcc), '-cubin', '-arch=sm_120', '-std=c++20', '-w']
        includes = ['-I', str(strata / 'include'), '-I', str(kernels), '-I', str(strata / 'third_party/ggml')]
        for name in NAMES[:2]:
            subprocess.run(flags + ['-I', str(tmp / 'inc')] + includes + ['-o', str(out / f'{name}.cubin'), str(tmp / f'{name}.cu')], check=True)
        for name in NAMES[3:]:
            subprocess.run(flags + ['-I', str(tmp / 'geometry')] + includes + ['-o', str(out / f'{name}.cubin'), str(tmp / f'{name}.cu')], check=True)
        build_mmq(nvcc, tmp, out)
    return [out / f'{name}.cubin' for name in NAMES]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out', type=Path, help='directory replaced by the cubins')
    for cubin in build(parser.parse_args().out):
        print(cubin)
