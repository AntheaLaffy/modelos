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

native_gr_postops.cu, native_gr_norm.cu and the router take n at run time, so
the retained modules serve n=2048 for them.
"""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from tools.paths import paths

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


def build(out):
    """Write qwen4_decode.cubin, qwen4_ple.cubin and qwen4_mmq.cubin into the directory `out`."""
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
        common = [str(nvcc), '-cubin', '-arch=sm_120', '-std=c++20', '-w', '-I', str(tmp / 'inc'),
                  '-I', str(strata / 'include'), '-I', str(kernels), '-I', str(strata / 'third_party/ggml')]
        for name in ('qwen4_decode', 'qwen4_ple'):
            subprocess.run(common + ['-o', str(out / f'{name}.cubin'), str(tmp / f'{name}.cu')], check=True)
        build_mmq(nvcc, tmp, out)
    return [out / 'qwen4_decode.cubin', out / 'qwen4_ple.cubin', out / 'qwen4_mmq.cubin']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out', type=Path, help='directory replaced by the three cubins')
    for cubin in build(parser.parse_args().out):
        print(cubin)
