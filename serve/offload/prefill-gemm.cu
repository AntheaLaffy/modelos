// SPDX-License-Identifier: MIT
// The prompt path's dense products, in place of the cuBLAS GemmEx calls of
// Strata's Gemm::f16 and Gemm::bf16 (src/prefill/gemm.cu): W transposed, X
// as is, FP32 sums and output. Y[t*ldy+n] = acc*Y[t*ldy+n] + sum_k X[t*ldx+k]*W[n*depth+k].
// Rows are tokens, columns outputs; depth and both strides are multiples of 8.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

namespace {
using namespace nvcuda;
constexpr int BM = 64, BN = 128, BK = 32, LD = BK + 8, THREADS = 256;

template <typename T>
__device__ __forceinline__ void tile(T (*dst)[LD], const T* __restrict__ src, int ld, int first, int count, int k0,
                                     int depth, int lines) {
    // One 16-byte piece of 8 elements per thread per pass; outside the
    // matrix the tile holds zeros.
    for (int piece = threadIdx.x; piece < lines * (BK / 8); piece += THREADS) {
        const int line = piece / (BK / 8), k = (piece % (BK / 8)) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (first + line < count && k0 + k < depth)
            v = *reinterpret_cast<const uint4*>(src + (size_t) (first + line) * ld + k0 + k);
        *reinterpret_cast<uint4*>(&dst[line][k]) = v;
    }
}

template <typename T>
__device__ void product(const T* __restrict__ X, int ldx, const T* __restrict__ W, float* __restrict__ Y, int ldy,
                        int rows, int cols, int depth, int accumulate) {
    __shared__ __align__(32) T xs[BM][LD];
    __shared__ __align__(32) T ws[BN][LD];
    __shared__ __align__(32) float stage[THREADS / 32][16 * 16];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = warp / 4, wn = warp % 4;   // 2 x 4 warps, 32 x 32 each
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < depth; k0 += BK) {
        tile(xs, X, ldx, row0, rows, k0, depth, BM);
        tile(ws, W, depth, col0, cols, k0, depth, BN);
        __syncthreads();
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b[2];
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &xs[wm * 32 + i * 16][kk], LD);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &ws[wn * 32 + j * 16][kk], LD);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(stage[warp], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int r = row0 + wm * 32 + i * 16 + e / 16, c = col0 + wn * 32 + j * 16 + e % 16;
                if (r < rows && c < cols) {
                    float* y = Y + (size_t) r * ldy + c;
                    *y = stage[warp][e] + (accumulate ? *y : 0.0f);
                }
            }
            __syncwarp();
        }
}
}  // namespace

// Grid: (ceil(cols/128), ceil(rows/64)); block 256 threads.
extern "C" __global__ void __launch_bounds__(THREADS)
prefill_gemm_f16(const __half* X, int ldx, const __half* W, float* Y, int ldy, int rows, int cols, int depth, int accumulate) {
    product(X, ldx, W, Y, ldy, rows, cols, depth, accumulate);
}
extern "C" __global__ void __launch_bounds__(THREADS)
prefill_gemm_bf16(const __nv_bfloat16* X, int ldx, const __nv_bfloat16* W, float* Y, int ldy, int rows, int cols, int depth,
                  int accumulate) {
    product(X, ldx, W, Y, ldy, rows, cols, depth, accumulate);
}
