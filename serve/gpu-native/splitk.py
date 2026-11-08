"""FP32 split-K component experiment, compiled only in the shared CUDA guest.

No serving dispatch, captured arguments or model gate is defined here.
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M", "N", "K"],
            do_not_specialize_on_alignment=["M", "N", "K"])
def partial_f32(X, W, P, M, N, K, PARTS: tl.constexpr,
                BN: tl.constexpr, BK: tl.constexpr):
    column = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.program_id(1)
    row = tl.arange(0, 16)
    chunk = tl.cdiv(K, PARTS)
    begin = part * chunk
    acc = tl.zeros((16, BN), tl.float32)
    for block in range(tl.cdiv(chunk, BK)):
        inner = begin + block * BK + tl.arange(0, BK)
        valid = (inner < K) & (inner < begin + chunk)
        x = tl.load(X + row[:, None] * K + inner[None, :],
                    (row[:, None] < M) & valid[None, :], 0)
        w = tl.load(W + column[None, :] * K + inner[:, None],
                    (column[None, :] < N) & valid[:, None], 0)
        acc = tl.dot(x, w, acc)
    tl.store(P + (part * M + row[:, None]) * N + column[None, :], acc,
             (row[:, None] < M) & (column[None, :] < N))


@triton.jit(do_not_specialize=["ELEMENTS"],
            do_not_specialize_on_alignment=["ELEMENTS"])
def reduce_f32(P, Y, ELEMENTS, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for part in range(PARTS):
        acc += tl.load(P + part * ELEMENTS + index, index < ELEMENTS, 0)
    # The destination pointer is BF16. Round once, after all FP32 partials.
    tl.store(Y + index, acc, index < ELEMENTS)


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def unsplit(X, W, Y, M, N: tl.constexpr, K: tl.constexpr,
            BN: tl.constexpr, BK: tl.constexpr):
    # Each output accumulates K in order in one CTA. No rounded partials or
    # cross-CTA sum; only the final destination store converts to BF16.
    column = tl.program_id(0) * BN + tl.arange(0, BN)
    row = tl.arange(0, 16)
    acc = tl.zeros((16, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        inner = block * BK + tl.arange(0, BK)
        x = tl.load(X + row[:, None] * K + inner[None, :],
                    (row[:, None] < M) & (inner[None, :] < K), 0)
        w = tl.load(W + column[None, :] * K + inner[:, None],
                    (column[None, :] < N) & (inner[:, None] < K), 0)
        acc = tl.dot(x, w, acc)
    tl.store(Y + row[:, None] * N + column[None, :], acc,
             (row[:, None] < M) & (column[None, :] < N))
