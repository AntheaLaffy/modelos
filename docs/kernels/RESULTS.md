# Copied production path

Native execution is BF16, CPL0, `mm=none`, without libcuda/CUDA userspace or TCP. All rows include production prefill, decode and greedy sampling.

| Shape | Native tokens equal to CUDA/SGLang | Native tok/s | SGLang HTTP tok/s |
|---|---:|---:|---:|
| B1: five short streams + 128/128 | 448/448 | not measured | 754.9 at 128/128 |
| B4: 128/128 | 512/512 | not measured | 2393.6 |
| B16: fixed 128/128 batch | 2048/2048 | not measured | 7159.6 |

Accepted: unchanged production Triton attention, cuBLAS GEMM/GEMV, fused RMSNorm/QK-norm/RoPE/SiLU/KV-store helpers and PyTorch argmax run natively.
Accepted: CUDA-built upstream RoPE tables, full runtime dimensions and original GEMV parameter templates match SGLang; export prefill workspaces and packed pointers too.
Accepted: B4 native generation matches all 512 tokens. B16 matches all 2048 with an atomic batched HTTP reference; the earlier concurrent HTTP reference differed at the last stream's final two tokens and remains preserved separately.
Accepted: place the 6.58-GB B16 arena at GPU VA 64 GiB; the low-address mapping returned `NV_ERR_NO_MEMORY`. No arithmetic kernel was changed.

KV: upstream page size 1, separate token-major K/V, slot zero reserved; reuse the three-token radix prefix for subsequent short streams. cuBLAS binaries remain workspace-only.

Bundles: `/workspaces/kernels/bundles/{20261103T042109Z,20261103T044107Z,20261103T055405Z}-native-compose`. Each retains its image, binding, module data and runner; the original memory snapshot stays in workspace. Replay under `flock /workspaces/gpu.lock` with `python3 BUNDLE/compose-native.py BUNDLE`.

CPU/FP32 milestone: B1 matches 327/448 positions, not strict equality. Throughput parity, the matched Linux/ModelOS performance pair and the 2x target are not established.
