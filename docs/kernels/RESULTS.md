# Copied production path

| Path | Precision / boundary | Token gate | tok/s |
|---|---|---|---:|
| ModelOS B1, production prefill | BF16; CPL0, mm=none, no libcuda, no TCP | 448/448 equal to SGLang and identical-cubin CUDA control | pending graph measurement |
| Stock production composition, B1 | BF16; no TCP; production GEMM/prefill | 448/448 equal to SGLang: five short streams + 128/128 | pending graph measurement |
| Stock production composition, B4 | BF16; no TCP; production GEMM/prefill | 512/512 equal to SGLang HTTP at 128/128 B4 | pending graph measurement |
| SGLang 0.5.23, 128/128 B1/B4/B16 | BF16; HTTP, CUDA Graph | baseline | 757 / 2339 / 6965 |

Accepted: run all 28 Qwen layers, production prefill GEMMs/attention and greedy sampling at CPL0; B1 matches all 448 SGLang tokens. Export prefill workspaces as well as decode resources; bind packed pointer fields without changing instruction bytes.
Accepted: use production GEMM/attention prefill, CUDA-built upstream RoPE tables, full CuTe dimensions and the original graph GEMV parameters; B1 matches SGLang for all 448 tokens.
Accepted: unchanged upstream attention/metadata entry points and cuBLAS support B4, matching all 512 SGLang HTTP tokens. The reference server is guest-loopback-only, authenticated, and terminated after the benchmark.

KV layout: upstream page size 1, token-major separate K/V, slot zero reserved. Preserve the three-token radix prefix for subsequent short streams. No upstream arithmetic is rewritten; cuBLAS binaries stay workspace-only.

B1 bundle: `/workspaces/kernels/bundles/20261103T042109Z-native-compose` (image, module data and binding; original snapshot remains in workspace). CPU/FP32 milestone: 327/448 token positions match; strict FP32 equality is not met by this BF16 path.

Next: native B4/B16 and matched graph measurements. These rows establish no OS speedup or project 2x claim.
