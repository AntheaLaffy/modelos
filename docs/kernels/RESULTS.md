# Copied production path

| Path | Precision / boundary | Token gate | tok/s |
|---|---|---|---:|
| ModelOS B1, tokenwise prefill | BF16; CPL0, mm=none, no libcuda, no TCP | 320/320 equal to same-cubin CUDA control | pending production prefill |
| Stock production composition, B1 | BF16; no TCP; production GEMM/prefill | 448/448 equal to SGLang: five short streams + 128/128 | pending graph measurement |
| Stock production composition, B4 | BF16; no TCP; production GEMM/prefill | 512/512 equal to SGLang HTTP at 128/128 B4 | pending graph measurement |
| SGLang 0.5.23, 128/128 B1/B4/B16 | BF16; HTTP, CUDA Graph | baseline | 757 / 2339 / 6965 |

Accepted: run all 28 Qwen layers from extracted kernels at CPL0; include argmax static shared memory in its SM120 QMD allocation.
Accepted: use production GEMM/attention prefill, CUDA-built upstream RoPE tables, full CuTe dimensions and the original graph GEMV parameters; B1 matches SGLang for all 448 tokens.
Accepted: unchanged upstream attention/metadata entry points and cuBLAS support B4, matching all 512 SGLang HTTP tokens. The reference server is guest-loopback-only, authenticated, and terminated after the benchmark.

KV layout: upstream page size 1, token-major separate K/V, slot zero reserved. Preserve the three-token radix prefix for subsequent short streams. No upstream arithmetic is rewritten; cuBLAS binaries stay workspace-only.

Next: finish native prefill workspace mapping, then native B4/B16 and matched graph measurements. These rows establish no OS speedup or project 2x claim.
