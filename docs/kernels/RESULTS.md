# Copied production path

| Path | Precision / boundary | Generated | Token comparison | tok/s |
|---|---|---:|---|---:|
| ModelOS B1, tokenwise prefill | BF16; CPL0, mm=none, no libcuda, no TCP | 320 | 320/320 equal to the same-cubin stock CUDA composition | pending production prefill |
| SGLang 0.5.23, 128/128 B1/B4/B16 | BF16; HTTP, CUDA Graph | baseline | stock SGLang reference | 757 / 2339 / 6965 |

Accepted: compose all 28 Qwen layers from extracted production kernels, including cuBLAS GEMV, Triton attention, fused helpers and PyTorch greedy sampling. Include the argmax static shared allocation in the SM120 QMD size; retain the original instruction bytes. cuBLAS binaries remain workspace-only and are extracted locally at build time.

Next: production GEMM/attention prefill and exact stock-SGLang tokens, then B4/B16. The current tokenwise prefill control does not establish SGLang parity, an OS speedup, or the project 2x target.
