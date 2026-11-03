# Production-kernel generation

BF16 native execution: CPL0, `mm=none`, no libcuda/CUDA userspace, no TCP. Each shape includes production prefill, decode and greedy sampling.

| Shape | Native = CUDA/SGLang | CPU/FP32 matching positions | Native tok/s | SGLang HTTP tok/s |
|---|---:|---:|---:|---:|
| B1: five short streams + 128/128 | 448/448 | 327/448 | unmeasured | 754.9 at 128/128 |
| B4: 128/128 | 512/512 | 512/512 | unmeasured | 2393.6 |
| B16: fixed 128/128 batch | 2048/2048 | 1804/2048 | unmeasured | 7159.6 |

Accepted: unchanged production Triton attention, cuBLAS GEMM/GEMV, RMSNorm/QK-norm/RoPE/SiLU/KV-store and PyTorch argmax run natively.
Accepted: CUDA-built upstream RoPE tables, full runtime dimensions, original GEMV parameters, prefill workspaces and packed pointer bindings match SGLang.
Accepted: native B4 matches all 512 tokens; fixed B16 matches all 2048. B16 uses one atomic batched HTTP reference; the earlier concurrent reference's two tail-token differences remain preserved separately.
Accepted: move the 6.58-GB B16 arena to GPU VA 64 GiB after the low-address mapping returned `NV_ERR_NO_MEMORY`. No arithmetic kernel was modified.

KV uses upstream page size 1, separate token-major K/V and reserved slot zero. Short streams reuse the three-token radix prefix. cuBLAS binaries stay workspace-only.

Bundles: `/workspaces/kernels/bundles/{20261103T042109Z,20261103T044107Z,20261103T055405Z}-native-compose`. Each contains its image, binding, module data and runner; original snapshots remain in workspace. Replay with `flock /workspaces/gpu.lock python3 BUNDLE/compose-native.py BUNDLE`.

Generation parity is established for these shapes. Strict CPU/FP32 equality is unmet at B1/B16. Throughput parity, the matched Linux/ModelOS performance comparison and the 2x target remain unmeasured.
