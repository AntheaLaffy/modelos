# Production-kernel generation

BF16 native execution: CPL0, `mm=none`, no libcuda/CUDA userspace, no TCP. Each shape includes production prefill, decode and greedy sampling.

| Shape | Native = CUDA/SGLang | CPU/FP32 matching positions | Composed CUDA Graph tok/s | Native tok/s | SGLang HTTP tok/s |
|---|---:|---:|---:|---:|---:|
| B1: five short streams + 128/128 | 448/448 | 327/448 | 795.02 | unmeasured | 754.9 at 128/128 |
| B4: 128/128 | 512/512 | 512/512 | 2458.13 | unmeasured | 2393.6 |
| B16: fixed 128/128 batch | 2048/2048 | 1804/2048 | 7128.70 | unmeasured | 7159.6 |

Accepted: composed B1 CUDA Graph, 128/128, no TCP, one warmup plus three warm repeats: **795.02 tok/s**, decode **1.2540 ms/step**, prefill 1.7493 ms (medians). Warm throughput range 794.98–795.08 tok/s; all 128 outputs matched per repeat. Timing includes input upload, graph replay, synchronization and token readback; cold load/build is excluded. Raw results remain under `/workspaces/kernels/20261103T064604Z-measure-graph`.

Accepted: the same CUDA Graph/no-TCP gate passes B4 and B16 across all three warm repeats: **2458.13 / 7128.70 tok/s**, decode **1.6095 / 2.1647 ms/step**, prefill **3.8809 / 12.3675 ms** (medians). Throughput ranges 2455.76–2458.86 and 7124.61–7146.39 tok/s. Raw runs: `/workspaces/kernels/{20261103T064939Z,20261103T065250Z}-measure-graph`. Reproduce with `flock /workspaces/gpu.lock python3 serve/kernels/guest.py measure-graph BATCH BUNDLE`.

Accepted: the generic GPU-state builder captures two stock SGLang 128/128 B1 streams, six completed checkpoints and 224 memory views per checkpoint with zero missing pages. Both named sampled-output slots equal the HTTP reference token. Raw image: `/workspaces/kernels/20261103T090628Z-image`; 77 opaque ioctl-pointee notices remain recorded. Native same-VA restoration and stream replay are separate pending gates. Build locally with `python3 serve/kernels/image.py build CONFIG` (`command.json`, `requests.json`); closed library/code bytes never enter Git.

Accepted: unchanged production Triton attention, cuBLAS GEMM/GEMV, RMSNorm/QK-norm/RoPE/SiLU/KV-store and PyTorch argmax run natively.
Accepted: CUDA-built upstream RoPE tables, full runtime dimensions, original GEMV parameters, prefill workspaces and packed pointer bindings match SGLang.
Accepted: native B4 matches all 512 tokens; fixed B16 matches all 2048. B16 uses one atomic batched HTTP reference; the earlier concurrent reference's two tail-token differences remain preserved separately.
Accepted: move the 6.58-GB B16 arena to GPU VA 64 GiB after the low-address mapping returned `NV_ERR_NO_MEMORY`. No arithmetic kernel was modified.

KV uses upstream page size 1, separate token-major K/V and reserved slot zero. Short streams reuse the three-token radix prefix. cuBLAS binaries stay workspace-only.

Bundles: `/workspaces/kernels/bundles/{20261103T042109Z,20261103T044107Z,20261103T055405Z}-native-compose`. Each contains its image, binding, module data and runner; original snapshots remain in workspace. Replay with `flock /workspaces/gpu.lock python3 BUNDLE/compose-native.py BUNDLE`.

Generation parity is established for these shapes. BF16 parity is the accepted gate; CPU/FP32 differences are not a blocker. Throughput parity, the matched Linux/ModelOS performance comparison and the 2x target remain unmeasured.

Accepted: capture CPU-written VRAM command/USERD pages before doorbells; the stock B1 decode and sampler window yields 3 unchanged GPFIFO entries with their pushbuffers and host writes (`image.py streams IMAGE`). Both 128-token references and sampled-output gates pass; all six memory checkpoints have zero missing pages. Native mapping has also accepted all 167 fixed VAs; native stream replay remains pending.
