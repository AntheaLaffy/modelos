# Production GPU execution

BF16, no TCP; native execution is CPL 0, `mm=none`, without libcuda/CUDA userspace. The composed-kernel path remains the working fallback.

| Composed path, 128/128 | Native tokens equal CUDA/SGLang | Stock CUDA Graph tok/s | Native tok/s | SGLang HTTP tok/s |
|---|---:|---:|---:|---:|
| B1 (+ five short streams) | 448/448 | 795.02 | pending | 754.9 |
| B4 | 512/512 | 2458.13 | pending | 2393.6 |
| B16 fixed batch | 2048/2048 | 7128.70 | pending | 7159.6 |

Stock measurements: one warmup, three warm repeats; medians include input upload, graph replay, synchronization and token readback. Decode: **1.2540 / 1.6095 / 2.1647 ms/step**; prefill: **1.7493 / 3.8809 / 12.3675 ms** (B1/B4/B16). Cold load/build is excluded. Accepted change: all three warm repeats preserve their reference tokens.

| Generic stock-engine image | Native graph | Native graph + sampler | Gate |
|---|---:|---:|---|
| B1, one captured decode step after 128-token stock prefill | **1.4051 ms** | **1.4423 ms** | token **273 = SGLang** |

Accepted change: restore **191** memory objects at all **167** original GPU VAs, recreate **57** RM objects, and replay copied setup/GPFIFO/pushbuffer/parameter bytes. Capture stops before **GP_PUT** publication. GPU completion comes from a counter mechanically identified across both prompts, rather than the queue-front-end fence. QMDs, program bytes and dependency links are unchanged. PAT/WC is enabled for native CPU mappings; the serving launch path is untouched. This is one first replay, not a 128-token throughput result.

One tool: `python3 serve/kernels/image.py build CONFIG`, then `restore IMAGE`; CONFIG supplies the stock command and requests. Closed code and generated images remain workspace-only. KV retains upstream page size 1 and separate token-major K/V; BF16/SGLang parity is the gate, and CPU/FP32 differences do not block it.

Next: consecutive native decode tokens and three warm repeats, then B4/B16 and production prefill buckets. Raw stock runs: `/workspaces/kernels/{20261103T064604Z,20261103T064939Z,20261103T065250Z}-measure-graph`; accepted image/replay: `/workspaces/kernels/20261103T105244Z-image`, `/workspaces/kernels/20261103T113730Z-native-state`.
