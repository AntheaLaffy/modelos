# Production GPU migration

BF16, no TCP. Native: CPL 0, `mm=none`, no libcuda/CUDA userspace. The accepted composed path remains the fallback.

| Composed 128/128 | Stock CUDA Graph tok/s | Stock decode ms/step | Stock prefill ms | Native token gate |
|---|---:|---:|---:|---:|
| B1 | 795.02 | 1.2540 | 1.7493 | 448/448, including five short streams |
| B4 | 2458.13 | 1.6095 | 3.8809 | 512/512 |
| B16 | 7128.70 | 2.1647 | 12.3675 | 2048/2048 |

Stock: one warmup + three repeats, medians include upload, replay, synchronization and readback; request tok/s includes prefill. Earlier SGLang HTTP rates: 754.9 / 2393.6 / 7159.6 tok/s (different boundary).

| Generic image | Native ms/step | Native decode tok/s | Gate / limit |
|---|---:|---:|---|
| B1: 128-token stock-prefill snapshot + 127 native steps | **1.2870** | **776.98** | **508/508**, warmup + three repeats |
| B4: same scope | **1.6194** | **2470.09** | **2032/2032**, warmup + three repeats |
| B16: same scope | **2.1034** | **7606.72** | **8128/8128**, warmup + three repeats |
| Production worker Graph, prefill 64/1 | **1.7409** | — | **4/4** tokens, warmup + three repeats; equals unmodified SGLang |

Accepted: same-VA opaque memory/setup/submission restore; unchanged QMDs, parameter blocks and dependency bytes. Each decode input comes from the previous native output. B4 adaptive split metadata calls the installed production SGLang function through Triton CPU interpretation; KV retains upstream page size 1 and separate token-major K/V. Native decode rates exclude stock prefill.

Accepted B16 change: export the production input-buffer/attention-metadata integer tensors as 127 small byte-patch sets (4.13 MiB). Native execution copies those exact bytes and fills token IDs only from its own previous output; no floating-point activations, KV values or logits are imported after the initial snapshot. Warm runs: 267.0867 / 267.2387 / 267.1321 ms per 127 steps.

Accepted prefill change: CUDA captures the original generation-worker call, including sampling, into one graph. All QMDs, parameters and dependencies are driver-generated. GPU progress counters are initialized only at the program boundary and excluded from replayed CPU page writes. This fixes repeated execution without rewriting GPU programs. Warm 64/1 runs: 1.7890 / 1.7409 / 1.7157 ms; all four outputs equal the unmodified cold SGLang reference. Next: 512/1024 prefill with the same tool.

Tool: `python3 serve/kernels/image.py build CONFIG`, then `restore IMAGE`. Optional `input_method`/`input_mode` observe an engine call; `compile_input` captures that existing call with CUDA Graph; `return_tensor` names its GPU result. The compiled output must equal the unmodified cold warmup. Closed code/images stay workspace-only. Raw stock: `/workspaces/kernels/{20261103T064604Z,20261103T064939Z,20261103T065250Z}-measure-graph`; native B1/B4: `20261103T120025Z-native-state`, `20261103T124840Z-native-state`; prefill source/replay: `20261103T133456Z-image`, `20261103T134848Z-native-state` (all under `/workspaces/kernels/`).

B16 source/native: `/workspaces/kernels/20261103T150555Z-image`, `/workspaces/kernels/20261103T152419Z-native-state`. These are decode-only measurements; the stock composed graph and HTTP numbers above are different execution boundaries.

Prefill 64 source/native: `/workspaces/kernels/20261103T154915Z-image`, `/workspaces/kernels/20261103T160746Z-native-state`. These are standalone fixed-input prefill steps, including sampling, excluding image restore/load; coupling prefill and decode plans is not yet a serving-path claim.
