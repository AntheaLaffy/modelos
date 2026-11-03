# Production GPU migration

BF16, no TCP; native is CPL 0, `mm=none`, without libcuda/CUDA userspace. All timing medians use one warmup and three warm repeats.

| Composed 128/128 baseline | Stock CUDA Graph request tok/s | Stock decode ms/step | Stock prefill ms |
|---|---:|---:|---:|
| B1 | 795.02 | 1.2540 | 1.7493 |
| B4 | 2458.13 | 1.6095 | 3.8809 |
| B16 | 7128.70 | 2.1647 | 12.3675 |

Stock timings include upload, replay, synchronization and readback; request throughput includes prefill. The accepted composed native fallback matches 448/448 B1 tokens (five short streams included), 512/512 B4 and 2048/2048 B16. Operator SGLang HTTP references are 757.31 / 2339.17 / 6965 tok/s, a different boundary.

| Restored stock SGLang decode graph | Native ms/step | Native decode tok/s | Matching native outputs |
|---|---:|---:|---:|
| B1 | 1.2870 | 776.98 | 508/508 |
| B4 | 1.6194 | 2470.09 | 2032/2032 |
| B16 | 2.1034 | 7606.72 | 8128/8128 |

Each request starts from a stock 128-token prefill snapshot and executes 127 consecutive native decode steps; each next input ID comes from the previous GPU output. These decode-only rates exclude prefill and image restore, and are not an exact paired OS comparison with the composed or HTTP baselines. B1 is near the supplied SGLang decode figure of 1.274 ms/step. BF16 parity is the gate; CPU/FP32 differences do not block it.

| Restored production prefill + sampling | Native ms/request | Matching outputs |
|---|---:|---:|
| B1 64/1 | 1.7409 | 4/4 |
| B1 512/1 | 4.5923 | 4/4 |
| B1 1024/1 | 8.0220 | 4/4 |

Prefill uses fixed captured inputs, standalone from decode, and includes sampling but excludes image restore/load. All four outputs at each length match the unmodified cold SGLang worker. This is not a coupled prefill/decode or TCP serving claim.

Accepted: restore opaque memory, setup and submissions at identical GPU VAs; copy driver-produced QMDs, parameters and dependencies unchanged. B16 exports actual integer input/attention-metadata byte patches (4.13 MiB for 127 steps); native token IDs still come from its own outputs. GPU progress counters are initialized once per program and retain GPU ownership during CPU page replay. KV retains production page size 1 and separate token-major K/V.

Accepted prefill extension: the same tool captures the original generation-worker call, including sampling, as a CUDA Graph at 64, 512 and 1024 tokens; no new kernel or handwritten prefill plan. The composed fallback and serve-owned launch path are unchanged. Next owner: serve integrates these images into its serving path; no further kernels-lane experiment is queued.

Build on the user's machine: `python3 serve/kernels/image.py build CONFIG`, then `restore IMAGE`. The thin adapter names engine tensors; `compile_input` captures existing worker code and checks it against the unmodified warmup. Closed cuBLAS code and all image binaries remain workspace-only.

Artifacts under `/workspaces/kernels/`: stock `{20261103T064604Z,20261103T064939Z,20261103T065250Z}-measure-graph`; accepted native decode `{20261103T120025Z,20261103T124840Z,20261103T152419Z}-native-state`. Prefill source/replay: 64: `20261103T154915Z-image` / `20261103T160746Z-native-state`; 512: `20261103T161012Z-image` / `20261103T162440Z-native-state`; 1024: `20261103T162635Z-image` / `20261103T164139Z-native-state`.

Reuse milestone: mega's accepted tuned SGLang, BF16, 128/128, no TCP. The same capture/restore tool copies its production programs unchanged.

| Tuned image | Native decode ms/step | Native decode tok/s | Matching native outputs |
|---|---:|---:|---:|
| B4 | 1.3292 | 3009.22 | 2032/2032 |
| B16 | 1.5163 | 10551.75 | 8128/8128 |
| B32 | 1.8567 | 17235.33 | 16256/16256 |
| B64 | 2.3642 | 27070.57 | 32512/32512 |

One warmup and three warm repeats, 127 native feedback steps per request from a stock-prefill snapshot. B4 improves 21.8% over the stock SGLang image's 2470.09 tok/s at the same boundary; mega's 2808 Linux HTTP rate includes a different boundary. Required tool change: retain configured engine environment and chain its existing `sitecustomize` before capture instrumentation, instead of replacing the engine's startup hook. No kernel, QMD or parameter change. Source/native: `/workspaces/kernels/20261103T165105Z-image`, `/workspaces/kernels/20261103T171617Z-native-state`.

Accepted B16 reuse: 38.7% over the stock native SGLang image at the same decode-only boundary. `modelos image build` packages the captured programs; `modelos image run` passes four consecutive native requests. Image: `/workspaces/kernels/modelos-mega-b16`; source/native: `20261103T172315Z-image` / `20261103T174233Z-native-state`.

One-command build, on the stock-side workspace with the installed engine venv/model, NVIDIA driver/SDK and accepted L1 kernel build cache: put `serve/kernels` on `PATH`, then `modelos image build --engine sglang --model MODEL --batch 16 --config CONFIG --output IMAGE`. `CONFIG` contains the engine's `command.json` and `requests.json`, including its existing startup environment; mega's optional dependencies are in `serve/engine/README.md`. Omit `--config` for the stock preset. The vLLM preset is present but its GPU reuse gate is pending. Each GPU guest is internally protected by `/workspaces/gpu.lock`.

Serve consumption: `modelos image run IMAGE` boots the standalone native consumer. The image contains paired `memory.bin`, `state-data.h`, `state.json`, named tensor slots and `bzImage`. Keep the original GPU VAs and GPU counter ownership when consuming the copied setup/submission stream; fill the named input slots and feed back GPU outputs. TCP and Rust objects remain serve-owned. Proprietary image/code bytes stay on the user's machine. Generic tool extensions add configured tensor paths and int32/int64 input/output contracts; no per-kernel adapter was added.

Accepted B32 reuse: configuration-only batch/graph-bucket extension, through the same build/run commands; 127 native feedback steps per request, one warmup plus three warm repeats. Image: `/workspaces/kernels/modelos-mega-b32`; source/native: `20261103T174259Z-image` / `20261103T175757Z-native-state`. The 14070 tok/s stock SGLang Linux HTTP reference has a different execution boundary.

Accepted B64 reuse: configuration-only batch/graph-bucket extension; the same tool passes all four native requests. Image: `/workspaces/kernels/modelos-mega-b64`; source/native: `20261103T175914Z-image` / `20261103T181714Z-native-state`. The 21289 tok/s stock SGLang Linux HTTP reference has a different execution boundary. B4/B16/B32/B64 reuse is complete; vLLM remains the next gate.
