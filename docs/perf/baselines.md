# Baseline matrix

Machine/date for every table below: **g485, RTX 5090 VFIO, 2026-11-01 UTC**.
Ordinary Linux controls use Debian stock kernel `6.12.113+deb13-amd64`, NVIDIA
`615.78.08`, four vCPUs and 24 GiB guest RAM. Qwen3-0.6B has BF16 checkpoint
weights. Eager/server precision and kernels differ from the FP32-activation L1
functional arithmetic; the distinction is material to both speed and tokens.

## Engines and measurement boundaries

| Engine | Version / exact invocation | Tuning and boundary |
| --- | --- | --- |
| vLLM V1 | 0.32.0; `serve/perf/run.sh vllm`; each run retains `server-command.json` | BF16, TP1, default compile + CUDA graphs, chunked prefill, prefix caching; 128 maximum running sequences, 2048 context, memory utilization 0.85, token-budget sweep. Full local streaming HTTP, scheduler and client receipt. |
| SGLang | 0.5.23; `serve/perf/run.sh sglang` | BF16, default graph/attention selection and radix cache; 128 maximum running requests, 2048 context, static memory fraction 0.85; chunked-prefill sweep. Same HTTP client and workload as vLLM. |
| TensorRT-LLM | 1.2.1 PyTorch backend; `serve/perf/run.sh trtllm` | TP1, checkpoint BF16 via automatic dtype, maximum batch 128, 2048 context, chunked prefill; native autotuning and CUDA graph capture retained, token-budget sweep. Streaming HTTP with `detokenize=false` returns IDs, excluding text detokenization. |
| Linux optimized Qwen megakernel | AlpinDale `5030e154d39ecd054df03eb4dd9c8aa8185414d1`; `serve/perf/run.sh megakernel` | Upstream SM120 defaults, B1 only; streaming `Decoder.step`, direct greedy ID receipt, no HTTP or scheduler. Adapter uses checkpoint RoPE theta instead of upstream's hardcoded 10000. Correctness is separately recorded. |
| PyTorch eager, reference only | Torch 2.13.0+cu130, Transformers 5.19.0; `serve/perf/run.sh eager` | BF16, eager attention, no compile or graph, greedy GPU argmax plus copied output IDs. Warm direct inference including prefill, excluding tokenization/loading; no HTTP. |
| L1 arithmetic timing control | Instrumented generated SM120 cubin; `serve/perf/run.sh l1` | Same one-CTA/32-thread arithmetic as L1, FP32 activations/KV; CUDA setup in an ordinary Linux guest. This is not a fresh kernel-only replay acceptance or a mature optimized backend. |

vLLM's own [optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization/)
recommends retaining graphs and tuning batched-token budget for latency versus
throughput. SGLang's own [tuning guide](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning)
describes graph capture, batch size and memory tuning. The harness preserves
these engines' optimizations instead of forcing eager execution. All measured
configurations, not just the fastest selected cell, remain available.

## SM120 backend eligibility

Mirage MPK branch `mpk` was checked at
[`2edbcf4035d61b66fc16a1d36ffab41c4c401549`](https://github.com/mirage-project/mirage/blob/2edbcf4035d61b66fc16a1d36ffab41c4c401549/python/mirage/mpk/persistent_kernel.py).
Its `linear_layer` and residual-linear dispatch select SM100 for capability
100 through 119, Hopper for 90 through 99, and Ampere for 80 through 89;
capability 120 reaches `Unsupported compute capability`. This is a source
eligibility failure, not a measured runtime failure or a reason to run SM100
instructions on this GPU. No Mirage performance number is entered here.

The selected Linux microbenchmark candidate explicitly targets SM120 in its
[upstream build file](https://github.com/AlpinDale/qwen_megakernel/blob/5030e154d39ecd054df03eb4dd9c8aa8185414d1/qwen_megakernel/build.py).
It is a specialized research implementation, not proof that a mature generic
megakernel serving backend supports 5090. Its decode path launches a persistent
transformer kernel and a separate fused head; its no-sync generator still queues
multiple kernels per token. Neither is a single launch for the entire service
lifetime. General batching, cancellation, paged KV and LoRA are absent.

NVIDIA's [supported hardware list](https://nvidia.github.io/TensorRT-LLM/supported-hardware.html)
names datacenter Blackwell and DGX Spark; RTX 5090 eligibility must be tested
with the particular backend and kernels. A Qwen architecture entry in a model
support matrix alone does not qualify an SM120 run.
The actual run [203224](results/20261101T203224Z-trtllm/manifest.json) then
completed all requested shapes on the 5090, with autotuning and CUDA graph
capture for 34 batch sizes in its server log. Thus **this TRT-LLM 1.2.1 BF16
PyTorch configuration does execute on SM120**. Earlier MPI/library/JIT-header
startup failures are environment diagnostics, superseded by that run, not
evidence that the GPU is unsupported.

[AutoMegaKernel](https://github.com/RightNow-AI/AutoMegaKernel) was also checked:
its current advertised importer covers the Llama family on CUDA through SM120.
That does not qualify the Qwen3 architecture, QK normalization or this pinned
checkpoint. It is a candidate for the optional Llama follow-up, not a measured
Qwen baseline. This lane has not found a mature, numerically qualified generic
SM120 megakernel serving engine for the requested model.

SGLang's experimental [NVIDIA megakernel plugin](https://github.com/sgl-project/sgl-nvidia-mega)
was checked as well. Its published model/hardware table covers large DeepSeek,
Qwen3.5 and Kimi variants on multi-GPU SM103 configurations, not Qwen3-0.6B on
a single SM120 card. The existence of `--enable-nvidia-megakernel` therefore
does not qualify this baseline and is not silently enabled.

The SM120-specialized Qwen candidate did execute: the corrected full run is
[`20261101T193737Z-megakernel`](results/20261101T193737Z-megakernel/correctness.json).
All five 64-token streams differ from independent HF **BF16** streams, not
only from the FP32 golden sequence (16/320 token positions agree with HF BF16).
Its ~930 decode token/s at 128/128 is retained as a diagnostic, **excluded from
eligible baseline wins**. Adapter changes were checkpoint RoPE theta and C++20
for current Torch headers; the upstream CUDA arithmetic was not modified.
Its direct timings complete, but the separate earlier Kineto attempt deadlocked;
profiling is explicitly unqualified for this candidate.

## Tuned serving results

All tables in this section: **g485 RTX 5090 VFIO, 2026-11-01 UTC**, pinned
Qwen3-0.6B, BF16, TP1, four vCPUs / 24 GiB, driver 615.78.08. vLLM 0.32.0
uses Torch 2.13.0+cu130; SGLang 0.5.23 uses Torch 2.14.1+cu130 and Triton 3.8.0;
both use Transformers 5.19.0. TRT-LLM 1.2.1 uses Torch 2.9.1+cu130,
Transformers 4.57.3 and FlashInfer 0.6.4. Their own dependency sets are retained. Results
describe these exact versioned configurations, not an engine-independent
ranking or a converged search of every tuning parameter.

The [full matrix](results/matrix.md) contains all input/output shapes,
latencies, SLO bounds, NVML activity, CPU/output token and board tokens/J,
including failed/partial attempts. [summary.json](results/summary.json) is the
machine-readable index. Every run links its complete command, environment,
requirements, scripts/image hashes and post-exit PCI check. Exact GPU activity
unions were measured in separate B1 profiles; per-cell NVML activity is a
coarse measurement, and exact per-cell GPU busy fraction remains unknown.

The budget sweep at 128 input / 128 output illustrates why one default is not
the whole baseline. Values are output token/s, median of three fixed-batch
repeats; these are throughput, **not automatically SLO goodput**.

| Engine / attention | Token budget | B1 | B4 | B16 | B64 | Run |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| vLLM / default | 2048 | 635.43 | 2065.07 | 6260.60 | 20618.88 | [192119](results/20261101T192119Z-vllm/manifest.json) |
| vLLM / default | 8192 | 647.53 | 2095.04 | 6334.29 | 20974.29 | [193025](results/20261101T193025Z-vllm/manifest.json) |
| vLLM / default | 16384 | 629.94 | 2072.15 | 6221.33 | 20573.80 | [195307](results/20261101T195307Z-vllm/manifest.json) |
| SGLang / auto | 2048 | 714.72 | 2205.00 | 6767.59 | 6953.39 | [193353](results/20261101T193353Z-sglang/manifest.json) |
| SGLang / auto | 8192 | 713.90 | 2211.70 | 6776.22 | 7459.32 | [192431](results/20261101T192431Z-sglang/manifest.json) |
| SGLang / auto | 16384 | 715.42 | 2215.59 | 6771.37 | 7426.32 | [194959](results/20261101T194959Z-sglang/manifest.json) |
| SGLang / XQA, page 64 | 8192 | 711.66 | 2232.47 | 6899.42 | 7020.69 | [193826](results/20261101T193826Z-sglang/manifest.json) |
| SGLang / Triton | 8192 | **757.31** | **2339.17** | **6965.25** | 6205.46 | [194608](results/20261101T194608Z-sglang/manifest.json) |
| TRT-LLM / PyTorch | 8192 | 634.16 | 1993.87 | 6043.98 | 20256.51 | [203224](results/20261101T203224Z-trtllm/manifest.json) |
| TRT-LLM / PyTorch | 2048 | 633.86 | 1993.21 | 5982.00 | 19640.14 | [203503](results/20261101T203503Z-trtllm/manifest.json) |
| TRT-LLM / PyTorch | 16384 | 630.49 | 1998.75 | 6038.92 | 20085.32 | [203728](results/20261101T203728Z-trtllm/manifest.json) |

On this shape the selected SGLang/Triton B1/B4/B16 points beat the corresponding
vLLM-8192 throughput by 16.95%, 11.65% and 9.96%. vLLM-8192 is the strongest
observed B64 point. Its lead over SGLang is configuration/workload dependent;
the measurements do not isolate a causal reason for the B64 difference.
TRT's three budgets all completed without request errors; 8192 is its best
observed B1/B16/B64 choice on this shape, while 16384 is marginally faster at
B4. The detokenization boundary differs as documented above, so these are
configured service results rather than an isolated GPU-kernel comparison.

For the two useful reference configurations at 128/128, SLO is first token
<=1 s and **every** token interval <=50 ms, full output required. TTFT includes
arrival, local HTTP, scheduling, prefill and client receipt. Quantiles below
are medians of per-repeat quantiles, not a pooled P99. ITL quantiles use only
requests whose events expose exactly one token each; bundled-token requests
have unknown true ITL. CPU is guest server-tree CPU, excluding the client;
energy is GPU board only.

| Engine / batch | Output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s | CPU ms/output token | Output tokens/board J |
| --- | ---: | --- | --- | --- | ---: | ---: |
| SGLang Triton / 1 | 757.31 | 7.226 / 10.584 | 1.275 / 1.638 | 757.31 | 1.614 | 2.608 |
| SGLang Triton / 4 | 2339.17 | 13.276 / 14.334 | 1.617 / 2.261 | 2339.17 | 0.547 | 9.434 |
| SGLang Triton / 16 | 6965.25 | 27.470 / 31.863 | 2.093 / 3.778 | 6965.25 | 0.205 | 27.910 |
| SGLang Triton / 64 | 6205.46 | 80.671 / 86.409 | 9.674 / 11.851 | 5963.06 | 0.220 | 43.031 |
| vLLM 8192 / 1 | 647.53 | 6.702 / 8.489 | 1.503 / 1.888 | unknown [628.02, 647.53] | 1.057 | 2.530 |
| vLLM 8192 / 4 | 2095.04 | 14.615 / 23.274 | 1.801 / 2.232 | 2095.04 | 0.327 | 9.226 |
| vLLM 8192 / 16 | 6334.29 | 25.133 / 31.331 | 2.316 / 2.907 | 6334.29 | 0.112 | 27.594 |
| vLLM 8192 / 64 | 20974.29 | 57.639 / 73.703 | 2.502 / 4.788 | unknown [20974.29, 20974.29]* | 0.054 | 60.450 |
| TRT-LLM 8192 / 1 | 634.16 | 12.764 / 46.635 | 1.480 / 2.091 | 634.16 | 1.868 | 2.515 |
| TRT-LLM 8192 / 4 | 1993.87 | 37.029 / 50.755 | 1.811 / 3.112 | 1993.87 | 0.615 | 9.016 |
| TRT-LLM 8192 / 16 | 6043.98 | 47.333 / 51.565 | 2.398 / 4.495 | 6043.98 | 0.225 | 25.773 |
| TRT-LLM 8192 / 64 | 20256.51 | 68.078 / 84.162 | 2.467 / 10.120 | 20256.51 | 0.087 | 62.441 |

*A median of three lower/upper bounds can coincide even though one repeat's
point goodput is unknown. This is not exact observability in every repeat.
The raw repeat bounds remain available. Short board-energy samples carry
counter-resolution and boundary uncertainty; do not interpret small differences
in tokens/J as a statistically established advantage.

Finite open-loop tests send 128 requests at the offered rate, without a client
semaphore. They reuse a prompt set across load levels, allowing native warm
prefix hits at later levels. These are real load tests, not a maximum sustained
capacity result. The following selected runs retain the same machine/versions
above; values are one arrival train each, not three-repeat estimates.

| Engine / budget / attention | Offered requests/s | Output t/s | SLO goodput t/s | TTFT P99 ms | ITL P99 ms |
| --- | ---: | ---: | --- | ---: | ---: |
| vLLM / 8192 / default | 8 | 1018.14 | unknown [954.50, 1018.14] | 12.104 | 2.486 |
| vLLM / 8192 / default | 32 | 3887.88 | unknown [3644.89, 3887.88] | 13.708 | 4.695 |
| vLLM / 8192 / default | 128 | 12855.89 | 12855.89 | 20.258 | 5.627 |
| SGLang / 8192 / Triton | 8 | 1020.18 | 1020.18 | 11.288 | 2.353 |
| SGLang / 8192 / Triton | 32 | 3894.27 | 3894.27 | 20.138 | 10.396 |
| SGLang / 8192 / Triton | 128 | 7430.94 | 2670.49 | 960.084 | 52.169 |
| SGLang / 8192 / XQA | 32 | 2804.72 | 0.00 | 4327.379 | 12.018 |
| SGLang / 8192 / XQA | 128 | 7647.83 | 7647.83 | 601.932 | 27.298 |
| TRT-LLM / 8192 / PyTorch | 8 | 1017.72 | 1017.72 | 45.146 | 8.780 |
| TRT-LLM / 8192 / PyTorch | 32 | 3864.52 | 3864.52 | 49.702 | 11.843 |
| TRT-LLM / 8192 / PyTorch | 128 | 7387.49 | 7387.49 | 619.660 | 14.732 |

The nonmonotonic XQA result is retained literally; its cause is unisolated.
Warmup uses four B1 requests and does not guarantee every dynamically selected
shape is JIT-warm. Any compilation or scheduling stall within a measured
arrival train remains part of that result. Long, repeated steady-state tests
are required before selecting a capacity/SLO operating point.

The earlier vLLM 16384-budget attempt `194359` stopped during a periodic Python
debug traceback. Removing that diagnostic hook allowed `195307` to complete.
It is not counted as a demonstrated engine-capacity failure.

## Completed eager reference

Machine/date/version: **g485 RTX 5090 VFIO, 2026-11-01 UTC, Torch 2.13.0+cu130,
Transformers 5.19.0, BF16 eager**. Each number below is the median of three
measured iterations of a fixed batch, after warmup. These are
iteration ITL quantiles, not a pooled serving P99. TTFT is direct model-to-ID
delivery, after meter initialization. TTFT P99 is the maximum of just three
iteration observations, so it is not a well-resolved serving tail. GPU board energy
excludes the host and other components.

| Prompt/output | Batch | Output token/s | TTFT P50 / P99 ms | ITL P50 / P99 ms | CPU ms/output token | Output tokens/board J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32/32 | 1 | 97.68 | 11.66 / 11.92 | 10.204 / 11.233 | 10.637 | 0.991 |
| 32/32 | 4 | 380.34 | 11.71 / 11.98 | 10.446 / 10.942 | 2.748 | 2.925 |
| 32/32 | 16 | 1504.24 | 11.68 / 11.78 | 10.520 / 11.578 | 0.694 | 13.323 |
| 32/32 | 64 | 5683.02 | 18.93 / 18.96 | 10.965 / 11.902 | 0.184 | 32.114 |
| 128/128 | 1 | 96.74 | 12.14 / 12.88 | 10.266 / 11.562 | 10.707 | 0.900 |
| 128/128 | 4 | 380.81 | 11.78 / 11.80 | 10.423 / 11.611 | 2.749 | 3.327 |
| 128/128 | 16 | 1510.80 | 19.81 / 19.83 | 10.457 / 11.505 | 0.690 | 10.133 |
| 128/128 | 64 | 5605.03 | 74.34 / 74.51 | 10.794 / 12.256 | 0.189 | 16.498 |
| 512/128 | 1 | 97.06 | 11.46 / 11.79 | 10.218 / 11.444 | 10.737 | 0.821 |
| 512/128 | 4 | 379.04 | 24.81 / 24.89 | 10.434 / 11.722 | 2.757 | 2.570 |
| 512/128 | 16 | 1454.11 | 112.03 / 112.07 | 10.183 / 11.422 | 0.726 | 5.458 |
| 512/128 | 64 | 2312.03 | 514.17 / 514.28 | 23.862 / 26.314 | 0.467 | 5.619 |

All these direct eager iterations satisfy the harness's 1 s first-token / 50 ms
maximum ITL check, so its fixed-batch goodput equals throughput for this run.
This does not establish open-loop service capacity. The raw measured cells,
versions, commands and post-exit checks are in
[`20261101T192856Z-eager`](results/20261101T192856Z-eager/metrics.json).
This supersedes the first eager run's timing/energy presentation: the corrected
meter takes a final sample, and measured energy spans cover 99.87–101.44% of the
inference intervals. Very short intervals still carry NVML counter resolution
uncertainty; longer runs are needed for precise energy comparisons.

Llama-3.2-1B is optional and is not substituted for a missing Qwen measurement.
Its gated checkpoint/license and a different architecture would need a separate
qualified model cache, correctness reference and recorded suite.
