# B64 accounting and final tuning round

Qwen3-0.6B BF16; SGLang0.5.23/Torch2.14.1+cu130, RTX5090/170SM,
Linux6.12.113/615.78.08, 4vCPU/24GiB; context8192, memory .85, max requests128.

| Kernel class | ms/decode | DRAM read GB |
|---|---:|---:|
| Body GEMMs | 0.8417 | 0.881200 |
| Attention | 0.9691 | 1.409583 |
| Head | 0.1934 | 0.311228 |
| Norm/RoPE | 0.1764 | 0.000177 |
| GEMM reduction | 0.0695 | 0.000050 |
| Activation | 0.0342 | 0.000011 |
| KV store | 0.0246 | 0.000025 |
| Other GPU | 0.0407 | 0.010356 |
| Graph gaps less overlap | 0.0081 | 0 |
| GPU + graph gaps | **2.3576** | **2.612631** |
| HTTP equivalent, stock21289 | **3.0063** | - |

Normal CUPTI averages127 decode steps, context129..255, unshared physical KV;
separate NCU application replay at context193, cache-control none. All396 graph
node names/counts match stock HTTP;12 outside nodes also match the counter pass.
Do not combine unshared-KV bytes with a repeated-prompt HTTP trace's shared-prefix
attention latency. NCU durations are not normal latency; writes are excluded.

Body reads .88121GB for .88080GB of weights: one pass. Attention is the largest
class: .969ms/1.410GB. At measured1704.9GB/s the read-only floor is **1.5324ms**,
versus **1.5031ms** needed for42578tok/s. Keeping other costs fixed while body,
attention and head reads reach that bandwidth gives **2.5283ms/25314tok/s**.
The .6486ms HTTP boundary difference includes prefill, occupancy, host work and
harness/layout differences; none is credited to the OS. These are conditional
budgets at the measured bandwidth and read volume, not a universal hardware ceiling.

Existing Inductor ATEN/TRITON exhaustive search, FP32 accumulation, TF32 off,
persistent TMA off: M32 gate **11840/14336**, rejected before timing. Existing
QK/RoPE fusion at M32 is14336/14336 exact but **14152 vs stock14461tok/s**.
Matched cold-prefix M64 control: **21228tok/s**. Exhaustive search matches
27456/28672: rejected before timing. Extended QK is28672/28672 exact,
**21240tok/s** (+0.06%, no meaningful gain); disabling overlap is28672/28672
exact, **17130tok/s**: slower. No new tuning promoted. Earlier single-M64
mismatches against a combined M32->M64 warm-prefix oracle are withdrawn;
the corrected comparisons use identical cold-cache lifecycles.
Accepted low-batch kernels remain the capture-restore image's serving configuration;
new Linux token-qualified rates alone cannot qualify a change for that image.

Reproduce counters/timing: `bash serve/engine/account.sh UNIQUE_NAME 64 stock`;
`account_table.py --batch 64` joins them. `triton-high-exhaustive` and
`ENGINE_QK_BATCHES=32,64` are experiment controls, not serving defaults.

The remeasured vLLM0.32.0/Torch2.13 BF16 control captures FULL graphs at
1/4/16/32/64/128: **20142tok/s** (one warm, median3). Its own repeated gate
matches26366/28672; informational only, not admitted to the exact-token table.
The external27267 line is retained. No new capture or OS speedup is claimed.
Final matched-boundary choices and the operator conclusion are in [README](README.md).
