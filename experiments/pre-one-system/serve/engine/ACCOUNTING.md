# B16 decode accounting

Linux 4 vCPU / 24 GiB, driver 615.78.08, BF16 128/128: accepted **9210.60 tok/s**, per-request OpenAI HTTP including tokenization. Ledger target **14319** uses batched HTTP excluding tokenization. No OS gain is claimed.

| Kernel class | ms / decode | DRAM read GB |
|---|---:|---:|
| Body GEMMs | .7680 | .881210 |
| Attention | .3170 | .352395 |
| Head GEMM | .1885 | .311200 |
| Norm / RoPE | .1272 | .000164 |
| Activation | .0324 | .000008 |
| KV store | .0231 | .000021 |
| Other GPU | .0292 | .002894 |
| Graph gaps less overlap | .0368 | 0 |
| GPU active + graph gaps | **1.5223** | **1.547891** |
| HTTP equivalent | **1.7371** | — |

Normal CUPTI averages 127 decode steps, context 129–255. Separate NCU application replay counts context193 with preceding cache state preserved (`--cache-control none`); per-class node counts match. NCU durations are not used as normal latency. The **.2149 ms** boundary difference includes prefill, host work, outside-graph gaps and harness differences.

Body reads .88121 GB against .88080 GB of projection weights: essentially **one DRAM pass already**. Effective bandwidth: body **1147**, attention **1112**, head **1651 GB/s**. At measured streaming peak 1704.9 GB/s, total read-only floor is **.9079 ms**; the older 1.431 GB ledger point was a shorter context.

Keeping other kernels, gaps and boundary difference fixed: body alone at that bandwidth gives **1.486 ms / 10767 tok/s**; all GEMM/attention reads at peak give **1.370 ms / 11681**; also making head GEMM free gives **1.187 ms / 13477**. These conditional budgets do not prove a physical ceiling or global impossibility of 2x. Kernel fusion and boundary work can also change.

Exact head: existing Marlin group128 coarse index, BF16/FP32 error bounds, original-row cuSPARSE/Inductor verification, complete-head fallback. B16 top-k/gather component: **448/448 exact, .2624 vs .1988 ms**, **.2312 GB**, **21.06%** mean original-row union including **5/28** full fallbacks (3.90% on successful calls). These are real B1 states regrouped at B16, not batched HTTP requests. Per-tile component B1/B4/B16: **.1489/.1879/.2892 ms**, each 448/448 exact.

Whole B1 per-tile engine: **320/320 + 128/128 exact; HTTP median3 516.91 vs control 759.82 tok/s**. Sampled GPU active time 1.246→1.228 ms, internal gaps .043→.926 ms. The new GPU-to-CPU decision dependency is consistent with lost overlap; no isolated OS cost is claimed. **Rejected; default head unchanged. Non-greedy sampling and requested logits/logprobs require the complete head.**

Weight reuse: existing STANDALONE, BF16 target / same-model FP8 draft, top-k1. Windows5/4 (steps4/3): **6864/7168** each; window4 plus deterministic inference: **5968/7168**. Timed streams are 2048/2048, but short streams fail: no rate counts. **No new engine/prefill gain accepted; 2x remains unresolved.**

Reproduce timing/counters with `bash serve/engine/account.sh UNIQUE_NAME`, then `account_table.py`. Rejected opt-in controls: `certified-head`, `standalone-fp8`; `ENGINE_SPEC_TOKENS=4/5`, optional `ENGINE_SPEC_DETERMINISTIC=1`. They require a stock token oracle. Raw files stay under `/workspaces/engine/`.