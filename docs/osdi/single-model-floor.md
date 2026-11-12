# Single-model floor: ModelOS against Strata, vLLM and SGLang

Operator quote 225: *"任何单模型都必须接近或者超过 strate / vllm / sglang 的水平, 我说我们目前测试的这几个 qwen 的模型."*

Each row gives ModelOS's best measured number for a model and scene beside the strongest baseline measured on **the same scene**, with the ratio and the results line both come from. Where a baseline was never run, the cell says so instead of borrowing a number from another scene.

`results/index.jsonl` numbers are cited as `index:<case>`. **Every ratio is ModelOS's advantage**: 1.00 means level with the baseline, above 1.00 means ModelOS is better. For a latency column that is baseline / ModelOS (lower is better); for a throughput or rate column it is ModelOS / baseline.

## Qwen3-0.6B (BF16, 32 GiB guest, GPU passthrough, timing disk on local NVMe)

| Scene | ModelOS | Strongest baseline | Ratio | Lines |
|---|---|---|---|---|
| 128/128 B1, complete latency (closed loop, n=5) | **179.35 ms** (`index:665`, native path, 11-08) | vLLM 0.32.0 **209.55 ms** (median of 5; `index:perfaudit-20261108-vllm-closed-128-128-B1`) | **1.17x** | ModelOS ahead by 30.2 ms |
| 128/128 B64, complete latency | **377.17 ms** (`index:669`) | vLLM **386.43 ms** (median of 5, `index:perfaudit-20261108-vllm-closed-128-128-B64`) | **1.02x** | parity (9.3 ms) |
| 128/128 open loop, highest rate inside the interactive SLO (TTFT <= 500 ms, TPOT <= 30 ms) | 128 req/s (`index:perfaudit-20261108-modelos-captured-slo-128-128`) | vLLM **160 req/s** (`index:perfaudit-20261108-vllm-slo-128-128`) | **0.80x** | **behind**: 32 req/s light. The plan's older "124 to 131 against 226 req/s" row is the same gap on a differently tuned vLLM |
| 128/128 native path, SLO | 96 req/s (`index:perfaudit-20261108-modelos-native-slo-128-128`) | (same vLLM row) | 0.60x | the captured path is the one that competes |
| mixed shapes, open loop SLO | 160 req/s (`index:perfaudit-20261108-modelos-captured-slo-mixed`) | vLLM **192 req/s** (`index:perfaudit-20261108-vllm-slo-mixed`) | **0.83x** | behind, closer than 128/128 (same ratio as the plan's "160 against 192") |
| 128/128 B1, time per token | 1.32 ms (`index:qwen3-0.6b-native-http-check`) | vLLM: not measured per token on this scene | - | ModelOS only |

Reading: Qwen3-0.6B is **at or above vLLM at batch 1 and parity at batch 64**, and **behind at high concurrency** (0.80x at 128/128). The plan's longer-standing "124 to 131 against 226" row is the same gap measured with a different server configuration (vLLM 226 req/s there against 160 here), so the ratio to quote is the one measured on the same day and the same flags: 0.80x, not 0.55x.

## Qwen3.8-Flash-Next (IQ3_S/IQ4_NL offload, ~50 GB of Experts)

| Scene | ModelOS | Strata 0.1.45.3 | Ratio |
|---|---|---|---|
| Distinct ShareGPT prompts, 1 client: first token | 544-701 ms, mean 594 ms (`index:flash-sharegpt-5-1client`) | **208-251 ms** (`index:fair-strata-sharegpt-5-1client`) | **0.36x** |
| Distinct ShareGPT prompts, 1 client: time per token | 7.4-8.9 ms (`index:flash-sharegpt-5-1client`) | derived from Strata's 139-171 tok/s: **5.8-7.2 ms** | **0.81x** |
| Distinct ShareGPT prompts, 4 clients: total throughput | 85.4 / 90.1 / 91.7 tok/s (`index:flash-sharegpt-c4-run-g162..g164`); **89.9 tok/s** on the current build (`index:flash-sharegpt-c4-g190`) | **139.0 / 139.8 / 140.4 tok/s** (`index:fair-strata-sharegpt-c4-run-r1..r3`) | **0.65x** |
| Distinct ShareGPT prompts, 4 clients: first tokens | 1.48 s for all four, together (`index:flash-sharegpt-c4-g190`) | 0.24 / 0.73 / 0.96 / 1.22 s, admitted one after another | ModelOS's first token is 6x Strata's first but 0.82x Strata's last: ModelOS starts all four together, Strata serialises |
| Result 1's two-model setting, per-request throughput | **46.9-64.3 tok/s**, first token 653-858 ms (`index:flash-policy-default-swap96-g187`, `-g189`) | Strata+vLLM on Linux: 27.8-38.7 tok/s, first token 1.19-1.27 s (`index:result1-linux-sharegpt-distinct-r4`) | **1.21-2.31x** | *two-model only*; Strata loses whole-resident mode there |

Reading: on its own, Flash is **behind Strata on every distinct-prompt scene** (0.36x first token, 0.65x throughput). The one scene where ModelOS's Flash leads Strata is result 1, where Strata and vLLM must share a 32 GiB guest and Strata loses whole-resident mode; that lead is a many-model result, not a single-model one, and is labelled so.

## Qwen3-8B (BF16)

| Scene | ModelOS | vLLM | SGLang |
|---|---|---|---|
| 128/128, first token | **19.6 ms** (`index:qwen3-8b-full-http-generality`, 3133a4e3) | **not measured** | **not measured** |
| 128/128, time per token | 13.75 ms (`index:qwen3-8b-full-http-generality`, 6e8d73fb) | **not measured** | **not measured** |
| 2048/128, first token | **245.5 ms**; 1885 ms complete | **not measured** | **not measured** |
| 16 concurrent 128/128, per-token median | 13.15 ms (`index:qwen3-8b-full-http-generality`, 6e8d73fb) | **not measured** | **not measured** |

**Qwen3-8B has no baseline at all.** The plan says so ("Qwen3-8B still needs its baselines"); until one vLLM config and one SGLang config are run on the same scenes, no ratio exists and the floor claim for this model is open. The measured ModelOS numbers are recorded above so the baselines can be run once, against them.

## Gaps, largest first (for the order's item 5)

1. **Flash against Strata**: first token 0.36x, 4-client throughput 0.65x on distinct prompts. Causes already measured in this lane: prompt orchestration (49 runs of ~8 ms with a routing readback per layer, against Strata's structure) and MTP drafts in slot windows (ModelOS ~1 token per window per slot at 4 clients, Strata 6.3-6.7 per window).
2. **Qwen3-8B baselines**: none, so no claim either way.
3. **Qwen3-0.6B at high concurrency**: 0.80x at 128/128, 0.83x on mixed shapes; parity at batch 1 and 64.

## Boundaries

- Every ModelOS and vLLM number above is a closed-loop or open-loop run in the frozen setup (`docs/osdi/plan.md` section 1): 32 GiB guest, GPU passthrough, timing disk on the local NVMe, shared host.
- The Qwen3-0.6B and vLLM rows are from 11-08, before the policy refactor and the prefill changes of 11-12; they are the last measured pair on identical flags. A re-run of both on the current build is a separate item.
- Strata rows are diagnostic baselines (Strata's own production HTTP server), not plan-eligible rows; they are labelled that way in their results lines.
- Ratios are computed from the numbers in the cited lines, not re-derived from raw data.