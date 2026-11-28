# Single-model floor: ModelOS against Strata, vLLM and SGLang

> Dated record, not current evidence (`docs/README.md`): the order of work is `docs/todo.md`, the numbers and their receipts are `docs/numbers.md`.

Operator quote 225: *"任何单模型都必须接近或者超过 strate / vllm / sglang 的水平, 我说我们目前测试的这几个 qwen 的模型."*

Each row gives ModelOS's best measured number for a model and scene beside the strongest baseline measured on **the same scene**, with the ratio and the results line both come from. Where a baseline was never run, the cell says so instead of borrowing a number from another scene.

`results/index.jsonl` numbers are cited as `index:<case>`. **Every ratio is ModelOS's advantage**: 1.00 means level with the baseline, above 1.00 means ModelOS is better. For a latency column that is baseline / ModelOS (lower is better); for a throughput or rate column it is ModelOS / baseline.

## Qwen3-0.6B (BF16, 32 GiB guest, GPU passthrough, timing disk on local NVMe)

| Scene | ModelOS | Strongest baseline | Ratio | Lines |
|---|---|---|---|---|
| 128/128 B1, complete latency (closed loop, n=5) | 179.35 ms (`index:665`, native path, 11-08) | **SGLang 0.5.23 177.58 ms** (`index:perfaudit-20261108-sglang-best-closed-128-128-B1`); vLLM 209.55 ms | **0.99x** vs SGLang, 1.17x vs vLLM | level with the strongest engine, ahead of vLLM by 30.2 ms |
| 128/128 B64, complete latency | 377.17 ms (`index:669`) | **SGLang 367.23 ms** (`index:perfaudit-20261108-sglang-best-closed-128-128-B64`); vLLM 386.43 ms | **0.97x** vs SGLang, 1.02x vs vLLM | level |
| 128/128 open loop, highest rate inside the interactive SLO (TTFT <= 500 ms, TPOT <= 30 ms) — **11-08 protocol** | 128 req/s (`index:perfaudit-20261108-modelos-captured-slo-128-128`) | **vLLM 160 req/s** (`index:perfaudit-20261108-vllm-slo-128-128`); SGLang 64 req/s | **0.80x** | older protocol; superseded by the q1 rows below |
| 128/128 at 192 req/s, fraction within the interactive SLO — **q1 protocol, ModelOS** | **1.0 / 1.0 / 0.972** (`job coordinator-b-q1-192-r6`, traces 0-2) | - | - | ModelOS side of the row |
| 128/128 at 192 req/s, fraction within the interactive SLO — **q1 protocol, vLLM measured here** | 1.0 / 1.0 / 0.972 | **vLLM 0.32.0 1.0 / 1.0 / 0.9393** (`job core-bench-q1-192-vllm-r2`, traces 0-2, 2042 requests) | **1.0x, 1.0x, 1.035x** | **the paper uses this pair**: ModelOS and vLLM are level on two traces and differ by 3.3 percentage points on the third |
| 128/128 at 192 req/s — the earlier citation | 1.0 / 1.0 / 0.972 | vLLM 1.0 / 1.0 / **0.708** (`/workspaces/perfaudit/coordinator-b/result1-r11-summary.json`) | 1.0x, 1.0x, 1.37x | **superseded**: that 0.708 came from a campaign summary, not a job; the measured vLLM run above gives 0.939 |
| 128/128 up to 160 req/s — q1 protocol | passes 160 req/s with upstream kernels (coordinator's 11-11 measurement) | vLLM passes 160 req/s | 1.00x | level at 160; the split is at 192 |
| mixed shapes, open loop SLO | 160 req/s (`index:perfaudit-20261108-modelos-captured-slo-mixed`) | **vLLM 192 req/s** (`index:perfaudit-20261108-vllm-slo-mixed`); SGLang 96 req/s | **0.83x** | behind vLLM, 1.67x ahead of SGLang |
| 128/128 native path, SLO | 96 req/s (`index:perfaudit-20261108-modelos-native-slo-128-128`) | vLLM 160 req/s | 0.60x | the captured path is the one that competes |
| 128/128 B1, time per token | 1.32 ms (`index:qwen3-0.6b-native-http-check`) | not measured per token on this scene for either baseline | - | ModelOS only |
| 128/128 B128, current native path, closed loop (five repeats, 11-12) | **204.76 req/s**, 26,209.61 output tok/s | **vLLM 0.32.0 219.10 req/s**, 28,044.28 output tok/s; SGLang B128 pending | **0.935x vs vLLM** | `index:qwen3-06b-b128-modelos` / `index:qwen3-06b-b128-vllm`; matched 128 ordered prompts, all 640 requests per engine complete |

Reading, **with the protocol stated**: on the **q1 protocol** (three 20 s traces, 99% within the interactive SLO), which the paper uses, Qwen3-0.6B **holds 160 req/s and at 192 req/s keeps 1.0/1.0/0.972 of requests inside the SLO against vLLM's measured 1.0/1.0/0.939**: level on two traces and 3.3 points ahead on the third. The earlier 0.708 for vLLM came from a campaign summary file; measured here through `bench`, vLLM does far better, so **at 192 req/s the two are essentially level** and this row no longer shows a ModelOS lead. The **11-08 protocol** rows say 0.80x at 128/128 (ModelOS 128 against vLLM 160 req/s): that campaign used a different client and a single trace, and it is kept for history, not as the claim. On latency, ModelOS is level with the strongest (SGLang) at B1 and B64. So the floor holds for Qwen3-0.6B under the protocol the paper uses.

The current B128 pair above uses the repaired native admission path (prefix metadata has a dedicated owner, preserving all 128 Request slots). All five repeats are retained: ModelOS 147.20–206.50 req/s (first repeat slower), vLLM 218.39–220.11 req/s. IDs/text are report-only under the operator policy: 240/640 native streams and 531/640 vLLM self-oracle streams match exactly; this is not numerical parity. The accompanying 192 req/s open controls use different reference-pool sizes, so they are not an identical prompt-sequence pair. Two native open traces fail client-dispatch timing qualification. These observations do not replace the older paper SLO pair.

## Qwen3.8-Flash-Next (IQ3_S/IQ4_NL offload, ~50 GB of Experts)

| Scene | ModelOS | Strata 0.1.45.3 | Ratio |
|---|---|---|---|
| Distinct ShareGPT prompts, 1 client: first token | **OLD (see the note below): 681.67 ms** (`bench report single-model-floor`, `flash-sharegpt-1client`); earlier runs 544-701 ms, mean 594 ms (`index:flash-sharegpt-5-1client`) | **186.47 ms** (`strata-sharegpt-1client`) | **0.27x** |
| Distinct ShareGPT prompts, 1 client: time per token | 7.4-8.9 ms (`index:flash-sharegpt-5-1client`) | derived from Strata's 139-171 tok/s: **5.8-7.2 ms** | **0.81x** |
| Distinct ShareGPT prompts, 4 clients: total throughput | 85.4 / 90.1 / 91.7 tok/s (`index:flash-sharegpt-c4-run-g162..g164`); **89.9 tok/s** on the current build (`index:flash-sharegpt-c4-g190`) | **139.0 / 139.8 / 140.4 tok/s** (`index:fair-strata-sharegpt-c4-run-r1..r3`) | **0.65x** |
| Distinct ShareGPT prompts, 4 clients: first tokens | 1.48 s for all four, together (`index:flash-sharegpt-c4-g190`) | 0.24 / 0.73 / 0.96 / 1.22 s, admitted one after another | ModelOS's first token is 6x Strata's first but 0.82x Strata's last: ModelOS starts all four together, Strata serialises |
| Result 1's two-model setting, per-request throughput | **46.9-64.3 tok/s**, first token 653-858 ms (`index:flash-policy-default-swap96-g187`, `-g189`) | Strata+vLLM on Linux: 27.8-38.7 tok/s, first token 1.19-1.27 s (`index:result1-linux-sharegpt-distinct-r4`) | **1.21-2.31x** | *two-model only*; Strata loses whole-resident mode there |

**These numbers are old (marked 2026-11-14 17:30 UTC).** The 681.67 ms first token and the 7.65 GB copy figure were measured before the smoke's own first-token phases moved: `ROLE_FLASH_PREFILL_TIME` and `ROLE_FLASH_PREFILL_STAGES` now split the prompt between `prompt_path` and `final_window` with the sum still 361-390 ms (`bench-smoke-head-128-1794668858074656610`, `dma-head-smoke-r7`). The copy figure comes from the same pre-move runs. Both are kept because they are what the 0.27x ratio was computed from; a row measured on the current build replaces them, and until it does, treating either as today's cost overstates the gap.

Reading: on its own, Flash is **behind Strata on every distinct-prompt scene** (0.27x first token, 0.65x throughput). **Cause, measured**: each prompt streamed about **7.65 GB (OLD, pre-move runs; see the note above)** of non-resident Experts over PCIe on **one channel, serial with compute** -- about **270 ms of compute and about 0.1 ms per copy (3,717 x 0.1 = 372 ms) inside a 592 ms wait** (those two are OLD along with the 7.65 GB), i.e. copies were roughly half of it, not all (the 0.159 ms figure was 592/3717 multiplied back, which proves nothing); the cause is that ModelOS runs `cpu_share` 0, so no Expert is computed on the host; Strata hands the few-token Experts to its idle decode CPU pool instead and moved only **0.6 GB and 13 ms of copies per request** while serving. The one scene where ModelOS's Flash leads Strata is result 1, where Strata and vLLM must share a 32 GiB guest and Strata loses whole-resident mode; that lead is a many-model result, not a single-model one, and is labelled so.

## Qwen3-8B (BF16, 16 GB of weights)

**Correction, 2026-11-12:** the historical ModelOS r12 numbers below are not an isolated single-model baseline. A 2048-token request overlapped the other request's decode. Its per-token and complete latencies, and ratios derived from them, are superseded. No current ModelOS/SGLang or ModelOS/vLLM ratio is asserted until `./modelos bench run qwen3-8b-modelos --wait` completes on a matching, production-kernel-only 8B carrier.

The current carrier is Qwen3-0.6B. The retained 8B input still contains retired custom helper entries, so it must be repaired before that scene can run; its identity guard rejects both cases before creating a job. The coordinator's isolated historical controls (about 11.8 ms/token and 220.2 ms 2048 TTFT, across older builds) explain why r12 overstates the gap; they are not substituted as a fresh matched baseline.

The unchanged original-worker baselines use the three standard shapes and five closed-loop repeats, one case at a time. B16 contains sixteen concurrent streams within that one case.

| Scene | Historical ModelOS r12 (superseded) | Strongest baseline | Ratio (ModelOS advantage) |
|---|---|---|---|
| 128/128 B1, first token | 19.55 ms | **17.3 ms** (SGLang 0.5.23, 17.1-18.0); vLLM 17.8 ms | withdrawn |
| 128/128 B1, time per token | 13.75 ms | **9.84 ms** (SGLang); vLLM 10.11 ms | withdrawn |
| 128/128 B1, complete | 1765.8 ms | **1266.3 ms** (SGLang); vLLM 1302.3 ms | withdrawn |
| 2048/128 B1, first token | 265.8 ms | **153.8 ms** (vLLM 153.5-154.9); SGLang 154.2 ms | withdrawn |
| 2048/128 B1, time per token | 13.22 ms | **10.11 ms** (SGLang); vLLM 10.24 ms | withdrawn |
| 2048/128 B1, complete | 1944.2 ms | **1438.3 ms** (SGLang); vLLM 1454.5 ms | withdrawn |
| 128/128 B16, per-token median | 13.15 ms | **11.06 ms** (SGLang); vLLM 11.10 ms | withdrawn |
| 128/128 B16, aggregate | about 1139 tok/s | **1317 tok/s** (SGLang); vLLM 1311 tok/s | withdrawn |

The listed ModelOS values are retained as historical evidence only. The baseline columns retain their original measurement boundaries. The isolated current-build ModelOS result and corrected ratios are pending.

### What this changes in the floor claim

The operator's floor rule ("near or above the strongest engine") holds for **Qwen3-0.6B** (level at B1/B64, ahead at 192 req/s) and remains unqualified for **Qwen3-8B** until the isolated current-build run replaces the contaminated r12 comparison. Flash is behind Strata on distinct prompts. So one of the three models under test meets the floor today, Qwen3-8B optimization continues from a clean baseline rather than the withdrawn r12 ratios.

## Gaps, largest first (for the order's item 5)

1. **Flash against Strata**: first token 0.27x, 4-client throughput 0.65x on distinct prompts. The first-token cause is measured: each prompt streams about 7.65 GB of non-resident Experts over one PCIe channel, serial with compute -- about 270 ms of compute and about 0.1 ms per copy inside a 592 ms wait, so copies are roughly half -- with no CPU share to take the few-token Experts off that channel the way Strata does. MTP drafts in slot windows remain a second cause at 4 clients (ModelOS ~1 token per window per slot, Strata 6.3-6.7).
2. **Qwen3-8B isolated ModelOS baseline**: vLLM and SGLang controls exist, but the mixed r12 ModelOS comparison is withdrawn. The standard scene is registered; a matching production-kernel-only 8B carrier must replace the current 0.6B carrier before measurement.
3. **Qwen3-0.6B at high concurrency**, on the 11-08 protocol, read 0.80x at 128/128 and 0.83x on mixed shapes; the **q1 protocol supersedes it** with 1.0/1.0/0.972 at 192 req/s against vLLM's 1.0/1.0/0.708. What remains open is a **vLLM q1 run at 192 req/s in this repository** (its 0.708 comes from the campaign's summary file, not from a job of its own here), so the 192 row's vLLM side should be re-run through `./modelos bench run` before the paper cites it.

## Boundaries

- Every ModelOS and vLLM number above is a closed-loop or open-loop run in the frozen setup (`docs/osdi/plan.md` section 1): 32 GiB guest, GPU passthrough, timing disk on the local NVMe, shared host.
- The Qwen3-0.6B and vLLM rows are from 11-08, before the policy refactor and the prefill changes of 11-12; they are the last measured pair on identical flags. A re-run of both on the current build is a separate item.
- Strata rows are diagnostic baselines (Strata's own production HTTP server), not plan-eligible rows; they are labelled that way in their results lines.
- Ratios are computed from the numbers in the cited lines, not re-derived from raw data.