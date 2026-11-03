# Production-engine optimization

Qwen3-0.6B BF16; SGLang 0.5.23, Torch 2.14.1+cu130, CUDA Graph.
RTX 5090, all 170 SMs; Linux 6.12.113, driver 615.78.08; 4 vCPU / 24 GiB.
OpenAI per-request HTTP includes tokenization: 32 requests, one warm repeat,
then median of three; prefix cache flushed after upstream warmup.
Ledger uses native batched HTTP/SSE without tokenization.
Primary B1/B4/B16 targets: 1515 / 4787 / 14319. Cells: matched stock -> patch.

| Shape / metric | B1 | B4 | B16 |
|---|---:|---:|---:|
| 128/128 output tok/s | 756 -> 760 | 2339 -> 2808 | 6943 -> 9211 |
| 64/1 requests/s | 166 -> 166 | 348 -> 306 | 594 -> 617 |
| 512/1 prompt tok/s | 58179 -> 60419 | 109617 -> 116301 | 136152 -> 141941 |
| 1024/1 prompt tok/s | 77316 -> 82111 | 123466 -> 126195 | 148078 -> 150526 |
| 4096/1 prompt tok/s | 83085 -> 83977 | 106122 -> 106768 | 108041 -> 109246 |

9408/9408 tokens exactly match stock SGLang BF16: five short streams plus 128/128,
at each batch size. CPU/FP32 milestone: timed 2688/2688; short 3123/6720
(the stock BF16 short streams also differ). B1's primary difference is under 1%.
Against ledger's strongest B16 7159.6 this is 1.286x; 2x remains unmet.
64/1 remains below the strongest eligible stock configuration; retain stock there.
All measurements are Linux; no OS speedup is attributed.

Accepted changes, in order:
- Existing Triton M16 body: 6943 -> 8573; body 1.335 -> .855 ms.
- B4 ATen/Triton selection: 2339 -> 2669.
- B16 KV cap 8 -> 2: 8687; attention .204 -> .192 ms.
- B16 exhaustive GEMM search: 8782; body .855 -> .837 ms.
- Existing FlashInfer warp O/down at M16, compute warps 4 -> 1: 9006;
  body .837 -> .770 ms. Other projections retain Triton.
- Existing dynamic-M Triton prefill gate-up: 9122; B16 prefill body
  10.369 -> 9.630 ms; decode unchanged.
- B4 warp O only: 2747 (independent repeat 2742); body .788 -> .747 ms.
  Down retains stock selection. M4-O alone measured 757/8953 at B1/B16.
- Existing fused QK norm/RoPE: match stock's FP32 RoPE expression order,
  replacing separate rounded FP32 operations in the generated header.
  Matched B4 2747 -> 2783; B16 8953 -> 9182. Initial matched B16 profile:
  norm+RoPE 73.3 -> 43.9 us/step; decode span 1.577 -> 1.532 ms.
- Existing packed M4 QKV warp GEMM: B4 2783 -> 2808 (independent run 2809).
  QKV 197 -> 193 us/step; B4 decode profile 1.378 -> 1.367 ms.
  The existing warp-runner call interface is retained; capture tools are unchanged.

Configurations: bases triton-b16 / triton-autotune / triton-b16-exhaustive;
KV caps 8/8/2; features row-warp,prefill-gate,warp-b4-o,qk-stock-fma,qkv-warp.
Context/chunk 8192, memory .85, max requests 128; Triton attention; graph buckets
1/4/16/64. Warp row: 160 threads, N16/M8/K256, 8 stages, 98976 B SMEM,
CLC/TMA/PDL off. New M4 QKV: N32/M8/K256, 4 stages, 128 threads,
56 registers, 83072 B SMEM, cluster 1, CLC/TMA/PDL off.
Fused QK: 256 threads, 48 registers, 0 B SMEM, PDL on.
Prefill gate-up: M64/N128/K32, 128 threads, 3 stages, 24576 B SMEM, 126 registers,
CLC/TMA off. The patch changes two FP32 RoPE expressions in SGLang's existing
diffusion/qknorm_rope.cuh at build time; installed package sources stay intact.
Generated headers, cubins and raw files remain under /workspaces/engine.

Rejected controls:
| Result | Candidates |
|---|---|
| Token mismatch | Global Lt, FlashInfer Lt/TinyGEMM, original QK fusion, NGRAM, B4 warp down, row compute-warps 2/4, FlashInfer decode |
| Qualified slower | cuTile 6024; split-K 8305; PDL 8525; KV=1 8516; warp MLP stages 2/3/4 8902/8884/8948; head Triton/warp 9038/9037 |
| No clear gain | TMA selector, MLP fusion, KN packing |
| B4 follow-ups | Gate warp 2778; gate exhaustive 2760; Lt down 2795 selects the original split-K16 cubin; split-K8 has no matching heuristic |
| Unqualified | Broad prefill GEMM / FlashInfer GEMM token failures; persistent TMA prefill fault |
| Head bounds | Norm/low-rank retain at least 97.5%; certified W8 screening passes B1 448/448 but HTTP 517 vs 760; B16 component .262 vs .199 ms. Rejected. |
| Weight reuse | STANDALONE BF16 target / FP8 draft, windows5/4: 6864/7168; window4 + determinism: 5968/7168. No rate counts. |

Optional warp dependency:

    /workspaces/venvs/perf-sglang/bin/python -m venv /workspaces/engine/tools/installer
    /workspaces/engine/tools/installer/bin/python -m pip install --no-cache-dir --target /workspaces/engine/vendor/cutedsl 'nvidia-cutlass-dsl[cu13]==4.8.1' 'cuda-bindings==13.4.4'

Run bash serve/engine/run.sh NAME VARIANT REFERENCE_GATE BATCH_CSV SHAPE_CSV FEATURES.
First run baseline for the stock oracle. Each job freezes its Python source;
the wrapper holds /workspaces/gpu.lock and checks the GPU before/after the guest.
Blockers: host decisions in certified screening lose overlap; existing speculative verification fails the stock BF16 token oracle. No further GEMM-selection swaps.
Keep at most one GPU job queued.

B16 [decode accounting](ACCOUNTING.md): 1.522 ms GPU, 1.548 GB read at context 193;
body / attention / head .768 / .317 / .188 ms. HTTP equivalent remains 1.737 ms.

Rejected opt-in experiments are reproducible through `run.sh` features `certified-head`
and `standalone-fp8` (`ENGINE_SPEC_TOKENS=4/5`, optional `ENGINE_SPEC_DETERMINISTIC=1`).
The head composes upstream Marlin, BF16/FP32-safe bounds and original-row library
verification with full fallback; sampling/logprobs keep complete logits.
`head_component.py` uses retained real hidden states under /workspaces/engine.
Defaults retain the accepted engine. See [accounting and rejected controls](ACCOUNTING.md).


[High concurrency and open-loop goodput](HIGH_CONCURRENCY.md): graph coverage alone
raises stock B64 HTTP 6688 -> 21289 tok/s, all28672 tokens exact; this fixes the
installed automatic max48 eager fallback and is also available to stock SGLang.
Existing B4/B16 accepted kernel presets and the table above are unchanged.
For fine graph buckets set `ENGINE_GRAPH_BUCKETS=default ENGINE_GRAPH_MAX=128`;
for fixed buckets use `ENGINE_GRAPH_BUCKETS=1,4,16,64`. High tuned preset uses
`triton-b16-exhaustive-kv8` with `row-warp,warp-b4-o,qk-stock-fma,qkv-warp`.
Set `ENGINE_ARRIVAL_RATES=48,96,160,192` for matched seeded Poisson arrivals;
`ENGINE_SKIP_THROUGHPUT=1` selects arrival-only runs. `traffic.py` reuses the
existing perf request observer and SLO contract; `high_trace.py` analyzes Kineto,
and `high_report.py` summarizes private runs. `ENGINE_NATIVE_COMPARE=1` compares
native batched HTTP and individual token-ID HTTP on the same ShareGPT IDs.
`ENGINE_DISABLE_OVERLAP=1` is an independent scheduler control.
`ENGINE_INFORMATIONAL_ONLY=1` permits STANDALONE measurement after a failed gate,
always labels it unqualified, and never changes the strict default gate.

[B64 final-round accounting](B64_ACCOUNTING.md): attention/KV1.410GB is the largest
class; total2.613GB, conditional major-read budget25314tok/s. M32 offers no
accepted improvement; matched cold-prefix M64 controls also show no meaningful gain.
Only tuning picked up unchanged by the existing capture-restore tool counts;
`qualified` in Linux benchmark output means token parity, not image promotion.

## Final high-batch round

128/128, BF16 greedy, Linux OpenAI per-request HTTP including tokenization;
one excluded warm repeat, then median3. Low batches use32 requests; high
batches128. Each cell compares the same workload, precision and cache lifecycle.

| Batch | Stock tok/s | Selected exact tok/s | Factor |
|---|---:|---:|---:|
| 1 | 756 | 760 | 1.005x |
| 4 | 2339 | 2808 | 1.200x |
| 16 | 6943 | 9211 | 1.327x |
| 32 | 14461 | 14461 | 1.000x |
| 64 | 21289 | 21289 | 1.000x |

B1/B4/B16 retain the accepted capture-restore serving kernels (9408/9408 exact);
B32/B64 select stock (43008/43008 exact), not the slower extended QK preset.
Graph buckets: low1/4/16/64; B32 control1/4/16/32/64/128; best B64 control
1/4/16/64. The new cold-B64 six-bucket pair is21228 ->21240 (28672/28672),
not a meaningful gain. No new tuning is promoted without unchanged capture pickup;
this round promotes none and claims no new native rate or OS comparison.

No tested matched shape reaches2x. The largest matched HTTP median gain is
**1.327x at B16**; using ledger's stronger native-HTTP7159.6 denominator gives
1.286x, with a different boundary. These are measured BF16 greedy results for
this model/workload/cache policy, not a proof that every algorithm is below2x.
See [B64 class times, bytes and rejected controls](B64_ACCOUNTING.md): conditional
read-only floor1.5324ms/41764tok/s, versus1.5031ms/42578 target; keeping other
costs fixed gives25314tok/s, below the retained27267 external line. This lane stops.
