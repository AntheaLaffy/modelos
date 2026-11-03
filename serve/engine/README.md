# Production-engine optimization

Qwen3-0.6B BF16; SGLang 0.5.23, Torch 2.14.1+cu130, CUDA Graph;
RTX 5090, all 170 SMs; Linux, driver 615.78.08; 4 vCPU / 24 GiB.
SGLang OpenAI completions HTTP, 32 requests, one warm repeat then median of
three (seeds 58/59/60), prefix cache flushed after upstream warmup.
Cells are matched stock -> patch. Primary targets B1/B4/B16: 1515/4787/14319.

| Shape / metric | B1 | B4 | B16 |
|---|---:|---:|---:|
| 128/128 output tok/s | 756 -> 757 | 2339 -> 2747 | 6943 -> 9122 |
| 64/1 requests/s | 166 -> 171 | 348 -> 306 | 594 -> 613 |
| 512/1 prompt tok/s | 58179 -> 61975 | 109617 -> 113379 | 136152 -> 140149 |
| 1024/1 prompt tok/s | 77316 -> 80566 | 123466 -> 127781 | 148078 -> 150686 |
| 4096/1 prompt tok/s | 83085 -> 83697 | 106122 -> 106783 | 108041 -> 109284 |

B1/B4/B16 bases: `triton-b16` / `triton-autotune` / `triton-b16-exhaustive`.
The new `prefill-gate` flag passes **9408/9408 exact tokens** across them;
B16 also enables M16-only `row-warp`. B1/B4 decode retains its base kernels. KV split caps: 8/8/2. LM head stays
stock. Ledger's strongest B16 control is 7159.6: this is **1.274x**, below 2x.
Ledger uses native batched HTTP/SSE without tokenization; this table includes
OpenAI per-request HTTP and server tokenization. All results are on Linux.

Accepted: existing M16 Triton body 1.335 -> .855 ms, B16 6943 -> 8573;
B4 ATen/Triton selection 2339 -> 2669; KV cap 8 -> 2, attention .204 -> .192 ms,
8687 tok/s; exhaustive GEMM search .855 -> .837 ms, 8782 tok/s.
Accepted next: use SGLang's vendored FlashInfer warp kernel for packed M16 row
projections (N<K), keep Triton for QKV/gate-up. Read SM120 SMEM limits from the
device; change compute warps 4 -> 1 for exact BF16 parity. Body .837 -> .770 ms,
9006 tok/s. Row kernels: 160 threads, N16/M8/K256, 8 stages, 98976 B SMEM,
CLC/TMA/PDL off. Other shapes/layouts retain the base path. No new kernel source.
Accepted next: existing Inductor GEMM only for prefill gate-up (M>=128, N=6K).
Keep M dynamic and weight dimensions static. Prefill body at B4 3.105 -> 2.800 ms,
B16 10.369 -> 9.630 ms; decode body .770 -> .772 ms (unchanged). Measured launch:
M64/N128/K32, 128 threads, 3 stages, 24576 B SMEM, 126 registers; CLC/TMA off.
64/1 B4 uses the stock control: the latest flag measures 306 requests/s.
Accepted next: B4-only O projection uses the existing packed warp GEMM (K2048),
body .788 -> .747 ms, 2747 tok/s (independent primary run 2742). Same 160-thread,
N16/M8/K256, 8-stage, 98976-B SMEM tactic; CLC/TMA/PDL off. Down stays stock-selected.
The flag passes a fresh 9408/9408 BF16-SGLang token replay across B1/B4/B16;
its B1/B16 primary replays are 757/8953, so enable it only for B4.
CPU/FP32 milestone: timed 2688/2688 exact; short 3123/6720, also unequal in stock BF16.

Rejected: global Lt, FlashInfer Lt/TinyGEMM, fused QK norm/RoPE, NGRAM and
forced B4 MLP fail exact tokens. Warp at M1/M4 gives 328/448 and 1516/1792;
it is enabled only at M16. Broad prefill GEMM tuning fails B16 (6288/7168);
FlashInfer prefill fails B1; persistent TMA prefill faults, so neither is adopted.
Warp MLP stages 2/3/4 give 8902/8884/8948; head Triton/warp gives 9038/9037.
All pass B16 tokens but lose to 9122. B4 warp down, row compute-warps 2/4 and
FlashInfer decode fail tokens. Qualified but slower: cuTile 6024, split-K 8305,
PDL 8525, KV=1 8516. TMA, MLP fusion and KN packing show overlapping ranges.

Install the optional warp dependency into the lane-owned vendor directory:
`/workspaces/venvs/perf-sglang/bin/python -m venv /workspaces/engine/tools/installer`
`/workspaces/engine/tools/installer/bin/python -m pip install --no-cache-dir --target /workspaces/engine/vendor/cutedsl 'nvidia-cutlass-dsl[cu13]==4.8.1' 'cuda-bindings==13.4.4'`
Run `bash serve/engine/run.sh NAME baseline`, then use a new name, VARIANT,
reference gate path, batch CSV, shape CSV and optional sixth-argument feature CSV: `prefill-gate`, or
`row-warp,prefill-gate` at B16; add `warp-b4-o` only for B4.
Context/chunk 8192, memory .85, max requests 128, Triton attention, graph buckets
1/4/16/64. Each job freezes its Python source; raw files stay in /workspaces/engine.
Exact-head norm/low-rank bounds retain at least 97.5% of vocabulary rows; rejected.
Next: QK norm/RoPE fusion and production prefill attention; 2x remains unmet.
