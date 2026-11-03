# Production-engine optimization

Qwen3-0.6B BF16; SGLang 0.5.23, Torch 2.14.1+cu130, CUDA Graph;
RTX 5090 (all 170 SMs), stock Linux 615.78.08, 4 vCPU / 24 GiB.
SGLang OpenAI completions HTTP: 32 requests, one warm repeat then median of
three, seeds 58/59/60; flush prefix cache after upstream warmup.
Cells are matched stock -> patch. Primary targets B1/B4/B16: 1515/4787/14319.

| Shape / metric | B1 | B4 | B16 |
|---|---:|---:|---:|
| 128/128 output tok/s | 756 -> 757 | 2339 -> 2669 | 6943 -> 8774 |
| 64/1 requests/s | 166 -> 177 | 348 -> 320 | 594 -> 597 |
| 512/1 prompt tok/s | 58179 -> 58715 | 109617 -> 108169 | 136152 -> 132676 |
| 1024/1 prompt tok/s | 77316 -> 78697 | 123466 -> 123616 | 148078 -> 148053 |
| 4096/1 prompt tok/s | 83085 -> 82952 | 106122 -> 105796 | 108041 -> 107347 |

B1/B4/B16 variants: `triton-b16` / `triton-autotune` / `triton-b16-exhaustive`.
Their five short streams plus 128-output stream pass 448/1792/7168 exact tokens
against stock BF16. KV split caps: 8/8/2. No SM/clock overrides; launch tiles,
warps and stages come from existing Inductor autotuning. LM head stays stock.

Accepted: M16 Triton body GEMMs take 1.335 -> .855 ms/step; B16 6943 -> 8573.
Accepted: B4 ATen/Triton selection at M4/M16, 2339 -> 2669; prefill stays flat.
Accepted: B16 KV split cap 8 -> 2, attention .204 -> .192 ms/step, 8687 tok/s.
Accepted: DEFAULT -> EXHAUSTIVE GEMM search, body .855 -> .837 ms, 8782 tok/s;
the complete matrix above independently repeats 8774. This is 1.227x ledger's
7159.6 control, below 2x. All gains here are kernels on Linux; OS is unmeasured.

Rejected controls: global cuBLASLt 5968/7168 exact; FlashInfer Lt/TinyGEMM
6592/5344 of 7168; fused QK norm/RoPE 6864; NGRAM 6320, with Triton <=5360;
forced B4 MLP 1516/1792. Rates do not count. Qualified but slower: body-Lt 6838,
cuTile 6024, split-K 8305, PDL 8525. MLP fusion 8793 overlaps existing ranges;
KN packing 8826 adds .88 GB and has overlapping ranges, so neither is adopted.

Run `bash serve/engine/run.sh NAME baseline`, then the same command with a new
name, VARIANT and `/workspaces/engine/runs/NAME/gate.json`. Optional final args:
batch CSV, shape CSV. Existing perf guest/venv/model required; context/chunk 8192,
memory .85, max requests 128, Triton attention, graph buckets 1/4/16/64.
Raw files stay in /workspaces/engine. Next: remaining TMA/low-M controls, then
prefill GEMM tuning. Full targets and read ceilings: docs/perf/2x-ledger.md.
