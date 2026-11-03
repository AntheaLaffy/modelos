# Production-engine optimization

Qwen3-0.6B BF16, SGLang 0.5.23, RTX 5090, stock Linux 615.78.08,
4 vCPU / 24 GiB, CUDA Graph. SGLang's OpenAI completions HTTP benchmark,
32 requests, one warm run then median of three (seeds 58/59/60).
Prefix cache is flushed after upstream warmup. Raw files stay in /workspaces/engine.

| 128/128 | Matched stock tok/s | Candidate tok/s | Exact tokens | Ledger 2x target |
|---|---:|---:|---:|---:|
| B1, Triton M16 only | 756.40 | 757.26 | 448/448 | 1515 |
| B4, ATen/Triton auto M4/M16 | 2339.50 | 2668.72 | 1792/1792 | 4787 |
| B16, Triton M16, KV split cap 8 | 6942.88 | 8572.80 | 7168/7168 | 14319 |
| B16, Triton M16, KV split cap 2 | 6942.88 | 8686.91 | 7168/7168 | 14319 |
| B16, exhaustive Triton search, KV cap 2 | 6942.88 | **8781.87** | **7168/7168** | **14319** |

Accepted: `triton-b16` uses existing Inductor/Triton BF16 transformer linears
at 16 rows; head, attention and SGLang scheduling stay stock. Internal compiler
CUDA Graph is disabled; SGLang owns the outer graph. Earlier accepted 8396.36
vs 6846.92 predates cache flushing. `triton-b16-kv2` changes only the production
attention KV split cap, 8 to 2: attention .204 to .192 ms/step; GEMM stays .855 ms.
`triton-autotune` lets existing ATen/Triton autotuning choose at 4 and 16 rows:
B4 improves 14.1%; its 64/1 regresses 348.5 to 319.9 req/s; prefill stays flat.
Accepted next: `triton-b16-exhaustive` changes only the existing GEMM search
space DEFAULT to EXHAUSTIVE. Body GEMM .855 to .837 ms/step; three repeats
8751/8799/8782 tok/s. `triton-b16-exhaustive-kv8` isolates this change with KV=8.
No new kernels, precision changes or weight conversion. Current B16 is 1.227x
ledger's 7159.6 control, below 2x. These are kernel results; no OS gain is measured.

Rejected controls: global cuBLASLt 5968/7168 exact; fused QK norm/RoPE 6864/7168;
NGRAM 6320/7168; NGRAM+Triton draft 12/4 5360/5344 of 7168; forced B4 MLP
1516/1792. Rates do not count. Body-only cuBLASLt passes but is 6838 tok/s.
Stream interval 4 is 8615 with overlapping ranges and 6.44-ms output frames.

Run: `bash serve/engine/run.sh NAME baseline`, then
`bash serve/engine/run.sh NAME2 VARIANT /workspaces/engine/runs/NAME/gate.json`.
Optional final args: batch CSV, shape CSV. Existing perf root/initrd/venv and
model required. Context/chunk 8192, memory .85, max requests 128, Triton attention,
decode graph buckets 1/4/16/64. KV=2 at B1 gives 725 tok/s (rejected); B4 fails exact tokens. B16 KV=2
prefill 512/1, 1024/1, 4096/1: 134230/148769/107995 prompt tok/s, flat.
Next: exhaustive-search prefill and B1/B4; existing split-K, PDL, and FlashInfer
GEMMs to reduce decode time. Targets: docs/perf/2x-ledger.md.
