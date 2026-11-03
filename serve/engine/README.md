# Production-engine optimization

Stock Linux, RTX 5090, 4 vCPU / 24 GiB, driver 615.78.08; Qwen3-0.6B BF16,
SGLang 0.5.23, CUDA Graph. Rates use SGLang's own OpenAI completions HTTP
benchmark, random ShareGPT prompts, 32 requests, one warm run then median of three
(seeds 58/59/60); each repeat completes 32 requests and 4096 output tokens.

| 128/128 B16 | Output tok/s | Exact tokens vs stock BF16 | Relative to matched stock |
|---|---:|---:|---:|
| Matched stock SGLang | 6846.92 | reference | 1.000x |
| Existing Inductor/Triton GEMMs | **8396.36** | **7168/7168** | **1.226x** |
| Ledger SGLang control | 7159.6 | earlier measurement | 1.046x |
| 2x target against that control | **14319** | required | â€” |

Accepted: opt-in `triton-b16` replaces only unquantized BF16 transformer linears
with 16 input rows using `torch.compile(F.linear)`, max-autotune, TRITON GEMM
backend, internal CUDA Graph disabled. SGLang still owns attention, fused helpers,
scheduling and its outer CUDA Graph. Other row counts and the LM head stay stock.
No new kernel source, precision change, weight conversion or binary is shipped.
The five short streams plus 128-token stream are checked at B16 before timing.
This is **1.173x** the ledger 7159.6 control, not 2x. OS gain is unmeasured here. A separate 128/32 profile reduces transformer GEMM time
from 1.335 to .853 ms/forward; matrix call count stays 113.

Run from the Workspace: `bash serve/engine/run.sh NAME baseline`, then
`bash serve/engine/run.sh NAME2 triton-b16 /workspaces/engine/runs/NAME/gate.json`.
Optional arguments after the reference are batch CSV and shape CSV.
Requires the existing perf guest root/initrd/venv and Qwen model. Raw results,
compiler cache and profiles stay under `/workspaces/engine`; no service persists.
Server: context/chunk 8192, memory fraction .85, max running 128, Triton attention,
decode graph buckets 1/4/16/64. No launch or clock overrides. New comparisons use upstream `--flush-cache` after
warmup, so prefill rows cannot reuse a previous shape's prefix. The accepted
8396 result above predates this cache-policy correction; it remains historical.

Next: compare the B16 kernel profile, test production fusion, then extend a winning
configuration to B4/B1 and prefill shapes. B1/B4/B64 and 64/1, 4096/1 are unmeasured
for this patch; their targets remain those in `docs/perf/2x-ledger.md`.
