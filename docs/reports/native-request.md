# First native GPU request

`native-model-r10` passed on the canonical `c7f24a28` runtime and Linux
`bd18eebba`. The real guest loaded the selected Qwen3-0.6B Image, bound one
original Instance, admitted the request over HTTP, and completed 128 native
Step fences and canonical readback/Commit publications.

The unchanged case is `sharegpt-4-128-fcbcdcbf395c`, from
`bench/corpora/qwen3-0.6b-smoke-reference.json`: 128 input tokens and 128 output
tokens. All output IDs and final text match that retained reference exactly.
The reference itself contains 128 copies of token 15 and 128 zero characters;
this is one functional exact-match case, not corpus-wide correctness. Its
recorded provenance is vLLM job `core-qwen06b-codex-b128-vllm-r1`, checked
against the original input IDs on 11-14. No reference was regenerated.

Raw evidence remains in `/workspaces/modelos/jobs/native-model-r10/`:
`native-request-inputs.json`, `native-request-body.json`, `native-request.sse`,
`native-request.json`, `done.json`, `kernel-symbols.txt`, serial and memory
logs. The lane's `native-model-r10-pass-summary.json` records the reference
SHA256 and scope. No benchmark, paper, story or design setting changed.

The memory supervisor used a 45097156608-byte RSS watchdog, with observed
process-tree peak 34472009728 bytes. `kernel_memory_limit` was false because
cgroup setup returned EBUSY; this is not a memory.max receipt.

The previous 42 owner CPU cases and one automatic Instance case used emulated
device arithmetic/fences. This guest supplies their first real model-request
result. This receipt gives no throughput, latency, 8B, Flash, prefix reuse,
GPU fault/replay, access-counter or BAR peer-to-peer qualification.

The distinct second case, `sharegpt-5-128-89e199092990`, has 48 distinct
reference tokens. `native-model-varied-r2` completed its original 128/128
request on `d696f32b`, with 128 GPU Step fences and publications, but failed
strict comparison: prefix 81, first mismatch at output 82 (reference 323,
observed 892), and 47 positional mismatches in total. Final text differed too.
The second-case milestone therefore remains open. Raw input, SSE, comparison,
symbols, serial and memory records remain under that job directory.

The automatic Rust path had substituted a compute-unit budget of one and a
down-projection split limit of one for the original path's live GPU geometry
and bounded eight-way reduction recipe. These alter original kernel selection
and reduction ordering. The correction obtains geometry from the matching
already-posted static-GR control's actual successful GSP reply, retains it
through the original channel handoffs, and restores the original reduction
bound with charged scratch. CPU transcript/command checks pass; whether this
accounts for the numerical divergence requires the next real request. Neither
the reference nor the original request/benchmark parameters changed.
