# The ten numbers, on Flash and the 27B, with receipts

The ten numbers are grouped under the five questions of `docs/osdi/experiments.md`
(quote 425): RQ1 numbers 1 and 7, RQ2 numbers 2, 3 and 10, RQ3 number 9, RQ4
numbers 4, 5, 6 and 8; RQ5 adds the OS's cost against Linux.

Every number has a receipt (quote 388): the job directory under
`/workspaces/modelos/jobs/` that produced it. A number with no receipt says so.
`./modelos bench report numbers` renders this table from those receipts
(`eval/bench/tables/numbers.toml`), so a cell whose receipt carries the value
follows a rerun; the sentences in this file are the source of the ones that
are not a single field.
The models are Flash and the 27B, one configuration and shape each, on
recorded agent traffic (quote 383). The baselines are Strata for Flash, and
vLLM and SGLang, each with MTP, for the 27B. The algorithms behind each number
are compared in `docs/algorithms.md`.

The receipts below were taken on 11-22 before the order was corrected
(`docs/design-status.md`). They stand as records. The next ones come in step 3
of `docs/todo.md`, after the design gaps and the algorithms.

**Traffic (method of 2026-11-24, quotes 420 and 421):** every number is a real
run. The agent replay follows the agentic-serving benchmarks: TensorRT-LLM's
trace replay with job-level metrics [1], TraceLab's coding-agent trace [2] and
Continuum's SWE-bench and BFCL replay [3].
- Sessions: AgentX (quote 431, in place of SWE-smith), real the coordinator traces
  (SemiAnalysis `cc-traces-weka-062126-256k`, Apache-2.0): 393 traces, 68,266
  requests of up to 256K tokens, main agents and subagents; each request's prompt
  is rebuilt from real code by its 64-token block hashes, so shared prefixes stay
  shared (RSInfer's AgentX preparation). Real coding-agent turns sit on 32K to 256K
  prefixes [2]. The text stays real, unlike [1]'s random token IDs, because a
  MoE's expert routing, MTP acceptance and n-gram drafts read the tokens.
- Each turn's output length is the recorded message's length, capped at 2,048.
- Before each turn after the first, the gap the trace recorded between the
  previous answer and this request (its tool calls and subagents).
- Closed loop: a session sends its next turn after its last answer and that
  tool time; N sessions run at once, started on a jittered ramp so copies do not
  stay in phase [1]; the shared system prompt is warmed first.
- Metrics: per turn, first token and time a token (P50, P99); per job (one
  session, tool time included), completion time, jobs an hour a user (3600 s
  over the mean job time) and completed jobs an hour per GPU [1]; the number of
  concurrent agents held at the SLO; prefix reuse as the share of prompt tokens
  served from cache [2] (`eval/loadgen/client.py` `jobs_row`).
- Configuration: every engine at its model's full context with MTP where the
  model has it: the 27B at 262,144 on ModelOS, vLLM and SGLang; Flash at the
  context Strata serves on this GPU, the same for ModelOS. The receipts of 11-22
  ran at 8,192 tokens with turns cut at 8,049, so they stand as records only.

[1] NVIDIA TensorRT-LLM team, "Evaluating Agentic Serving with Trace Replay and
Job-Level Metrics", TensorRT-LLM tech blog 27.
[2] K. Zhu et al., "TraceLab: Characterizing Coding Agent Workloads for LLM
Serving", arXiv 2606.30560, 2026.
[3] "Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV
Cache Time-to-Live", arXiv 2511.02230.

| # | Number | Flash: ModelOS | Flash: Strata | 27B: ModelOS | 27B: vLLM, SGLang |
|---|---|---|---|---|---|
| 1 | Models a GPU holds at the SLO | no receipt; the scene is written (`agent-27b-flash-modelos`: the 27B and a Flash Instance, one guest) | Strata holds one model a process | (same scene) | vLLM sleep mode, one model awake at a time: no receipt |
| 2 | Cold start to first token | no receipt | no receipt | no receipt; the scene is `cold-start-27b-modelos` (five fresh guests, 128/1) | no receipt |
| 3 | Wake to ready | no receipt; the scene is `flash-parkwake` (Flash parked and woken twice) | Strata has no park | no receipt | vLLM sleep level 1 wake: no receipt |
| 4 | Throughput under many clients | one client only (Strata serves one at a time) | one client only | 61 of 61 turns on four clients; 6,710 output tokens over the 631 s arrival window = 10.63 tok/s (the 2 s think time is inside the window) [3] | no receipt: SGLang refused to start at 0.85 static, rescheduled at 0.92 and 8 requests (`2647de49`); vLLM not run |
| 5 | First token and time a token | first token p50 9.00 s, p99 107.6 s; 25.4 ms a token p50, 31.0 p99 [1] | first token p50 585 ms, p99 9.77 s; 4.64 ms a token p50 [2] | first token p50 399 ms, p99 1.19 s; 21.3 ms a token p50, 36.3 p99 [3] | no receipt |
| 6 | Flash's first token | p50 9.00 s, p99 107.6 s: prompts read eight rows a window round (`docs/algorithms.md` F7) [1] | p50 585 ms, p99 9.77 s [2] | | |
| 7 | Two models on one GPU | no receipt; the scene is written (`agent-27b-flash-modelos`) | none | (same scene) | none |
| 8 | Prefix reuse across turns | 53 of 61 turns resumed; 80.6% of 291,027 prompt tokens reused [1] | 81.7% of 286,738 prompt tokens reused [2] | 29.6% of 291,027 reused: 57 saves skipped `no_prefix_layout` (`docs/todo.md` item 13) [3] | no receipt |
| 9 | The gain only an OS policy gives | no receipt; one scene serves numbers 1, 7 and 9 (`agent-27b-flash-modelos`) | none | (same scene) | none |
| 10 | Free VRAM before a model loads | 31.44 GiB of 31.44 (`ROLE_MEMORY before_models`; RAM 29.18 of 31.97 GiB free) [4] | | the 27B boot prints the same line: 31.44 GiB of 31.44, RAM 29.18 of 31.97 GiB free [3] | vLLM at 0.85 leaves at most 28.85 GiB for weights and KV (`bench-qwen3-8b-vllm-1794505586996242640`) |

Receipts:

1. `bench-agent-swesmith-flash-1client-1795333657552395065`
2. `bench-strata-agent-1client-1795332917434832902`
3. `bench-agent-swesmith-27b-modelos-1795335304935766882`
4. `bench-flash-sharegpt-1client-1795323243055384228`

Numbers 2 and 3's only receipts are of Qwen3-0.6B, not of either model this
table's columns name:
- Cold start: `bench-cold-start-modelos-1794492219203349097`, QEMU start to
  first exact token 6.97-7.06 s (median 7.00, n=5) against CRIU's 28.54 s and
  SGLang's 58.67 s (`eval/bench/tables/cold-start.toml`).
- Park/wake: `bench-headline-qwen4-parkwake-1794615686394645174`, 7 cycles of
  park to `retained` then wake and serve the same 4 requests; park 63.1-67.8 ms,
  wake 45.5-45.6 ms, 4 of 4 requests complete each cycle
  (`eval/bench/tables/many-model-parkwake.toml`). The two later parkwake jobs
  (`…1795314180631024606`, `…1795317038439136457`) ended on SIGTERM before
  their first cycle; until 2026-11-23 their bookkeeping-only receipts were
  "newer" and blanked the table, which `bench report` now ignores.
They stay out of the cells for that reason, not because nothing was measured.

Fixed-input receipts from before quote 383, kept as records:
- 27B at B1: 70.1 tokens a second, 14.3 ms a token (vLLM with MTP 7.44 ms).
- 27B at B16: first token 0.51 to 0.56 s, 747 tokens a second
  (`bench-qwen38-27b-nvfp4-modelos-1795310631820095057`).
- Flash on ShareGPT, one client: first token p50 2.84 s
  (`bench-flash-sharegpt-1client-1795323243055384228`).
