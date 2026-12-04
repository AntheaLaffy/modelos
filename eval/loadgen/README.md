# Open-loop generator

Implements evaluation plan v2 section 2; it does not launch a guest or replace
`eval/guest.py`. No result is final without the shared launcher's manifest
and guest host CPU counters. All generated files and raw responses live under
`/workspaces`.

`client.py` is the generator, and it is the only implementation: `./modelos
test unit` runs it against `tests/test_loadgen.py`. It needs no compiler and no
library beyond the Python standard library. `tools/build.py` installs this file
as `<build>/client/loadgen` and names it in the build receipt, and a job copies
that file in as `<job>/loadgen`; `tools/host_client.py` is the same copier for
a job directory built without a build.

It reads one JSON configuration. Example for the stock production SGLang
endpoint supplied by the shared tap launcher:

```json
{
  "engine": "sglang-stock", "protocol": "sglang", "model": "perf",
  "url": "http://GUEST_IP:8000/generate",
  "corpus": "/workspaces/serve/eval-corpus/cases-with-references.jsonl",
  "shape": "mixed", "rate": 96, "duration_s": 42, "seed": 20261105,
  "dispatch_cpu": 20, "io_cpus": [21, 22], "io_spin": true,
  "cpu_stat": "/sys/fs/cgroup/GUEST_GROUP/cpu.stat",
  "launcher_manifest": "/workspaces/serve/eval-run/guest.json",
  "diagnostic": true,
  "output": "/workspaces/serve/eval-run/summary.json",
  "raw_output": "/workspaces/serve/eval-run/requests.jsonl"
}
```

`replay` and `replay_time_scale` switch to a recorded trace: each row's own
`arrival_ns` becomes its offset, scaled, and rows must keep file order. A trace
with more than one `model_id` needs a `model_map` giving each its own endpoint,
and two models that resolve to one endpoint are refused.

`shape` is `128/128` or `mixed` (64% 128/128, 12% each 64/1, 512/1, 1024/1).
Offsets are Poisson and independent of completion. Corpus indices are shuffled
and consumed without replacement. The same corpus order/seed/rate/duration
produces the same arrival trace for each engine. HTTP bodies and transfer
bodies are built before the first arrival. The dispatcher sends each request
at its due time and reads its response to the end, so the trace is the same
schedule for every engine. Dispatch error is the whole wait from the scheduled
arrival to the first byte read, so queueing and connect time are both inside
it. Every trace reports its P99.9; 100 us or more disqualifies that trace.
Network connection time remains inside TTFT. The producer, owner-queue and
add-handle P99.9 counters diagnose a miss; they do not replace the dispatch
gate and their quantiles are not an additive partition.

Every JSONL corpus row has `case_id`, `shape`, `text` and engine-specific
`references`, for example:

```json
{"case_id":"sharegpt-17-128", "shape":"128/128", "text":"...", "references":{"sglang-stock":{"output_ids":[1,2],"output_text":"..."}}}
```

The example reference is schematic; a real vector must have the requested
output length. `corpus.py` streams the existing ShareGPT file and freezes exact
length, unique text inputs. It selects only by input text and tokenizer round
trip. It leaves references empty. `reference_engine` selects the original-worker
entry independently of the measured engine; by default it uses the measured
engine's name. A missing reference is reported as unavailable and never blocks
completion-count measurements. It does not certify an exact match. `capture_reference`
retains complete output IDs/text in raw rows for untimed original-worker
reference preparation. Never derive a corpus exclusion from measured responses.

`protocol=openai` handles vLLM and TensorRT-LLM completions. All requests contain
text, use temperature zero, ignore EOS, and request streaming.
TensorRT-LLM keeps `detokenize=true`: installed 1.2.1 suppresses `token_ids` in
that mode. Expected per-prompt completion counts decide inclusion; final text
is compared against its original worker and mismatches are reported only.
Continuous usage supplies actual token counts and token timing.
SSE `usage.prompt_tokens_details.cached_tokens` and SGLang
`meta_info.cached_tokens` are retained as `cached_input_tokens` in raw rows
and per-request timings. Zero is a reported zero; an unreported counter stays
null. Prefix reuse is never inferred from repeated input text or lower latency.
No client-side re-tokenization substitutes for missing IDs. TRT references must
include `output_text`; text differences are metrics, and short output is incomplete. Its production config
has `kv_cache_config.enable_block_reuse=false`, except for a separate shared-prefix
row, so the adapter does not call its nonexistent prefix-cache reset API.

TTFT starts at scheduled arrival. TPOT per request is
`(last token - first token)/(output tokens - 1)`, zero for one-token requests.
The two SLOs use TTFT <= 500 ms / TPOT <= 30 ms and TTFT <= 2 s / TPOT <= 100 ms.
Each trace reports goodput with and without the exact original-worker rule,
and whether at least 99% of offered requests satisfy each SLO. Failed, aborted,
or short streams never count. P99.9 latency is omitted below 20,000 relevant
observations. SSE cadence and coalescing are not acceptance checks.
A null latency quantile is censored/infinite, not zero. CPU cost uses the shared
launcher's cgroup `usage_usec` or explicit `qemu_pids` (QEMU plus its visible
vhost processes, `/proc/PID/stat` user+system ticks), arrival window plus response drain, divided by
complete output tokens; generator CPU is reported separately.

Before final runs the orchestrator must flush caches, warm the engine, use the
frozen server setup, bracket host CPU accounting and repeat three traces. Select
the highest offered rate that meets the 99% SLO from those traces. There is no
automatic flag search, guest configuration, or baseline change in this binary.

`./modelos test unit` runs the migrated `tests/test_loadgen.py` checks:
 real split TCP/SSE writes, cumulative and delta token IDs,
wrong/short streams and text-only TRT. Its synthetic data are never LLM results.

Use `./modelos test perf --config MANIFEST.json` for plan-shaped traces through
the single job runner. Manifest fields and qualification limits are in the
[current test plan](../../../docs/test-plan.md). The older per-lane controllers
remain pending retirement until their replacement's system part passes.

One dispatch thread sends each request at its scheduled arrival and reads the
whole response before the next arrival; a trace therefore measures the server
under the same schedule for every engine, and the summary's dispatch figure
carries the whole read, not only the enqueue. Completion waits for the expected final output count;
intermediate ID prefixes, finish labels and DONE markers never veto it.
TTFT/TPOT still use parser observation
time, including any client parse queue delay. Each raw row has `done_offset_ns`,
measured from the arrival trace base, so a saturation runner can count actual
completions during the arrival window and separately report drain.

A replay may set `window_s` to bound its wall-clock observation. At that boundary
it uses the existing interruption snapshot: `partial=true`, `pass_=false`, all
planned turns in session denominators, and per-turn first-response observations.
The full request input/output budgets and recorded dependencies stay unchanged.
A completed replay cancels this timer before writing its ordinary result.
