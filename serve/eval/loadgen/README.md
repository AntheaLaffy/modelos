# Compiled open-loop generator

Implements evaluation plan v2 section 2; it does not launch a guest or replace
`serve/eval/guest.py`. No result is final without the shared launcher's manifest
and guest host CPU counters. Client protocol work uses libcurl and json-c.
All generated files, dependencies and raw responses live under `/workspaces`.

`bash serve/eval/loadgen/build.sh` builds `/workspaces/serve/loadgen/loadgen`.
The host needs a C++17 compiler, libcurl headers/runtime, and json-c development
files. `JSON_C_PREFIX` selects a private json-c prefix (default
`/workspaces/serve/loadgen-tools/root/usr`); no GPU library is linked.

The binary takes one JSON configuration. Example for the stock production
SGLang endpoint supplied by the shared tap launcher:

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

`shape` is `128/128` or `mixed` (64% 128/128, 12% each 64/1, 512/1, 1024/1).
Offsets are Poisson and independent of completion. Corpus indices are shuffled
and consumed without replacement. The same corpus order/seed/rate/duration
produces the same arrival trace for each engine. HTTP bodies and transfer
handles are prepared before timing. One dispatch owner and pinned I/O owners
communicate through bounded queues; no Python executes on the request path.
`io_spin=false` enables libcurl's wakeable polling as a client diagnostic.
Dispatch error includes the cross-core queue through `curl_multi_add_handle`,
not only enqueue time. Every trace reports its P99.9; 100 us or more disqualifies
that trace. Network connection time remains inside TTFT. Additional P99.9
counters report producer lateness, owner-queue delay and the time inside
`curl_multi_add_handle`; these diagnose a miss and do not replace the full
dispatch gate. Their quantiles are not an additive partition.

Every JSONL corpus row has `case_id`, `shape`, `text` and engine-specific
`references`, for example:

```json
{"case_id":"sharegpt-17-128", "shape":"128/128", "text":"...", "references":{"sglang-stock":{"output_ids":[1,2],"output_text":"..."}}}
```

The example reference is schematic; a real vector must have the requested
output length. `corpus.py` streams the existing ShareGPT file and freezes exact
length, unique text inputs. It selects only by input text and tokenizer round
trip. It leaves references empty: original-worker outputs must be supplied for
each engine. `allow_missing_reference=true` permits explicitly labelled
preparation/diagnostics; it never certifies an exact gate. `capture_reference`
retains complete output IDs/text in raw rows for untimed original-worker
reference preparation. Never derive a corpus exclusion from measured responses.

`protocol=openai` handles vLLM and TensorRT-LLM completions. All requests contain
text, use temperature zero, ignore EOS, and request one-token streaming.
TensorRT-LLM keeps `detokenize=true`: installed 1.2.1 suppresses `token_ids` in
that mode. Per the plan, its gate is exact final text against its original worker;
continuous usage still proves full token counts and supplies token timing.
No client-side re-tokenization substitutes for missing IDs. TRT references must
include `output_text`; wrong text and short streams fail. Its production config
has `kv_cache_config.enable_block_reuse=false`, except for a separate shared-prefix
row, so the adapter does not call its nonexistent prefix-cache reset API.

TTFT starts at scheduled arrival. TPOT per request is
`(last token - first token)/(output tokens - 1)`, zero for one-token requests.
The two SLOs use TTFT <= 500 ms / TPOT <= 30 ms and TTFT <= 2 s / TPOT <= 100 ms.
Each trace reports goodput with and without the exact original-worker rule,
and whether at least 99% of offered requests satisfy each SLO. Failed, aborted,
or short streams never count. P99.9 latency is omitted below 20,000 relevant
observations. SSE coalescing is explicit and disqualifies per-token streaming.
A null latency quantile is censored/infinite, not zero. CPU cost uses the shared
launcher's cgroup `usage_usec` or explicit `qemu_pids` (QEMU plus its visible
vhost processes, `/proc/PID/stat` user+system ticks), arrival window plus response drain, divided by
complete output tokens; generator CPU is reported separately.

Before final runs the orchestrator must flush caches, warm the engine, use the
frozen server setup, bracket host CPU accounting and repeat three traces. Select
the highest offered rate that meets the 99% SLO from those traces. There is no
automatic flag search, guest configuration, or baseline change in this binary.

`smoke.py BINARY --output /workspaces/serve/loadgen/smoke-NEW` is the one CPU
transport milestone: real split TCP/SSE writes, cumulative and delta token IDs,
wrong/short streams and text-only TRT. Its synthetic data are never LLM results.

The diagnostic `production.py submit` runner accepts `--open-rates 32 96 192`
and `--open-shapes 128/128 mixed`, with an independent representative warmup
and cache flush for each shape/rate and each measured trace.
`--best-profile large` selects the already accepted mega KV8/no-prefill-gate
profile, suitable for high batches and open arrivals; `small` selects the
existing KV2/prefill-gate profile. Each guest uses one fixed, recorded profile,
not runtime tuning. These are diagnostics; final interleaving and quiet-host
conditions remain required.

The socket callback queues received bytes; the existing json-c SSE parser runs
in bounded slices between dispatch checks (up to 50 us, checking arrivals after
each line). A cumulative-ID burst therefore does not monopolize the libcurl
callback and delay publishing a new arrival. Completion waits for both network
completion and the exact parser gate; TTFT/TPOT still use parser observation
time, including any client parse queue delay. Each raw row has `done_offset_ns`,
measured from the arrival trace base, so a saturation runner can count actual
completions during the arrival window and separately report drain.
