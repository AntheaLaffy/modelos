# Request boundaries in the instrumented Strata capture

`9a9b0ca9` adds a host companion to the existing CUPTI observer and a request
activity reducer. This fills the missing request/CUPTI clock correlation;
it provides no new performance number. The floor scene remains uninstrumented.

The companion wraps the observer's existing `cuptiGetTimestamp` calls through
the private `modelos_capture_timestamp` symbol. Only the existing observer's
translation unit receives `-DcuptiGetTimestamp=modelos_capture_timestamp`;
the companion itself calls the real, normally linked CUPTI API. This avoids
an ELF interposition bug: the guest intentionally preloads official CUPTI
first, which would take precedence over an interposer with the same API name.
Each records `CLOCK_MONOTONIC` immediately before/after the real CUPTI call,
its actual status/timestamp and process ID in `clock-PID.jsonl`. Constructor
and destructor calls bracket the process lifetime. There is no CUDA call,
context, GPU kernel, timer thread or fixed-offset assumption. The CUDA13
`cupti_activity.h:7274` documents that these timestamps correspond to activity
record timestamps. The packaged engine and its Python observer run in the same
guest/kernel clock namespace; these are **not** the external client's clock.

For a guest request boundary B, every clock call finishing before B supplies
a lower CUPTI bound, and every call starting after B supplies an upper bound.
The greatest lower and least upper bounds enclose B, assuming monotonic order
of both clocks. This needs no interpolation or constant-offset/drift model.
Failed, absent or inconsistent observations are reported; no busiest burst
substitutes for missing evidence. For request begin `[b0,b1]` and first native
token `[e0,e1]`, GPU activity in `[b1,e0]` is certainly inside the interval;
`[b0,e1]` is the possible window. Both are reported, including an empty definite
interior. Boundary-crossing DMA bytes are never prorated.

The interval is the guest observer's `engine.generate` begin to first native
token from `eval/strata/observe.py:65`. It includes final decode and engine
host work, excludes earlier tokenizer/HTTP work, and is **not pure prefill or
host HTTP TTFT**. Exact input IDs remain in each record, so warmup versus the
five distinct prompts is explicit. Only the supplied engine PID's GPU
activities count; launch callbacks do not add GPU work or replace graph replay.

The companion and current existing observer were linked directly from this
checkout into `/workspaces/core/flash-capture-clock-r2/capture.so`, without
copying source, booting a guest or taking another kernel/image/base.
`build.json` records the compiler command, current source identity and output
digest; `build.log` is retained. The output exports `modelos_capture_timestamp`, needs
`libcupti.so.13` and has the same host toolkit RUNPATH limitation as the old
observer. The matched scene must keep its existing official CUPTI preload
before this combined observer, so the SONAME is resolved inside the guest.
The adapter already freezes/copies those two inputs to `/out`.

After an instrumented run, using the actual engine PID:

```sh
python3 tools/offload/capture_requests.py JOB/strata-baseline \
  --requests JOB/strata-baseline/http-requests.jsonl \
  --pid ENGINE_PID --output NEW_OUTPUT.json
```

Both raw `cupti-*.jsonl` and `clock-*.jsonl` live directly in the configured
`MODELOS_KERNEL_CAPTURE=/out` mount. Output uses exclusive creation; all raw
files stay. Window endpoints are `definite_window.start_ns/end_ns` and
`possible_window.start_ns/end_ns`; subtract them for the enclosing duration,
not an absent `ns` field. The completed matched run's guest engine PID350
is identified from its GPU activity/clock JSONL; extraction uses those saved
records on the host, without querying the exited guest's `/proc`.
CPU checks execute the actual wrapper with a host API fixture
preloaded first, on two threads, including a failed call; its deliberately changing clock
offset disproves dependence on a constant-origin guess. Correlation checks
cover inner/outer activity, per-PID exclusion, missing bounds and observed
clock reversal. Existing graph/overlap/clipped-byte accounting also passes.
The subsequent DMA `matched-clock-r1.py` submits the existing standard
`strata-sharegpt-c1-capture` scene after its official dry-run. Its resolved
config changes only `capture_hook` to this r2 artifact and records the exact
parent scene, old/new observer and source commit. This avoids editing the
other lane's benchmark sources. Workload, engine, five distinct prompts,
official CUPTI preload and sampling parameters remain those of that scene;
`./modelos test gpu --config ...` uses the normal job queue. The instrumented
result remains separate from the official floor.

The earlier host-only r1
compile/log remain retained; it had the preload-order defect above and is not
the input to use for the matched capture.
