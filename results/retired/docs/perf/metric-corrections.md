# Serving metric corrections: A07, A08 and A09

Measurement machine/date: **g485 / RTX 5090 VFIO, 2026-11-01 UTC**. Engine,
Torch, CUDA, checkpoint and command versions stay those in each original run.
This is CPU-only recomputation of retained observations, not a new GPU run.
The [independent audit](../audit/2026-11-01-serving-performance.md) identified
three definition/accounting defects in the original `612adc0` report.

## A07: actual submission TTFT

`TTFT = first_token_event - sent`, where `sent` is the actual tokenized
submission timestamp immediately before constructing/sending the HTTP request.
`scheduled_arrival_to_first_token = first_token_event - due` and
`client_dispatch_delay = sent - due` remain distinct. The identity holds per
request; separately calculated percentiles must not be added together.

The common pure-Python contract in `serve/perf/metrics.py` is used by both the
live client and the retained-data recomputation. It reevaluates the declared
per-request SLO (submission TTFT <=1 s, every exactly observable ITL <=50 ms,
complete requested output). Bundled-token intervals retain unknown eligibility
with explicit passing/unknown counts and lower/upper bounds. A request already
known to fail TTFT, output length or HTTP completion does not enter the upper
bound merely because its ITL is unobservable.

All **36,736 retained requests in 599 measured rows across 16 serving runs**
were recomputed, including the retained partial failed run. No request changed its known passing/failing SLO status in
this corpus. Actual TTFT quantiles still change; the corrected matrix reports
them, while scheduled-arrival latency and dispatch-delay quantiles remain in
`summary.json` and the per-run corrected records. This aligns the perf lane
with the test plan's submission boundary; it changes no governing definition.

## A08: open-loop arrival window and response drain

For `N` equally spaced requests offered at `r` requests/s, the frozen half-open
window is `[first_due, first_due + N/r)`. Goodput counts qualifying completed
requests/output tokens from that cohort after draining, divided by **N/r**.
First-to-last arrival span `(N-1)/r`, the arrival-window endpoints, response
drain after the window, and the full response interval are separately recorded.
The original measurement interval can also include meter/bookkeeping time;
it remains separate from first-due through last-response elapsed time.
The old `tokens_per_second` is retained as drain-inclusive output throughput.

Machine/date/version for this example: **g485 RTX 5090, 2026-11-01 UTC,
TRT-LLM 1.2.1 / Torch 2.9.1+cu130 / Transformers 4.57.3, BF16**, run
[`203728`, row 38](results/20261101T203728Z-trtllm/corrected-metrics.json).

| Measured/derived boundary | Value |
| --- | ---: |
| Requests / offered requests per second | 128 / 128 |
| Half-open arrival window | 1.000000 s |
| First-to-last scheduled arrival span | 0.9921875 s |
| Original response-inclusive measurement interval | 2.231215496 s |
| Last response after arrival-window end | 1.228845861 s |
| Historical response-inclusive SLO request rate | 57.367833914 requests/s |
| Corrected arrival-window SLO request rate | **128 requests/s** |
| Corrected arrival-window SLO output rate | **16384 tokens/s** |

This finite-cohort rate is **not sustained capacity**: responses complete after
the arrival window. Several engines can satisfy the same finite cohort at
identical arrival-window goodput while having different drain-inclusive output
rates. Capacity requires the separate long, repeated load protocol. Closed-loop
synchronized batches have no exogenous fixed-rate window; their goodput is
explicitly normalized by complete batch-cycle time, including final drain.
They are not presented as the same arrival-window capacity experiment.

## A09: all intersecting CPU/API trace intervals

Select every interval intersecting the first-to-last GPU-activity window, then
clip **both** ends before CPU/API union and launch-duration accounting. The
original selection omitted intervals starting before the window and allowed
API durations to extend past its end. Raw traces and original summaries remain
unchanged; the corrected artifacts are named `trace-summary-v2.json`.

Machine/date: **g485 RTX 5090, 2026-11-01 UTC**. Eager and vLLM use Torch
2.13.0+cu130, vLLM 0.32.0; SGLang uses 0.5.23 / Torch 2.14.1+cu130 / Triton
attention. These are instrumented spans, not unprofiled latency observations.

| Profile | Historical CPU union us/forward | Corrected CPU union us/forward | Historical API union us/forward | Corrected API union us/forward |
| --- | ---: | ---: | ---: | ---: |
| [Eager `190445`](results/20261101T190445Z-profile/trace-summary-v2.json) | 13742.110870 | 13742.221088 | 4517.487350 | 4517.457561 |
| [vLLM `191732`](results/20261101T191732Z-vllm/trace-summary-v2.json) | 440.891495 | 441.066635 | 328.134079 | 327.060211 |
| [SGLang `200049`](results/20261101T200049Z-sglang/trace-summary-v2.json) | 304.968536 | 305.062759 | 449.932434 | 449.932434 |

All three GPU activity unions, gaps, spans and kernel counts are unchanged.
The SGLang decode-only gap-removal ceiling remains 1.0556x; this small CPU/API
accounting correction does not change that GPU-span arithmetic or establish
an uninstrumented ModelOS speedup.

## Provenance and reproduction

Original `metrics.json`, raw requests, traces and original trace summaries are
retained. Per-run `corrected-metrics.json` records the original metric hash,
raw-request path/hash, analysis-source hashes, measurement date and contract
`submission-ttft-half-open-arrivals-v2`. The [validation receipt](results/metric-corrections-validation.json)
enumerates all corrected runs. The original four host-CPU runs used the
pre-correction client; its exact source reconstructs from commit `612adc0` plus
[`host-cpu-source.patch`](results/host-cpu-source.patch), matching all four
measured source hashes. CPU counters and output throughput are not remeasured.

```sh
python3 serve/perf/report.py
python3 serve/perf/trace.py <original-raw-trace> --steps <original-step-count> \
  --out docs/perf/results/<run>/trace-summary-v2.json
```

`report.py` recomputes from raw requests when available. On a clone without
the PVC corpus, it can consolidate the retained corrected rows after checking
their original-metric hash and contract version; this is reuse of a recorded
derivation, not independent validation of inaccessible raw timestamps.
The [isolated cold-report check](results/cold-report-check.json) reproduces
57 grouped cells from four copied runs with all raw-request paths unavailable.
Unchanged inputs/analysis keep corrected artifact bytes stable across reruns.

The fixed-batch throughput winners and GPU mechanism ranking are unchanged.
The corrected tables remain finite Linux controls. Same-core ModelOS benefit,
whole-machine energy, sustained capacity and a 1.3x advantage remain unproven.
