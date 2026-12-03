# RQ5-M1 stage observation, 2026-12-03

The original M1 attempts are retained in `eval/bench/evidence/m1-*-stages-sample20.json`.
Their source is `6c5d62bb8`, g485 run 47091605869. The new fields reference
those raw files directly; the original outcome, censoring and observations are
unchanged.

| Stage observation | vLLM 27B | SGLang 27B | Strata Flash |
|---|---:|---:|---:|
| Original M1 target/draft loading log components, seconds | 34.78; 2.38 | 33.06; 1.55 | No completed message in that attempt |
| Original M1 model-loading log interval, seconds | 51.821990 | Not logged as one interval | Not logged as one interval |
| Existing AgentX first original request HTTP TTFT, seconds | No request receipt in the retained attempt | 0.925369572 | 1.647833957 |
| Existing Strata loading log components, seconds | — | — | 0.2; 0.9; 1.1; 0.53; 0.3; 21.4 |
| Existing Strata mapped pinned cache complement phase, seconds | — | — | 10 |

The SGLang first-request source is
`bench-agentx-27b-sglang-mtp-sample20-1795873796692119683`, commit `52bbeb3fe`.
The Strata sources are
`bench-agentx-flash-strata-sample20-1795872335198779068`, commit `a51c9c973`.
Their five original request rows were compared directly with the current frozen
sample20 rows, including text, input/output lengths and arrival offsets. The
engine model configuration matches apart from absolute versus relative script
and corpus paths and the selected observation environment. Both use the original
30-second request timeout and closed clients. These two sources are uninstrumented
baseline receipts; they do not supply CUDA initialization or per-graph
memory measurements. Loader components remain separate and are not summed into
a model-loading wall interval.

The previous suite required `perf-done.json.stages` but had no producer for it.
`eval/bench/stages.py` now reduces the existing CUPTI graph inventory, the
supplementary runtime observation files, engine logs and original HTTP rows.
`eval/perf.py` publishes these fields even after interruption; the suite also
reduces the files after its child exits and stores them in its committed summary.
The suite's `baseline_stages` retains every source observation and identifies
the selected receipt for each field. Original missing-output lists and outcomes
stay on their original receipts.

`eval/bench/observer/stages.rs` forwards the existing CUDA 13 runtime entry points
used by the retained Strata executable and PyTorch `libtorch_cuda.so`:
initialization, pinned allocation/registration, stream capture and the three graph
instantiation variants. It forwards arguments and return values, preserves capture
mode and graph contents, and adds no explicit stream/device synchronization calls. Device-free-memory queries bracket the
capture/instantiation interval outside capture and CUPTI callbacks. Per-graph
records retain both samples and their signed difference. Aggregate reservation
uses the first capture's free-before and last instantiation's free-after; it does
not add overlapping deltas. These samples include shared-pool reservation, driver
graph storage and intervening allocations, rather than graph metadata alone.
Strata reuses its logged pinned-cache complement allocation, pinning and population phase (10 seconds, engine precision). Other pinned observations use allocation/registration API wall time, excluding CPU memcpy; the boundary is retained per source.
Initialization is the union of each process's first successful device-count and
device-selection API intervals. CUPTI graph entries with no corresponding runtime
observation remain listed with missing time/memory.

The existing 900-second RQ5-M1 batch is retained. One remaining M1 baseline gets
840 seconds plus the existing 60-second margin. Cross-runner committed history
records whether a guest was actually launched for that stage request. Each
baseline gets one scheduled missing-stage attempt; preparation errors do not
consume it, and a censored guest attempt does not silently repeat. Subsequent
batches advance to the other two baselines, then resume the Linux Image control
with its existing 840-second allocation. No frozen scene JSON, engine argv,
readiness timeout, corpus length, request timeout or measurement outcome was
changed. No device, guest or workflow was manually started.

The supplementary cdylib is published in place as
`/workspaces/core/vllm-8b-capture-tool-r7/stages.so`. The existing read-only xfer
publishes that observer directory as `modelos-assets/timeline-observer/` through its existing persistent assets root; input provisioning
can obtain both observer libraries and the original observer metadata there.

Host validation includes the four os/models ordinary/kernel no-run checks and
the real x86_64-unknown-none release role build. The 33 focused submission,
identity, report and lifecycle tests have identical names and outcomes to the
baseline. A versioned fake libcudart verifies unchanged API arguments/results,
failed instantiation followed by retry, all three instantiation entry points,
three capture records and three 320-byte deltas. These are CPU seam tests, not
device measurements. Both runner dry-runs resolve without a preparation error,
start no GPU and retain the 900-second hard bound. A history simulation advances
through the three stage attempts and back to the Linux control.

Full initialization/staging/graph stage numbers still require those scheduled
RQ5-M1 guest receipts. They are not filled from CPU seam tests or estimated from
component logs.
