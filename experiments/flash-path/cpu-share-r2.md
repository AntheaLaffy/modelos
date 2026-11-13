# Strata CPU share on the Flash prompt path

2026-11-13; same-build affected-subset comparison, `PF_MEASURE=0`.
This is not the final c1/c4 floor confirmation.

The completed `share-r2` chain interleaves auto and fixed450 three times.
Each job uses the existing `flash-sharegpt-c1-cpu-share-{auto,fixed450}` scene
and five distinct prompts from `bench/corpora/flash-sharegpt-5.jsonl`, producing
128tokens/request. Both arms use the repaired32-slot ring, input lifetime,
CPU join, full reset and actual GPU timing from the same canonical build.
The sole difference is CPU-share policy. Build and every job used the normal
locks; every submitted job passed the official dry-run first.

| Arm | Job TTFT p50, ms, in order | Median of three job p50s | Job TPOT p50, ms, in order | Median TPOT |
|---|---|---:|---|---:|
| Strata auto | 555.462016 / 546.000165 / 657.194141 | **555.462016ms** | 8.301485 / 8.290702 / 7.468489 | **8.290702ms** |
| fixed450 | 644.605037 / 630.484954 / 671.370012 | **644.605037ms** | 7.500600 / 7.509953 / 7.480234 | **7.500600ms** |

TTFT decreases **13.829%** at that aggregation boundary. Each adjacent pair
favours auto by89.143/84.485/14.176ms; the unpaired distributions overlap.
TPOT increases **10.534%** at the same aggregation boundary. Output streams
and speculative decode work differ, so the TPOT change cannot be attributed
to prompt scheduling alone. This is evidence for the prompt policy, not a
claim of improved aggregate serving throughput. The goals remain<=186.47ms
TTFT on the full c1 scene and>=147.70tok/s on the full c4 scene.

All six receipts pass, all30requests complete, all3840outputtokens are
present. Each prompt prints `PREFILL_TIME status=0`. All1380 GPU Expert
intervals are valid; auto additionally has690 valid whole-wall samples and
zero wall/timestamp errors. Full reset remains147copies/464,517,508B in all
arms. No guessed per-cell bound is enabled.

| Arm/run | Mean `PREFILL_TIME` over five prompts, ms | Sum copy bytes over five prompts | CPU Experts over five prompts |
|---|---:|---:|---:|
| auto1 | 451.697 | 7,922,795,520 | 11,548 |
| auto2 | 443.768 | 7,936,056,320 | 11,648 |
| auto3 | 549.777 | 7,631,155,200 | 11,782 |
| fixed1 | 543.266 | 17,475,962,880 | 6,919 |
| fixed2 | 531.895 | 17,475,962,880 | 6,919 |
| fixed3 | 574.406 | 17,475,962,880 | 6,919 |

Reported copy bytes decrease55.196% over the15prompts/arm; they include the
CPU result uploads as well as Expert transfers. This is traffic accounting,
not a separately measured CE bandwidth. Each auto job's gate is on in229/230
sample rows, with220 shared-arm samples; opposite-arm probes remain active.
CPU c and GPU g use separate pool-work/Expert-span boundaries, and the GPU
span ends before the CPU join. These figures do not make the whole GPU span
pure arithmetic or isolate the remaining compute floor.

The standard scene has no independent exact-stream oracle: every job
reports `exact_gate_unavailable=5`. Its zero `mismatched_complete_streams`
therefore cannot be used as proof of token parity. Actual observed IDs give:

| Comparison | Exact requests | Differing IDs /640 |
|---|---:|---:|
| auto1 vs auto2 | 2/5 | 221/640 |
| auto1 vs auto3 | 3/5 | 142/640 |
| fixed1 vs fixed2 | 5/5 | 0/640 |
| fixed1 vs fixed3 | 5/5 | 0/640 |
| auto1 vs fixed1 | 3/5 | 140/640 |
| auto2 vs fixed2 | 3/5 | 124/640 |
| auto3 vs fixed3 | 4/5 | 6/640 |

Differences are reported without an identical-token gate, as requested for
Strata's adaptive CPU/GPU split. No new numeric-parity or quality claim is
made from successful completion alone.

Evidence is retained at
`/workspaces/modelos/jobs/bench-flash-share-strata-r2-{auto,fixed450}-ab-{1,2,3}`:
`done.json`, `perf-done.json`, `requests.json`, `requests-observed.jsonl`,
`profile.json`, and `guest/eval-boot.log`. The driver and derived aggregate
are `/workspaces/.agent-state/lanes/ws/dma/share-r2.py` and
`share-r2-analysis.json`. Build source was `84f466ba`; producer ABI repair
`4da838ec` is included. The failed r1 activation is retained separately and
contributes no timing sample.

The next production policy is auto: it follows the actual Strata runtime
and improves the requested prompt metric. The fixed450 control remains
selectable through the existing knob. Next work removes diagnostic output
from the production critical path while retaining per-prompt timing/error
counts, then separates shared preparation, GPU Experts, draft cells and
submission/readback costs. The final c4 run must establish throughput;
this c1 subset does not do so.

Implementation following this result (not measured by the r2 table):
`d84a851f` selects auto by default and replaces production per-layer console
output with per-prompt stage/sample/error aggregates. `4a937338` publishes
QMD/argument descriptors at the front of the independent CE queue, then
Expert transfers. The compute queue acquires LIST before reading them.
This removes the separate descriptor submission/host wait from each of the
49runs; the non-CE fallback retains that sequence. Existing D/C ring reuse,
CPU-X-before-combine, and both completion tickets remain in place. Historical
run-start gaps motivated it, but their size is not a measured saving.

`02bdaff6` drains both stream tickets before model teardown, retains uncertain
tickets/readback storage, and retires the previously omitted CE/CPU scratch
objects after quiescence. `1c53eeac` preserves a pending H readback on timeout.
Actual-function CPU regressions cover LIST-first publication, descriptor-only
runs, no Expert-CE X wait, no extra CE-path host upload wait, incomplete/error
retirement, and no command-storage reuse until both streams drain. One
standard affected scene will check the combined batch; it is not another
3+3 or the final c1/c4 confirmation.

New stage counters are host intervals: `upload_ns` covers the serial
fallback upload/wait (near-zero bookkeeping on CE), `post_ns` covers CPU
publication, `complete_wait_ns` starts after CPU tasks, `cpu_work_ns` is
pool work, and `draft_ns` is the separate draft-cell path. `gpu_expert_ns`
is a GPU timestamp span before the CPU join and overlaps host CPU/work/wait;
it must not be added to those host counters as independent work.

## Phase budget from the retained r2 timestamps

The original auto logs contain matching46 GPU-Expert and46 eligible-layer
wall intervals per prompt. The wall begins before route readback and ends
after CPU output upload/before combine; the GPU-Expert interval is nested
inside it. Their sums therefore separate elapsed regions of this compute
stream; they do not identify pure kernel execution.

| Auto run | Mean prompt ms | PLE fetch ms | GPU Expert span ms | Eligible wall minus Expert ms | Remaining prompt ms |
|---|---:|---:|---:|---:|---:|
| 1 | 451.697 | 13.596 | 184.911 | 79.913 | 173.277 |
| 2 | 443.768 | 13.866 | 177.934 | 80.992 | 170.977 |
| 3 | 549.777 | 14.720 | 250.457 | 89.487 | 195.113 |

“Remaining” is prompt total−PLE fetch−eligible wall. It includes attention,
routing, first resident-only layers, descriptor/host work, draft cells and
instrumentation; it is not a kernel-time total. Eligible wall minus Expert
includes readback, shared preparation, host planning and CPU join, also not
pure CPU time. These are means of the five retained prompts in each run.
The derived rows are retained in `dma/share-r2-phase-budget.json`. Quiet
counters now retain explicitly paired wall/GPU sums by matching layer,
so a future run need not infer matching interval sets from verbose logs.

The first stage-accounting job, `bench-flash-prompt-stages-r1`, built
successfully but failed before generation: default-model unload returned404.
The new control inventory exposed a positive `instance` on the default row,
which the adapter interpreted as a named unload route. Runtime repair
`2e06bc5d` restores stable default/unloaded-Flash rows and distinct copy IDs;
adapter repair `23e7d31e` selects the supported control routes. The failed
job contributes no performance sample. Its raw data stays; the next affected
scene uses a new r2 name and rebuilds with those repairs.
