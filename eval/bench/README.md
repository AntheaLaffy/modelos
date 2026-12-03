# bench

## What it is

Scenes, the runner that executes them, and the tables they produce. One
experiment is a scene; the manifest names the data it loads; a run writes a job
directory whose rows the tables read back.

## Public interface

```sh
./modelos bench list                    # the manifest
./modelos bench run <scene>             # dry-run first with --dry
./modelos bench index                   # add finished jobs to results/index.jsonl
./modelos bench report <table>          # render a table from the rows
```

| Path | What it holds |
|---|---|
| `bench.py` | The runner and the manifest reader |
| `manifest.toml`, `data.toml` | The scenes and the data each loads |
| `scenes/` | One scene per experiment |
| `corpora/` | The prompts a scene replays |
| `tables/` | Rendered tables |
| `agreement.py` | Checks that two runs agree before a number is published |

## Depends on

`eval/` for the guest and the job, `tools/paths.py` for host roots, and the one
GPU lock. The benchmark settings themselves are the operator's; a lane does
not change them.

## Test

Dry-run any scene before submitting it (`./modelos bench run <scene> --dry`);
the harness tests are in `tests/test_bench*.py`.

## Hourly device batches

`device-bench.yml` runs `suite.py --part` on g485 and lab, rotating each UTC hour
through `RQ1-small`, `RQ1-large`, `RQ4`, `RQ2`, `RQ3`, `RQ5-M1`. RQ1's 45 minutes
are split into 20 and 25 minutes; RQ4 has 25 minutes, the other parts 15 each.
Each CI job stops at 30 minutes including setup. The frozen full-suite invocation
and `docs/osdi/experiments.md` remain unchanged.

Hourly RQ1-small rotates its thirteen original points, pairing each selected
point with its fixed-share twin in one guest. The original dispatch timestamp
selects the pair in six-hour steps, including retries; `rotating_points` records
all 26 windows. Each pair has the same 1140-second cap, eight-second arrival
prefix before batch scaling and one repeat.
Rate points scale that duration by 0.5/rate, retaining the original arrivals:
low-rate windows include every intended model without multiplying the request
count at high rates. The resulting prefixes are 7.6 seconds for count/SLO
points and 30.4/15.2/3.8/1.9/0.95 seconds for the five rate points.
The pair shares the build, startup and cache state; each window applies its own
Instance bindings and quotas. A late build no longer restarts every dispatch at
count-2 before it can reach any rate or SLO point. Refreshing the four native
Image records uses one host compiler invocation, followed by the same per-Image
record generation and in-place publication. Original request lengths, response limits, model
counts, rates and SLOs stay with the point. Raw observations retain failures in
the offered denominator. Capacity is the largest count with every intended
model represented and at least 90% per-model attainment in a complete window;
missing models or interrupted windows supply no capacity observation.

`rq1-count-2-aegaeon` runs "Aegaeon's policy, reimplemented" on the existing
vLLM 0.30/kvcached stack, with serial logical prefill/decode phases on one GPU.
The original count-2 requests, model IDs and SLO are shared with ModelOS. Before
replay, parked workers generate four native output tokens per model, crossing KV-only
and weights park/restore. The job keeps `lifecycle/model-0/costs.jsonl` with raw
RPC timings/outputs and `costs.json` with the resulting estimates. Decode and
switch costs use singleton observations; prefill scales from one observed
prompt, without batch/context fitting. These are preparation/function inputs,
separate from replay/SLO measurements. The frozen full-suite plan retains the
300-second baseline and 660-second large-model caps. Existing baseline receipts
are reused, including failed attempts and missing files; reuse never reruns them.

Hourly RQ1-large assigns one of its six original points to g485 per dispatch,
rotating by the original dispatch timestamp in six-hour steps, including retries.
`planned_jobs.rotating_points` retains the whole rotation. The selected point
gets 1440 seconds when all baselines have receipts, with 60 seconds left within
the 1500-second batch. Its five requests per Instance, long contexts, response
limits, SLOs and model bindings remain unchanged. This avoids sharing 660 seconds
between a build and six complete closed replays. The lab's corresponding dispatch
runs RQ1-small and reports that actual batch name: every RQ1-large point includes
Flash, whose disks stay on g485. Small-model baselines are labelled by their
original scene; they do not supply a matched large-model comparison. No new
device run is dispatched to confirm this change. The other lab batches also
select their non-Flash scenes before input provisioning; g485 retains every
Flash scene in their existing portions.

Hourly batches keep every figure point and original request length. They shorten
arrival windows, use one repeat, and proportionally shorten job caps where needed.
RQ4 replays AgentX and the W2 Poisson rates directly, without the old fixed-shape
closed loops or Flash functional prompts. Its hourly W2 windows use the original
two-second source-arrival prefix at every rate; the full suite keeps ten seconds.
Both five-request AgentX samples and all labelled W2 points remain. Existing baseline receipts are cited;
prior hourly summaries also supply baseline references and RQ1/RQ4 source jobs.
Each job is dry-run before submission. Budget termination is recorded separately
from completion. `results/bench/` summaries name the RQ portion, source commit,
runner, job paths and reused receipts; the original jobs and logs stay on disk.
The hourly RQ4 native Flash/27B jobs select the existing `--trace` builder option.
Each suite job copies actual `cargo_features` from its frozen `inputs.json`
build/runtime and retains requested `build_options` beside the raw job directory.
Missing inputs remain null; trace does not add a scene or alter request lengths.
Use the next scheduled hour to verify a change; do not dispatch another device run.

RQ3 on g485 allows 90 seconds for the first off/copy point of each model and
70 seconds for the other points, including preparation. These are independent
timeouts, not reservations: every point spends actual elapsed time against the
same 900-second deadline. Their sum is not rescaled into 38-second caps. Lab
retains eight 105-second caps. The two-second observation windows, requests,
repeats and all point/figure definitions remain unchanged.

RQ4's frozen AgentX sample20 corpora and sample manifests are regular files in
Git, so both runners read the same original bytes without external corpus
symlinks. Lab suite jobs use CPUs 0–23: Flash's unchanged offload profile needs
20 guest vCPUs, alongside host I/O CPUs 20–23. The lab device lock still
serializes suite execution.

Before the batch timer starts, `device-bench.sh` provisions every selected
scene's declared inputs, including suite-added W2 corpora and boot input trees.
Missing symlink targets are downloaded to their canonical paths from the
read-only `http://10.42.10.49:18485/` transfer (`MODELOS_INPUT_XFER` overrides it).
Existing files remain in place. `suite/inputs.json` records the per-scene input
list and all missing paths; preparation and all job dry-runs finish before the
first job starts. Missing inputs stop the batch before GPU work.

Every attempted CI batch uploads `device-bench-<runner>-<run>-<attempt>` even
when the suite fails. Download it with `gh run download <run> --name <name>`
and extract `device-bench.tar.gz`. It includes suite/submission logs, guest
logs, stderr, job JSON/JSONL receipts and existing files named by
`missing_outputs`. `manifest.json` maps archive members to original paths,
including absent paths. Copies are capped at 256 MiB total and 8 MiB per file;
larger files carry original head/tail byte ranges, with omissions recorded.
Runner originals remain untouched. Artifacts are retained for 30 days.

RQ2 uses one fresh guest per cold-start point in the hourly subset. The 27B
cold start and activation jobs get 210 and 120 seconds; Flash gets 180 and 120
seconds, followed by a 210-second session job. This keeps each model's jobs
together, so its cold build is followed by activation before switching inputs.
With the existing vendor receipts reused, caps total 840 seconds plus 60 seconds of margin. The activation jobs
use one sample of their existing original wake corpus and retain the park/wake
submit, copy, map, fence and ready counters in `activation-cost.json`.
Baseline receipts are referenced even when files are absent; missing filenames
remain in the report and are not rerun. Lifecycle baselines are read from
`lifecycle/activation.json` and `lifecycle/idle-cost.json`. Submission logs mark
the build/submission lease wait and the builder invocation before guest submission.

RQ2 also schedules the existing 27B sleep1/2 long-context scenes and Flash
Strata sessions20 once when they have no receipt. Strata serializes the same
76 turns at N=1; native Flash keeps N=1/2/4 windows. Original lengths, tool
gaps and session dependencies remain. Full-suite cold starts use three fresh
guests; hourly batches use one. Other than g485 RQ3, full and hourly parts share
the existing cap scaling, reserving 60 seconds per part. The itemized coverage and remaining
baseline/measurement gaps are in `results/suite-coverage-20261203.json`.
Recorded LithOS-related function failures and KTransformers source support
limits remain references; their absent performance scenes stay unavailable.

The original Flash sessions20 corpus and manifest are stored in Git, preserving
all 76 turns, lengths, dependency edges and tool gaps across both runners. Each
N=1/2/4 window observes 15 seconds in the hourly batch (30 in the full
suite), keeps interrupted request/session snapshots and drains disconnected requests before the next N. Every original turn remains
in the job denominator. Partial windows remain incomplete and fail the original
full-output checks; their first-response observations and session misses survive
instead of preventing later N windows from running.

RQ5 source controls retain their capability-only configuration: suite repeat and
window fields belong to serving replays. This keeps Linux/CUDA Image inference
independent of a ModelOS runtime build. Flash attaches the original parts Image
and its original source pack read-only and reads its tokenizer from the Image.
Both controls record per-request token timing, owner-thread hardware cycles,
observed process threads and guest interrupt deltas; missing measurements remain
missing in the per-model RQ5 report. Baseline reuse reads both runners' reports,
retaining original commits, outcomes, censoring and missing files.

M1 reuses each measured stage, including the original loader components and
recorded AgentX first-request TTFT. Loader components stay separate: their sum is
not substituted for a wall interval. `evidence/m1-*-stages-sample20.json` records
these values and their original files, lines and commits. `baseline_stages` in
the suite report links every selected field to its receipt; original incomplete
attempts and their outcomes remain alongside it.

The missing stage attempt runs once per baseline, across both runners' history.
Each scheduled RQ5-M1 batch gives its first remaining M1 baseline 840 seconds,
with the existing 60-second margin. The next scheduled batch advances to the
next baseline even if the attempt is censored. After those three attempts, the
same-Image 27B and Flash Linux controls share the unchanged 840 seconds
(660 and 180 seconds). Engine argv, readiness timeout, request
lengths and request timeout stay frozen. No manual device job is required.

The supplementary runtime observer in `observer/` is loaded beside the existing
CUPTI observer. It forwards original initialization, host allocation/registration,
stream capture and graph-instantiation calls. Memory queries run outside capture
and CUPTI callbacks. Per-graph records retain both free-memory samples; aggregate
memory uses the first/last samples rather than summing overlapping deltas. This
observes capture-time reservation including shared pools and driver storage,
not graph metadata alone. Strata retains its logged pinned-cache complement phase; other pinned staging
observations measure allocation/registration API wall time, excluding CPU memcpy. CUPTI's graph inventory keeps any unobserved
entry points explicit. `stages.py` publishes fields into `perf-done.json` and the
suite summary, including after interruption; unobserved fields remain missing.

Build the supplementary observer with `cargo build --release --manifest-path
eval/bench/observer/Cargo.toml` and publish its cdylib as `stages.so` beside the
selected `capture.so`. The input provisioner transfers this sole published
observer directory through the read-only `modelos-assets/timeline-observer/` xfer entry.
M2/M3 use the retained CPU trace-analysis receipts in `evidence/`, with their
original commit and paths, so lab does not need another copy of the input traces.

At batch completion, `figure_numbers` in `suite.json` (and the copied
`results/bench/*.json`) records one row per measured point/window: RQ, model,
commit, job, corpus, timing boundary and metric sources. Raw stage samples use
seconds and nearest-rank P50/P99 with an arithmetic median and sample count.
Replay TTFT/TPOT retain the receipt's milliseconds and offered denominator;
medians are calculated only when all request observations exist. Scalar SLO,
capacity, jobs/hour and counter values have null distribution fields. Capacity
requires every intended model at 90% attainment; partial windows retain their
original receipts. Each metric cites the strongest existing matching baseline
and selection statistic (P99 for RQ3 TTFT, P50 for other latencies, the scalar
value otherwise). Model, point family, corpus basename and SLO scale match;
original boundaries and commits remain attached. No baseline is rerun, and an
absent measured match stays empty.
