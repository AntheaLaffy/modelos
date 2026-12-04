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
python3 eval/bench/paper_summary.py      # committed paper receipts and coverage
```

`paper_summary.py` reads `results/bench/*.json` (including the baseline campaign),
the M1–M3 evidence and the committed M4 host-readiness receipt. It writes
`results/paper-summary-20261204.md` with each frozen figure coordinate's latest
and best recorded values, matching strongest baseline, original commit, sample
count and missing fields. It never runs a benchmark. Receipt inventory and
baseline scene coverage keep unmatched observations visible. Coverage counts
available coordinate/metric pairs; unknown values, commits and sample counts
stay missing. Run its selection tests with
`python3 -m unittest eval.bench.test_paper_summary`.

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
separate from replay/SLO measurements. The native full-suite large-model cap remains 660 seconds. Complete successful
baseline receipts are reused. Failed attempts, censoring and missing fields do
not suppress the quote 667 supplemental queue; raw attempts stay recorded.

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
Both five-request AgentX samples and all labelled W2 points remain. Complete successful baseline receipts are cited;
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
Native caps total 840 seconds on g485 (330 on lab). Hourly RQ2 runs these
native points first, then pending baselines against the remaining part of the
existing 30-minute deadline. A baseline keeps its scene's whole-run cap, bounded
by that deadline; its 1020-second readiness allowance is not a completion
prediction. Unstarted points retain their budget-exhausted receipt and no launch
marker, so the next scheduled RQ2 slot can attempt them. No native point loses
its cap to a baseline. The activation jobs
use one sample of their existing original wake corpus and retain the park/wake
submit, copy, map, fence and ready counters in `activation-cost.json`.
`perf-done.json` also retains lifecycle samples and joins each replay row's
explicit request ID to guest receive, first submit and first/last output times.
Queueing excludes overlapping activation of that same Instance; prefill spans
first submit to first output, and decode spans first to last output. These are
owner-clock wall intervals, separate from client TTFT/TPOT. Missing observations
remain null. Each window's stage distribution uses only its own request file;
initial activations stay tagged in the samples and are excluded from load-time distributions.
Missing filenames and historical failures remain in the report; incomplete
baseline scenes are eligible for the quote 667 supplement. Lifecycle baselines are read from
`lifecycle/activation.json` and `lifecycle/idle-cost.json`. New park observations
also retain each target park/stop call in `lifecycle/idle-cost.jsonl`; its
`park_target_ns` exports as `deactivate_to_inactive_s`, excluding resource
sampling and active-model startup. Old resource-only rows have no inferred
park duration. Legacy scenes wrapped in a lone `lifecycle` block provision
the same stock init/root/kernel as direct engine scenes. Submission logs mark
the build/submission lease wait and the builder invocation before guest submission.

RQ2 also schedules the existing 27B sleep1/2 long-context scenes and Flash
Strata sessions20 once in the supplemental campaign when they have no complete
successful receipt. Strata serializes the same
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
Measured stages from failed historical jobs remain available to later reports.
Each M1 scene declares both observers, so direct submission and suite submission
capture the same fields; their dry-runs require both published libraries.

The missing stage attempt runs once per baseline in the `remaining-20261204`
supplemental campaign. Each stage capture keeps its original whole-run allowance
(normally 1200 seconds), plus 60 seconds suite margin. Failed or incomplete
historical stage captures do not suppress it. The next scheduled batch advances
after the supplemental launch, retaining its actual outcome. Engine argv,
readiness/request timeouts and request lengths stay frozen.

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
M3 reuses its CPU trace-analysis receipt in `evidence/`. Each batch runs the
CPU-only W3 audit for M2, rather than substituting the older Functions receipt.
`M2` in the committed suite receipt retains replay corpus/model/request-index
links and `lifecycle/resident-resources.json` from ready baseline processes.
NVML bytes retain their checkpoint, process scope and original commit; original
W3 idle fractions remain missing where the source has no completion times.
The existing M4 UVM receipt stays reused; `python3 eval/m4_guest.py --run
/absolute/new-job --dry-run` prints its unchanged command without building or
booting a guest.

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
original boundaries and commits remain attached. A complete successful baseline is not rerun, and an absent measured match
stays empty. Incomplete historical observations remain distinct from the
quote 667 supplemental attempt.

The quote 667 coverage and component inventory is in
`analysis/baselines-once-20261204.md` and
`results/bench/baselines-once-20261204.json`. The manifest's `baseline_part` field
is the only baseline queue. Campaign launch markers are separate from successful
measurement receipts; legacy markers do not suppress a supplement. RQ2 repairs use
the manifest's `baseline_campaign` subdirectory. Complete successful receipts
always take precedence, including the existing 27B llama.cpp cold result.
`baseline_runner` assigns 27B SGLang cold exclusively to lab; other supplemental
scenes default to g485, except the non-MTP 27B vLLM/SGLang W1 controls and
the original 0.6B+27B MPS/time-slicing controls, which run on lab. RQ3/RQ4 keep
native points first and admit a pending control only when its whole-run cap
fits the actual remaining time. Deferred controls retain their once-only attempt
marker for a later batch; they do not consume one on a shortened startup.

W2 baseline scenes run all 18 original rate/length windows in one guest per
engine, using the same recorded-arrival client and exact two-second source
prefix as native hourly W2. `window-N-config.json`, `window-N.json`, raw
observations and `window-results.json` retain each window separately. Figure
export matches the rate as well as model, corpus, SLO and timing boundary.
Native model scenes and their caps are unchanged. Shared chat cold-start requests
now forward the original auth headers and raw text, observe actual usage counts,
and issue their untimed reference only after the first cold response.

The dedicated W2 baseline configurations have a 1740-second whole-run ceiling in
an 1800-second hourly slot. Their 1020-second readiness allowance, eighteen
30-second request deadlines and 87.914 seconds of summed planned arrivals no
longer compete for the former 1200-second ceiling. This is an execution budget,
not a completion prediction; setup or serving that exceeds it remains recorded.
Hourly non-MTP vLLM/SGLang and Strata instead append those exact W2 windows
to W1 in the same boot, inside W1's existing 1200-second cap. Each window
forwards its own open/closed-client pacing and reports partial output separately.
Strata's separate W2 configuration stays available for direct submission.
The native 540/900-second caps, frozen full-suite part budgets, corpora, lengths,
SLOs and engine settings stay as specified. `deferred_jobs` names the rest of
the once-only queue. Historical successful Strata floor receipts are recognized
in their original `values.strata_baseline` block and are not launched again.
Both native and baseline window receipts retain each labelled point in the
index and figure export. Server-reported prefix hits appear as
`cached_input_tokens`; an absent server counter stays absent.

RQ2 figure controls match the model and decision family, retaining each original
corpus, timing boundary and `same_corpus` flag. The 128/1 lifecycle control and
448/16 AgentX activation are visibly different workloads. Flash fresh-Strata
receipts use their target's model identity. The Strata sessions control uses the
same N=1 session ordering as native; it is not selected for N=2/4. Long vLLM sleep
replays retain the first wake observation when later offered contexts fail, with
request due-to-token and activation-call durations reported separately.

XSched, LithOS and KTransformers source/function limitations are retained in
`baseline_status` with the original evidence path and its recording commit;
they are not performance measurements at the submitting commit. The paper
summary lists these statuses and matches the model-specific MPS/time-slicing
controls to the corresponding RQ3 chat family, preserving every other cohort
condition. No unchanged failed external configuration is resubmitted.
