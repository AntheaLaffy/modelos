# RQ1 request stages and RQ2 lifecycle CDFs from retained logs

Extraction: 2026-12-03, from the result index at `b209c7f0d`. These are derived
records of existing jobs. No GPU, guest, baseline, benchmark window, repeat count,
deadline or experiment definition was changed. Every job retains its recorded
commit and conditions; the extraction commit is not its execution commit.

The four JSON files are:

- [`rq1-stage-breakdown-20261203.json`](../../results/rq1-stage-breakdown-20261203.json):
  one summary per small-model count/rate/SLO scene, original conditions, SLO
  totals and per-model populations, source paths and sizes, stage coverage, and
  host spans. It also retains engine aggregate counters separately.
- [`rq1-request-stages-20261203.json`](../../results/rq1-request-stages-20261203.json):
  request rows with the column names in `columns`. The source row order,
  request index, case/model identity, completion, HTTP status and error are
  retained. There are 90,053 rows in 28 jobs with request files, including
  31,656 complete rows and 32,193 rows with a first token. Four selected jobs
  have no request file; their populations and latency measurements stay absent.
- [`rq1-lifecycle-cdf-20261203.json`](../../results/rq1-lifecycle-cdf-20261203.json):
  guest-clock restore intervals, stage intervals and park intervals from the
  same 32 jobs, with source log line numbers. There are 959 observed restore
  operations, 937 recorded restore totals, 4,575 stage intervals, and 1,070
  park starts, of which 1,069 have a recorded end. Partial operations remain
  in the output with a null total or end. CDFs are separate for each job,
  Instance, operation and stage. Events include job setup and response drain;
  they have not been assigned to a host arrival window.
- [`rq2-lifecycle-cdf-20261203.json`](../../results/rq2-lifecycle-cdf-20261203.json):
  every retained `bench-activation-modelos-*/activation-cost.json` (57 jobs,
  229 sample records: 216 ready durations and 215 first-token durations), plus
  every retained `bench-*/parking.json` (three jobs, three sample records;
  one job has an empty sample list). All 57 activation files record disk
  storage. Host control-to-ready/first and guest park/wake stage distributions
  remain separate. Jobs without an index row retain their own `done.json`
  commit when present; absent provenance fields stay null.

## Selection and stage boundaries

For RQ1, read `results/index.jsonl` in its recorded order at the extraction
revision. Match the small-model `bench-rq1-{count,rate,slo}-...-modelos` jobs,
including fixed-share and `window300` variants. Strip only the final numeric
job suffix and take the last index row for each exact scene. Do not substitute
an older run when the selected job has no request output. The default count-8
point also supplies rate 0.5 and SLO scale 1.0; it is not counted twice.
Baseline receipts and large-model jobs are outside this small-model table.

A request partition needs arrival, activation start/end, prefill start/end,
first/last output and completion boundaries connected to the same request and
clock. These retained client rows have no owner request/handle identifier.
The serial log's session/request/handle values have no recorded mapping to
client `case_id`/`request_index`, and there is no recorded host/guest clock
transform. Prompt length or request ordering is not used as that mapping.
Consequently `queue_ns`, `activation_ns`, `prefill_ns` and `decode_ns` are null
for all client rows. The stage summaries report an observed sample count of
zero and null latency statistics, not zero-duration stages.

The available client timeline is reconstructed in nanoseconds relative to
that job's load-generator base, using the original definitions of
`Request.ttft`, `Request.tpot` and `write_observed` in `eval/loadgen/client.py`:

```text
due      = due_offset_ns
dispatch = round(due + dispatch_us * 1,000)
first    = due + round(ttft_ms * 1,000,000)
last     = first + round(tpot_ms * (output_tokens - 1) * 1,000,000)
end      = done_offset_ns
```

`first` requires an observed first token. `last` requires a complete stream
with more than one output token. The `observed_first_to_last_ns` span measures
client-observed token delivery, including gaps between SSE events; it is not
GPU decode time. `observed_first_to_end_ns` additionally includes response
completion/drain. The stream's terminal response is not its last token.
Single-token streams do not receive a zero decode sample. All missing values
remain null; no missing interval is recovered by subtracting unrelated counters.
The printed millisecond values are inverted with nearest-integer ns rounding.

For every row with a first token, subtract `first` from its original absolute
`first_token_monotonic_ns`. This gives one common host base per populated job;
the 28 bases and their row counts are recorded in `host_epoch_candidates`.
This relates client boundaries to each other and does not relate them to the
guest clock. Host span percentiles use only the stated observed samples, with
nearest rank `ceil(p*n)`; they do not replace the original offered-population
TTFT percentiles or `scaled_slo`, which are copied with their original totals.

Engine `prefill_step_ns`, `decode_step_ns`, device, compose, submit and poll
counters are retained as aggregates. Some overlap or describe batches, and
none is added to a client request's phase partition. Dispatch delay also
remains a client dispatch measurement, not owner queue time.

## Lifecycle distributions

Decode serial `t=`, Instance, ticket and numeric timing fields as hexadecimal.
`ROLE_IMAGE activation_stage` supplies explicit `start_ns`, `end_ns`,
`elapsed_ns` and cumulative `step_elapsed_ns`. Group by job, Instance and ticket.
`activation_total.elapsed_ns` is the restore owner's prepare-through-Ready
wall duration. The historical producer (`os/engine/image_activation/owner/mod.rs`
and `os/image/activation/timing.rs`, for example at `38c09de86`) emits these
stages for a restoring Instance. It does not emit an initial-boot activation
sample through this path. These intervals include scheduling and poll gaps;
they are not CPU or DMA-only costs. An omitted stage has no sample, rather
than a zero duration. `step_elapsed_ns` is cumulative and is never added to
the stage durations or to the total.

For park, pair `ROLE_IMAGE park_begin` and `parked` for the same Instance in
serial order, and subtract their guest `t=` timestamps. This is a serial
observation interval and includes logging overhead. Every matched pair and
partial start retains its source lines. The RQ1 restore and park distributions
are available from the RQ1 jobs, without claiming a per-client-request join.

For disk activation, use `activate_to_ready_ns` and
`activate_to_first_token_ns` from each `activation-cost.json` sample. The host
boundary is the control POST through observed Ready or first HTTP token;
it includes control transport, polling, client launch and fresh prefill.
Keep the completion observation brackets beside the durations. An empty
sample list or a missing completed sample is retained as such.

For park/wake receipts, use `park_to_retained_ns` and `wake_to_ready_ns` for
host CDFs. Keep `park_profile` and `wake_profile` separately for guest total,
submit, copy, map, fence and ready CDFs. Those profiles are the already-recorded
per-cycle counter differences; no lifetime aggregate is divided into invented
per-operation samples. The receipt's `phase_boundary` is retained alongside
each sample.

Every CDF uses the empirical distribution `F(x) = count(duration <= x) / n`.
The JSON gives one point for every distinct duration as
`[duration_ns, cumulative_samples, fraction]`, preserving ties. Missing
values do not enter the numeric CDF; `n`, the sample records and null fields
show its actual population. A series with no measured duration has `n=0`,
empty points and null percentile/min/max values. Jobs, Instances, clocks,
storage types and stage boundaries are never pooled.

The historical two-cycle receipt
`bench-headline-qwen4-parkwake-1794615686394645174` at `8d5d2c3b5` contains these host durations:
park 63,096,417 and 67,773,828 ns; wake 45,623,204 and 45,542,986 ns. Its
park and wake CDFs each have fractions 0.5 and 1.0. The other one-cycle receipt
stays a separate distribution. This table does not supply 27B/Flash lifecycle
stage samples: none of the retained activation-cost files names those models.

## Small-model coverage by recorded scene

Each row below is a distinct execution condition. `Rows` counts records read,
not successful requests. `Restore` and `Park` count measured lifecycle totals;
zero here means no such recorded sample, not a latency of zero. The request
phase fields remain null in every row.

| Scene (without rq1 prefix) | Run commit | Rows | Restore | Park |
|---|---|---:|---:|---:|
| count-12-fixed-modelos | `442db56e0` | 3600 | 0 | 1 |
| count-12-fixed-modelos-window300 | `d2bc138fe` | 1866 | 12 | 13 |
| count-12-modelos | `0a24aac82` | 0 | 20 | 25 |
| count-12-modelos-window300 | `b7da93ea1` | 1866 | 24 | 35 |
| count-16-fixed-modelos | `539d852d2` | 0 | 0 | 0 |
| count-16-fixed-modelos-window300 | `b8ffd4896` | 0 | 0 | 4 |
| count-16-modelos | `62ce40255` | 4800 | 0 | 6 |
| count-16-modelos-window300 | `44afd6e4c` | 2485 | 9 | 24 |
| count-2-fixed-modelos | `5845c9ef6` | 600 | 1 | 1 |
| count-2-modelos | `38c09de86` | 600 | 3 | 3 |
| count-4-fixed-modelos | `2b6c37a14` | 1200 | 0 | 2 |
| count-4-modelos | `935feb19f` | 1200 | 8 | 9 |
| count-6-fixed-modelos | `57e793386` | 1800 | 0 | 1 |
| count-6-modelos | `7b96ce9b0` | 1800 | 4 | 5 |
| count-6-modelos-window300 | `eec8f2f14` | 969 | 0 | 2 |
| count-8-fixed-modelos | `d3d4b540c` | 2400 | 0 | 1 |
| count-8-modelos | `45aa71acd` | 2400 | 0 | 2 |
| count-8-modelos-window300 | `0c1fc8025` | 1267 | 0 | 2 |
| rate-0_125-fixed-modelos | `29306453c` | 600 | 238 | 245 |
| rate-0_125-modelos | `ea647ae6d` | 600 | 43 | 47 |
| rate-0_25-fixed-modelos | `68a1c96df` | 1200 | 167 | 173 |
| rate-0_25-modelos | `7df6800d5` | 1200 | 0 | 2 |
| rate-1-fixed-modelos | `8142e00bc` | 4800 | 49 | 56 |
| rate-1-modelos | `c4c449608` | 4800 | 16 | 21 |
| rate-2-fixed-modelos | `d72c92482` | 9600 | 28 | 34 |
| rate-2-modelos | `534b558d7` | 9600 | 13 | 18 |
| rate-4-fixed-modelos | `c0f33b511` | 0 | 141 | 146 |
| rate-4-modelos | `b0d35d5fa` | 19200 | 21 | 27 |
| slo-0_3-fixed-modelos | `ebfa8f6f9` | 2400 | 59 | 65 |
| slo-0_3-modelos | `8ecb18f79` | 2400 | 2 | 10 |
| slo-0_5-fixed-modelos | `619eeacbd` | 2400 | 65 | 72 |
| slo-0_5-modelos | `91ca59f44` | 2400 | 14 | 17 |

## Validation and remaining fields

All request identities, outcomes, host boundary equations and lifecycle
intervals were compared with their retained source files. The 937 completed
restore operations have contiguous recorded phase boundaries whose elapsed
sum equals their own recorded total. CDF point ordering, cumulative counts,
fractions and denominators were checked against the serialized samples.
The four `os`/`models` host no-run builds (default and `kernel`) and the actual
`x86_64-unknown-none` role build passed. Existing load-generator summary and
RQ1 plotting tests were run; no tests or production source were added.

The missing per-request activation/prefill/decode boundaries, client/owner ID
mapping and host/guest clock transform remain explicit null fields. No new
27B/Flash/8B activation sample, RAM activation receipt or matching large-model
park/wake stage receipt is produced here. The underlying jobs, measurements
and logs remain in their original locations. The frozen evaluation plan and
paper are unchanged.
