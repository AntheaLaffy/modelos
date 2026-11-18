# eval/replay — Step replay on a null GPU

`docs/design.md` line 71: "the owner loop is deterministic given its completion
events, so a recorded event log replays on a null GPU with a cost table;
scheduling, batching and placement changes are then evaluated in CPU minutes".

This directory is that null GPU. It reads a recorded Flash job, fits what each
Op cost, and replays the job with no device present.

    modelos replay /workspaces/modelos/jobs/<job> --log modelos/eval-boot.log

## Where the recording comes from

Two grammars, both in `guest/eval-boot.log`.

The **old Flash Stages** (`serve/core/engine.c`, `serve/offload/model.c`, the
C path) write one `ROLE_FLASH_PROMPT` line per request, one
`ROLE_FLASH_PREFILL_TIME` and `ROLE_FLASH_PREFILL_STAGES` line for its phases,
one `ROLE_FLASH_DECODE` line per report interval, and one
`ROLE_FLASH_PATCHPOINT` line per (Step, publication, wait). Values are
**decimal**.

The **graph path** (`models/src/flash/runtime.rs`, the Rust path every run
since r150 boots) writes `ROLE_GRAPH_ROUND prepared|fenced|token` once per
Round, through `put_hex`, so every value is a **fixed 16-digit zero-padded hex
field with no `0x`**, including the line's `t=` stamp. `events.rounds` reads
them; `prepared` carries the Round's shape and its start stamp, `fenced` the
device's observation of that Round's fence, `token` its outcome. The role word
itself changed on 11-18 (`5a9b9673`) from the model to the format, so
`ROLE_FLASH_ROUND` (to r155) and `ROLE_GRAPH_ROUND` (r156 on) are both read.

A reader that parses one grammar as the other mis-prices silently: `tokens=10`
is 10 in the Flash grammar and 16 in the graph one, and `0000000000000010`
is the reverse. `events._number` uses the padded width and hex-only letters
to tell them apart; both are pinned by `test_the_two_grammars_print_numbers_differently`.

Neither grammar writes anything for the replay's benefit. Nothing in the guest
changed for this.

## The per-Op cost table: paired device records

`ROLE_FLASH_PATCHPOINT` is the only per-Op cost the guest itself stamps. Each
line is one interval between a producer's publication and the consumer's
observation of it, both clocked on the device:

    step=<u32> kind=<ProgramKind> rows=<template rows> publication=<p>
    point=<wait index> producer=<qmd> consumer=<wait qmd>
    start_ns=<u64> end_ns=<u64> valid=1

`valid=0` means the owner could not observe the pair. That is a gap, not a
zero: `replay.patches` counts those lines in `patchpoints_unobserved` and never
averages over them, because a table that cannot name a gap prices it at its
neighbours'.

The table key is `kind:rows:point`. Two points of one Step measure different
things, and a kernel's cost moves with rows; `step` identifies the observation
rather than the operation, so it is not part of the key. Nothing here is a
fitted kernel time or a completion-spacing estimate: every number is an interval
the device stamped.

Reading `dma-head-smoke-r7` (36 720 records, all `valid=1`, `kind=0`, 255
Steps, 144 points each):

| rows | points per Step | fenced point | other 143 points |
|---|---|---|---|
| 1 | 144 | 0.594 ms | 1.173 ms |
| 6 | 144 | 1.480 ms | 1.507 ms |

The fenced point is the wait where the Program's own output is published, and
it is the only point whose median is above 100 us. The other 143 sum to about
1.2 to 1.5 ms per Step at 3 to 8 us each: that is the owner's handshake around
the kernel, not kernel cost. **Boundary:** one job, one `ProgramKind`; the
records say nothing about speed, only what the device stamped.

A point runs from the producer's release to just before the consumer starts,
so its **length is the device waiting for the host**. The time **between** the
points is the device executing, and it is the first input a cost table needs: a
policy that shortens a wait changes the Step without changing any point's
duration. `events.execution` sums each request's spans minus its point
durations, and `./modelos replay` prints one row per prompt:

| prompt | windows | span | waiting | execution | of span |
|---|---|---|---|---|---|
| 1 | 47 | 989.5 ms | 144.2 ms | 845.3 ms | 85% |
| 2 | 52 | 945.2 ms | 156.8 ms | 788.3 ms | 83% |
| 3 | 55 | 922.5 ms | 149.7 ms | 772.7 ms | 84% |
| 4 | 36 | 942.2 ms | 101.7 ms | 840.4 ms | 89% |
| 5 | 65 | 995.7 ms | 162.4 ms | 833.3 ms | 84% |

Per prompt on `dma-head-smoke-r7` (36 720 records, all `valid=1`), 4.08 s of
the 4.80 s the records span is the device **executing** - 2.80 ms of the
16.00 ms per decode Step executes, 13.20 ms waits for the host. (The earlier
`idle` name had it backwards.) The span itself excludes the owner's poll
outside the first and last point. So the table prices the Ops a policy moves
and leaves the waiting outside it; a replay that adds the table up and calls
the sum a Step would be short by an order of magnitude.

## Four facts the replay has to get right, each measured

1. **A phase line is not a second interval.** `os/platform/profile.h` says so
   at the top ("Elapsed CPU/owner/device intervals overlap"). Summing a request's
   prompt phases predicts 3.2 to 4.1 s where the GPU took 0.87 to 1.42 s;
   `complete_wait_ns` equals `gpu_wait_ns` to within 1% because they are one
   interval reported twice. A prompt is priced at `total_ns`, a decode report
   interval at `step_ns`.
2. **The first token arrives during the prompt, not after it.** On every
   recorded request the observed first token is the prompt's `total_ns` plus 30
   to 41 ms. Adding the first decode window's whole cost overpredicts by about
   the prompt itself. What follows the prompt is a tail, fitted from the job.
3. **`step_ns` spans `windows` windows.** A window's cost is `step_ns /
   windows`. That per-window cost is nearly flat in rows (10.2 to 10.9 ms from
   142 to 380 rows) and moves with the CPU share of routed rows: fitted over one
   236-window deployment, `per_window_ms = 8.08 + 102.5 * cpu_rows / routed`,
   R² 0.81. `route` decides that share, so the replay prices it.

4. **A decode window's `rows` is not its token count.** A speculative window
   emits several tokens per row: on `bench-flash-full-r1-c1` the ratio ran 2.0
   to 3.5, so dividing a window's cost by `rows` overprices a token by exactly
   that factor. Measured per-token ratios against the recording were 0.72 to
   0.89 with rows and 0.86 to 0.99 with `SPECULATION`'s `emitted` count, which
   is what the replay divides by now. The line is emitted only under a
   speculative policy; without it one token per row is the stated assumption.

## A graph run's Rounds

`./modelos replay <job>` prints a Round table when the log has any:

```
 rounds  fenced    median      min       max
     34      34   357.0ms  120.7ms  3448.7ms
steady state (after the first round): 294.7ms

 template  rows  rounds    median
        0     1       2   129.9ms
        2     7       2   432.1ms
        2     8      30   435.8ms
tokens accepted: 2; rounds that moved the sequence: 0 of 34
```

`prepared`→`fenced` is the whole Round on the device, not the sum of its
handshakes, so it is the number a policy change moves and the number to
compare across runs. The first Round carries the slot's Program compile and
its copies and is named separately rather than averaged in. A Round that
prepared and never fenced is reported as a gap and left out of the median.

**E's acceptance, measured.** A recorded run replays on the CPU and predicts
its first token: the Rounds up to the one whose `token` line first accepts a
token are the whole cost of getting there, and nothing outside them is counted.

| job | predicted | observed | ratio |
|---|---|---|---|
| `r155` | 13.47 s | 13.66 s | 0.99 |
| `r156` | 13.77 s | 13.96 s | 0.99 |
| `r157` | 13.86 s | 14.05 s | 0.99 |

Per token, same rule and same source: a Round's `token` field is the id its
acceptance produced and 0 on a Round that produced none, so a nonzero id is a
token and the same id twice is one token re-accepted. Measured after the first
token: **5.273 / 5.263 / 5.269 s** for r155 / r156 / r157 - three runs within
0.2%, and 18 decode Rounds at the ~281 ms steady Round price plus the run's
own tails. These runs emit one token, so the per-token figure rests on one
sample each; a run that decodes further is what makes it a rate.

`test_a_retained_graph_job_predicts_its_first_token` holds the band at 0.9 to
1.1: tight enough to fail if a Round's hex interval were read as decimal
(orders of magnitude, not percent), and the observation is the job's own wall
clock, which includes the host's work outside the Rounds - so 0.99 rather
than 1.00 is the boundary, not a missing term.

On the three retained graph runs (`r155`, `r156`, `r157`), the median Round
is 353.6, 356.1 and 357.0 ms, and steady state 296.6, 297.0 and 294.7 ms:
the 0.6B graph round is ~295 ms and the three runs agree within 1%. The job's
own `fill_us`/`gpu_us` accounting reports ~411-416 ms a round, which is a
different boundary (it includes the host's fill and poll around the fence),
so the two are not interchangeable and neither replaces the other.

## What it predicts

First-token time and per-token time, both compared against the job's own
`requests-observed.jsonl`. A constant fit is printed as such, because a
constant cannot rank a change -- the table says which of its numbers are
predictions.

Over three retained jobs, reproducible with `./modelos replay <job>`:
first token 0.72-1.17x (the worst row is one inflight request, `sg5-0` in
`bench-flash-kv-disk24-r2`), per token 0.86-0.99x.

Per request on `bench-flash-full-r1-c1` after the emitted-count fix: first
0.94, 1.03, 1.05, 0.99, 0.97 and per token 0.96, 0.99, 0.93, 0.86, 0.91.

## Ranking a policy change: `--fit`

`job()` fits the table on the job it replays, so every point sits on the line
fitted from it and the residual is zero by construction. That is a check of
the arithmetic, not a prediction, and it cannot rank anything. `--fit <job>`
(repeatable) fits the table on other runs and holds this one out:

```
./modelos replay <held-out job> --fit <job A> --fit <job B>
```

Measured with the three retained `cpu_share` deployments (auto, fixed 450,
off), fitting on two and predicting the third:

| held out | first ratio | per-token ratio |
|---|---|---|
| `cpu-share-auto-1794545002679603116` | 1.08 | 1.03 |
| `cpu-share-fixed450-1794545850926632007` | 1.09 | 1.00 |
| `cpu-share-off-1794562411936615416` | 0.98 | **0.71** |

The third row is the one to read: with the share off, requests route 11% to
22% of rows to the CPU, and a rule fitted on the two share-on deployments
(2% to 7%) extrapolates. **A linear rule predicts inside the range it was
fitted on.** So each entry carries `x_min`/`x_max`, and the report names the
requests that leave it:

```
3 request(s) route a CPU share outside the fitted range (up to 0.217)
```

Fitted jointly over all three deployments the rule is `7.43 + 104.3 * share`
ms per window with mean absolute error 1.07 to 1.83 ms on windows of 11.0 and
20.4 ms. So the relation holds across the policy change; what a single narrow
fit cannot do is reach the far end of it. Ranking needs the deployments
spanning the change, which is what a policy sweep records.

**Boundary:** three jobs, one model, five prompts, 128 output tokens, one
client. The ratios are per request; the pooled figure hides `sg5-3` at 0.82
under a 1.09 first-token ratio in the fixed-share row.
Per request on `bench-flash-share-strata-r2-auto-ab-1`, a job that predates the
fix: first 0.98, 1.02, 1.03, 0.99, 0.99 and per token 0.88, 0.80, 0.74, 0.70,
0.78 -- those tokens came out before the denominator was right, and a re-run of
that job would move them.

**Boundary:** the replay prices Ops from recorded intervals. A decode window
still costs ~143 ms while its 144 patch points sum to 2.9 ms, so the table
covers the Ops a policy moves and the host's poll between them is priced from
the `DECODE` line's own `step_ns` instead.

## Limits

- A prompt's cost is not a function of its token count in any recording here:
  every Flash request is 142 to 158 tokens, so no slope is fittable. Within a
  scene the prompt is a constant.
- A multi-client scene needs its rows attributed by case id, which the serial
  line does not carry. `replay.compare` pairs by service order, which is what a
  single-client scene produces; say which you read.

## Layout

- `events.py` -- the line grammars, `requests()`, `patchpoints()`, `rounds()`.
- `cost.py` -- the fit, its residual, and the rule that a thin fit is a
  constant rather than an interpolation.
- `replay.py` -- the walk, the pricing, the patchpoint table and the comparison.
- `main.py` -- the command line behind `./modelos replay`.
- `tests/test_replay.py` -- beside the code; the last test uses a retained job
  when one is present and skips otherwise.