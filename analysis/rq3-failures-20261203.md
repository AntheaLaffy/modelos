# RQ3 failures on 2026-12-03

Source d03941936, g485 run 47081622413, result 51e86dbdf:
`results/bench/20261203T100909Z-d03941936-modelos-g485.json`.
Source 8d5925e45, lab run 47086644324, result ef7f8c02a:
`results/bench/20261203T103010Z-8d5925e45-modelos-lab.json`.
Both workflow logs were inspected with `gh run view --log-failed`.
The original JSON files, jobs and logs remain unchanged.

## Causes and changes

- The g485 batch took 346 seconds, below its 900-second budget. Each of
  its ten interrupted jobs instead ended after 34.18–34.20 seconds: the
  44-second per-job cap starts before build/queue and sends TERM ten seconds
  before its end. The suite logs show builds, including an unfinished
  `modelos-core` compilation; those interrupted jobs have no job directory.
  This is a per-job setup limit, not exhaustion of the whole RQ3 budget.
- All six single-model 27B copy/pages/faults arms read `build-done.json`
  during dry-run before invoking the builder. An interrupted build removes
  that receipt. Dry-run now consistently checks the scene's planned Image
  catalogue, without depending on the mutable current build receipt. Actual
  submissions still require the finished build receipt and model identity.
- Lab's six mixed-chat arms read absolute corpus links into g485's local
  assets directory. Both original mixed corpora and their manifests are now
  regular Git files, byte-for-byte equal to those targets. The producer writes
  these repository files directly. The original asset files remain in place.
  The single-model sample20 inputs were already made portable in 466c0a543.
- The g485 XSched job `bench-rq3-xsched-chat-agent-1796292894267193434`
  failed before server startup while freezing an undeclared 100 GiB mutable
  pack. Its lifecycle does not consume that disk, so the unused `disk` field
  is removed. The suite cites the already-recorded function-r3 job and evidence
  instead of retrying this baseline. That receipt records a first CUDA graph
  capture failure in the released deployment, with no performance measurement.
  XSched remains an explicitly named RQ3 point in `reused`; no number is invented.

## Scheduled execution

The sixteen hardware points and all builder switches stay. Each gets one repeat,
its original request lengths and five seconds of source arrivals, now also with
an actual five-second observation timer. Merely cutting arrivals did not bound
these closed clients: all five AgentX rows have arrival zero. Each job now has
52 seconds including setup and cleanup, totaling 832 seconds within the original
900-second batch. The two faults arms use the same five-second observation
window as the other mechanisms. Partial snapshots remain partial and keep their
original completion verdict; missing figure fields still remain missing. Raw
observations also retain unfinished requests and their response tokens/timestamps,
with null completion time until finished. The aggregate summary still counts only
terminal requests; an unfinished response never becomes a successful request.

The window timer and partial-snapshot handling come from RQ2 commit e0073cbf2,
not a second implementation. Its Image preparation/publication fixes are reused.
No model Image or device guest is created by this task. Required host-test
and role archive builds use the shared compilation slots. The next
regular RQ3 batch on each runner must verify setup fits these caps and inspect
completion, per-model timing and actual mechanism engagement. This change is
not itself a GPU timing result. The 900-second bound and figure definitions
are unchanged; no extra device workflow is dispatched.


## 16:00 g485 and 16:30 lab: per-point budget investigation

- g485 run [47145302438](https://github.com/yunwei37/modelos/actions/runs/47145302438),
  source `fe1833151`, suite elapsed **620.872 s**, 22 points, all exit `-15`.
  Workflow measurement step: 16:00:11–16:10:32 UTC (about 621 s).
- Lab run [47151290087](https://github.com/yunwei37/modelos/actions/runs/47151290087),
  source `734317e13`, suite elapsed **225.810 s**, eight points, all exit `-15`.
  Workflow measurement step: 16:30:11–16:33:58 UTC (about 227 s).
- Both original artifacts were downloaded with `gh run download`; full job
  logs were saved with `gh run view --log`. Downloaded archives, extracted
  originals and full logs remain under
  `/workspaces/modelos/evidence/t-1912-rq3-budget/run-<run-id>/` and
  `run-<run-id>-job.log`. No original result is edited or removed.

Every point's requested cap was **38 s**. `plan()` divided 840 seconds by
all 22 g485 points before runner filtering. Lab then removed 14 Flash-dependent
points, but its scale was capped at one: its eight caps still totaled only
304 seconds. `run_job()` sends TERM at `limit_s - 10`; each child exited
immediately around 28.17 seconds, leaving most of that cleanup allowance unused.
This was repeated single-point termination, not exhaustion of the 900-second
RQ3 hard bound. Neither run produced a new request measurement.

| Runner | Point (without `rq3-` / `-sample20`) | Elapsed s | Last recorded phase |
|---|---|---:|---|
| g485 | `chat-27b-on` | 28.177 | No phase output |
| g485 | `chat-27b-no-priority` | 28.175 | No phase output |
| g485 | `chat-27b-no-preemption` | 28.174 | No phase output |
| g485 | `copy-27b-off` | 28.175 | No phase output |
| g485 | `copy-27b-on` | 28.189 | No phase output |
| g485 | `pages-27b-off` | 28.194 | No phase output |
| g485 | `pages-27b-on` | 28.179 | No phase output |
| g485 | `chat-flash-on` | 28.191 | No phase output |
| g485 | `chat-flash-no-priority` | 28.180 | No phase output |
| g485 | `chat-flash-no-preemption` | 28.186 | No phase output |
| g485 | `copy-flash-off` | 28.192 | No phase output |
| g485 | `copy-flash-on` | 28.193 | No phase output |
| g485 | `pages-flash-off` | 28.189 | No phase output |
| g485 | `pages-flash-on` | 28.181 | No phase output |
| g485 | `faults-27b-off` | 28.186 | No phase output |
| g485 | `faults-27b-on` | 28.183 | No phase output |
| g485 | `faults-flash-off` | 28.190 | No phase output |
| g485 | `faults-flash-on` | 28.182 | No phase output |
| g485 | `counters-27b-off` | 28.184 | No phase output |
| g485 | `counters-27b-on` | 28.180 | Role compilation output |
| g485 | `counters-flash-off` | 28.184 | No phase output |
| g485 | `counters-flash-on` | 28.199 | No phase output |
| lab | `copy-27b-off` | 28.181 | Role/text build |
| lab | `copy-27b-on` | 28.165 | Role/text build |
| lab | `pages-27b-off` | 28.164 | Role/text build |
| lab | `pages-27b-on` | 28.164 | Role/text build |
| lab | `faults-27b-off` | 28.168 | Role/text build |
| lab | `faults-27b-on` | 28.173 | Submitted at +27.660 s; supervisor interrupted |
| lab | `counters-27b-off` | 28.167 | Role/text build |
| lab | `counters-27b-on` | 28.169 | Kernel build |

Lab acquired its build/submission lease within 0.00011 seconds for every
point. Its first three points stopped during the text build; pages-on reached
text build completion at 13.54 s, faults-off finished the text build in 0.05 s,
and counters-on reached the kernel build. Faults-on alone submitted at
`1796315581.156352`, **27.660 s** after its job-name timestamp. Its supervisor
started at `1796315581.573520` and ended at `1796315581.5766504`, recording
`SystemExit('job supervisor interrupted by signal 15')`, peak guest RSS zero
and no guest capture. Thus its cap paid for build/publication/submission,
leaving no guest observation interval. All eight build commands and actual
role/text compiler durations are preserved in the downloaded point logs.

On g485, 21 complete point log files contain zero bytes; counters-27b-on
contains role compilation warnings, without a finished build or submission.
The original `bench.cmd_run()` did not log lease acquisition/build invocation,
so those empty logs cannot distinguish lease wait from a silent builder or
its compilation-slot wait, nor identify a historical lock holder. The artifact
manifest lists all 22 new job directories as absent. Older jobs included for
`timing` are separate receipts and do not establish execution of these new jobs.
Current main already logs lease wait, build invocation and submission; it is
used unchanged here. No specific competing process is asserted without a record.

### Bounded repair and remaining g485 startup work

The runner now allocates caps after its existing runner filter, allowing lab
**105 s per point** (95 s before TERM), totaling 840 s. g485 retains 38 s
per point and all 22 points. The source-arrival/observation window is shortened
from five to two seconds; both repeat counts remain one. These changes do not
change requests, input/output lengths, per-request timeouts, scene mechanisms,
figure definitions, baseline reuse, or the 900-second hard bound.

Single-model points are grouped by model and switch. Four consecutive on arms
share boot inputs and default builder options, so the canonical builder can
reuse its existing receipt; each still gets a separate guest and observation.
This avoids repeatedly interleaving a default build with an ablated build.
Flash chat follows Flash hardware using the same boot input set; 27B/Flash
chat follows last. The original sequence switched boot-input sets six times;
the new sequence switches twice. Both mixed workloads require Flash and remain
on g485, while lab provisions only its eight original single-model points.

This is a partial budget repair, **not evidence that every g485 pair can now
produce numbers within one dispatch**. Its recorded chat-on and no-priority
setup times are 122.401 and 130.730 s, against 28 s before TERM. Shortening a
traffic window cannot remove that startup time. There is no recorded startup
boundary for the other 20 points in this run. Further g485 work needs the next
already-scheduled RQ3 lease/build/submit and guest startup records to locate
and reduce the preparation cost; changing the point set, inventing timings,
or lengthening the frozen batch would not resolve that evidence gap.
No device, guest, Image build or extra workflow is started by this task.
