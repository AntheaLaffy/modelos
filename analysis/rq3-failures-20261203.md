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
