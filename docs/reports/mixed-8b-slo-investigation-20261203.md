# Mixed-model 8B SLO investigation, 2026-12-03

The retained summary was inspected at `b9df89cc8`. The execution is
`f4a34164c`, job `bench-headline-qwen2-mixed-modelos-1796261591127856131`,
lab's scheduled 2026-12-03 01:30 UTC batch. Its source is
[`lab-multimodel-run-20261203.json`](../../results/lab-multimodel-run-20261203.json).
The investigation remains blocked on access to that job's request and guest
logs. No scheduling or activation change was made.

## Recorded numbers and conditions

The original replay completed 178/178 requests, with overall TTFT p50
59.513754 ms and 22,838 output tokens over the 599-second arrival window.
The 8B completed 67/67 requests: 66/67 satisfied the original interactive SLO,
`fraction_slo=0.9850746268656716`, `meets_interactive_slo=false`, due-to-first
p50 60.078469 ms and p99 1305.139432 ms. The 0.6B's original 111/111 completion
and 111/111 interactive-SLO counts remain as recorded; no reproduction is
requested for them.

Conditions remain lab VFIO group 15, eight guest vCPUs, CPU mask
`0-7,20-23`, 32768 MiB guest memory, the original 178-row replay at 1/6 arrival
time scale, and the existing two-Image scene. Its `source_copies` activates
the 8B from device 2 and its boundary specifies both Instances resident. The
benchmark, SLO, model configuration and frozen evaluation plan are unchanged.

At the execution commit, `eval/loadgen/client.py` defines interactive success
as completion, due-to-first <=500 ms and TPOT <=30 ms; the model's required
fraction is 99%. Its `quantile` uses nearest rank. All 67 8B requests completed
and the run records no request without a first token, so its p99 is rank 67,
the maximum. Since 66 requests satisfy both limits, the request with
1305.139432 ms due-to-first is the single 8B SLO miss; it exceeds the original
first-token limit by 805.139432 ms. Its index, case ID, dispatch delay and TPOT
are not in the summary.

## Missing source files and access evidence

These paths do not exist in the current pod:

- `/workspaces/modelos/jobs/bench-headline-qwen2-mixed-modelos-1796261591127856131`
- `/workspaces/.agent-state/lanes/design-1129/lab-receipts/lab-20261203T01`
- `/workspaces/modelos/evidence/lab-multimodel-20261203`

The intended lab access command, `ssh -o BatchMode=yes -o ConnectTimeout=5
-o StrictHostKeyChecking=yes lab 'ls -l <job-directory>'`, returned exit 255:
`root@lab: Permission denied (publickey,password).` No remote files were
changed. The newly published RQ1 request-stage results cover other count,
rate and SLO jobs, not this lab job. Historical mixed jobs on this pod have
different job IDs and execution commits and were not substituted.

The summary's overall dispatch/owner-queue percentiles cannot identify the
8B row or partition its latency. No queue, activation or prefill duration is
inferred from those aggregates; no 0.6B request is assigned as its competitor.
The structured companion preserves these unobserved fields as null:
[`mixed-8b-slo-investigation-20261203.json`](../../results/mixed-8b-slo-investigation-20261203.json).

## Remaining work

Retrieve the existing job's `requests-observed.jsonl`, `requests.json`,
`guest/eval-boot.log`, `guest/launcher.json` and available performance/trace
receipts from lab, without launching a new run. Select the 8B row with
`ttft_ms=1305.139432` and retain its request index, case ID, due, dispatch,
first, completion, input length and TPOT. Compare overlapping 0.6B client
intervals and join guest admission, activation, prefill and fence events only
when the recorded identity and clock boundaries support that join. Missing
joins stay explicit rather than being inferred from request order or length.

The shared owner and schedule paths were inspected, but this request cannot
yet be attributed to a scheduling or activation mechanism from the available
records. No performance improvement is claimed. Once an unnecessary shared
operation is identified and changed, verification belongs to the unchanged
`headline-qwen2-mixed-modelos` scene in lab's existing scheduled :30 check;
no separate 8B case or additional device measurement is introduced here.

Production and test source deltas are both zero. Raw data and the original
result record remain in place. The four `os`/`models` no-run test builds (default and `kernel`) and the real
`x86_64-unknown-none` role release build passed, as did the existing
load-generator `SummaryTest` and a comparison against the retained summary
and execution-version SLO code. Build logs are recorded in the task's
`evidence/` directory; source-equivalent checks do not supply the missing
request timeline or device performance numbers.
