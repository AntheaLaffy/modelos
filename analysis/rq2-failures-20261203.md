# RQ2 startup and receipt repairs, 2026-12-03

The failed batches ran source `2c2e408b4`: g485 run `47074048567`, recorded
by `2929fb28f` in `results/bench/20261203T091431Z-2c2e408b4-modelos-g485.json`,
and lab run `47074054994`, recorded by `2af4f0700` in
`results/bench/20261203T091433Z-2c2e408b4-modelos-lab.json`.
The failed-step logs and original g485 job directories were read. Lab's JSON
records its job paths; its guest files are on that runner, not this pod.
Original results, job files and logs are retained.

## Observed failures

- g485's 27B cold job ran 233.754 s, including its build. Its first guest
  reached `ROLE_NATIVE_INPUTS pool_inputs_fenced`, then reported
  `ROLE_NATIVE_ACCEPTANCE bind_error code=2` (`Error::State`). The published
  27B graph had zero shape-appendix words. Runtime preparation now consumes
  those Image declarations, so there was no eager preparation to bind.
  The selected Flash graph also had zero shape-appendix words.
- g485's Flash cold job ended at 230.297 s with exit -15; the session job
  ended at 170.508 s with exit -15. Neither created its job directory. Their
  suite logs were empty: these caps expired before guest submission, during
  the build/submission portion. The existing evidence does not identify
  which build or lock phase consumed that interval.
- The vLLM cold and sleep-2 jobs ran 53.891 and 53.619 s. Their guest/server
  logs reached vLLM initialization; their terminal error records signal 15.
  The suite allowed 60 s including setup, while the scenes allow 1020 s
  readiness. It also expanded the cold scene's one sample to three.
- Lab records 234.526 s for 27B, 0.258 s for Flash cold, 0.368 s for vLLM
  cold and 0.367 s for sleep-2. Its session preparation named the absent
  `eval/bench/corpora/agentx-eval-flash-sessions20.jsonl`. Commit `466c0a543`
  made RQ4's independent sample20 corpora portable; the whole-session pair
  remained absolute links to assets that were not on lab.
- RQ2 did not schedule native activation measurements. It looked for their
  park/wake records in RQ1 jobs, whose selected configurations do not request
  these samples. Vendor activation output accounting also looked for ordinary
  `requests.json` instead of the lifecycle producer's actual files.

## Implementation

The canonical builder refreshes graph/recipe/Program records while holding
its existing exclusive leases. Native records use the existing host producer
and in-place publisher. Flash regenerates the architecture catalogue in its
one cold-parts file, preserving the original payload and bank offsets and
updating the container length/CRC fields. The write and manifest update also
hold the existing GPU lease because queued inputs reference the immutable inode.
Record derivation runs before that lease; identical records leave files untouched. The host producer's fixture path resolver now finds the repository
root from both crate and nested tool manifests. Native record generation runs
inside one cargo invocation, so its executable stays under the existing build
slot lease until every record has been written.

On this pod, the published shape appendix now has 52 words for 27B, 10 for
0.6B and 39 for Flash. Native file sizes are unchanged. All 299,786,552 bytes
of Flash's original payload compared equal before and after publication;
native bank boundary samples also compared equal. Re-publication left Image
and manifest modification times unchanged. These are host format observations,
not device timing measurements.

Hourly RQ2 uses the original two cold-start scenes with one sample each and
connects the existing 27B/Flash activation scenes with one sample of their
original wake corpus. Their actual lifecycle calls record submit/copy/map/
fence/ready counter deltas beside control-to-ready and first-token observations.
The caps are 240/90/180/90/240 s, totaling 840 s within the 900 s batch.
Existing vendor receipts remain references, including their missing-file
reports; none is rerun because files are absent.

The original Flash sessions20 JSONL and manifest are regular Git files with
bytes equal to the existing assets. All 76 turns, requested lengths, dependency
edges and tool gaps are retained. Each N=1/2/4 replay observes 30 seconds and
writes the existing interruption snapshot before progressing to the next N.
Disconnected requests drain before that next window. The full planned session
turns remain the denominator; partial windows keep `partial=true`, `pass_=false`
and the original missing-output checks. Per-turn first responses and session
misses remain available even when a whole session does not complete.

Lifecycle baselines read `lifecycle/activation.json` and
`lifecycle/idle-cost.json`. Missing receipts and absent samples are still
reported. No frozen scene, request length, baseline engine setting or paper
file was changed.

## Verification boundary

Both runner configurations resolve all five native RQ2 jobs and reference the
eight recorded vendor jobs in dry runs. Focused harness, summary and routing
checks pass, as does the existing real-socket HTTP/SSE transport script.
A separate slow-stream fixture confirms a bounded window exits 143, retains
its first response and planned turn, records a session miss and fails completion.
The existing activation function also records all ten stage deltas and proves
its wake with a completed request in a controlled host fixture.

No device run was dispatched. New cold-start, activation and N-session device
observations belong to the next scheduled RQ2 rotation, with the source commit
and raw paths recorded by the existing runner. A partial session window remains
a partial observation; its full-run latency/throughput fields are not invented.

The 11 Flash encoder/decoder checks have the same nine passes and two failures
with the origin/main test definitions and the current definitions. Both failures
reach the existing decoder assertion that `image.graphs.get(count())` must
return an error. The first run also saw an executable path removed by build-slot
cleanup; retaining that same inode through the comparison removed the path
errors. The original logs and both comparisons remain in the task receipt.
