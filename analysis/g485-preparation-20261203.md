# g485 preparation boundaries, 2026-12-03

The three retained g485 batches did not submit any native guest. Their raw
artifacts and results remain unchanged. The RQ2 result has five native points
with exit `-15` and three vendor points with exit `1`; RQ3 has 22 native points
with exit `-15`. RQ4 has native 27B exit `-15` and Flash exit `1`.
The latter Flash log records termination of the records producer.

Artifacts and full workflow logs for runs
[47191132122](https://github.com/yunwei37/modelos/actions/runs/47191132122),
[47201908763](https://github.com/yunwei37/modelos/actions/runs/47201908763),
[47212656257](https://github.com/yunwei37/modelos/actions/runs/47212656257),
and the existing lab comparison
[47207263743](https://github.com/yunwei37/modelos/actions/runs/47207263743)
are retained under
`/workspaces/.agent-state/coordinator/pod-agents/t-2232-g485-prep-time/evidence/`.
`timing-boundaries.json` contains every point and its source job path;
`lab-existing-stage-boundaries.json` contains the lab decomposition.
Some large lab files are retained as the artifact's original head/tail byte
ranges; no missing middle has been reconstructed or assigned a duration.

## Before the first native point

Workflow job/step timestamps have one-second resolution. The first attempt
uses the suite's nanosecond job-name timestamp. This is an attempted submission,
not guest execution: every g485 native attempt stopped before `submit:` and
before its job directory was created.

| Run / source | Job start UTC | Checkout/setup to measurement step (s) | Step to first attempt (s) | Suite wall (s) |
|---|---|---:|---:|---:|
| 47191132122 / `4039471a6` | 20:00:07 | 5.000 | 0.598 | 849.094 |
| 47201908763 / `4c6c2747e` | 21:00:09 | 4.000 | 1.954 | 766.270 |
| 47212656257 / `efb204fd9` | 22:00:08 | 4.000 | 1.271 | 620.744 |
| 47207263743 / `1290d0f86` | 21:30:06 | 3.000 | 1.270 | 128.823 |

## Every point's observed preparation

For an interrupted build, “builder interval” ends at the point's return and
includes termination/parent polling; it is not a completed-build duration.
For lab it is `build:` to `submit:`. Outer lease is the submission transaction
lock, not the two artifact leases inside the builder. Cargo durations are its
reported completed release stages in order (role, then text); an em dash means
no completion was logged. Unreported inner waits, records generation, Image
preparation and compilation are not assigned invented individual times.

| Run | Point | Wall (s) | Outer lease (ms) | Builder interval (s) | Completed Cargo stages | Last observed stage |
|---|---|---:|---:|---:|---|---|
| 47191132122 | agentx-27b-modelos-sample20 | 530.294 | 2.781 | 530.267 | — | artifact lease / records, inner boundary absent |
| 47191132122 | agentx-flash-modelos-sample20 | 318.429 | 0.093 | 318.412 | — | native Image records (SIGTERM) |
| 47201908763 | cold-start-27b-modelos-sample20 | 162.209 | 0.107 | 162.193 | — | artifact lease / records, inner boundary absent |
| 47201908763 | activation-modelos-27b | 88.264 | 0.078 | 88.248 | — | artifact lease / records, inner boundary absent |
| 47201908763 | cold-start-flash-modelos-sample20 | 138.170 | 0.094 | 138.154 | — | artifact lease / records, inner boundary absent |
| 47201908763 | activation-modelos-flash | 88.261 | 0.085 | 88.245 | — | artifact lease / records, inner boundary absent |
| 47201908763 | agentx-flash-modelos-sessions20 | 162.468 | 0.110 | 162.451 | — | artifact lease / records, inner boundary absent |
| 47201908763 | activation-27b-vllm-sleep1-long-sample20 | 39.330 | 0.105 | — | — | submitted |
| 47201908763 | activation-27b-vllm-sleep2-long-sample20 | 42.713 | 0.117 | — | — | submitted |
| 47201908763 | agentx-flash-strata-sessions20 | 43.288 | 0.108 | — | — | submitted |
| 47212656257 | rq3-copy-27b-off-sample20 | 28.180 | 1.762 | 28.151 | — | role archive |
| 47212656257 | rq3-pages-27b-off-sample20 | 28.180 | 0.087 | 28.16 | 13.99s | text archive |
| 47212656257 | rq3-faults-27b-off-sample20 | 28.192 | 0.085 | 28.176 | 13.89s | text archive |
| 47212656257 | rq3-counters-27b-off-sample20 | 28.174 | 0.091 | 28.157 | 13.59s | text archive |
| 47212656257 | rq3-copy-27b-on-sample20 | 28.172 | 0.094 | 28.155 | 13.50s | text archive |
| 47212656257 | rq3-pages-27b-on-sample20 | 28.170 | 0.127 | 28.154 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-faults-27b-on-sample20 | 28.171 | 0.091 | 28.154 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-counters-27b-on-sample20 | 28.188 | 0.088 | 28.172 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-copy-flash-off-sample20 | 28.179 | 0.085 | 28.163 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-pages-flash-off-sample20 | 28.187 | 0.082 | 28.171 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-faults-flash-off-sample20 | 28.191 | 0.085 | 28.174 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-counters-flash-off-sample20 | 28.174 | 0.078 | 28.158 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-copy-flash-on-sample20 | 28.185 | 0.080 | 28.168 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-pages-flash-on-sample20 | 28.187 | 0.086 | 28.17 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-faults-flash-on-sample20 | 28.177 | 0.088 | 28.159 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-counters-flash-on-sample20 | 28.175 | 0.088 | 28.159 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-chat-flash-on-sample20 | 28.176 | 0.100 | 28.158 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-chat-flash-no-priority-sample20 | 28.195 | 0.115 | 28.179 | — | artifact lease / records, inner boundary absent |
| 47212656257 | rq3-chat-flash-no-preemption-sample20 | 28.198 | 0.083 | 28.181 | — | role archive |
| 47212656257 | rq3-chat-27b-on-sample20 | 28.184 | 0.082 | 28.167 | 5.95s, 12.80s | text complete; next phase not timed |
| 47212656257 | rq3-chat-27b-no-priority-sample20 | 28.177 | 0.084 | 28.16 | 13.58s, 0.05s | kernel configuration/link |
| 47212656257 | rq3-chat-27b-no-preemption-sample20 | 28.184 | 0.088 | 28.167 | 7.00s, 0.05s | kernel configuration/link |
| 47207263743 | cold-start-27b-modelos-sample20 | 73.483 | 0.111 | 32.896 | 7.54s, 0.08s | submitted |
| 47207263743 | activation-modelos-27b | 54.721 | 0.098 | 31.624 | 6.76s, 0.05s | submitted |

Every g485 native row above has no guest startup, activation, traffic or teardown
measurement. In RQ3, several role builds completed in 13.50–13.99 s, but the
38 s cap sent TERM after 28 s, during text compilation or before kernel
publication. The final no-preemption point reached `LD vmlinux.o` before TERM.
The 620.744 s batch total remained below 900 s: it repeatedly hit single-point
limits before consuming the batch budget.

## Existing lab timing, without another run

The lab's 15.978 s cold start and 1.104 s wake-to-first-token are nested device
intervals, not end-to-end suite point durations. Its two point walls are
73.483 s and 54.721 s. Each repeated the builder, taking 32.896 s and 31.624 s.

| Sequential wall boundary (s) | Cold 27B | Activation 27B |
|---|---:|---:|
| Attempt to builder invocation | 0.016886 | 0.016598 |
| Builder to submit | 32.896170 | 31.624121 |
| Submit to worker start | 0.809657 | 0.420963 |
| Worker start to launcher construction | 17.645775 | 0.055347 |
| Launcher construction through point return | 22.114513 | 22.603970 |
| Total point wall | 73.483 | 54.721 |

The launcher construction timestamp precedes QEMU spawn. Its last wall row
includes launcher preparation and teardown as well as the guest; no exact
QEMU wall-spawn timestamp was retained. Independent nested measurements are:

| Nested observation (s), not additive to the wall table | Value |
|---|---:|
| Cold QEMU initialization | 4.164633 |
| Cold resume to first token | 11.813311 |
| Cold QEMU to first token | 15.977944 |
| Activation QEMU initialization | 4.233232 |
| Activation launcher construction to initial ready observation | 16.631351 |
| Park to inactive | 0.060371 |
| Wake to ready | 0.808484 |
| Wake to first token | 1.103968 |

## Preparation defects and repair

The unit runner's retained worker logs show the outer shared build lease
wrapped **all** Rust compilation, test execution and Python checks. It held
that scope during 20:50:00–21:06:23 and 22:02:06–22:08:50 UTC, overlapping
the failing RQ2/RQ3 preparation. `unit-runner-boundaries.json` retains the
step events and original unit script. Earlier RQ4 evidence separately records
builder PID 3263581 holding both exclusive artifact leases while its records
Cargo child 3263587 queued for slots whose tests needed those leases; the
original action and run records remain in `t-1912-unit-green/`.
The builder now serializes writers with `.writer.lock` while retaining artifact
leases only for publication/linking. Records generation and both Cargo archive
compilations run without either artifact lease; the records executable itself
uses a shared read lease after acquiring its Cargo slot. This removes the
exclusive-artifact/queued-Cargo side of the cycle even when several test readers
reach their short read leases together. The existing boot receipt remains until
compilation finishes and exclusive publication begins. All updates still replace
the one canonical build and Image. A controlled host fixture verifies both lock
files are free at every Cargo call, exclusive during publication and linking,
and that the preceding receipt survives compilation and is retained as evidence.

These observations identify actual lease/slot dependencies, but do not give
a historical per-point partition between artifact waiting and quiet records
compilation.

Moving that outer lease only to each test binary is insufficient. The existing
unit logs include a 717.48 s models library binary at source associated with
unit run 47199116724, and 265.73 s in unit run 47211668537. The repaired path
holds the same two shared artifact leases at live Image metadata reads only,
then releases them before model binding, composition and other in-memory work.
Owned metadata bytes and every existing assertion/test remain. The production
records tool also imports two test I/O helpers: their test read leases are
compiled only for test targets, so a builder already holding exclusive leases
does not recursively wait on itself. This changes the hardware I/O seam,
not the model implementation.

The g485 Cargo wrapper's three-slot acquisition loop also left this task's
host check queued from 23:15:39 to 23:33:15 UTC with only a `sleep` child and
no compiler output. The original empty log and the explicit restart condition
remain in evidence. The installed queue change lets a canonical build request
the next free slot while ordinary callers serialize their slot-acquisition
attempts; all three slots, memory cleanup, targets, job limits, nice and I/O
priorities remain as before. Once the canonical caller owns a slot it releases
the pending marker and ordinary callers can use the other two. Marker/queue
ownership is a descriptor lock, so process exit releases it. Six controlled
host processes verified the next-slot order, concurrent use of the remaining
slots and lock release. Canonical queue wait/acquire timestamps are now logged.

The installed source change is recorded in `eval/ci/cargo-priority.patch`.
`queue-install.json` records installation at 23:33:15 UTC; the timestamp logging
update is recorded in `queue-install-v3.json` at 23:38:05 UTC. Existing wrapper
processes keep their loaded script. The restarted os/kernel host check completed
at 23:35:27 after 44.661 s including compilation. This is a host queue/build
observation, not a device speedup. No external run was dispatched or canceled.

The unit setup now generates both native models' arch/recipe records with the
existing `records` command in one Cargo invocation instead of four. Its Cargo
runner holds shared leases only while the records executable reads the Images;
compilation and slot waiting hold none. Existing record-comparison/publication
logic remains at its previous shared/exclusive boundaries. Unit tests still
run through the PATH Cargo wrapper. Library/integration tests and doctests
remain included; unused example links are no longer built as part of unit tests.

The build reuse state previously included `results/index.jsonl`, which is
appended after each point. That changed the recorded source metadata despite
identical runtime inputs, forcing another build for the same role/input set.
Results are now excluded from source inventory, while explicit input references
into that directory remain recorded as inputs. Host checks verify result append
preserves reuse, source edits invalidate it, and changing an explicitly declared
result input still invalidates it. Source commit and external input/output
metadata checks remain.

The g485 RQ3 caps now allow 90 s for the first off/copy point of each model and
70 s for the other points (TERM after 80/60 s). Their independent nominal caps
sum to 1580 s; they are **not reservations**. Each point spends actual elapsed
time against the unchanged 900 s shared deadline, which still clips every job.
This removes the static sum-of-worst-case rescaling that forced all points to
38 s, below even the recorded lab builder duration. Lab retains eight 105 s
caps. All 22/8 points, order, model inputs, switches, requests, per-request
timeouts, two-second observations, repeats and figure definitions remain.
Dry-run/prepared-scene comparison confirms those scene contents are identical.

Timestamped builder messages now expose writer/artifact lease waiting, native
records and publication, graph directory, role/text archives, CPU math, runtime link, kernel
configuration/link, boot Image and publication boundaries in the original
submission log. No additional timing gate or persistent checker is added.
The unused `device-quiet` marker writer is removed; it had no reader.

## Verification and remaining scheduled observation

The existing focused host checks, four os/models host compilation combinations,
and the real none-target role build are checked before publication. Raw check
logs and comparisons are retained in the same evidence directory. Production
Rust has no net change. Total test lines have no net change: two forwarding
helpers and redundant fixture comments were removed while moving the read
leases; no assertion or test case was removed or added. Tracked executable
Python/shell/workflow code decreases by 14 lines; the installed existing Cargo
wrapper grows by 12, for a combined production decrease of two lines.

After rebasing, two `flash_binding` and two `flash_validate` tests returned
`Invalid` from the retained Flash metadata parsing path. The same four named
failures occur at current main `35da42d8e`; its focused retained-runtime test
passes. Earlier `32a938140` also has the same two binding failures.
`publication3-baseline-checks.json` and the raw baseline/final logs retain those
outcomes. They are not counted as new failures or as passing tests. Earlier
focused logs and later checks remain associated with their actual source
commits and input conditions. The metadata file observations are retained,
without asserting retrospective equality of unobserved input states.

The final records export also covers the two `tools/arch` caller sites after
upstream `3755c56df` changed `Graph::name` to return `&str` directly. The callers
use that return value directly, without restoring an Option/Result wrapper.

No device or guest was manually started. The next scheduled g485 RQ2/RQ3/RQ4
batches must associate their commit with the new phase markers and establish
actual preparation/guest/activation durations and per-point outputs within the
unchanged batch deadlines. Those device outcomes are not established by host
checks, and the historical missing inner timing boundaries remain missing.
