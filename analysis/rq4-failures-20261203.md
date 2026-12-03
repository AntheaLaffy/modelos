# RQ4 preparation and timeout evidence, 2026-12-03

Run [47121706542](https://github.com/yunwei37/modelos/actions/runs/47121706542),
source `805483294`, is recorded by `34f011c95` in
`results/bench/20261203T140012Z-805483294-modelos-g485.json`.
The original results, job directories, guest logs and downloaded artifact remain unchanged.
The earlier BAR1 correction `f0c46326f` is already in this source revision.

## Observed boundaries

| Model | Original job | Submission to worker start | Worker start to first window | End |
|---|---|---:|---:|---|
| 27B | `bench-agentx-27b-modelos-sample20-1796306412597337053` | 527.058 s | No window; guest log empty | SIGTERM, exit 1, 226 missing fields/files |
| Flash | `bench-agentx-flash-modelos-sample20-1796306949314045836` | 641.783 s | 47.268 s | SIGTERM, exit 1, 225 missing fields/files |

The 27B worker started at 14:08:59.655 UTC, with less than ten seconds before
its termination. Flash started at 14:19:51.097 UTC and wrote
`window-0-config.json` at 14:20:38.365 UTC. Its guest admitted the first request
(prompt `0x1bf`, output `0x18`) and wrote no completed-round record before
termination at 14:24:03. The first Flash window had 205.215 seconds after
client configuration. These are separate observations: preparation consumed
most of both allocations, and Flash also made no visible first-request completion.

Both builds invoke `tools.arch.publish.with_records` before the role compiler.
That invocation previously selected the rotating host-test Cargo output, while
the role and text compiler already used the canonical build's Cargo directory.
The 27B role archive was produced at 14:08:27.130 UTC (14.73 seconds in its
compiler log). The Flash build reused that archive (0.08 seconds in its log).
The combined submission/preparation duration is not the role compiler duration;
the receipt has no individual queue/record-derivation timestamps. A host-only
check of this change compiled the metadata executable in 16.68 seconds and
spent 233.116 seconds in the wrapper plus compile/run. At 14:53 UTC the disk
had about 183 GiB available, below the wrapper's 200-GiB cleanup condition;
its rotating output was removed by a following command. These are current
host observations, not serving measurements or a decomposition of the earlier run.

## Changes

The metadata generator uses the canonical build's Cargo output and optimization
level 2, matching the role. Cargo still checks its source dependencies and the
same generated records are published through the original in-place writer.
A host integration check of the actual publisher command took 50.213 seconds
for 27B's three records and 0.051 seconds for the following dense Image's two
records. All five records were byte-for-byte equal to their current published
inline records. Publication was replaced by inspection for this check, so no
Image or manifest was written. The first duration includes compilation/queue
and the second is the warm invocation; these are not device timings.
The duplicate post-link TLS-script rewrite is removed; the script is already
written before the same link command.

For the hourly RQ4 only, quote 565 reduces W2's original source-arrival prefix
from ten seconds to two, retaining all eighteen labelled W2 points per model.
Every retained row keeps its original text, input/output lengths, and SLO;
only the original arrival is divided by its labelled Poisson rate, as before.
Each prefix contains one actual request; none of the points is empty.
The sum of last planned arrival offsets across those windows drops from
414.646262 to 87.913686 seconds per model. This is a calculation from the
corpora, not measured serving performance. Both original five-request AgentX
samples, the 540/900-second job allocations, 1500-second total hard limit,
repeat counts, pass conditions, and baseline receipt reuse remain as recorded.
The full-suite W2 prefix remains ten seconds.

Before a guest handles termination, it now saves QMP `info registers -a` in
`guest/launcher.json` as `termination_registers`, or records the QMP error.
The normal teardown and outer hard deadline still apply. The existing artifact
collector already includes that JSON. This supplies the owner/AP instruction
pointers missing from the current Flash evidence.

## Metric boundary

The two frozen `agentx-*-modelos-sample20` corpora contain five independent
requests, each with an empty `prefix_group` and empty `after`. The scene
boundary explicitly says they are not full-session/job-level results.
`eval/loadgen/client.py:508` groups complete planned sessions for `jobs_row`;
with no session IDs it returns `None`. Therefore these scenes can produce
request TTFT/TPOT and request throughput, but do not produce complete-session
jobs/hour even after all five requests finish. Existing `sessions20` scenes
supply those dependencies; RQ4 currently reuses Flash's RQ2 session source.
There is no 27B session job in this RQ4 plan. No independent-request rate is
renamed into complete-session throughput, and the frozen plan is unchanged.

## Remaining device observation

No extra device job was started. The next scheduled RQ4 must record 27B and
Flash completion counts and P50/P99 first-token and per-token times. Complete
AgentX session jobs/hour remains subject to the metric boundary above.
The current logs do not identify Flash's blocked instruction or an execution
fault; the preparation changes alone do not establish that its first request
will complete. If that request still stops, retain `termination_registers` and
the unchanged guest log to locate the owner and worker before making an
execution change. Existing baseline receipts are referenced, not rerun.

## Host verification

On parent `8dcac1053`, both `os` and `models` passed
`cargo test --no-run --lib --tests` with and without `--features kernel`.
The real `x86_64-unknown-none` release role build passed. Ten existing Rust
focused tests and 32 existing Python tests passed; no Rust source or test
source is changed. RQ4 dry-run resolves both jobs and all 38 windows without
starting a GPU. Its exit status still records the existing baseline receipt
missing fields plus the dry-run notice. Host checks exercise both successful
and failed QMP sampling before teardown, and verify every retained W2 row
against its original corpus and arrival scaling. No test lines were added.


## Lab long-request boundary, 2026-12-03 16:00 UTC

Downloaded both original artifacts again, including
[47127361559](https://github.com/yunwei37/modelos/actions/runs/47127361559)
(source `34f011c95`, result `848e958a3`). Its only native job is
`bench-agentx-27b-modelos-sample20-1796308212722004313`: exit 1,
535.200 seconds including setup, 221 missing output entries. Lab omits Flash
before provisioning; this run contains no Flash execution to diagnose.

The original `window-0-observed.jsonl` records:

| Case | Input tokens | Output tokens | Complete | TTFT ms | TPOT ms |
|---|---:|---:|---|---:|---:|
| ax-25-2208 | 448 | 24 | true | 302.594236 | 13.951948695652174 |
| ax-11-897 | 27,648 | 0 | false | null | null |
| ax-11-1084 | 48,064 | 0 | false | null | null |
| ax-1-3195 | 75,520 | 0 | false | null | null |
| ax-38-2229 | 156,224 | 0 | false | null | null |

The second and third requests record a 180-second `TimeoutError`. The fourth
was in flight at termination and the fifth had not been dispatched. The
partial summary has three terminal requests; the raw observation file retains
all five planned rows. These counts and latencies describe this receipt only.

The last `TRACE_REQUEST` is Step `0xf1`, handle 1, session 3, position
`0x1fc0`, 64 prefill rows: the owner published progress through position 8,192.
Its `ROLE_ROUND_PROFILE` has `pass_ns=0x5a27eaec5`,
`wall_ns=0x205925f` and `kernel_ns=0x1e34c20`. Later admission records occur at
`now_ns=0x2e8581dd58` and `0x58799cafca`, so the owner still admitted requests
after that final published Step. There is no subsequent completed-round,
`ROLE_GPU_FAULT placed`, replay refusal, or instance-failure line in this
83,511-byte original guest log.

### What the current source can and cannot identify

The default hybrid state starts with `min(sequence, rows)` backed tokens
(`models/src/activation/implementation.rs`, `Context::state_layout`): 8,192
for this Image. `KvLayout::within` lays out the full context while mapping
these startup heads; additional KV goes through
`Resources::serve_fault`, `Space::service_events` and the existing fault
mapping/replay owner. Thus the last completed long-request position coincides
with the first-touch boundary. This is a source/log correspondence, not a
recorded fault address or proof of a particular replay failure.

The original boot producer explicitly writes `0x40830` to the first channel's
primary PDB at `0x4b0200`; no corresponding literal PDB write appears for the
other three channel instances in its instruction stream. Their actual live
PDB values are produced by firmware and are absent from these artifacts.
At source `349adcc64`, the default interactive class selects the high-priority compute
channel, while `Allocation::binding` accepts replay attribution only after
matching the actual PDB and both replay bits. Reading those live values,
replay/nonreplay fault packets, and the pending Step is necessary to distinguish
a missing channel replay binding from a kernel or mapping failure. No PDB
flags, placement policy, paging mechanism or request budget was changed on
this correspondence alone.

For g485 Flash, the original log stops after first admission, with no
completed Program/Step and no raw fault packet. Its first raw request records
zero output and a timeout; the other four planned requests remain in the file.
No saved register, current Program, worker position or fault packet identifies
which operation held this request. The two original launcher receipts predate
the `termination_registers` change in `1f74f21ba`.

The subsequent scheduled RQ2 run `47133222200` was also downloaded. Its five
new jobs exit -15 during preparation and have no new guest launcher/log in
the artifact; its retained older session receipt is a separate job. It adds
no execution-state observation for either RQ4 failure.
The existing 16:00 RQ3 run `47145302438` (source `fe1833151`) was then read:
all 22 points exit -15 after 28.174–28.199 seconds, and the artifact manifest
lists every new job directory as absent. It contains no new launcher or
termination-register capture for these attempts. Only existing scheduled
receipts were read.

### Remaining metric and execution work

The exact outstanding observation is the stalled native Step plus the actual
channel PDB and fault-ring state at the next scheduled failure. CPU registers
alone may locate a stopped owner but cannot identify an unreleased GPU command.
At source `349adcc64`, the `eval/guest.py` termination handler saves CPU registers only;
`Space::service_events` does not record an unmatched fault's raw packet.
This handoff does not claim an execution repair.

`eval/bench/suite.py::plan` still selects the two independent sample20
AgentX points for RQ4. The 27B sessions20 source has 42 turns across five
sessions and Flash has 76 turns across eight sessions; neither is the
five-independent-request source above. The frozen RQ4 sample rows cannot
supply complete-session jobs/hour. The existing RQ2 Flash sessions source
can supply its own session observations. At `349adcc64`, RQ4's
`session_sources` is only a list of job paths and `figure_inputs` does not
extract those window metrics. The subsequent `f5588740c` adds figure-value
collection for existing jobs, including session windows in RQ2; it does not
add a scheduled 27B session source or change RQ4's sample20 inputs. The frozen plan,
corpora, pass conditions, paper, original results and baseline reuse stay as
recorded. Completing the requested full-session output still requires the
original session-source wiring as well as the execution repair.
## RQ4 session wiring and next-failure capture, 2026-12-03

The source boundary in `06557eb26` remains the observation: the last published
27B position is 8,192 tokens, the initial backed KV limit. The saved receipt
has no fault packet or live PDB establishing why the following Step stopped.
This change does not claim to repair that execution failure.

The existing two RQ4 jobs now append one window containing their original
sessions20 source, with all original parallel sessions, dependencies and tool
gaps. Every preceding sample20/W2 window is unchanged, including its rows and
ordering. The added windows retain all 42 turns across five 27B sessions and
all 76 turns across eight Flash sessions, with original prompt/output lengths.
They use the original session scene's 1200-second per-request timeout and no
short-window cutoff. The 540/900-second job limits, 1500-second batch limit,
baseline receipt reuse and frozen corpora are unchanged. Each session window
shares the original model's resident instance; there is no new boot or job.
It executes if the original prefix finishes within the original budget; neither
an execution stall nor an outer time limit is reported as a completed session.
RQ2's existing session observation windows are unchanged. Existing vendor
sessions20 receipts are referenced where present; none is scheduled again.

RQ4's session sources now name its own two model jobs. The existing figure
collector retains their session jobs/hour and request P50/P99 TTFT/TPOT,
including interrupted session observations with the original full planned
session denominator. These rows carry `partial` and `censored` and point to
the sessions20 corpus. A host fixture exercises zero completed sessions and
measured request latencies; it is not serving performance. Missing latencies
remain absent.

The existing RQ4 trace build records each submitted Step's request positions before
it completes, instead of waiting for answer publication. The existing round
profile still records completions. Each acknowledged framebuffer channel's
actual PDB, expected private root and tier is logged at binding observation;
no PDB flag is written and no optional binding is promoted to replay permission.
The trace also records all eight fault-buffer packet words before binding
selection and before GET acknowledgement, including an entry held by a failed
acknowledgement. The unused last-fault copy is removed. Existing ring ownership,
mapping completion and replay rules are unchanged.

Before teardown, the existing TERM handler additionally reads both MMU fault
ring register sets and the six fault address/instance/info/status registers
through QMP at the GPU's actual PCI BAR0. It saves the raw read responses or the
observation error in `guest/launcher.json:termination_mmu`, beside the existing
CPU register snapshot. There is no fault acknowledgement, MMU write or manual
GPU job. The next scheduled RQ4 request must retain that launcher, the full
serial log, `TRACE_SUBMIT` versus `ROLE_ROUND_PROFILE`, all `ROLE_GPU_PDB` lines,
and raw packet/placement/replay lines. Those observations are required to
locate and repair the 27B stop; the current source and historical receipt do
not distinguish an unbound/nonreplayable channel fault from an in-flight
kernel or mapping/replay failure.

Host verification on `9dd153f2f` plus this change passed all four ordinary/kernel
`os`/`models` no-run builds and the actual `x86_64-unknown-none` release role
build with `trace`. Both configurations passed 105 GPU and 37 object tests,
with identical names/results to the unmodified parent. Fifty existing Python
checks passed. The original TERM handler was also exercised with successful
MMU reads and failed PCI observation, retaining save/close and original signal
handling. RQ4 dry-runs resolve both g485 model jobs and lab's 27B job, with
`gpu_started=false`; their nonzero status records the dry-run notice and
missing local files for reused baseline receipts, not configuration errors.
No test source lines were added. No manual device run or baseline rerun occurred.

On the publication parent `f588d8687`, ordinary/kernel trace configurations
both retain the same existing `gpu::program::recipe` failure,
`a_launch_checks_argument_count_and_writes_the_declared_field_width`
(`Bounds` at `tests.rs:155`), with the other 104 GPU tests passing. The
unmodified parent reproduces it in both configurations; the recipe source
changed in `791a27693` and is untouched here. Object tests pass 37/37 in both
trace configurations, all four no-run builds pass, and the final real trace
role build passes. There is no additional failure from this task.

The existing scheduled RQ4 run `47191132122` (source `4039471a6`, artifact
`15768931426`) was also read. Its new 27B job
`bench-agentx-27b-modelos-sample20-1796328012598206745` exits -15 after
530.294 seconds, with only the outer build log. Its new Flash job
`bench-agentx-flash-modelos-sample20-1796328542892582634` exits 1 after
318.429 seconds; `tools.arch.publish.with_records` reports SIGTERM while
running the records command. Neither new job directory or guest exists in
this artifact. The older included guest logs name other job IDs. This run
therefore supplies no new 8,192-token execution state. The original archive,
manifest, suite receipt and outer build logs are retained in the task evidence.
