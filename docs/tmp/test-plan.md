# Testing the one ModelOS image

Current merge contract, 2026-11-05. The [design](design.md) and
[evaluation plan, sections 2 and 6](osdi/plan.md) govern. There is one build,
one test entry point, one VM launcher and one GPU queue. CPU, GPU and ModelOS
perf boot the same EFI-stub kernel and Image from a GPT NVMe disk with an ESP
through OVMF. The polled NVMe driver reads the Image; there is no canonical
`-kernel`/loader alternative. `dosfstools` and `mtools` must be on PATH. The
[old test plan](../experiments/testing/legacy-test-plan.md) describes retired
profiles; its passes do not qualify the merged system.

```sh
./modelos test unit
./modelos build --out /workspaces/modelos/build
./modelos test cpu --build /workspaces/modelos/build --wait
./modelos test gpu --build /workspaces/modelos/build
./modelos test perf --build /workspaces/modelos/build --config /path/to/perf.json
```

Only `./modelos build` builds the system. `unit` requires Python 3.11+, pinned
Rust, g++, pkg-config, libcurl and json-c development packages. It needs no
model, VM or GPU. `JSON_C_PREFIX` optionally selects a locally prepared json-c
prefix; there is no implicit private-prefix dependency.

| Suite | Existing checks migrated here | Boundary |
|---|---|---|
| `unit` | Rust core objects, memory, Step, cancellation/fences and rings; GPU memory/PTE host tests; Python split TCP/SSE, cumulative/delta IDs, wrong/short streams and TRT final text | No VM. Synthetic HTTP fixtures are not model results. Unit affinity is explicitly diagnostic |
| `cpu` | Eight full exact HTTP streams, compiled 30-second TCP trace, checked response vectors, object moves, changeable roles, high-RAM object, parked workers, idle ticks, eight-core NMI halt; seven malformed/no-disk boots | The **same** kernel and disk, GPU absent. Recorded HTTP response fixture plus an exact layer-47 production expert component; no full-model inference |
| `gpu` | CPU acceptance (including move/role probes) before a short GPU guest; Qwen BF16 complete token and text equality at 128/128 B1 and B64, 64/1 and 512/1, two vectors each | Own original-worker references; no implicit baseline or cold-start series |
| `perf` | Upstream SGLang `one_batch_server` closed client and compiled Poisson/recorded-arrival generator, original-worker vectors, both exact/non-exact goodput, dispatch and SSE qualification | Plan-shaped diagnostic until feature parity, interleaving, quiet host and all repeat/sample conditions pass |

The same image also runs Step CPU Ops through the role mailbox, at one and two
workers, and compares 102400 layer-47 production expert output bytes against
the retained Linux-object oracle. Production PLE hashing then resolves 16 real
cold rows into disk Move Steps and IQ4_NL CPU decode Ops; the resulting 10240
bytes match the independent retained source-engine inputs. This component gate is not full offload serving.

`cpu --loss 5` adds the old 5% netem loss check and requires observed drops.
The six rejection cases use the current MOSGPU01 header: header CRC, payload
CRC, arena/segment overlap, outside RAM, outside direct map, and absent disk.
They stage sparse corrupted payloads on NVMe GPT/ESP media; the missing-Image
case boots an ESP without an Image partition.
An additional corrupted expert payload must be rejected before any production
expert arithmetic begins, including inside the disk-to-CPU activation Step.
The launcher is instrumented to reject any GPU PCI access during CPU checks.

## Host memory admission

Every shared-launcher guest and canonical build holds
`/workspaces/modelos/host-memory.lock` for its whole lifetime. Admission waits
until host `MemAvailable` covers its need plus a4GiB margin. Guests reserve
their actual QEMU RAM plus2GiB overhead; the functional CPU fixture uses26GiB
to cover its Image objects above24GiB, while both frozen GPU profiles remain
32GiB. The lock spans lazy guest RAM population and teardown, not just spawn.
Launcher receipts record the admission and waiting time separately from boot.

The builder uses `-j4`. A first measurement reserves12GiB; subsequent admission
uses the largest observed process-tree RSS peak plus50% and1GiB, at least4GiB,
with the separate host margin retained. A100ms sampler counts each process
once, includes descendants, and conservatively counts shared resident pages
again. Build receipts retain the measurement; the host's maximum is kept in
`/workspaces/modelos/build-memory.json`. This lock is distinct from temporary
outer `guest.lock` wrappers, which may themselves wait on the job queue.

Each job now has an external supervisor spanning preparation, input staging,
snapshot freezing and execution. Where the container delegates the memory
controller, the worker and all descendants join a child cgroup with
`memory.max` equal to the guest admission budget (RAM plus2GiB) and
`memory.oom.group=1`; the supervisor remains outside it to write the failure
receipt and clean the owned snapshot. The present Workspace cannot enable
its child memory controller (`EBUSY`, resident agent/lane processes). It uses
the reported RSS-watchdog fallback, rather than claiming a kernel RSS limit.

The supervisor samples each process's RSS, anonymous RSS and virtual size
every100ms into `process-rss.jsonl`; `memory.json` retains the budget, per-process
peaks, return status and cgroup/fallback evidence. The supervision loop
uses the existing20–23 host CPU affinity, recorded in the memory receipt. The
worker inherits the original allowed core set required by the guest launcher. It reaps the entire job tree,
including clients in separate sessions, on a budget failure. Host workers
also inherit an8GiB address-space ceiling, which rejects a single oversized
allocation immediately. Only the shared QEMU launcher lifts that address-space
ceiling for the guest's large PCI aperture; QEMU RSS still counts toward the
whole-job budget. Measurements must report these peaks before increasing the
host allowance. Without cgroup delegation the RSS guard remains sampled;
the address-space ceiling is per process, not a kernel tree-memory limit.
Large immutable packs are referenced by fixed path and never materialized as
the pack in host anonymous memory. `done.json` is published by the supervisor
after teardown and memory accounting; intermediate worker results use
`worker-done.json`.

## Jobs and evidence

VM jobs live only in `/workspaces/modelos/jobs/NAME/`. `--output` chooses NAME;
otherwise a unique name is assigned. Submission freezes the kernel, oracle,
compiled client, gate library, controller source and a read-only raw input
under a unique `/workspaces/modelos/snapshots/submission-*/` directory
with an owning-job receipt. Changing a builder's global
disk cannot change a queued job. Inputs carry fixed paths and the build's source commit;
a frozen source snapshot prevents another checkout update changing the runner.

All VM jobs serialize on one queue lock to avoid conflicting tap addresses.
Every GPU guest is inside `flock /workspaces/gpu.lock`. There is no separate
per-lane queue. `queued.json` reports the controller PID and `done.json` path;
`done.json` is the terminal success **or failure** marker. `--wait` runs in the
foreground and returns nonzero on failure. SIGTERM/INT/HUP produce failure
markers and tear down the guest; an uncatchable SIGKILL or host loss necessarily
requires the coordinator to reconcile a missing marker.

A lane queues a GPU validation only after the first passing merged image,
writes the printed marker path to `/workspaces/.agent-state/lanes/repo.wait`,
and ends its turn for the waker. It does not poll while holding the GPU.
A real PCI vendor `0xffff` writes the shared stop marker with the last guest.
Vendor `0x10de` after an Xid is recorded and is not itself a stop condition.

`result.json` (unit) or `done.json` (VM) uses `serve/eval/result.py` version 1:
UTC date, source commit, exact command, configuration, boundary, setup, status,
pass/fail and diagnostic label. Raw console, launcher manifest, vectors and
traces stay in the job directory. Register a measurement with:

```sh
python3 tools/index_result.py /workspaces/modelos/jobs/NAME/done.json --table conformance
```

Commit that one metadata line to `results/index.jsonl`, following
[results/README.md](../results/README.md). A final plan-table row additionally
needs that table's measured values and all qualification evidence; this helper
never promotes a diagnostic or edits the plan's tables. Prepared legacy oracle
fallbacks without worker provenance are diagnostic and cannot qualify final rows.

## One exact rule

`serve/eval/gate.cc` is the byte-exact token/text predicate linked into both
the compiled generator and the Python gate library. HTTP success, terminal
completion and the full output budget are required independently of equality.
Every engine is checked against **its own** original worker. TRT with
detokenization uses exact final text and streamed token counts; no client-side
retokenization substitutes for unavailable IDs.

For closed loop, ModelOS and ordinary baseline rows require exact equality.
Plan section 2 permits vLLM B4+ composition-dependent mismatches; open loop
applies the same composition rule to every engine. Report mismatch rates and
both exact/non-exact goodput. Failed or short streams count in offered load
but never in goodput. `serve/eval/gates.py::policy` makes that decision explicit.
Dispatch P99.9 >=100 us and coalesced SSE disqualify a performance trace;
latency P99.9 is omitted below 20,000 observations, never fabricated.

## Performance manifest

`--config` is an explicit JSON manifest, not another runner. Required fields:
`engine` (`modelos`, `sglang-stock`, `sglang-best`, `vllm`, `trtllm`), `python`
(the pinned SGLang-client environment), `corpus`, `long_corpus`, `open_rates`,
`open_duration`, `oracle_provenance`, and `artifacts` (each external input's
`path` and its producer commit). Baselines additionally supply their accepted QEMU
boot-payload `payload` and local raw `disk`; the shared launcher supplies all
CPU/RAM/network/VFIO policy. ModelOS defaults to the canonical frozen build.
ModelOS also needs `reference_corpus` with independent original-worker vectors;
it never certifies itself by recording its own output as the reference.

Closed shapes default to 128/128 B1/4/16/32/64, 64/1, 512/1, 1024/1 B1 and
2048/128 B1/16; five repetitions. `closed_shapes` can select the plan's Qwen3-8B
128/128 B1/16 or an explicitly diagnostic capability subset. Open shapes are
128/128 and `mixed`, three traces per offered rate, independent warmup and
cache flush. Corpora contain server text, input IDs for the upstream client's
length accounting, unique case IDs and engine-specific output vectors.
Baseline vectors are acquired from that baseline's worker without selecting a
stable subset. ModelOS vectors must already come from its original worker.

This is not a claim that every shape currently runs on the merged image.
Unavailable buckets, prefix/activation/offload capabilities must fail or remain
not_run. M1 prefix/cancellation checks remain in the capability adapter, and historical
cold/activation/offload checks stay in the migration inventory until their system
part passes;
none is silently declared covered by the short GPU gate. Final experiments
still require interleaved systems, corpus/input pins, model/engine versions,
quiet-host receipts and the plan's sample counts. No GPU performance job is
part of CI or an implicit `gpu` validation.

## CI and validation after each pushed step

Every push and pull request runs `unit` and lint on GitHub-hosted Ubuntu.
Hosted Linux KVM can be enabled with a udev access rule; KVM availability is
not the reason CPU CI is deferred. **No self-hosted runner is registered**:
GitHub tokens and runner registration are account actions reserved for the operator.

The current CPU test boots the **same complete image** as GPU serving. Its
canonical build still needs private Workspace inputs that cannot currently be
built or fetched on a hosted runner:

| Missing portable input | Current source |
|---|---|
| Qualified bring-up capture used to generate aliases | `/workspaces/hw/m3-generic64-capture-r3` |
| State/family headers and typed bring-up plan | `/workspaces/hw/m3/generic64-boot-build/init/modelos_m3_boot/{state-data.h,family-data.h}` and `/workspaces/hw/m3/generic64-boot-plan.bin` |
| Captured model/program payload and its qualification manifest | Path named by `/workspaces/hw/m3/generic64-boot-build-done.json` |
| Tokenizer and compiled text AOT | `/workspaces/models/qwen3-0.6b/hf/tokenizer.json` and components named by `/workspaces/hw/m3/http-components.json` |
| Retained offload CPU component inputs and independent output oracle | `/workspaces/build/core-step/role-expert/{image.raw,strata-tier-data.h,strata-dispatch-data.h,expert-fixture.json}` |
| Retained PLE routing/raw/output oracle | `/workspaces/build/core-step/role-ple/{image.raw,ple-fixture.json,ple-input.bin}` |
| Production CPU source inputs | `/workspaces/build/core-strata/source` and its pinned llama.cpp/musl dependencies, verified by `strata-dispatch-build.py` |
| Prepared host toolchain layout | `/workspaces/serve/toolchain/usr` and `/workspaces/trim/toolchain/usr` |

Linux source and Rust dependencies have public pins. The qualified capture/AOT
bundle does not yet have a public reproducible build/fetch path; firmware and
extracted cuBLAS also have locally supplied licensing requirements. No private
artifact is uploaded to make CI green. A smaller CPU-specific image or changed
CPU/RAM/network profile would violate the one-image/frozen-setup contract.

Commit each step and push it to `main` immediately from the shared
`/workspaces/repository`. Validation follows the push:

```sh
git add <paths>
git commit -m "Describe the step"
git push origin HEAD:main
./modelos test unit
./modelos build --out /workspaces/<lane>/build
./modelos test cpu --build /workspaces/<lane>/build --wait
./modelos test gpu --build /workspaces/<lane>/build
```

Fix a failure with the next pushed commit before other work. Every GPU job uses
the single queue, with at most one pending job per lane. CPU acceptance uses the
26-GiB admitted guest; GPU acceptance uses the 32-GiB guest. Both preserve the
one Image, KVM and common network/affinity contract. Hosted CI runs unit/lint;
Workspace CPU/GPU receipts remain local acceptance records.

## Migrated owner capability checks

`gpu --config OWNER.json` additionally runs `tests/owner.py` inside that same
GPU guest, with the shared original-worker oracle and C exact predicate. This
ports the old owner-client's complete batch vectors, prefix hit/miss/flush and
cancelled-reader survival, concurrent cancellation, arena drain and idle checks.
The manifest specifies `python` (the pinned SGLang/aiohttp client environment),
`closed_shapes` (input/output/batch triples), `prefix_tokens` if supported,
`idle_samples` and an `open_config` for the compiled generator. `closed_only`
selects an explicit bucket-only diagnostic; it never qualifies prefix or cancel.
The old threaded-control and binary-protocol branch is retired. This adapter
has been migrated and linted, but has **not** been run on the merged M1 prefix
or B24/B48 system; their complete old source stays retained under experiments/testing. It is not
a second maintained launcher or an acceptance receipt.

Jobs whose frozen disk exceeds 10 GiB remove that disposable snapshot before
writing their end marker. The input manifest retains the source disk path and
hash needed to regenerate it. The newest qualified evidence, manifests, kernel
and oracle remain; raw data and disks are never committed to Git.

For an accepted stock baseline, a `server_script` file plus its `artifacts`
producer commit can replace a prebuilt `payload`. The runner copies that exact accepted
worker script, prepares the original stock initrd with `stock.py`, and supplies
the same boot payload to the shared launcher. An explicit accepted local raw
`disk` is required. This port preserves the old preparation body and changes no
baseline flags, tuning or VM setup; it performs no new flag search.


## Review hardening (rev-eng)

Perf manifests now require `served_model` for ModelOS readiness, plus a pinned
`client_environment` tree and interpreter file pin. All corpus/reference/script,
disk and boot-file inputs need explicit fixed paths. External virtfs shares must be
compact pinned read-only bundles; writable shares are limited to the job itself.
Broad `/workspaces` shares are rejected. Files and bundles are frozen into uniquely
owned local storage and the manifest is rewritten to those copies. Host OS/runtime
libraries remain part of the frozen host setup. An unsupported legacy bundle is
a preparation error, not permission to borrow mutable inputs while queued.

Closed gates reject abort, short, changed-prefix, coalesced-token and missing-DONE
streams before exact equality. Owner capability traces additionally require every
offered request to complete exactly and pass dispatch/SSE qualification. Paper
open-loop mismatch reporting still uses the shared plan policy. Process groups
and subreaper ownership terminate and reap benchmark descendants before teardown.

CPU accounting version 2 deduplicates Tgid: QEMU's group includes CLONE_THREAD
vhost workers. Earlier explicit-PID CPU costs that added those same-group workers
are void; cgroup-based counters and numerical/latency observations are distinct.
Use the same version on both sides of any new cost pair. The host counter fixture
checks both group-only and separate-vhost accounting; it is not a GPU measurement.

One-system migration is not complete merely because the new framework exists:
rev-eng #11 identified surviving production/engine/perf execution paths outside
repo's owned directories. Their system owner must retire them while preserving
the pinned regression-control artifact and its rebuilding sources. Until then,
only the unified suites are covered by this document's queue/gate guarantees.

## Recorded workload replay (quote 115)

Use the same `./modelos test perf --build DIR --config MANIFEST` and queued job
runner. Select `replay: "/absolute/trace.jsonl"` or `replays: ["/absolute/a.jsonl",
"/absolute/b.jsonl"]`. Without either, the fixed-shape plan matrix is unchanged.
Replay does not substitute Poisson, shuffle rows, resample prompts or bucket
shapes. Every row supplies `case_id`, nondecreasing integer `arrival_ns` (ties
allowed), `input_tokens`, `output_tokens`, consistent `shape`, materialized `text`,
`model_id`, and engine-keyed `references`. Prefix metadata stays in the frozen
input; the actual text is sent over HTTP. Raw rows retain case/model identity,
prefix group, original arrival and scheduled offset. The recorded offset is
relative to the compiled generator's monotonic origin; optional positive
`replay_time_scale` multiplies **all** offsets uniformly (default 1).

Add the replay files, `tokenizer_file` (production tokenizer JSON), client
runtime, and other consumed inputs to `artifacts`. Submission snapshots all of
them and checks declared files before execution. Tokenization and original-worker
reference preparation happen before the timed replay. Every arbitrary-length
row gets its own untimed non-streaming B1 original-worker reference, requiring
full output count, successful completion and actual response IDs/text, without
selecting responses or imposing timed SSE cadence on oracle preparation; ModelOS
requires those independent references already in the pinned file. Reference
vectors and their producer records stay in the local job. Text must tokenize to exactly
the row's input length. Generation uses the row's output budget, greedy sampling,
ignore-EOS and per-token SSE through the existing compiled generator and gate.

A single logical `model_id` may use the activated worker. Multiple identities
require `model_map: {"logical-id": {"url": "http://HOST:PORT/generate", "model":
"served-name"}}` (OpenAI uses `/v1/completions`). All instances must already be
activated by the declared guest script; the adapter does not invent or activate
weights. Missing routes or routes collapsing identities onto one worker fail.
For native SGLang, distinct identities need distinct endpoint URLs; OpenAI can
also route by distinct served model names. Preparing and measuring use the same
explicit map. Do not use a many-model trace with one implicitly shared worker.

Each full replay is warmed once, then measured three times. Cache is flushed at
run boundaries and left enabled throughout each replay, preserving within-trace
prefix reuse. TRT retains its frozen block-reuse-disabled setup. Arbitrary replay
rows stay separate from fixed-shape plan rows. Dispatch P99.9 still measures
scheduled arrival to compiled I/O-owner dispatch, and must be below 100 us.
Completeness, exact/non-exact policy and per-token SSE qualification still apply.
The replay arrival window ends one nanosecond after the final scheduled arrival;
response drain remains in the CPU accounting boundary. Small traces do not earn
P99.9 latency or final-table claims.

For a short path check, set `replay_smoke: 4` (allowed 1–8). It selects only the
first rows, skips the entire fixed-shape matrix, prepares independent references,
warms once and replays once. It requires complete/per-token responses and the shared open-loop gate policy,
including reported exact mismatches and both goodputs, but
records `diagnostic=true`, `qualified=false`, `dispatch_qualified=false` and no
SLO qualification. Observed dispatch error is retained, never promoted from this
smoke. The Azure input is `serve/eval/traces/smoke.jsonl`; this check is not a
performance result or a new baseline.

Azure path validation: `repo-azure-replay-smoke-r2/done.json`, framework 1ef78f9,
stock SGLang 0.5.23/Qwen3-0.6B BF16, frozen smoke input path
the named retained input.
All four recorded requests completed (59 output tokens), 3/4 exact token/text
streams and one mismatch retained, per-token SSE passed; final vendor 0x10de.
This passes only the operational smoke: qualified=false and no performance,
SLO or dispatch qualification. R1 is void because oracle preparation failed
before timed replay. Metadata links both runs in `results/index.jsonl`.


Build disk retirement: identical disk inputs reuse the existing immutable
`image-*.raw`. When inputs change, the build's existing `image.json` remembers
the superseded disk paths. Successful builds and completed jobs attempt to
retire those paths after checking queued/running job inputs. A shared image
lease protects submission publication; cleanup uses nonblocking locks and
preserves active readers/current disks. Cleanup errors are observations and do
not fail or delay admission of a build. This is storage cleanup, not a gate.


Dependency consolidation now selects `/workspaces/modelos/toolchain` for the
merged LLVM/WABT/flex/bison tools and `/workspaces/modelos/references/text-reference.json`
for the text oracle. Retained Strata, llama.cpp/musl and megakernel inputs live
under `modelos/baselines`; the distinct stock and capture NVIDIA revisions live
under `modelos/sources`. The suite's unused legacy loader branch was removed;
ModelOS continues through its one UEFI/NVMe launch path. Old dependency prefixes
and unused Linux/kernel trees have now been retired after their frozen readers
finished. A working-directory inventory (excluding immutable snapshots, caches
and installed dependencies) finds one ModelOS repository and one Linux source.
Runtime dependencies, boot records and tool payloads are retained under
`/workspaces/modelos/`. The post-migration CPU and GPU suites completed; the GPU
run produced 33,288 tokens with zero observed token mismatches. These are
diagnostic serving checks, not training completion or performance claims.
The canonical Linux source remains `/workspaces/modelos/sources/linux`; the
canonical build is `/workspaces/modelos/build`, with at most one current build
per lane.
