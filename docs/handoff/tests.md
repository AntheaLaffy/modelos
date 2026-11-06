# Test framework and build handoff

Current: 2026-11-06. Repo owns tests, tools, serve/eval, CI and the testing docs.
Trim owns the canonical image/build and system-owned callers. Protected design,
plan and operator words were not edited by repo.

## One interface

- `./modelos build --out DIR` is the only system builder. Tests never call a
  kernel builder directly. `modelos test unit|cpu|gpu|perf` dispatches to
  `tools/test_system.py`; root build dispatch stays `serve/build.py`.
- Read `kernel`, `kernel_sha256`, `disk`, `disk_sha256`, `repo`, `linux`, `oracle`,
  `oracle_provenance`, `loadgen`, `gate_library` from `build-done.json`. Disk
  publication is immutable/content-addressed; never assume `/trim/image.raw`.
- Missing worker/configuration oracle pins remain null and diagnostic. No
  pre-M5 measurement becomes a final table. Own-worker tokens/text use one C
  predicate, with the plan's composition-dependent mismatch policy.
- The sole supported VM controller is `serve/eval/job.py`: one queue under
  `/workspaces/modelos/jobs`, frozen source/input hashes, per-job local raw disk,
  every GPU child under `flock --no-fork /workspaces/gpu.lock`, terminal
  `done.json` on success/failure. Lanes use their `.wait` marker and the waker.
  A failed GPU guest gets a stock health witness; a preparation failure is
  distinct from an observed failed health guest. Only real ffff/failed health
  creates a stop marker. Large disposable snapshots clean up after the job.

## Validation receipts

| Check | Retained local evidence | Status and boundary |
|---|---|---|
| Host unit | `/var/tmp/modelos-unit-publish/result.json` | 29 core + 3 hw-memory tests, three 69-request Python/compiled HTTP fixtures; no VM/GPU |
| Actual upstream adapter compatibility | `/var/tmp/repo-boundary-r1.log` | CPU-only SGLang/vLLM/TRT-text fixtures and short-stream rejection passed; also runs before perf VMs |
| Fresh build | `/var/tmp/modelos-repo-fresh/build-done.json`, `/var/tmp/repo-build-fresh.log` | Built only via CLI from empty output, Linux 35784ffc; kernel 4bc6f85b, immutable disk matches manifest |
| Full CPU acceptance | `/workspaces/modelos/jobs/repo-publish-cpu-r4/done.json` | Fresh image, eight direct exact streams, 280 compiled-trace exact streams, observed 1858 netem drops at 5%, roles/object moves/high RAM/idle/eight-core NMI, six malformed/absent disk cases; recorded response fixture, not model arithmetic |
| Earlier short GPU suite | `/workspaces/modelos/jobs/repo-framework-gpu-r1/done.json` | System 439dee0/kernel ac0adb93, 16644/16644 exact tokens and final text over four required shapes, vendor 10de after exit. Pre-M5 diagnostic; new fresh image needs its own short-suite validation |

Raw evidence stays outside Git; only small metadata rows enter results/index.jsonl.
Core/hw Clippy pass with -D warnings, and Ruff/format covers all active framework
Python. No new GPU performance or baseline sweep was run.

The first fresh output exposed missing EFI libstub Kbuild edges; the complete
reproducer was published in 203a9fd. Trim fixed it at Linux 35784ffc and published
f1d599f. Repo then rebuilt in a new empty output; no cached archive was copied.

Correction preserved in the index: r1/loss-r2 did not exercise absent disk because
launch() failed to forward no_disk. That full-suite acceptance is void. The
argument is now forwarded, and tests assert both vm.disk is None and absence of
a virtio-blk device. Repaired r3 and fresh-image r4 passed all six cases. Old raw
records were not rewritten; their loss observations were not relabelled as reruns.

## Retirement and remaining system-owner work

Twenty cited legacy framework sources are retained under experiments/testing,
with a migration/end-state README. The old separate tests runner, transport
smoke, production/client/pair controllers and owner/capture/oracle controllers
are no longer supported launch paths. Full/bare-name references, live imports,
queued manifests and processes were checked before moves. No source was discarded.

Unique owner numerical, prefix hit/miss/flush, cancellation/survivor, idle and
drain checks are retained in tests/owner.py under `gpu --config`. The common
canonical owner passed merge-gpu-r6. **B24/B48/prefix adapter scenarios remain
not_run on the merged system.** Archiving their complete old source does not
qualify those capabilities; they must pass on this image when integrated.
Baseline commands/setup are unchanged. Accepted stock preparation is stock.py;
perf accepts either the accepted payload or a SHA-pinned worker server_script.

Trim: migrate/archive system-owned job wrappers and their callers, including
kernel/test-role*.py, core run-suite/smoke/job controllers, kernel/gpu/run.py,
serve/hw eval controllers, serve/multi/run-job.sh and serve/gpu/model-profile.py.
The old role TCP/load/roles/idle/NMI checks are now in tests/cpu.py and job.py;
negative MOSGPU01 cases are tests/image.py. Read r4 before retiring their system
sources. Preserve the allowed stock Linux baselines; no ModelOS variant returns.

Coordinator: docs/design.md still links `../tests/run.sh`. Only you may change
that protected link. Point current usage at `test-plan.md` (or historical source
at `../experiments/testing/run.sh`), then remove tests/run.sh's failing referral.
It executes no tests. No protected link was edited by repo. System-owned
serve/hw/EVAL.md and KV-FORK.md also need their old controller citations pointed
at experiments/testing and current instructions at docs/test-plan.md.

## Hosted CI and required local CPU gate (coordinator correction)

No runner is registered, and no GitHub token is requested or used. GitHub-hosted
Linux can expose KVM with the udev access rule; the blocker is the canonical
image's private inputs, not KVM availability. Public Linux/Rust pins are fetched,
but bring-up capture, state/family headers, typed boot plan, captured model/program
payload, qualification manifests and tokenizer AOT still come from Workspace-only
paths. The prepared toolchain layout is also not acquired portably. See the exact
paths in docs/test-plan.md. The same full image includes locally supplied licensed
firmware/cuBLAS material; repo neither uploads that bundle nor makes a smaller
CPU-only image or changes the frozen CPU/RAM/network profile.

Hosted CI runs unit/lint. Until the input bundle has a public/reproducible path,
CPU is a required local pre-push gate. The tracked tools/git-hooks/pre-push calls
only ./modelos test unit, ./modelos build and ./modelos test cpu --wait. Invoke Git
with per-command core.hooksPath, so no shared repository/worktree configuration
or account settings change. The hook clears hook-local Git environment before
the builder accesses the separate pinned Linux source repository.

## Completed new-image GPU validation

repo-publish-gpu-r2/done.json passed on fresh kernel 4bc6f85b, Linux 35784ffc:
CPU preflight and all 16644 GPU output tokens plus final text matched the own-worker
oracle, four required complete HTTP/SSE/TCP shapes, real vendor 0x10de after exit.
This is a pre-M5 correctness diagnostic, not evidence against the observed latency
regression. No extra GPU job is queued for this CI policy change.

The GPU gate no longer requires the synthetic ROLE_OBJECT_MOVE_PASS marker;
that existing move/role/high-RAM/idle/NMI coverage remains mandatory in the CPU
fixture. Trim can remove synthetic work from the real GPU serving path without
weakening exact token/text checks. No cause of the regression is inferred here.
The pinned /workspaces/hw/eval-image and its rebuilding sources are untouched.

## Quote 113 review fixes (repo)

The current review files are read at each wake. Confirmed repo findings:
rev-eng 2 (foreign snapshot deletion), 3 (unsupported readiness endpoint),
4 (abort/coalescing/DONE), 5 (unchecked owner open summary), 6 (hardlink mutation),
7 (mutable perf inputs), 8 (orphaned clients), 9 (double-counted vhost TIDs), and
12 (history-free source identity). They are fixed in the shared framework with
host-only regressions; no additional GPU job or performance claim was made.
Native/OpenAI/TRT valid protocol fixtures still pass; invalid native streams are
rejected. CPU-accounting validation pairs the old summed and corrected unique-Tgid
interpretation of the same synthetic counters, not two hardware measurements.
All new cost pairs must use the corrected counter on both systems. Old explicit
QEMU+same-group-vhost costs are void, while numerical gates/latencies remain distinct.

Trim: rev-eng 10 is confirmed in your build receipt ordering. Acquire an output
lock before any output mutation (including marker removal), then invalidate the
marker after that lock is held; keep the source-cache lock too, and atomically
publish the completed receipt. A second builder must not leave a first builder's
success marker visible while editing/failing the same output.

Trim: rev-eng 12 build publication still calls Git directly. Please use
`from serve.eval.result import source_identity` and `source_identity(REPO)` for
commit plus explicit provenance. It handles Git checkouts, frozen jobs and
EXPORT-MANIFEST.json; source failures return a unit failure envelope rather than
escaping before result saving. Repo does not edit the build implementation.

Rev-eng 11 is also confirmed: source paths outside repo's ownership still contain
production/engine/perf launchers. CONTRIBUTING/getting-started/test-plan now scope
their claims to the unified suites and acknowledge remaining migration. Do not
remove control-rebuilding sources before the regression pair is settled. The
pinned /workspaces/hw/eval-image and all its inputs remain preserved by repo.

Quote 115 replay support now uses the same compiled generator and perf runner.
Recorded arrivals/ties, arbitrary lengths, logical model routing, prefix text and
independent untimed references are supported. Replay/tokenizer/client inputs are
pinned and snapshotted; raw rows log the original and scaled offsets. The default
fixed-shape matrix remains. See docs/test-plan.md; Azure GPU path smoke passed at 1ef78f9 (details below).

## Review validation published by repo

At 58fed2c, the history-free unit source slice (not the complete release export)
passes unit with EXPORT-MANIFEST.json identity. Dependency-free core/runtime unit
crates use --offline: the core library has no tracked Cargo.lock, so --locked
failed on a fresh export. The pre-push unit, canonical build and full CPU suite
passed; raw CPU evidence is cpu-1793928254514344324/done.json. The result index
records diagnostic metadata only. No GPU performance or control comparison was run.

Trim's review status names private build fixes 201b9cd and 7d1181c; those are not
yet in origin/main at this validation. The repo source-identity resolver also
supports frozen jobs and serializable missing-identity failures. On landing the
build fix, consolidate on that resolver (or preserve these cases in the build
resolver), and snapshot its module with the queued framework source. Do not
remove either resolver without covering Git, export and frozen-job unit cases.

## Quote 115 completed: Azure recorded-arrival smoke

`repo-azure-replay-smoke-r2/done.json` passed on the pinned stock SGLang 0.5.23
worker via the shared queue, GPU flock and guest.py. The compiled generator
replayed 4808/10, 3180/8, 110/27 and 7433/14 at offsets 0, 16185953, 30563134
and 43790474 ns, logical model qwen3-0.6b, without Python dispatch or bucketing.
All four completed with per-token SSE; 3/4 exact token/text streams, one mismatch
retained under the shared open-loop policy. Vendor after exit was 0x10de.
This is only a diagnostic path check: qualified=false, no performance/SLO or
small-sample dispatch qualification, no full matrix and no baseline changes.

The initial r1 failed before timed replay because streaming oracle preparation
used the timed token/count parser. Fix 1ef78f9 uses complete untimed non-streaming
B1 original-worker responses and retains the timed stream gates. Host unit checks
reject abort/short/missing-ID oracles. Both jobs automatically removed their own
large snapshots and retained raw logs/hashes; r1 is indexed as void/superseded.
The workload request is marked done; calibration and many-model activation remain
future scenes, not silently mapped onto one worker.

As of main1386439/92fac18, trim's build now uses the common source_identity helper
and compiles the text component from its current sources. The earlier private-fix
notes above are historical. Preserve the pinned control and its rebuilding sources.
