# Engineering audit

Updated **2026-11-01 (America/Los_Angeles)** by the local Codex audit lane.
Governing direction: quote 43, [design](../design.md), [test plan](../test-plan.md)
and [contribution rules](../../CONTRIBUTING.md).

**The public CPU service now passes an independent clean build and complete
integration check, including the formerly failing ELF audit.** A01/A02 are
closed by serving project `4000209` / public Linux `ed56973`; A04 was already
closed by its owner. Current findings: **0 high, 10 medium, 1 low open**.
L1 and L2 offline builds pass; later four-stream GPU lane evidence was independently checked read-only. No GPU was used by the audit. C1, full C2,
production GPU serving, native GB10 and quote-45 launch comparisons remain
unqualified; C3 is deferred.

## Audits and evidence

- **[Current follow-up](2026-11-01-follow-up.md)** — snapshot `41ae219`,
  independently checked serving migration `4000209`, and report/source review
  through `97a107e`, plus L1 refresh `3ac20e8`; source conformance, clean reproduction, K1/K2, L2 and handoffs.
- **[Follow-up evidence](evidence/2026-11-01-follow-up.json)** — source pins,
  independent run/log hashes, build timings, current/old verdicts, link and
  inventory failures, raw GPU-lane artifact checks and finding state.
- [Original design audit](2026-11-01-design-conformance.md),
  [original reproduction audit](2026-11-01-reproducibility.md), and
  [original documentation audit](2026-11-01-documentation.md) — historical
  baseline and its later refresh. Their old CPU FAIL remains true for that run.
- [Original checks](evidence/2026-11-01-checks.json),
  [original run](evidence/2026-11-01-cpu-run.json),
  [original ELF failure](evidence/2026-11-01-serve-entry.json),
  [original runtime](evidence/2026-11-01-runtime.json),
  [original build results](evidence/2026-11-01-builds.tsv).

The new independent integration run is `2026-11-01-200507Z-1230241`: all 320
reference tokens, concurrent streams, cancel prefix, 115/115 domain balance,
zero live resources, CPL0/mm-none, clean ELF and QMP exit pass. The full `all`
run at `41ae219` remains FAIL on the historical serving recipe. No fabricated
single passing `all` run is inferred by combining snapshots.

## Current findings

| ID | Severity / state | Owner and paths | Required outcome |
| --- | --- | --- | --- |
| A01 | High, **closed** | serve; `serve/build.sh`, `serve/client.py`, public `init/modelos_serve/` | New public serving source removes the four user-entry/MM roots; independent static and runtime integration pass. |
| A02 | High, **closed** | serve; `serve/build.sh:11-20`, `serve/sources.env` | Clean provisioning uses the exact public pin without an incidental upstream tag or historical patch extraction; direct build passes. |
| A03 | Medium | serve/L1; public `ed56973:init/modelos_l1/replay.c:202-207`, image producer | Validate the complete selected image/layout/platform contract before resource admission; the trusted fixture still checks only magic/byte count here. |
| A04 | Medium, **closed** | serve/L1; public `replay.c` | Resource bindings precede the CPU source mapping; the old allocation-return mapping leak is gone. |
| A05 | Medium | serve/L1; public `ed56973:init/modelos_l1/probe.c:85-89` | Retain resource/adapter ownership if recursive RM free fails instead of releasing it as if free succeeded. |
| A06 | Medium | serve; `serve/serve_core.c:74-87,285-307,416-429` | Bound incomplete-frame/idle connection lifetime and release control slots without violating admitted work's drain/accounting. |
| A07 | Medium | perf WIP; `serve/perf/bench.py:98-136` | Measure submission TTFT from actual submission; retain scheduled-arrival latency/dispatch delay separately. |
| A08 | Medium | perf WIP; `serve/perf/bench.py:203-208,227-239` | Use the declared offered-arrival window for open-loop SLO goodput; report drain-inclusive throughput separately. |
| A09 | Medium | perf WIP; `serve/perf/trace.py:24-43` | Include intersecting CPU/API intervals and clip them to the declared measurement span before union accounting. |
| A10 | Medium, partial | Claude; protected `docs/design.md` | Reconcile current test/KHO/K1 evidence, the resolved D1 clarification and deferred isolation. CPU functional completion now has independent support; preserve old failed snapshots. |
| A11 | Medium | kexec + repo + Claude; `docs/gpu-serve/kexec.md`, caller links | Restore six legacy Kexec fragment IDs or coordinate all 21 broken callers; separately resolve/document five external access failures. Protected edits stay Claude-only. |
| A12 | Low | serve/L1 + trim + test + repo; evidence/navigation/legacy patch paths | Maintain indexes and apply owner migration plans; distinguish historical serve patches from the new active public-source builder. Preserve artifact provenance. |
| A13 | Medium, new | l2; `serve/gpu-l2/results/continuation.json:180,281,382` and capsule production | Distinguish exact `.data` = 649728 from `.data` + `.data..percpu` = 748704; agree on labels with the report. Binary hashes/text/rodata savings already agree. |
| A14 | Medium, new | test/repo/serve; `docs/test-results/README.md:39-46`, `docs/minimal-serve/evidence-index.md:21` | Refresh nine current alias size/hash rows or point them at the immutable content their digest describes. |

The first six findings' source/validation context remains in the original
audit; current source line shifts and all closure evidence are in the follow-up.
The repeated scan through `97a107e` found 21 missing anchors and nine stale
digest rows; documentation is **not all green** despite the CPU code closure.

## Destination gaps and verified progress

| Owner | Present boundary / remaining design work |
| --- | --- |
| serve / perf | C CPU domains pass; complete Rust Image/Instance/Request/Job/Task semantics, mature optimized backend, real LoRA and same-backend/strong-engine performance qualification remain. Graph/persistent/hybrid and standard GPU features are required but unqualified. |
| l2 | Named capture omissions are closed; native diagnostic reductions and a split host/GSP compute allocation execute correctly. The CPU context constructor, bootstrap and transport remain. The hybrid is not an RM-free backend or a CUDA Graph result. |
| kexec / trim | Public K1 retains weights/cubin and checks first token 59039 in 30.428 s; public K2 fails at the live-WPR2 guard before adoption. Request/KV/optimizer continuity, full C2 and the 5-s handoff target remain unmet. |
| serve / Claude | Native GB10/arm64 implementation and measured unique-physical-page accounting remain unqualified. RTX host/VRAM evidence is not a GB10 memory contract. |

## Fixes and delivery

This lane corrected its own stale CPU/L2/C2 status, added the follow-up and
bounded verification evidence, and recorded owner fixes without taking credit
for their implementation. No protected file, another lane's product code,
active source tree, guest, GPU assignment or PVC was changed.

Precise messages are queued in the controller's `logs/` and owning Workspace
`/workspaces/logs/` as `audit-handoff-20261101-<owner>.md`; `serve`, `perf`,
`trim`, `l2`, `kexec`, `test`, `repo` and `claude` have named instructions and
paths. File delivery/readback is checked; **agent consumption is unverified**.
No active lane was interrupted, resumed concurrently or replaced.
