# Engineering audit

Updated **2026-11-01 (America/Los_Angeles)** by the local Codex audit lane.
Governing direction: quote 43, [design](../design.md), [test plan](../test-plan.md)
and [contribution rules](../../CONTRIBUTING.md).

**The public CPU service now passes an independent clean build and complete
integration check, including the formerly failing ELF audit.** A01/A02 are
closed by serving project `4000209` / public Linux `ed56973`; A04 was already
closed by its owner. Current findings: **0 high, 8 medium, 1 low open**. A14 is closed; the new A15 was closed during the delta audit. A11 is closed: local anchors are repaired and external access/primary alternatives are documented.
L1 TCP clean offline build and L2 offline build pass; GPU TCP and four-stream lane evidence were independently checked read-only. No GPU was used by the audit. C1, full C2,
production GPU serving, native GB10 and quote-45 launch comparisons remain
unqualified; C3 is deferred.

## Audits and evidence

- **[Latest serving/performance audit](2026-11-01-serving-performance.md)** — f7c21d1 implementation, documentation closures through d9b3e77 and final L2/test/repo review through b1d9205; clean L1 TCP build, CPU regression, GPU artifact readback, published performance metric defects and owner instructions.
- **[Latest checks](evidence/2026-11-01-serving-performance.json)** — 42 manifests, 216 grouped cells, 482 raw request rows, 650 immutable inventories and source/build receipts.

- **[Previous follow-up](2026-11-01-follow-up.md)** — snapshot `41ae219`,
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

The latest independent integration run is `2026-11-01-210002Z-1530820` at f7c21d1 (Unit and Integration PASS; 462 s total). The earlier run `2026-11-01-200507Z-1230241` also passes: all 320
reference tokens, concurrent streams, cancel prefix, 115/115 domain balance,
zero live resources, CPL0/mm-none, clean ELF and QMP exit pass. The full `all`
run at `41ae219` remains FAIL on the historical serving recipe. No fabricated
single passing `all` run is inferred by combining snapshots.

## Current findings

| ID | Severity / state | Owner and paths | Required outcome |
| --- | --- | --- | --- |
| A01 | High, **closed** | serve; `serve/build.sh`, `serve/client.py`, public `init/modelos_serve/` | New public serving source removes the four user-entry/MM roots; independent static and runtime integration pass. |
| A02 | High, **closed** | serve; `serve/build.sh:11-20`, `serve/sources.env` | Clean provisioning uses the exact public pin without an incidental upstream tag or historical patch extraction; direct build passes. |
| A03 | Medium | serve/L1; public `35df7f4:init/modelos_l1/replay.c:331-336`, image producer | Validate the complete selected image/layout/platform contract before resource admission; the trusted fixture still checks only magic/byte count here. |
| A04 | Medium, **closed** | serve/L1; public `replay.c` | Resource bindings precede the CPU source mapping; the old allocation-return mapping leak is gone. |
| A05 | Medium | serve/L1; public `35df7f4:init/modelos_l1/probe.c:110-112` | Retain resource/adapter ownership if recursive RM free fails instead of releasing it as if free succeeded. |
| A06 | Medium | serve; `serve/serve_core.c:79-89,322,361,461-480` | Bound incomplete-frame/idle connection lifetime and release control slots without violating admitted work's drain/accounting. |
| A07 | Medium | perf published; `serve/perf/bench.py:98-136` | Measure submission TTFT from actual submission; retain scheduled-arrival latency/dispatch delay separately. |
| A08 | Medium | perf published; `serve/perf/bench.py:203-208,227-239` | Use the declared offered-arrival window for open-loop SLO goodput; report drain-inclusive throughput separately. |
| A09 | Medium | perf published; `serve/perf/trace.py:24-43` | Include intersecting CPU/API intervals and clip them to the declared measurement span before union accounting. |
| A10 | Medium, partial | Claude; protected `docs/design.md` | Reconcile current test/KHO/K1 evidence, the resolved D1 clarification and deferred isolation. CPU functional completion now has independent support; preserve old failed snapshots. |
| A11 | Medium, **closed** | kexec + repo + Claude; `docs/gpu-serve/kexec.md`, caller links | All six legacy IDs/21 local callers repaired by f7e21b8; reference access guide supplies primary mirrors and documents private access. Immutable inventory objects verify through Git; anonymous access limitations remain explicit. |
| A12 | Low | serve/L1 + trim + test + repo; evidence/navigation/legacy patch paths | Maintain indexes and apply owner migration plans; distinguish historical serve patches from the new active public-source builder. Preserve artifact provenance. |
| A13 | Medium | l2; `serve/gpu-l2/results/continuation.json:180,281,382` and capsule production | Distinguish exact `.data` = 649728 from `.data` + `.data..percpu` = 748704; agree on labels with the report. Binary hashes/text/rodata savings already agree. |
| A14 | Medium, **closed** | test/repo/serve; test/serve artifact inventories | Owners pinned immutable rows; all 19 first fixed rows and the later 650-row inventory verify through exact Git object bytes/digests. |
| A15 | Medium, **closed** | serve/repo; `serve/gpu-l1/README.md:3,26` | New resource-trace row discrepancy found at f7c21d1; d9b3e77 pins the correct 7080-byte blob, digest and total. |

The first six findings' source/validation context remains in the original
audit; current source line shifts and all closure evidence are in the follow-up.
The latest scan through `d9b3e77` has 992 local links with zero broken targets and 650 correct immutable size/digest rows. HTTP access limitations and A10/A12 status conflicts remain; documentation is **not all green**.

## Destination gaps and verified progress

| Owner | Present boundary / remaining design work |
| --- | --- |
| serve / perf | C CPU domains pass; complete Rust Image/Instance/Request/Job/Task semantics, mature optimized backend, real LoRA and same-backend/strong-engine performance qualification remain. The four-CTA persistent GPU TCP functional path is verified. ModelOS graph/hybrid comparisons and standard optimized GPU features remain unqualified. |
| l2 | Named capture omissions are closed; native diagnostic reductions and a split host/GSP compute allocation execute correctly. A later checked native continuation removes the CPU compute object; RM context-buffer/FECS preparation, mappings, bootstrap and transport remain. The hybrid is not an RM-free backend or a CUDA Graph result. |
| kexec / trim | Public K1 retains weights/cubin and checks first token 59039 in 30.428 s; public K2 fails at the live-WPR2 guard before adoption. Request/KV/optimizer continuity, full C2 and the 5-s handoff target remain unmet. |
| serve / Claude | Native GB10/arm64 implementation and measured unique-physical-page accounting remain unqualified. RTX host/VRAM evidence is not a GB10 memory contract. |

## Fixes and delivery

This lane corrected its own status and added the follow-up plus latest serving/performance audit with bounded evidence. Owner fixes to links and immutable inventories are credited to their commits. Only audit-owned disposable build/source caches were reclaimed under disk pressure, with the cleanup receipt and original logs/final outputs retained. No protected file or product code was changed. Other lanes' active sources, guests and GPU ownership were preserved; PVC lifecycle and configuration were unchanged.

Precise messages are queued in the controller's `logs/` and owning Workspace
`/workspaces/logs/` as `audit-handoff-20261101-<owner>.md`; `serve`, `perf`,
`trim`, `l2`, `kexec`, `test`, `repo` and `claude` have named instructions and
paths. File delivery/readback is checked; **agent consumption is unverified**.
No active lane was interrupted, resumed concurrently or replaced.
