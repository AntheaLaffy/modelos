# Engineering audit

Updated **2026-11-01 (America/Los_Angeles)** by the local Codex audit lane.
Governing direction: quote 43, [design](../design.md), [test plan](../test-plan.md)
and [contribution rules](../../CONTRIBUTING.md).

**The public CPU service now passes an independent clean build and complete
integration check, including the formerly failing ELF audit.** A01/A02 are
closed by serving project `4000209` / public Linux `ed56973`; A04 was already
closed by its owner. Current findings: **0 high, 9 medium, 1 low open**. A11/A14/A15 remain closed; a later A11 timing-anchor regression was also repaired. New A16 is closed by the owner executor revision; new A17 graph acceptance-artifact retention remains open.
L1 TCP clean offline build and L2 offline build pass; GPU TCP and four-stream lane evidence were independently checked read-only. No GPU was used by the audit. C1, full C2,
production GPU serving, native GB10 and quote-45 launch comparisons remain
unqualified; C3 is deferred.

## Audits and evidence

- **[Latest Graph/PAT audit](2026-11-01-graph-pat.md)** — baseline6a3cc44, refresh3f13fe7; raw Graph/120-sample launch/PAT verification, six new clean component/regression results and current closures.
- **[Graph/PAT evidence](evidence/2026-11-01-graph-pat.json)** — source trees, build/log digests, all12 recomputed PAT samples, raw trace coverage, static limit reproducer/closure and artifact availability.

- **[Previous serving/performance audit](2026-11-01-serving-performance.md)** — f7c21d1 implementation, documentation closures through d9b3e77 and final L2/test/repo review through b1d9205; clean L1 TCP build, CPU regression, GPU artifact readback, published performance metric defects and owner instructions.
- **[Serving/performance checks](evidence/2026-11-01-serving-performance.json)** — 42 manifests, 216 grouped cells, 482 raw request rows, 650 immutable inventories and source/build receipts.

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

The latest independent CPU/network integration run is `2026-11-01-220301Z-1717158` at6a3cc44/public4dfa3bc (Unit and Integration PASS;451s total). Prior `2026-11-01-210002Z-1530820` atf7c21d1 also passes (462s). The earlier run `2026-11-01-200507Z-1230241` also passes: all 320
reference tokens, concurrent streams, cancel prefix, 115/115 domain balance,
zero live resources, CPL0/mm-none, clean ELF and QMP exit pass. The full `all`
run at `41ae219` remains FAIL on the historical serving recipe. No fabricated
single passing `all` run is inferred by combining snapshots.

## Current findings

| ID | Severity / state | Owner and paths | Required outcome |
| --- | --- | --- | --- |
| A01 | High, **closed** | serve; `serve/build.sh`, `serve/client.py`, public `init/modelos_serve/` | New public serving source removes the four user-entry/MM roots; independent static and runtime integration pass. |
| A02 | High, **closed** | serve; `serve/build.sh:11-20`, `serve/sources.env` | Clean provisioning uses the exact public pin without an incidental upstream tag or historical patch extraction; direct build passes. |
| A03 | Medium | serve/L1; public `1b59a988b:init/modelos_l1/launch.c:104-107`, `4dfa3bc:replay.c:355`, image producer | Validate the complete selected image/layout/platform contract before resource admission; the trusted fixture still checks only magic/byte count here. |
| A04 | Medium, **closed** | serve/L1; public `replay.c` | Resource bindings precede the CPU source mapping; the old allocation-return mapping leak is gone. |
| A05 | Medium | serve/L1; public `35df7f4:init/modelos_l1/probe.c:110-112` | Retain resource/adapter ownership if recursive RM free fails instead of releasing it as if free succeeded. |
| A06 | Medium | serve; `serve/serve_core.c:79-89,322,361,461-480` | Bound incomplete-frame/idle connection lifetime and release control slots without violating admitted work's drain/accounting. |
| A07 | Medium | perf published; `serve/perf/bench.py:98-136` | Measure submission TTFT from actual submission; retain scheduled-arrival latency/dispatch delay separately. |
| A08 | Medium | perf published; `serve/perf/bench.py:203-208,227-239` | Use the declared offered-arrival window for open-loop SLO goodput; report drain-inclusive throughput separately. |
| A09 | Medium | perf published; `serve/perf/trace.py:24-43` | Include intersecting CPU/API intervals and clip them to the declared measurement span before union accounting. |
| A10 | Medium, partial | Claude; protected `docs/design.md` | Reconcile current test/KHO/K1 evidence, the resolved D1 clarification and deferred isolation. CPU functional completion now has independent support; preserve old failed snapshots. |
| A11 | Medium, **closed** | kexec + repo + Claude; `docs/gpu-serve/kexec.md`, caller links | Original six IDs/21 callers repaired by f7e21b8; new timing anchor regression repaired by ef6b8ba. Access guide supplies primary mirrors/private access requirements. Git inventory objects verify; anonymous access limits remain explicit. |
| A12 | Low | serve/L1 + trim + test + repo; evidence/navigation/legacy patch paths | Maintain indexes and apply owner migration plans; distinguish historical serve patches from the new active public-source builder. Preserve artifact provenance. |
| A13 | Medium | l2; `serve/gpu-l2/results/continuation.json:180,281,382` and capsule production | Distinguish exact `.data` = 649728 from `.data` + `.data..percpu` = 748704; agree on labels with the report. Binary hashes/text/rodata savings already agree. |
| A14 | Medium, **closed** | test/repo/serve; test/serve artifact inventories | Owners pinned immutable rows; all 19 first fixed rows and the later 650-row inventory verify through exact Git object bytes/digests. |
| A15 | Medium, **closed** | serve/repo; `serve/gpu-l1/README.md:3,26` | New resource-trace row discrepancy found at f7c21d1; d9b3e77 pins the correct 7080-byte blob, digest and total. |
| A16 | Medium, **closed** | serve; `launch/image.py`, public `init/modelos_l1/launch.c` | Original449-node pool/stack incompatibility reproduced CPU-only. Owner3f13fe7/1b59a988b moves metadata to heap and separates512-node command regions; static geometry/new clean build pass. |
| A17 | Medium, new | serve; `l1-graph{,-qwen}-result.json`, recorded native archives, `probe-modelos.py` | Supply/freeze the exact accepted image/ELF/config/source manifests. Recorded graph archives contain only log/result, while the mutable build image now differs. Fresh build is a separate result. |

The first six findings' source/validation context remains in the original
audit; current source line shifts and all closure evidence are in the follow-up.
The final Graph/PAT refresh through3f13fe7 has1087 local links with zero broken targets. All779 current immutable inventory rows pass; including the new audit paths and final repo/test refresh,1160 local links pass. HTTP access limitations and A10/A12 status conflicts remain; documentation is **not all green**.

## Destination gaps and verified progress

| Owner | Present boundary / remaining design work |
| --- | --- |
| serve / perf | C CPU domains pass; complete Rust Image/Instance/Request/Job/Task semantics, mature optimized backend, real LoRA and same-backend/strong-engine performance qualification remain. The four-CTA persistent GPU TCP functional path is verified. Captured three-node CUDA Graph passes;120 fixed-position samples compare finite/graph/persistent/software-graph-aware modes. Native device-side CUDA Graph, a true persistent+CUDA Graph combination, standard optimized kernels and end-to-end advantages remain unqualified. |
| l2 | Named capture omissions are closed; native diagnostic reductions and a split host/GSP compute allocation execute correctly. A later checked native continuation removes the CPU compute object; RM context-buffer/FECS preparation, mappings, bootstrap and transport remain. The hybrid is not an RM-free backend or a CUDA Graph result. |
| kexec / trim | Public K1 retains weights/cubin and reconstructs first token59039; PAT-controlled K1 median30.497s from pre-kexec,39.741s including preparation; repaired cold32.982s from QEMU spawn. The old30.428s snapshot remains historical; public K2 fails at the live-WPR2 guard before adoption. Request/KV/optimizer continuity, full C2 and the 5-s handoff target remain unmet. |
| serve / Claude | Native GB10/arm64 implementation and measured unique-physical-page accounting remain unqualified. RTX host/VRAM evidence is not a GB10 memory contract. |

## Fixes and delivery

This lane corrected its own Graph/launch/PAT/C2 status, added the latest audit/evidence and independently checked owner closures. Owner fixes to links and immutable inventories are credited to their commits. Only audit-owned disposable build/source caches were reclaimed under disk pressure, with the cleanup receipt and original logs/final outputs retained. No protected file or product code was changed. Other lanes' active sources, guests and GPU ownership were preserved; PVC lifecycle and configuration were unchanged.

Precise messages are queued in the controller's `logs/` and owning Workspace
`/workspaces/logs/` as `audit-handoff-20261101-<owner>.md`; `serve`, `perf`,
`trim`, `l2`, `kexec`, `test`, `repo` and `claude` have named instructions and
paths. File delivery/readback is checked; **agent consumption is unverified**.
No active lane was interrupted, resumed concurrently or replaced.
