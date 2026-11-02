# Engineering audit

Updated **2026-11-01 (America/Los_Angeles)** by the local Codex audit lane.
Governing direction: quote 43, [design](../design.md), [test plan](../test-plan.md)
and [contribution rules](../../CONTRIBUTING.md).

**The public CPU service now passes an independent clean build and complete
integration check, including the formerly failing ELF audit.** A01/A02 are
closed by serving project `4000209` / public Linux `ed56973`; A04 was already
closed by its owner. Current findings: **0 high, 10 medium, 1 low open**. A11/A14/A15 remain closed; a later A11 timing-anchor regression was also repaired. A16 stays closed; A17 exact acceptance-artifact retention remains open and A18 adds a paged-KV oracle defect. New ordinary CUDA kernels compile bit-identically, checked formal CPU all runs pass independent readback, and single-request KV/cursor restoration is now demonstrated at its recorded boundary. Stock Qwen DPS now passes320/320 and three128-token outputs; a later explicitly patched FP32 mode also passes320/320 and three128-token outputs. Native execution and matched OS/SLO benefits remain unqualified.
L1 TCP clean offline build and L2 offline build pass; GPU TCP and four-stream lane evidence were independently checked read-only. No GPU was used by the audit. C1, full C2,
production GPU serving, native GB10 and true native device-side Graph/hybrid
remain unqualified; measured launch subsets pass and C3 is deferred.

## Audits and evidence

- **[Latest receive/recovery audit](2026-11-01-receive-recovery.md)** — d9ee385 CPU experiment; d902aa6 K/L2/census,94738a2 formal readback. A06 reproduced with three16-slot controls; normal115-release acceptance recovers; matched K1 and UUID-bound SM replay verify.
- **[Latest bounded evidence](evidence/2026-11-01-receive-recovery.json)** — actual probes/arrays,152s serve and175s SM builds, preserved audit setup failures, stopped CPU guests,120 continuation checks/nine K artifacts and nine L2 binaries.

- **[Previous controller/memory/backend audit](2026-11-01-controls-backend.md)** — implementationea1679f, supplementald2bc24a plus8b6bc40 FP32 readback; new87s canonical build/30s CPU boot, exact17/18 trees, full17-patch CPU readback, four new L2 archives and stock-DPS numerics.
- **[Previous bounded evidence](evidence/2026-11-01-controls-backend.json)** — exact firmware failure/retry, formal artifact checks, MMIO recomputation, lossless ELF storage and continuing A13.

- **[Previous CUDA-control/protocol/kernel audit](2026-11-01-control-repro.md)** — baseline258324e, kernel refresh4eddd01, test/policy refresh througha222426;448 stock outputs, exact gcc artifact reproduction, frozen v2 checks,15/16 exact source trees and a new canonical TCP build/CPU guest acceptance.
- **[Previous bounded evidence](evidence/2026-11-01-control-repro.json)** — raw/control/compiler identities, A12 clean-stage/source-regeneration limits, new15 formal acceptance, quote48 eligibility and stopped4096MiB guest evidence.

- **[Previous multi-CTA/RM audit](2026-11-01-parallel-rm.md)** — baselineecd260a, review through6badffb, supplemental10ba9b0; four fresh component builds,896 native tokens,19 L2 variants/57 binaries, full control tapes and current805e7ba2 CPU acceptance.
- **[Previous bounded evidence](evidence/2026-11-01-parallel-rm.json)** — exact pins/failures/builds/hashes, raw numerical recomputation including sequenced control-continuation reassembly, A13 section differences and remaining acceptance-artifact limits.

- **[Previous ordinary-kernel/CPU/request-state audit](2026-11-01-optim-cpu.md)** — baseline52b1e7b, review through43e3986, publication refresh907c062; clean optimized image161s, bit-identical CUDA compilation, three formal CPU all passes,12 K1 request samples and the new paged-KV negative control.
- **[Previous bounded evidence](evidence/2026-11-01-optim-cpu.json)** — raw hashes, exact pins/artifacts, complete numerical-control reproducer and verification limits.

- **[Previous Graph/PAT audit](2026-11-01-graph-pat.md)** — baseline6a3cc44, refresh3f13fe7; raw Graph/120-sample launch/PAT verification, six new clean component/regression results and current closures.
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

The latest independently checked formal tests/run.sh all is
2026-11-01-015157Z-2575733 atd9ee385 (published94738a2):
Unit109.981022s, Kernel272.349963s,
Integration288.415718s, all PASS. All17 source patches/tree,
nine artifact hashes and token/concurrent/cancel/115-balance checks verify.
Earlier complete runs remain separate literal records.

The audit separately clean-builds serving805e7ba2 in152s, then demonstrates
A06 in a4096MiB/four-vCPU CPU-only guest:15 stalled connections permit stats,
16 block all1/10/30s probes for each of three input forms; closing one restores
access. The ordinary client then passes133.776946s/320 tokens, concurrent
cancellation and115 releases. An initial audit metadata-start race and its
separately stopped guest are retained. Both guests are stopped.
Public SM replay builds175s and passes the common entry audit. No GPU was used.

Matched K1 readback verifies15 positive/120 successor tokens plus corruption
rejection and nine large artifacts. Profile pause ratio1.354463x is not
C1/OS-abstraction benefit; all six ModelOS samples exceed5s. Three new L2
branches/nine binaries and complete81952-byte stock responses verify. Later
composed197/213/watchdog/throughput publications remain outside this frozen raw
acceptance. Quote48/deferredC3/fullC2/nativeGB10 boundaries remain.

## Current findings

| ID | Severity / state | Owner and paths | Required outcome |
| --- | --- | --- | --- |
| A01 | High, **closed** | serve; `serve/build.sh`, `serve/client.py`, public `init/modelos_serve/` | New public serving source removes the four user-entry/MM roots; independent static and runtime integration pass. |
| A02 | High, **closed** | serve; `serve/build.sh:11-20`, `serve/sources.env` | Clean provisioning uses the exact public pin without an incidental upstream tag or historical patch extraction; direct build passes. |
| A03 | Medium | serve/L1; public `805e7ba2:init/modelos_l1/launch.c:143-147`, `4dfa3bc:replay.c:355`, image producer | Validate the complete selected image/layout/platform contract before resource admission; the trusted fixture still checks only magic/byte count here. |
| A04 | Medium, **closed** | serve/L1; public `replay.c` | Resource bindings precede the CPU source mapping; the old allocation-return mapping leak is gone. |
| A05 | Medium | serve/L1; public `35df7f4:init/modelos_l1/probe.c:110-112` | Retain resource/adapter ownership if recursive RM free fails instead of releasing it as if free succeeded. |
| A06 | Medium | serve; `serve/serve_core.c:79-89,322,361,461-480` | Real CPU witness:15 stalled peers permit stats;16 block all1/10/30s probes across empty/header/prompt cases. Bound lifetime/reclaim slots and preserve admitted drain/accounting. |
| A07 | Medium, partial | perf published; `serve/perf/bench.py:98-136` | Frozen throughput client implements submission TTFT and separate arrival/dispatch fields; committed perf source/results still need publication and migration. |
| A08 | Medium, partial | perf published; `serve/perf/bench.py:203-208,227-239` | Frozen throughput client passes the half-open offered-window check; committed perf source/results still need migration, with drain throughput separate. |
| A09 | Medium | perf published; `serve/perf/trace.py:24-43` | Include intersecting CPU/API intervals and clip them to the declared measurement span before union accounting. |
| A10 | Medium, partial | Claude; protected `docs/design.md` | Reconcile current test/KHO/K1 evidence, the resolved D1 clarification and deferred isolation. CPU functional completion now has independent support; preserve old failed snapshots. |
| A11 | Medium, **closed** | kexec + repo + Claude; `docs/gpu-serve/kexec.md`, caller links | Original six IDs/21 callers repaired by f7e21b8; new timing anchor regression repaired by ef6b8ba. Access guide supplies primary mirrors/private access requirements. Git inventory objects verify; anonymous access limits remain explicit. |
| A12 | Low | serve/L1 + trim + test + repo; evidence/navigation/legacy patch paths | Fix new throughput recipe stage ordering; identify committed inputs for frozen-protocol regeneration; test-reference selector/schema detail is closed by5529a4d/feb47fd and verified in the17-patch formal run. Preserve owner migration/provenance; older native ordered prepare.sh remains valid. |
| A13 | Medium | l2; `serve/gpu-l2/results/continuation.json:180,281,382` and capsule production | Distinguish exact sections from families. Newcontrol-phase data=637056 versus family736032; four new vmlinux capsules each include98976percpu bytes under that label. Binary hashes/text/rodata savings already agree. |
| A14 | Medium, **closed** | test/repo/serve; test/serve artifact inventories | Owners pinned immutable rows; all 19 first fixed rows and the later 650-row inventory verify through exact Git object bytes/digests. |
| A15 | Medium, **closed** | serve/repo; `serve/gpu-l1/README.md:3,26` | New resource-trace row discrepancy found at f7c21d1; d9b3e77 pins the correct 7080-byte blob, digest and total. |
| A16 | Medium, **closed** | serve; `launch/image.py`, public `init/modelos_l1/launch.c` | Original449-node pool/stack incompatibility reproduced CPU-only. Owner3f13fe7/1b59a988b moves metadata to heap and separates512-node command regions; static geometry/new clean build pass. |
| A17 | Medium | serve; Graph/optim result manifests, recorded native archives, `probe-modelos.py` | Freeze exact accepted image/ELF/config/source identities and checked vectors, or retain explicit availability/source-check limits. Three named archives have only log/result; fresh builds are separate results. |
| A18 | Medium, partial | serve/test; `launch/optim.cu:9-12,27-37`, public `launch.c:110-119`, `docs/gpu-serve/l1.md:861,864-867` | Qualify page selection with outputs that change under wrong mapping/table bypass, retain a failing negative control and actual vectors, and narrow the current mechanism claim. CPU-only counterexample passes both current permutations; source uses the table correctly. Proposal d2951a8 narrows the claim and test6273d5b adds the gate; functional control remains unqualified. |

The first six findings' source/validation context remains in the original
audit; current source line shifts and all closure evidence are in the follow-up.
Atd902aa6, all1188 immutable inventory rows and1579 local Markdown links pass;
no JSON parse errors. Of1473 external URLs,266 return HTTP200 and1207 are
inaccessible, retaining earlier cache results for unchanged URLs. Mechanical/
access checks are distinct from semantic support or Git-object existence.
Newer publication parent files are not silently included; A10/A12/A13/A17/A18
remain open.

## Destination gaps and verified progress

| Owner | Present boundary / remaining design work |
| --- | --- |
| serve / perf | C CPU domains pass; complete Rust Image/Instance/Request/Job/Task semantics, mature optimized backend, real LoRA and same-backend/strong-engine performance qualification remain. The four-CTA persistent GPU TCP functional path is verified. Captured three-node CUDA Graph passes;120 fixed-position samples compare finite/graph/persistent/software-graph-aware modes. Ordinary WMMA/tiled-softmax/multi-stream fixtures now execute; A18 limits paged-addressing qualification. Native device-side CUDA Graph and a true persistent+CUDA Graph combination remain unqualified. The new multi-CTA896-token result and five-node chain now pass independent raw readback; Graph is favored only for this tested decoder, whose128/128 rate is7.980 versus normal-engine757.306 tokens/s at different arithmetic/request boundaries. Stock-DPS B1 numerics now qualify at declared FP16; native DPS, optimized ModelOS performance and OS advantages remain unqualified. |
| l2 | Named capture omissions are closed; native diagnostic reductions and a split host/GSP compute allocation execute correctly. A later checked native continuation removes the CPU compute object; RM context-buffer/FECS preparation, mappings, bootstrap and transport remain. Nineteen variants/57 archived binaries and named-RM text reduction247274bytes/7.45% now independently verify; the fresh no-gr-rtti build passes. The hybrid is not an RM-free backend or a CUDA Graph result. Three further UUID-bound SM/proxy branches and nine artifacts verify; observer and replay variants are distinct. Later composed/transport/watchdog results are owner publications pending separate raw verification. |
| kexec / trim | Public K1 retains weights/cubin and reconstructs first token59039; PAT-controlled K1 median30.497s from pre-kexec,39.741s including preparation; repaired cold32.982s from QEMU spawn. The old30.428s snapshot remains historical; public K2 fails at the live-WPR2 guard before adoption. New K1 single-request actual KV/cursor restoration checks96 next tokens across12 positive runs; restore pause medians6.024/6.234s miss5s. New matched kernel replacement verifies120 continuations/15 positive guests plus corruption rejection; Linux also restores KV. Observed stronger-profile ratio1.354463x; ModelOS medians6.030/6.138s still miss5s. Multi-request/Job/optimizer, live-context, gateway/fullC2 and matched optimized recovery remain unqualified. |
| serve / Claude | Native GB10/arm64 implementation and measured unique-physical-page accounting remain unqualified. RTX host/VRAM evidence is not a GB10 memory contract. |

## Fixes and delivery

This increment strengthens A06 with real failure/control/recovery evidence,
refreshes full CPU readback, checks matched K1 arithmetic/artifact retention,
and verifies partial L2 SM replay with a fresh offline build. Only audit docs/
evidence changed. A13 remains; A12 adds precise stale navigation sentences.
Audit setup/start errors remain explicit and both own guests stopped.
Completed audit intermediates reclaimed409812456logical bytes with unchanged
final artifacts/full logs. Other owners, dirty work, GPU and PVC lifecycle
remain untouched.

Precise messages are queued in the controller's `logs/` and owning Workspace
`/workspaces/logs/` as `audit-handoff-20261101-<owner>.md`; `serve`, `perf`,
`trim`, `l2`, `kexec`, `test`, `repo`, `claude` and `mega` have named instructions and
paths. File delivery/readback is checked; **agent consumption is unverified**.
No active lane was interrupted, resumed concurrently or replaced.
