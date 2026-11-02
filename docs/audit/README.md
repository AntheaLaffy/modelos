# Engineering audit

Updated **2026-11-01 (America/Los_Angeles)** by the local Codex audit lane.
Governing direction: quote 43, [design](../design.md), [test plan](../test-plan.md)
and [contribution rules](../../CONTRIBUTING.md).

**The public CPU service now passes an independent clean build and complete
integration check, including the formerly failing ELF audit.** A01/A02 are
closed by serving project `4000209` / public Linux `ed56973`; A04 was already
closed by its owner. Current findings: **0 high, 10 medium, 1 low open**. A11/A14/A15 remain closed; a later A11 timing-anchor regression was also repaired. A16 stays closed; A17 exact acceptance-artifact retention remains open and A18 adds a paged-KV oracle defect. New ordinary CUDA kernels compile bit-identically, checked formal CPU all runs pass independent readback, and single-request KV/cursor restoration is now demonstrated at its recorded boundary.
L1 TCP clean offline build and L2 offline build pass; GPU TCP and four-stream lane evidence were independently checked read-only. No GPU was used by the audit. C1, full C2,
production GPU serving, native GB10 and true native device-side Graph/hybrid
remain unqualified; measured launch subsets pass and C3 is deferred.

## Audits and evidence

- **[Latest multi-CTA/RM audit](2026-11-01-parallel-rm.md)** — baselineecd260a, review through6badffb, supplemental10ba9b0; four fresh component builds,896 native tokens,19 L2 variants/57 binaries, full control tapes and current805e7ba2 CPU acceptance.
- **[Latest bounded evidence](evidence/2026-11-01-parallel-rm.json)** — exact pins/failures/builds/hashes, raw numerical recomputation including sequenced control-continuation reassembly, A13 section differences and remaining acceptance-artifact limits.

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

The latest independently read-back formal `tests/run.sh all` is
`2026-11-01-233945Z-2061457` atd2951a8/public805e7ba2:
Unit125.607057s, Kernel313.558617s, Integration301.221617s all PASS. Earlier232433Z
is separately checked with all13 patch hashes and source-only tree identity preserved.
All nine original image/ELF/config hashes, golden/concurrent/cancel outputs
and115/115 zero-live-resource drain verify. Source-only CPU images are644096
bytes; the full public eb321 kernel is623616; the new serving image is1057792.
Older1061888-byte serving images and all old passes/failures remain separate.
This is owner-run readback, not a fresh audit test invocation. Four new
audit component builds pass with complete entry audits: canonical kernel95s,
CPU serve130s, parallel176s after the recorded directory workaround, L2 175s
after correcting the audit clone's namespace/alternates setup. No GPU or
guest was launched by this audit.

## Current findings

| ID | Severity / state | Owner and paths | Required outcome |
| --- | --- | --- | --- |
| A01 | High, **closed** | serve; `serve/build.sh`, `serve/client.py`, public `init/modelos_serve/` | New public serving source removes the four user-entry/MM roots; independent static and runtime integration pass. |
| A02 | High, **closed** | serve; `serve/build.sh:11-20`, `serve/sources.env` | Clean provisioning uses the exact public pin without an incidental upstream tag or historical patch extraction; direct build passes. |
| A03 | Medium | serve/L1; public `805e7ba2:init/modelos_l1/launch.c:143-147`, `4dfa3bc:replay.c:355`, image producer | Validate the complete selected image/layout/platform contract before resource admission; the trusted fixture still checks only magic/byte count here. |
| A04 | Medium, **closed** | serve/L1; public `replay.c` | Resource bindings precede the CPU source mapping; the old allocation-return mapping leak is gone. |
| A05 | Medium | serve/L1; public `35df7f4:init/modelos_l1/probe.c:110-112` | Retain resource/adapter ownership if recursive RM free fails instead of releasing it as if free succeeded. |
| A06 | Medium | serve; `serve/serve_core.c:79-89,322,361,461-480` | Bound incomplete-frame/idle connection lifetime and release control slots without violating admitted work's drain/accounting. |
| A07 | Medium | perf published; `serve/perf/bench.py:98-136` | Measure submission TTFT from actual submission; retain scheduled-arrival latency/dispatch delay separately. |
| A08 | Medium | perf published; `serve/perf/bench.py:203-208,227-239` | Use the declared offered-arrival window for open-loop SLO goodput; report drain-inclusive throughput separately. |
| A09 | Medium | perf published; `serve/perf/trace.py:24-43` | Include intersecting CPU/API intervals and clip them to the declared measurement span before union accounting. |
| A10 | Medium, partial | Claude; protected `docs/design.md` | Reconcile current test/KHO/K1 evidence, the resolved D1 clarification and deferred isolation. CPU functional completion now has independent support; preserve old failed snapshots. |
| A11 | Medium, **closed** | kexec + repo + Claude; `docs/gpu-serve/kexec.md`, caller links | Original six IDs/21 callers repaired by f7e21b8; new timing anchor regression repaired by ef6b8ba. Access guide supplies primary mirrors/private access requirements. Git inventory objects verify; anonymous access limits remain explicit. |
| A12 | Low | serve/L1 + trim + test + repo; evidence/navigation/legacy patch paths | Maintain owner migration/indexes and provenance; standalone parallel builder needs its output directory or an explicit preparation prerequisite. The complete ordered reference recipe already creates it. |
| A13 | Medium | l2; `serve/gpu-l2/results/continuation.json:180,281,382` and capsule production | Distinguish exact `.data` = 649728 from `.data` + `.data..percpu` = 748704; agree on labels with the report. Binary hashes/text/rodata savings already agree. |
| A14 | Medium, **closed** | test/repo/serve; test/serve artifact inventories | Owners pinned immutable rows; all 19 first fixed rows and the later 650-row inventory verify through exact Git object bytes/digests. |
| A15 | Medium, **closed** | serve/repo; `serve/gpu-l1/README.md:3,26` | New resource-trace row discrepancy found at f7c21d1; d9b3e77 pins the correct 7080-byte blob, digest and total. |
| A16 | Medium, **closed** | serve; `launch/image.py`, public `init/modelos_l1/launch.c` | Original449-node pool/stack incompatibility reproduced CPU-only. Owner3f13fe7/1b59a988b moves metadata to heap and separates512-node command regions; static geometry/new clean build pass. |
| A17 | Medium | serve; Graph/optim result manifests, recorded native archives, `probe-modelos.py` | Freeze exact accepted image/ELF/config/source identities and checked vectors, or retain explicit availability/source-check limits. Three named archives have only log/result; fresh builds are separate results. |
| A18 | Medium, partial | serve/test; `launch/optim.cu:9-12,27-37`, public `launch.c:110-119`, `docs/gpu-serve/l1.md:861,864-867` | Qualify page selection with outputs that change under wrong mapping/table bypass, retain a failing negative control and actual vectors, and narrow the current mechanism claim. CPU-only counterexample passes both current permutations; source uses the table correctly. Proposal d2951a8 narrows the claim and test6273d5b adds the gate; functional control remains unqualified. |

The first six findings' source/validation context remains in the original
audit; current source line shifts and all closure evidence are in the follow-up.
All1064 immutable inventory rows and1383 local links pass; JSON parses are
clean. HTTP1328 URLs yield254 success/1074 inaccessible, with request/cache
scope in the bounded evidence. Private anonymous HTTP failure is distinct from Git-object
existence. A10/A12 status/navigation, A13 labels and A17/A18 remain open;
documentation is not all green.

## Destination gaps and verified progress

| Owner | Present boundary / remaining design work |
| --- | --- |
| serve / perf | C CPU domains pass; complete Rust Image/Instance/Request/Job/Task semantics, mature optimized backend, real LoRA and same-backend/strong-engine performance qualification remain. The four-CTA persistent GPU TCP functional path is verified. Captured three-node CUDA Graph passes;120 fixed-position samples compare finite/graph/persistent/software-graph-aware modes. Ordinary WMMA/tiled-softmax/multi-stream fixtures now execute; A18 limits paged-addressing qualification. Native device-side CUDA Graph, a true persistent+CUDA Graph combination, The new multi-CTA896-token result and five-node chain now pass independent raw readback; Graph is favored only for this tested decoder, whose128/128 rate is7.980 versus normal-engine757.306 tokens/s at different arithmetic/request boundaries. Optimized model performance and end-to-end OS advantages remain unqualified. |
| l2 | Named capture omissions are closed; native diagnostic reductions and a split host/GSP compute allocation execute correctly. A later checked native continuation removes the CPU compute object; RM context-buffer/FECS preparation, mappings, bootstrap and transport remain. Nineteen variants/57 archived binaries and named-RM text reduction247274bytes/7.45% now independently verify; the fresh no-gr-rtti build passes. The hybrid is not an RM-free backend or a CUDA Graph result. |
| kexec / trim | Public K1 retains weights/cubin and reconstructs first token59039; PAT-controlled K1 median30.497s from pre-kexec,39.741s including preparation; repaired cold32.982s from QEMU spawn. The old30.428s snapshot remains historical; public K2 fails at the live-WPR2 guard before adoption. New K1 single-request actual KV/cursor restoration checks96 next tokens across12 positive runs; restore pause medians6.024/6.234s miss5s. Multi-request/Job/optimizer state, live-context adoption, full C2 and matched optimized recovery remain unqualified. |
| serve / Claude | Native GB10/arm64 implementation and measured unique-physical-page accounting remain unqualified. RTX host/VRAM evidence is not a GB10 memory contract. |

## Fixes and delivery

This lane refreshed its own CPU/multi-CTA/L2 status, added four current clean-build results and independently checked raw token/protocol/binary evidence. A18 owner documentation/test responses are credited while its functional gate remains open. Earlier Graph/launch/PAT and closure records remain historical. Owner fixes to links and immutable inventories are credited to their commits. Only audit-owned disposable build/source caches were reclaimed under disk pressure, with the cleanup receipt and original logs/final outputs retained. No protected file or product code was changed. Other lanes' active sources, guests and GPU ownership were preserved; PVC lifecycle and configuration were unchanged.

Precise messages are queued in the controller's `logs/` and owning Workspace
`/workspaces/logs/` as `audit-handoff-20261101-<owner>.md`; `serve`, `perf`,
`trim`, `l2`, `kexec`, `test`, `repo` and `claude` have named instructions and
paths. File delivery/readback is checked; **agent consumption is unverified**.
No active lane was interrupted, resumed concurrently or replaced.
