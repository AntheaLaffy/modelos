# Engineering audit

Updated **2026-11-01 (America/Los_Angeles)** by the local Codex audit lane.
Governing direction: quote 43, [design](../design.md), [test plan](../test-plan.md)
and [contribution rules](../../CONTRIBUTING.md).

**Current independently audited snapshot3179efb.**
Findings: **0 high,14 medium,1 low open**. New A22: native builder can reuse
an old private source copy while advertising the shared tree's newer commit;
CPU witness and actual a2/d6 mismatches verify. Fresh native build fails at
missing driver link6s and diagnostic-symbol link95s; optional scratch retry
was stopped during measured storage pressure. A02 remains closed at unchanged
default inputs; prior9 CPU artifact hashes verify. Token-boundary C2 checks
1968 actual resumed IDs, not complete service/control recovery. Production
copy passes a bounded fixture; attention still fails. New d6 full ELF and
public TCP numerical/SLO evidence verify. Protected design mixes DPS phase
baselines; four new caller anchors fail. C1/full C2 unqualified; C3 deferred.
No GPU, guest or other agent used this turn.

## Audits and evidence

- **[Latest continuation/native/source audit](2026-11-02-continuation-native.md)** — snapshot3179efb, new A22 CPU/source witness and clean native failures, actual resumed-token/matched numerical checks, production-code boundaries and L2 readback.
- **[Latest bounded evidence](evidence/2026-11-02-continuation-native.json)** — exact old/new source hashes, original-prefix reproducer,36 L2 binaries, current public ELF/static audit,12s tooling build, numerical ratios and four missing anchors.

- **[Previous public CPU/reclaim/L2 audit](2026-11-01-reclaim-controls.md)** — snapshot91236bd, A02 closed, clean23-patch/full CPU acceptance,204s L1, exact buddy/source guards, six L2 archives and persistent TCP numerics.
- **[Previous bounded evidence](evidence/2026-11-01-reclaim-controls.json)** — nine CPU artifact hashes, exact four source comparisons, failed storage attempts/owned cleanup, actual arrays/tapes/ELF unions and link inventory.

- **[Previous throughput/numerics audit](2026-11-01-throughput-numerics.md)** — deferred57bb0cb publications; native TCP/SLO, repeated DPS counterexample, stock BF16 numerical gate,7s capture tooling and2s identical cubin.
- **[Previous bounded evidence](evidence/2026-11-01-throughput-numerics.json)** — actual-array/rate/latency arithmetic,13 stock raw hashes,17 upstream sources, missing full ELF, provenance limits and latest formal CPU readback.

- **[Previous L2 firmware/CPU audit](2026-11-01-l2-firmware.md)** — 403a63e;233s documented L2 build, four retained native archives, A13 exact/family evidence, stale root status and latest CPU failure.
- **[Previous L2 bounded evidence](evidence/2026-11-01-l2-firmware.json)** — twelve L2 binaries, config/environment differences, summary/inventory reruns and six formal CPU artifact hashes.

- **[Previous DPS continuity/source audit](2026-11-01-dps-continuity.md)** — new A20 script-publication gap,20 optimization configs,21504 K tokens, exact two-cubin reproduction,15 production sources and latest CPU failure.
- **[Previous DPS bounded evidence](evidence/2026-11-01-dps-continuity.json)** — raw arithmetic/hashes, public receiver, script-binding counterexamples, CPU builds and supplement closures.

- **[Previous CPU publication audit](2026-11-01-cpu-publication.md)** — 964e7de; current a2eec0ec failure, formal unit/kernel PASS versus integration FAIL, independent 20-patch source reconstruction, six artifact hashes and navigation repair.
- **[Previous bounded evidence](evidence/2026-11-01-cpu-publication.json)** — fresh 147 s default L1, literal default serve failure, formal readback, patch hashes/tree and cache-bounded census.

- **[Previous native/publication audit](2026-11-01-native-publication.md)** — snapshot7a3c131; reopened A02 source-copy mismatch, new A19 public receiver binding, native1792-token pair and resident24-token positive.
- **[Previous bounded evidence](evidence/2026-11-01-native-publication.json)** — fresh81s canonical/153s default-L1 builds, literal serveFAIL, actual analyzer readbacks and five broken fragments.

- **[Previous receive/recovery audit](2026-11-01-receive-recovery.md)** — d9ee385 CPU experiment; d902aa6 K/L2/census,94738a2 formal readback. A06 reproduced with three16-slot controls; normal115-release acceptance recovers; matched K1 and UUID-bound SM replay verify.
- **[Previous bounded evidence](evidence/2026-11-01-receive-recovery.json)** — actual probes/arrays,152s serve and175s SM builds, preserved audit setup failures, stopped CPU guests,120 continuation checks/nine K artifacts and nine L2 binaries.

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

The previous complete CPU passes below are historical. Current defaultd6deb5692 and23-patch c32c72bb pass the latest audit run2026-11-01-064743Z-3324810; A02 closes. Earlier failures remain literal historical outcomes.

An earlier independently checked complete PASS remains historical:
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
| A02 | High, **closed at91236bd** | serve/trim; public CPU mirrors/default sources | Four exact byte comparisons and independent full23-patch C/Rust/unit/CPU serving PASS; historical failures retained. |
| A03 | Medium | serve/L1; public `805e7ba2:init/modelos_l1/launch.c:143-147`, `4dfa3bc:replay.c:355`, image producer | Validate the complete selected image/layout/platform contract before resource admission; the trusted fixture still checks only magic/byte count here. |
| A04 | Medium, **closed** | serve/L1; public `replay.c` | Resource bindings precede the CPU source mapping; the old allocation-return mapping leak is gone. |
| A05 | Medium | serve/L1; public `35df7f4:init/modelos_l1/probe.c:110-112` | Retain resource/adapter ownership if recursive RM free fails instead of releasing it as if free succeeded. |
| A06 | Medium | serve; `serve/serve_core.c:79-89,322,361,461-480` | Real CPU witness:15 stalled peers permit stats;16 block all1/10/30s probes across empty/header/prompt cases. Bound lifetime/reclaim slots and preserve admitted drain/accounting. |
| A07 | Medium, partial | perf published; `serve/perf/bench.py:98-136` | Frozen throughput client implements submission TTFT and separate arrival/dispatch fields; committed perf source/results still need publication and migration. |
| A08 | Medium, partial | perf published; `serve/perf/bench.py:203-208,227-239` | Frozen throughput client passes the half-open offered-window check; committed perf source/results still need migration, with drain throughput separate. |
| A09 | Medium | perf published; `serve/perf/trace.py:24-43` | Include intersecting CPU/API intervals and clip them to the declared measurement span before union accounting. |
| A10 | Medium, partial | Claude + repo; protected docs/design.md:944-954 and status tables | Correct mixed CLC/static phase endpoints/percentages and the false beats-SGLang sentence; reconcile stale milestones without changing measured results or C1/C2/C3 boundaries. |
| A11 | Medium, **closed** | kexec + repo + Claude; `docs/gpu-serve/kexec.md`, caller links | Original six IDs/21 callers repaired by f7e21b8; new timing anchor regression repaired by ef6b8ba. Access guide supplies primary mirrors/private access requirements. Git inventory objects verify; anonymous access limits remain explicit. |
| A12 | Low, partial | repo/L2/test/kexec/serve/perf/kernels; frozen inputs and navigation | Repair four caller anchors at README.md:63, docs/repo-layout.md:126, serve/gpu-l2/results/README.md:84. Restore/repoint joint2/tape.bin; exact protocol input publication and four unknown preload durations remain. FIFO classification conditional is fixed at source; fresh rerun is blocked by missing input. |
| A13 | Medium | l2; `serve/gpu-l2/results/continuation.json:180,281,382` and capsule production | Distinguish exact sections from families. Latestfirmware-profile.json:16,1284,2585 labels family735968 as data; four decoded vmlinux binaries have exact636992 plus98976percpu. Earlier control-phase637056/family736032 remains historical. Binary hashes/text/rodata savings already agree. |
| A14 | Medium, **closed** | test/repo/serve; test/serve artifact inventories | Owners pinned immutable rows; all 19 first fixed rows and the later 650-row inventory verify through exact Git object bytes/digests. |
| A15 | Medium, **closed** | serve/repo; `serve/gpu-l1/README.md:3,26` | New resource-trace row discrepancy found at f7c21d1; d9b3e77 pins the correct 7080-byte blob, digest and total. |
| A16 | Medium, **closed** | serve; `launch/image.py`, public `init/modelos_l1/launch.c` | Original449-node pool/stack incompatibility reproduced CPU-only. Owner3f13fe7/1b59a988b moves metadata to heap and separates512-node command regions; static geometry/new clean build pass. |
| A17 | Medium | serve; Graph/optim manifests/native archives; `l1-throughput-cache-recovery.json:7` | Freeze exact accepted image/ELF/config/source identities and checked vectors, or retain explicit availability/source-check limits. Three old named archives have only log/result; current final-public bzImage/config verify but full vmlinux is unavailable after cleanup. Fresh builds remain separate results. |
| A18 | Medium, partial | serve/test; `launch/optim.cu:9-12,27-37`, public `launch.c:110-119`, `docs/gpu-serve/l1.md:861,864-867` | Qualify page selection with outputs that change under wrong mapping/table bypass, retain a failing negative control and actual vectors, and narrow the current mechanism claim. CPU-only counterexample passes both current permutations; source uses the table correctly. Proposal d2951a8 narrows the claim and test6273d5b adds the gate; functional control remains unqualified. |
| A19 | Medium | mega + trim; serve/megakernel/build-native.sh, patch-native.py, linux-constant2.patch | Bind the accepted modified DPS receiver to an exact tested public-fork revision/tree, or demonstrate an already published equivalent. Base805 plus private-export patches remains historical acceptance. |
| A20 | Medium | mega; serve/megakernel/{optimize-dps.py,prepare-dps-experiment.py,dps-warps.py,dps-chunks.py}, optimization manifests | Bind exact tested scripts to retrievable committed bytes;79 file/revision labels mismatch,60 references/nine hashes lack a matching published path version at2a. Stored outputs/rates remain valid. |
| A21 | Medium | kernels; `serve/kernels/capture-elf.h:65-73`, `capture.c` | Bind resource metadata to the correct function/module or report ambiguity; CPU two-cubin witness has identical signatures and1152/1280 static-shared bytes, but fallback returns one arbitrarily. |

| A22 | Medium | kernels; serve/kernels/build-native.sh:12-13, bind-native.py:188, native-copy-binding.json:558 | Validate actual complete build source/tree/patch/config, initialize prerequisites, restore a clean documented native build and correct historical whole-tree revision labels. Actual old a2 files contradict advertised d6;6s/95s clean failures retained. |


The first six findings' source/validation context remains in the original
audit; current source line shifts and all closure evidence are in the follow-up.
At2a77a1b:1188 immutable inventories match Git bytes;1743 local links resolve.
At supplemental b7ec7c2:1778 local links resolve;1506 external URLs are276
HTTP200/1230 inaccessible, with exact-URL cache reuse. No JSON parse errors.
Latest formal041320Z unit112.655s/kernel301.186s PASS, integration55.871s
FAIL. Six image/ELF/config hashes,20 patches/tree and numerical receipts verify.


At90197e5:1188 immutable inventory rows pass;1862 local links have no broken
target;1529 external URLs are281 HTTP200/1248 inaccessible with cache reuse.
Formal045632Z unit113.835s/kernel291.377s PASS, integration23.118s FAIL.

At403a63e:1188 immutable inventories pass,1809 local links have no broken
target,1526 external URLs are279 HTTP200/1247 inaccessible with exact-URL
cache reuse. Latest043050Z unit124.901s/kernel286.734s PASS and integration
45.699s FAIL; six final CPU artifact hashes and20-patch reconstruction verify.

## Destination gaps and verified progress

| Owner | Present boundary / remaining design work |
| --- | --- |
| serve / perf | C CPU domains pass; complete Rust Image/Instance/Request/Job/Task semantics, mature optimized backend, real LoRA and same-backend/strong-engine performance qualification remain. The four-CTA persistent GPU TCP functional path is verified. Captured three-node CUDA Graph passes;120 fixed-position samples compare finite/graph/persistent/software-graph-aware modes. Ordinary WMMA/tiled-softmax/multi-stream fixtures now execute; A18 limits paged-addressing qualification. Native device-side CUDA Graph and a true persistent+CUDA Graph combination remain unqualified. The new multi-CTA896-token result and five-node chain now pass independent raw readback; Graph is favored only for this tested decoder, whose128/128 rate is7.980 versus normal-engine757.306 tokens/s at different arithmetic/request boundaries. Stock-DPS B1 numerics qualify on the original declared FP16 inputs; broader serving input now fails at case6/output10 and cannot be substituted silently; native DPS warm B1 now passes same-cubin1792-token acceptance; its TCP/production/SLO and causal OS advantage remain unqualified. New public FP32-token engine checks302 releases/13784 outputs; raw four-stream311–339 differs from SLO233–272. Original BF16 SGLang short streams pass only2/5 before native import; exact source reuse alone does not qualify that backend. |
| l2 | Named capture omissions are closed; native diagnostic reductions and a split host/GSP compute allocation execute correctly. A later checked native continuation removes the CPU compute object; RM context-buffer/FECS preparation, mappings, bootstrap and transport remain. Nineteen variants/57 archived binaries and named-RM text reduction247274bytes/7.45% now independently verify; the fresh no-gr-rtti build passes. The hybrid is not an RM-free backend or a CUDA Graph result. Three further UUID-bound SM/proxy branches and nine artifacts verify; observer and replay variants are distinct. Earlier subdevice/cold-subdevice/GA10x/source-firmware checkpoints now independently verify12 retained binaries, fixed32-word/2D/cleanup logs,101 creations/21 classes,62 function103 allocations and200/216 messages. That checkpoint retained2960469 named RM bytes; the earlier channel-min has2864912 bytes; latest audited bif-replay-pinned has2724239 bytes,17.933485% below native0, with12 new archives/36 binaries verified. Independent RM-free initialization is unimplemented. Other unreviewed publications keep their own boundaries. |
| kexec / trim | Public K1 retains weights/cubin and reconstructs first token59039; PAT-controlled K1 median30.497s from pre-kexec,39.741s including preparation; repaired cold32.982s from QEMU spawn. The old30.428s snapshot remains historical; fresh-RM K2 fails at live-WPR2; newer resident data-plane continuation passes24 new tokens without new RM, with about15GiB old RAM quarantined and no reusable lifecycle. New K1 single-request actual KV/cursor restoration checks96 next tokens across12 positive runs; restore pause medians6.024/6.234s miss5s. New matched kernel replacement verifies120 continuations/15 positive guests plus corruption rejection; Linux also restores KV. Observed stronger-profile ratio1.354463x; ModelOS medians6.030/6.138s still miss5s. Selected DPS/TMA instance continuity checks21504 tokens/10752 after kexec; old mappings/helper stay live, without new RM. Latest source-free buddy reclaim verifies17920 comparisons/8960 new outputs and12.811GiB median return, while source-in-use GPU resources remain quarantined; full control-plane adoption is separate. Multi-request/Job/optimizer, reusable context/control-plane lifecycle, gateway/fullC2 and external interrupted-Request streaming/acknowledgment and matched full-service recovery remain unqualified. New token-boundary DPS continuation checks1968 actual resumed IDs across six positive guests; it is a bounded component result. |
| serve / Claude | Native GB10/arm64 implementation and measured unique-physical-page accounting remain unqualified. RTX host/VRAM evidence is not a GB10 memory contract. |

## Fixes and delivery

This increment adds A22 with actual source hashes and an original-code CPU
reproducer, updates claim/status scope, and records clean native failures,
production reuse, token-boundary continuation and artifact/link checks. Only
three audit paths change. Historical A02 failures and later closure remain.
No GPU/guest/other agent was used. Only an identified audit-owned optional
CPU retry was signalled during storage pressure; other lanes remain intact.

Precise messages are queued in the controller's `logs/` and owning Workspace
`/workspaces/logs/` as `audit-handoff-20261101-<owner>.md`; `serve`, `perf`,
`trim`, `l2`, `kexec`, `test`, `repo`, `claude`, `kernels` and `mega` / design have named instructions and
paths. File delivery/readback is checked; **agent consumption is unverified**.
No active lane was interrupted, resumed concurrently or replaced.
