# CPU publication and result audit — 2026-11-01

Frozen project: 964e7de4e1384cc5574ea8877b53e73ae8ead193, continuing
[cd07278](2026-11-01-native-publication.md). Only two new commits, 5b9fdb6 and
964e7de, change the test plan/results; product sources and protected design
are unchanged relative to cd07278. Publication-parent deltas in the
[evidence](../../results/archive/docs/audit/evidence/2026-11-01-cpu-publication.json) do not enlarge acceptance.
No GPU, guest, other agent or product/protected-file edit was used by audit.

**1 HIGH / 11 MEDIUM / 1 LOW remain open.** A02 persists at the newer
a2eec0ec serving pin. A12's five broken fragments are repaired; its other
reproduction/hygiene details remain, with a new incorrect budget label.
This increment corrects the audit's stale snapshot, link and test status.

## A02 HIGH: independent default build still fails

At serve/sources.env:4 the current public Linux pin is
a2eec0eca9ca30319bf8529fca26d5925873c7e3, not the earlier 9b1675cd.
serve/build.sh:26-29 compares the repository application with that fork.
The unchanged documented JOBS=4 serve/build.sh again exits 1 before compilation
(timed command 0 s, source provisioning excluded):

    serve/serve_core.c ... init/modelos_serve/serve_core.c differ: char 775, line 31

The exact two SHA256 values are 7d98e8ec5ff6f9b15fa27ab3a9bade1c3d422eb4bd4aba143cbe43410be2add9
and dc1dfe291702f1b67701c7d95d2649d4a45a4acf06d24a5f18b10d8b0356fcfb.
The other three compared application files match. Audit independently fetched
the public commit into its own clean tracked cache and recomputed all four
comparisons; it did not check out or alter an owner's source tree. The source/
pin contract is wrong, while the equality gate correctly rejects it.

Serve/trim: publish mutually consistent intended CPU application copies and
public pin, keep the equality gate, then clean-build and rerun full CPU
acceptance. A default L1 build or an older CPU PASS does not close this finding.
The [formal raw failure](../../results/archive/docs/test-results/2026-11-01-034256Z-2845124/evidence/integration-build.log):3
agrees with the new audit log at /workspaces/build/audit/20261101-verdict/serve-build.log.

## New formal all-run: readback, not a second runtime execution

The test lane ran JOBS=4 tests/run.sh all at committed project cd07278,
run 2026-11-01-034256Z-2845124. Its source-worktree field records unrelated
dirty files, but the runner uses a detached committed snapshot. Audit leaves
those files and the shared index intact.

| Suite | Recorded result / elapsed | Independently checked boundary |
| --- | --- | --- |
| Unit | PASS / 100.430571318 s | Five regenerated 64-token reference arrays equal the committed reference; six host aggregate equality receipts; 252 distinct capacity/position/layer comparisons and numerical PASS. Actual host vectors are not newly reconstructed from aggregate rows. |
| Kernel | PASS / 274.424824476 s | Both retained image/ELF/config triples (six hashes), static audit receipts and four-worker CPL0/mm-none logs through 20 s, followed by QMP quit. |
| Integration | FAIL / 40.529890537 s | Source checkout succeeds, then the same cmp fails. No serving image, guest, static/runtime, concurrent/cancel or reclamation acceptance was reached. |

All three suite JSONs equal their run.json entries. Recorded maximum hidden
absolute error is 0.00390625; the numerics use both relative and absolute
tolerances, so this value alone is not an allclose failure. This audit did
not independently rerun model export or the full CPU suite after its owner
had just retained this unchanged-product failure. Prior complete CPU passes
remain historical rather than new-pin acceptance.

The canonical public producer is 0fdc1ad915600d46ac95ccf32e3032fd7a702f59.
Audit independently regenerated each format-patch from public Git objects,
verified all 20 ordered hashes against both the test receipt and
docs/kernel-trim/dispatch/series-application.json, applied them in an
audit-owned bare index to pristine 2ff600d29ee478d0a8d46ef8a58afb5e038fe692,
and obtained 04f4b18a9175a1e9537601cdadbbb0784f47dc1a in 1.964 s.
This is the exported core tree, not the full fork tree. The test's C/Rust
kernel images are both 644096 bytes. Different full-fork build measurements
in the previous audit remain separate artifacts, not a regression by name.
Owner cleanup removed reproducible source/model inputs after the test;
the six final binaries/configs and raw evidence still exist and hash correctly.

## Fresh default L1 build

JOBS=4 serve/gpu-l1/build-modelos.sh at a2eec0ec / NVIDIA
3751c47901dccc668830e38f8970c06788a4e314 passes in 147 s with a fresh kernel
output directory. The common final-ELF audit passes: user GDT slots 4/5/6
zero, no forbidden entry roots or syscall return instructions, six IRQ/NMI
IRETs. This is the default compile-only fixture, not selected TCP/DPS runtime
acceptance. No GPU was accessed and no guest was started.

The private mount namespace reuses installed CUDA compiler/firmware read-only
and the unchanged driver-core compile cache. Existing absolute dependencies
include /workspaces/src/linux-serve, /workspaces/src/nvidia-modelos,
/workspaces/venvs and the reference firmware root. This is clean tracked
source/fresh kernel output, not provisioning an empty machine from nothing.
Full commands/logs/final identities remain under
/workspaces/build/audit/20261101-verdict. Only 1278 completed own .o/.a files
(381276012 logical bytes) were reclaimed; final hashes remain identical.

## A12 LOW: navigation closure and small new prose errors

8f0d977 repairs the five removed megakernel fragment targets identified by
the last audit. At 964e7de, all 1723 scanned local Markdown links resolve.
All 1188 immutable Git inventory rows match exact bytes and SHA256; JSON
parse errors are zero. Of 1491 external URLs, 276 return HTTP 200 and 1215
are inaccessible in the scanner's cache-aware check. Unchanged URLs reuse
the prior cache; these counts do not establish live semantic correctness or
missing private Git objects. No entire-repository citation validation is claimed.

New low-severity evidence: docs/test-results/2026-11-01-034256Z-2845124/summary.md:12
(also owner-handoff.md and the dated summary) calls 644096 bytes the image
budget. The actual receipt's bzImage_limit is 708608, matching
docs/test-plan.md:78 and tests/run.py:90. 644096 is the actual
image size. Test owner: correct that label in the owned prose; retain actual
bytes and the passing verdict. docs/test-plan.md:109 also still says the
current list has 17 patches immediately after its correct 20-patch selector.
Update that count without changing historical 17-patch run descriptions.
These are A12 subdetails, not new product failures or a reason to alter budgets.

## Design conformance and precise remaining owner work

The design constraints are unchanged. The prior
[source/artifact matrix](2026-11-01-native-publication.md#design-conformance-and-remaining-boundaries)
remains applicable, with A02 now bound to a2eec0ec. New ELF/boot receipts
support kernel-only CPL0 execution, not removal of internal kernel tasks or
hardware mappings. Recording/compilation uses external Linux userspace;
no evidence introduces libcuda after ModelOS entry. Direct RM/load-time code
and stable privileged mapping changes remain distinct from traditional
process VM. CPU domains implement partial Request/Task semantics; complete
Rust Image/Instance/Job and GPU lifecycle admission remain destination work.
C2 data retention, reconstructed execution and live device/control ownership
stay separate. No GB10/SMMU/coherence or unique-physical-page result was added.

| Finding | Owner / files | Required outcome |
| --- | --- | --- |
| A02 HIGH | serve + trim; serve/sources.env, serve_core.c, build.sh | Align the intended public CPU source contract; retain cmp; pass clean serving and full CPU acceptance. |
| A03 MEDIUM | serve/L1; public init/modelos_l1/launch.c, replay.c, image producer | Admit only the complete matching selected image/layout/platform/resource contract before live allocations. |
| A05 MEDIUM | serve/L1; public init/modelos_l1/probe.c | Retain adapter/resource ownership on recursive RM-free failure rather than releasing uncertain storage. |
| A06 MEDIUM | serve; serve/serve_core.c:79-89, transport loop | Bound stalled receive lifetimes and recover slots while preserving admitted-request drain/accounting; retain the real 16-slot witness. |
| A07 MEDIUM partial | perf; serve/perf/bench.py:98-136, docs/perf | Publish actual-submit TTFT and separate arrival/dispatch delay, migrating affected published results. |
| A08 MEDIUM partial | perf; serve/perf/bench.py:203-239, docs/perf | Publish half-open offered-window goodput and retain drain throughput as a separate quantity. |
| A09 MEDIUM | perf; serve/perf/trace.py:24-43 | Clip every intersecting event to the measured interval before union accounting. |
| A10 MEDIUM partial | the coordinator only; docs/design.md:151-160,365-368,489-490,753-755,821-826 | Reconcile the stale test/link/backend/C2 status sentences with named receipts and reversal conditions; preserve deferred C3 and bounded lifecycle claims. |
| A12 LOW partial | test, repo, serve, perf; test summaries/plan, throughput recipe, frozen generator inputs, repo-layout | Correct new budget/count labels; finish prior stage-order/input-provenance/status hygiene. Five fragment defects are closed by 8f0d977. Preserve historical staged-path incident evidence. |
| A13 MEDIUM | l2; summarize-native.py:9-13, results/*.json, docs/gpu-serve/l2.md | Name exact sections versus section families explicitly; preserve old identities and correct affected labels. |
| A17 MEDIUM | serve; Graph/optim manifests and native archives | Bind retained accepted image/ELF/config/source and vectors, or keep missing historical artifacts explicitly unavailable. New DPS files cannot restore old absent images. |
| A18 MEDIUM partial | serve + test; launch/optim.cu, selected paged-KV fixture | Supply an independent logical oracle and a wrong-mapping/bypass control with changed required output that fails; roundoff/permutation equality is insufficient. |
| A19 MEDIUM | mega + trim; build-native.sh, patch-native.py, linux-constant2.patch, native manifest | Bind the accepted patched DPS receiver to its exact tested public-fork revision/tree, or demonstrate public tree equivalence. |

Root README's newer bounded CPU/K/runtime status and the protected design's
older status table remain inconsistent under A10. Audit corrects its own
index and does not rewrite either owner. Current C1 is unproved, full C2
unqualified, C3 deferred; owner GPU receipts are not fresh audit GPU runs.

No product paths changed in this delta. New retained test logs/config/reference
copies are intentional run provenance; audit found no new generated build
outputs or duplicated executable patch stack in those two commits. Existing
reproduction/dead-copy limitations remain in A12 rather than being deleted
from another owner's area.

## Fixes and handoff

Only docs/audit/README.md, this report and its bounded evidence change.
Audit updates its current pin/formal-run/census and partial closure records.
The table above is the precise handoff; controller and Workspace file queues
name existing owners. Queue readback proves delivery, not agent consumption.
No stopped owner is restarted, and no active owner is interrupted.
