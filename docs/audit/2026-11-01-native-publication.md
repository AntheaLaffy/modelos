# Native execution and publication audit — 2026-11-01

Local audit lane; America/Los_Angeles. Frozen implementation and
mechanical census: project7a3c131c5c9774fb0abb80ae7fd72f66e0062789.
This continues [526c2af](2026-11-01-receive-recovery.md).
[Bounded evidence](../../results/archive/docs/audit/evidence/2026-11-01-native-publication.json) retains actual
analyzer outputs, source mismatch, artifacts, build failures and exact scope.
Publication-parent advancement does not enlarge this independent acceptance.
No GPU, other agent, guest, product edit or protected-file edit was used.

**1 high /11 medium /1 low open:** A02 is reopened; A19 is new. The earlier
A01/A04/A11/A14/A15/A16 closures remain bounded by their tested artifacts.
Native DPS and live GPU data-plane continuity are verified progress, not
reasons to suppress a default-build regression or claim full C1/C2.

## Reproduction and A02 HIGH regression

| Documented entry / source | Fresh-output result |
| --- | --- |
| JOBS=4 kernel/build.sh modelos-trim-cpu, public0fdc1ad915600d46ac95ccf32e3032fd7a702f59 | PASS81s,623616-byte bzImage /10986952-byte ELF; common entry audit passes. |
| JOBS=4 serve/build.sh, public9b1675cd48a9c64360caf24a5b00c76492ea1f51 | FAIL exit1 before compilation, timed recheck0s. |
| JOBS=4 serve/gpu-l1/build-modelos.sh, same9b1675cd / driver3751c479 | PASS153s, default compile-only fixture; common entry audit passes. No GPU workload ran. |

A02's new literal error is:
    serve/serve_core.c ... init/modelos_serve/serve_core.c differ: char775,line31

The public pin was advanced in serve/sources.env without synchronizing its
repository application copy. serve/build.sh:26-29 intentionally requires
these files to match. The new public source adds a launch-specific context/
prompt extension and domain timing/accounting, while the project copy retains
the older implementation. The wrong artifact is the pin/application-copy
binding, not the equality gate or previously passing805e7ba2 results.

Serve owner: align the intended public CPU source/pin and repository copies,
retain the equality gate, then rerun clean serving and full CPU acceptance.
A later GPU run or old complete CPU PASS cannot substitute. The test owner
must retain this failure separately. No new tests/run.sh all PASS is claimed:
the known pre-compilation failure blocks that snapshot's serving acceptance.

Raw root: /workspaces/build/audit/20261101-native. Fresh outputs use clean
tracked public source with audit-owned caches. Four-task builds reuse installed
tools and the unchanged3751 driver core; firmware/compiler inputs are bound
read-only in a private mount namespace for L1. The default L1 build does not
rebuild/qualify the selected fast TCP or private DPS profile. Final image/
ELF/config hashes and complete logs remain. Only2370 completed own .o/.a
intermediates,402640404 logical bytes, were reclaimed with final hashes unchanged.

Source setup is explicit: the first audit command used a local-cache origin
which lacked the new commit. An attempted duplicate public network pack was
stopped after confirming the identical canonical commit in the existing local
public object cache. The kernel then used that exact local object; public9b
was fetched from its URL with depth1 and the existing805 negotiation tip.
Those provisioning attempts are audit orchestration, not product failures.
The actual builder failure above is independently reproduced after checkout.

## Qualified DPS native pair

The exact committed serve/megakernel/analyze-native.py was rerun CPU-only
against a private evidence copy, reading retained cubin/image/entry artifacts.
Its complete result equals docs/megakernel/paired-results.json. Each of the
recorded stock, unrecorded Linux and kernel-only runs checks24 requests and
1792 actual generated IDs against the original five64-token and one128-token
goldens. Manifest, cubin, image and entry checks pass. No new GPU was executed.

Linux port-compatible B1 rate:357.606926965 output tokens/s.
ModelOS identical-cubin B1 rate:360.060965410.
Observed ratio:1.006862391, or +0.686239%. Three repeats follow warmup.
The cubin is ceb6c01effa2562cea605c9e64b4b8fbffeddedc2e629d64fda8baef229c02fa.
This establishes bounded native framework execution. Sequential boots,
unlocked clocks, no networking/startup and near-full-request GPU globaltimer
coverage prevent causal OS/SLO-goodput attribution. Original511tok/s DPS uses
different TMA/CLC configuration; the compatibility loss also occurs on Linux.
The old7.98-to360 comparison is a kernel/precision change, not a45x OS gain.

The FP16 rounding correction is explicit in the owner manifest; the earlier
wording “converted exactly” is no longer a defensible general claim. This
audit verifies tokens/artifact identity, not an independent recomputation of
all98215 changed tiny weight values. B16, general shapes, TCP integration of
this DPS engine, LoRA and production acceptance remain unqualified.

## New A19 MEDIUM: accepted DPS receiver lacks a tested public-fork binding

docs/megakernel/native.md identifies public805e7ba2 as the source export,
then applies the repository compatibility/constant-bank/request-consumer
patches to /workspaces/megakernel/linux. serve/megakernel/build-native.sh:6-12
requires that private export and invokes patch-native.py; it does not name a
public fork revision containing the accepted modified receiver. Public9b's
init tree has no L1_DPS_PASS consumer marker.

This is a publication/binding gap against design5.1 and quote30's public-fork
authority, not a claim that the code is unavailable as a patch, numerically
wrong, or that no equivalent Git object exists anywhere. The documented
base-plus-patch recipe is useful and its native acceptance remains valid;
it is distinct from a tested public-fork revision build.

Mega + trim owners: publish the accepted modifications in the existing public
Linux fork and bind the exact tested revision/tree into the recipe/manifest,
or identify an already published equivalent with source-tree evidence.
Preserve the accepted805-plus-patch run as historical; do not rewrite another
lane's source or weaken source identity checks.

## Live GPU continuation: positive data plane, incomplete control plane

The committed resident-analyze.py was rerun on every published resident
sample; the complete JSON equals the published summary. All three continuous
guests' actual observed arrays independently match reference indices8..15:
24/24 new tokens. Source-prefix, source/prejump acknowledgements, same final
inputs, CPU canary/corruption controls and all exit/vendor checks pass.

Full pause median3.714728429s [3.525028442,3.815370271]; kexec-marker median
2.417688162s [2.410170696,2.510256553], with100ms polling. The gap and normal
teardown controls lose the old-kernel acknowledgement before jumping. Thus
keeping both NVIDIA state and PCI bus mastering is a demonstrated condition
of this experiment. The previous fresh-RM WPR2 rejection remains a separate
negative, not a universal statement that live GPU work cannot continue.

The receiver reserves16099483648 bytes of old RAM, leaving1073741824 scratch,
and retains old VRAM/queues/context until VM exit. This has no demonstrated
new-RM allocation, reusable epoch/cancel/reclaim, interrupt/IOMMU import or
optimized-backend/gateway qualification. It is positive live data-plane
continuity with substantial memory cost, not complete context lifecycle or
full C2. These were owner GPU guests, read-only to the audit.

## Design conformance and remaining boundaries

| Constraint | Current code/artifact / verdict |
| --- | --- |
| Ring0, no traditional process/VM | kernel/audit-entry.py; new0fd C and9b default L1 ELFs have zero user GDT entries, no forbidden user-entry roots/syscall returns. Actual native DPS logs report CPL0/mm-none. Retained kernel tasks/page tables remain allowed. |
| No libcuda/CUDA userspace; direct RM | Public3751c479:src/nvidia/arch/nvalloc/unix/src/modelos-rm.c:8-49 and native DPS manifest/log identify kernel-only RM submission. Stock recorder/comparison userspace is outside ModelOS entry. |
| Load-time compilation | serve/megakernel/prepare-dps-l1.py and build-native.sh compile ahead; unresolved TMA builtin is not submitted. Existing emulated-copy/atomic path and typed bank2 are explicit compatibility choices. A19 publication remains. |
| Stable mappings / privileged changes | linux-constant2.patch relocates into a new code/constant pool; resident receiver reserves old DMA memory instead of recycling it. Neither introduces per-request process paging. Full generation/lifetime admission remains A03. |
| Image/Instance/Request/Job/Task | serve/serve_core.c:42-63,346-434 and qwen.h retain CPU domains/arenas; A02 blocks the new default recipe, A06 receive bounds remain open. Complete Rust generations/epochs and real training Jobs remain destination work. |
| C2 three properties | Retained data/reconstructed execution still pass earlier matched K1; resident continuation adds a live data-plane positive. Control-plane ownership/reclamation and full C2 remain separate. |
| Platform memory | RTX host quarantine/VRAM paths are explicit; no new native GB10 coherence/SMMU/unique-physical-page result exists. |

Quotes50-53 add prefill-only, low precision and disk-tier placement directions;
they do not establish a measured implementation. Expert placement in RAM/VRAM
and cold-weight disk placement must not be silently replaced by a different
offload contract. Governing design content still has stale test/receiver/D1/
isolation text (A10); updated proposals and new runtime facts are not protected
design edits by this lane.

## Documentation, hygiene and handoffs

At7a3c131:1188 immutable inventory rows all match exact Git bytes/digests.
1685 local links have five missing fragments, all in
docs/proposals/decisions-review.md:301,328,359,360,396 after the megakernel
README heading changes. Exact targets are retained in the JSON. A12 now
includes these links. Mega/design owners must preserve compatible fragments
or update their owned callers. No protected or other-owner file was changed.

1482 external URLs yield274 HTTP200/1208 inaccessible with retained prior
exact-URL cache; access failure is not a missing Git object or semantic proof.
No JSON parse error was found. Per-run source/config/log copies are provenance
artifacts, not automatically removable dead code. The reported shared-index
incident (544b171 included K files; a791fb1 records attribution) violates the
stage-only-owned-paths rule; preserve published history and inspect all staged
paths before future commits, without resetting another owner's index.

| Owner | Precise remaining instruction |
| --- | --- |
| serve | A02 align source/pin/copies; A03 selected-image admission; A05 failed-free ownership; A06 bounded receive occupancy; A17 exact accepted artifacts; A18 discriminating wrong-map control. Paths serve/build.sh, sources.env, serve_core.c, public init/modelos_l1/{launch,probe}.c, probe-modelos.py, launch/optim.cu. |
| perf | A07/A08 publish/recalculate submission TTFT and half-open-window goodput; A09 clipped intersecting trace unions. Paths serve/perf/{bench,trace}.py, docs/perf, frozen-protocol generator inputs. |
| mega + trim | A19 exact tested public receiver revision/tree for the native DPS patch set; preserve current acceptance. Paths serve/megakernel/{build-native.sh,patch-native.py,linux-constant2.patch}, public Linux fork, manifests. |
| mega + design + repo | A12 restore five compatibility anchors/callers and existing stage/provenance/navigation defects. Paths docs/megakernel/README.md, docs/proposals/decisions-review.md, throughput recipe/generator and repo indexes. |
| l2 | A13 exact-section/family labels still need producer/capsule/prose alignment; retain source-bound composed/watchdog branches separately. Paths summarize-native.py, results capsules, docs/gpu-serve/l2.md. |
| kexec | Preserve positive resident continuation versus fresh-RM negative; qualify lifecycle/optimized-backend/gateway/memory cost before full C2. Paths experiments/resident, resident-analyze.py, docs/gpu-serve/kexec.md. |
| test | Retain new default-build FAIL and old full-suite PASS separately; require fresh clean CPU acceptance after A02 fix and retain A06/A18 negative controls. Paths tests/, docs/test-results/. |
| the coordinator | A10 targeted protected-design reconciliation with native DPS, positive resident data plane, source publication and current default-build regression; preserve C1/fullC2/nativeGB10/deferredC3 boundaries. |

Messages are delivered through existing supervisor queues, with file readback;
agent consumption is unverified. No active session is interrupted/resumed or
replaced. This audit edits only its index, report and bounded evidence.
