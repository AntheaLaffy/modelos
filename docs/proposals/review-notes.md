# Design review notes: evidence, decisions and numerical targets

Review of [the draft](design-draft.md), including the questions originally
published in `c7d65a9`. Evidence snapshot:
[`52b1e7b`](https://github.com/yunwei37/modelos/tree/52b1e7b8fcc988d1713185dc5714cec1f4295383),
read on 2026-11-01 UTC. This review updates only proposal files. the coordinator owns
adoption into `docs/design.md` and all edits to the operator's words (Q37 (the operator's instruction log (private))).
The governing the operator's instruction log (private) are requirements;
this review is not a new operator instruction.

During review, Q40 (the operator's instruction log (private)) and canonical [decisions D1–D5](../history/design-2026-11-01.md#15-decisions-taken-2026-11-01)
were published in [`2dbef84`](https://github.com/yunwei37/modelos/commit/2dbef84920d2aad71fc19911a6fc29d07ec5fbd2).
They delegate design judgment to the coordinator and settle the former operator-facing
choices. Section 2 records those decisions rather than requesting answers.
The current task and canonical Section 0 make **at least 1.3x over the strongest
eligible same-hardware baseline** binding. This note no longer recommends
replacing that gate with lab correctness counts. [Decisions review](decisions-review.md)
records its evidence status and the stale canonical D5 paragraph; the
[paper outline](paper-outline.md) maps the required experiments.

The same snapshot also records [Q41]: prioritize best performance with a
significant advantage; isolation is not a current requirement; a lane researches
and the coordinator decides. Canonical Section 0 accordingly assumes one trusted tenant
and defers C3. All isolation settlement criteria below are **future evidence**,
not current performance gates. Resource lifetime, initialized data and correct
cancellation/DMA handling still matter for correct execution.

Q42 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)) additionally require an easy-to-use open-source artifact and
OSDI-style claims, reproducible evidence and engineering audits. Q44 (the operator's instruction log (private)) requires
the coordinator's canonical edits to be targeted, with evidence and reversal conditions.
This follow-up proposes only sentences affected by new facts and decisions;
it does not regenerate or edit either protected canonical file.

Q45 (the operator's instruction log (private)) makes persistent, host-created CUDA Graph replay, device-side graph and
persistent+graph candidates to compare. Standard attention/GEMM/tensor-core,
paged-KV and multi-stream support now has separate bounded ordinary-CUDA
fixture acceptance, as recorded in the [D1 operation review](decisions-review.md#standard-cuda-operations-fixture-coverage-model-integration-pending).
This covers operator/ABI/queue mechanisms, not mature model integration,
production libraries or service-level benefit. The initial chain failure is
historical; a separate published-source follow-up now passes that chain. Recorded straight-line
kernel-node graph acceptance now passes; device-side graph, persistent+graph
and end-to-end launch-performance selection remain unqualified. A later
[fixed-position native comparison](decisions-review.md#fixed-position-launch-evidence-and-its-decision-limit)
supplies microbenchmark data; its graph-aware persistent mode is a software
interpreter, not device-side CUDA Graph launch. The
[launch/recovery admission review](decisions-review.md#launch-and-recovery-evidence-admission)
records exact scope, sources and the repaired PAT control. The reusable L1
resource-table follow-up also strengthens
fresh-binding evidence; see its [report and matrix](../gpu-serve/l1.md#follow-up-1-reusable-resource-replay-and-two-guest-configurations).

**Observed** means read in a committed lane result, not rerun by this lane.
**Target** means the exact future acceptance to reproduce or obtain.
**Pending** means no accepted result at this snapshot. A fixture contract,
functional pass, static audit and production claim are different evidence.

## Current direction follow-up: attribution and CPU offload

The governing record now extends through Q47 (the operator's instruction log (private)), read at
[`bc60a93`](https://github.com/yunwei37/modelos/tree/bc60a93622b7d09e68d9bcf5d64d4315418386f7). Q46 (the operator's instruction log (private)) adds copies, launch/scheduling, TCP and
kernel-versus-OS attribution; Q47 (the operator's instruction log (private)) adds CPU-offload scenes. The
[draft](design-draft.md#performance-attribution-and-cpu-offload-quotes-4647)
now proposes transfer ownership/completion and feasible memory budgeting;
the [paper extension](paper-outline.md#whole-path-attribution-and-offload-extension)
maps prefill-heavy requests, critical-path records and competent Linux offload
controls to F2/F3/F4/F9. These are planned evidence, not newly accepted results
or additions to the test lane's published cell counts. Older mechanism evidence
below retains its original snapshot. No new operator decision is requested.

## Current Q48 engine-selection follow-up

At [snapshot c4d70b0](https://github.com/yunwei37/modelos/tree/c4d70b0489c82d25ce757cd6e4a54d4faecfff7b),
Q48 (the operator's instruction log (private)) and the adopted Section 0 make the hand-written decoder a functional/size
path and prefer a qualified mature megakernel framework. the coordinator additionally
permits a standard fast-kernel set under CUDA Graph. The
[engine-admission review](decisions-review.md#q48-engine-selection-and-evidence-to-admit-a-backend)
maps the remaining question to candidate/model support, a reproducible image
export, native model correctness and same-engine service evidence. No engine
is newly qualified by this proposal. The draft now includes the adopted option
and its compatibility metadata; the coordinator owns selection under Q40 (the operator's instruction log (private)). Existing
lab counts stay regression targets for their functional images, rather than
numerical or performance qualification of a replacement engine. The later
[source/numerics review](decisions-review.md#branch-specific-source-eligibility-and-a-bounded-numerical-defect)
adds a branch-specific Mirage candidate and a structural argmax defect in a
different Qwen backend. What settles those leads is actual model acceptance
at the recorded configuration, followed by native replay and matched service
measurement. A frontend pass or power-of-two reduction witness alone does
not settle them. A later [stock model review](decisions-review.md#stock-model-acceptance-dps-selection-is-now-evidence-backed-within-b1)
now checks the actual passing DPS FP16 and AlpinDale FP32 arrays and timings.
That reading established the stock gate. The Q49 follow-up below records
canonical DPS selection and bounded native acceptance; production generic
framework maturity and same-engine service performance, including the
full-request engine's cancellation, streaming and checkpoint interfaces,
remain unqualified.
No operator decision is requested (Q40 (the operator's instruction log (private))); no direct stock rate becomes a
promised native floor or SLO.

## Q49: selected native engine and corrected timing boundary

The [native DPS review](decisions-review.md#q49-selected-dps-now-runs-natively-with-a-bounded-same-cubin-control)
supersedes the earlier stock-only/native-pending status. Canonical Q49 now
selects DPS. The compatible variant passes kernel-only inference and an
identical-cubin Linux comparison within B1/context scope; original TMA remains
loader-blocked. Source inspection narrows the paired timer to submission
through completion acknowledgement: post-completion ID copy/validation and
service delivery are outside it. This is progress for the replay mechanism,
not C1 acceptance or a causal OS speedup. Cancellation/streaming, same-core
service, optimized KV recovery and training remain open (Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q49 (the operator's instruction log (private))).
The [new workload directions](design-draft.md#performance-attribution-and-cpu-offload-quotes-4647)
also retain Q50 (the operator's instruction log (private))–Q53 (the operator's instruction log (private)) as unqualified scenes with the corrected disk/experts
tiering; no capacity/performance figure is inferred from the request.

## Q46/Q50: new evidence narrows the performance question

The [prefill/accounting review](decisions-review.md#q46q50-prefill-progress-and-a-bounded-whole-path-ceiling)
now admits real HTTP/SSE service records for the handwritten backend, phase
ablations, token checks and separately bracketed cold staging/front-end work.
It replaces a future-only TCP description; it does not qualify a DPS service.
The conditional B1 outside-body ceilings are below 1.3x even against this
backend's own traces; D5 still needs the strongest-system primary metric.
This favors qualified backend work before attributing a win to boundary removal.
Publish per-repeat tails and SLO classification, not only peak throughput.
Closure still needs strongest-engine prefill/service comparisons, a matched
same-core transport/policy control and the optimized engine's own lifecycle
and recovery evidence (Q41 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))–Q50 (the operator's instruction log (private))).

The [DPS reference/target review](decisions-review.md#dps-optimization-target-is-separate-from-d5-acceptance)
distinguishes the local engine-optimization target from strongest-baseline
acceptance. The [new CPU rerun](decisions-review.md#cpu-source-gate-follow-up-the-new-serving-pin-also-fails)
still fails source consistency with the newer public serving pin. No new
operator decision is needed: the coordinator can adopt these bounded corrections
under Q40 (the operator's instruction log (private)), with artifact fixes remaining with serve/trim (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))).

The [optimized DPS review](decisions-review.md#q49-optimized-gate-stock-gain-native-body-parity-and-service-input-rejection)
now closes the optimized-native-pair gap for the original workload. V primary
records independently reparsed here yield **740.884 tokens/s** on the stock
TMA backend and **546.170 / 550.292 tokens/s** on the identical adapted
Linux/ModelOS cubin (rates rounded to three decimals); the latter is a
completion bracket, not streaming throughput. The calculated OS ratio is
**1.007546849x**, with unlocked sequential boots and no causal advantage.
Selected runner/source identity now matches the new manifest, without a
fresh clean reproduction. The stock static and parallel extensions each
complete the actual corpus but pass only **51/53** cases; neither has an
eligible rate for that corpus. Their exact raw-array evidence, unresolved
first mismatches and configuration boundaries are linked in the review.

The settling evidence is a qualified actual-input backend and its own native
streaming/cancel/lifecycle acceptance, then equal-policy/protocol Linux and
strongest-service goodput. Preserve the original narrow success and broader
rejections. Do not infer a precision waiver or import another engine's
recovery acceptance. the coordinator can decide the documented canonical arithmetic
and scope corrections under Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q55 (the operator's instruction log (private)); no operator answer is
pending. The local engine target is achieved; the project performance gate
is not.

The [publication follow-up](decisions-review.md#publication-follow-up-production-kernels-and-resident-dps)
also records Q54 (the operator's instruction log (private))'s production-kernel reuse direction and the new owner-reported
resident DPS/TMA continuity. New-request execution across handoff is now
demonstrated; interrupted DPS Request resume and RM lifecycle ownership remain
unqualified. That initial follow-up was report-level admission; the later
[independent DPS review](decisions-review.md#independently-checked-resident-dps-continuity-cost-and-admission-limits)
now reparses every retained OS-phase array, recomputes guest medians/ratios and
marker intervals, and checks the source-level timing/descriptor contract.
The current descriptor is narrower than the proposed Model Image/Request/
epoch ABI, and conservative old-RAM quarantine is an ownership cost, not the
minimum required DMA footprint. Closure requires evidence for the specific
reclaim, compatibility, repeated-handoff or interrupted-request claim made.
The [F7 mapping](paper-outline.md#f7-admission-three-different-recovery-properties)
keeps those properties separate; no new operator decision or GPU run is needed
for this documentation correction (Q35 (the operator's instruction log (private)), Q40 (the operator's instruction log (private)), Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))).

## Late CPU artifact status

The [source-gate review](decisions-review.md#late-artifact-check-current-cpu-serving-source-gate-fails)
retains the earlier unit/kernel PASS plus integration publication failure.
The [later synchronized-source run](decisions-review.md#late-cpu-closure-clean-synchronized-source-and-full-acceptance)
now passes all CPU suites, source binding and the serving image's own static/
functional checks. Its recorded input pins bound that closure; older failures
and token/rate anchors retain their original scope. This does not change DPS
numerics or establish a GPU/performance result (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))).

## Current D1/D2 acceptance follow-up

The [new admission review](decisions-review.md#current-d1d2-evidence-launch-choice-and-request-continuation)
supersedes the older no-continuation and unpassed-chain status below. Finite
Graph is favored locally on the pinned multi-CTA decoder, not universally or
at the service level. K1 restores actual GPU KV/cursor and checks successor
tokens without prefix replay; every restore sample still misses the proposed
handoff target. K2 remains negative, and mature-backend/strong-engine/same-core
performance, job/multi-request recovery and gateway delivery remain open.
The later [same-cubin stock CUDA control](decisions-review.md#same-cubin-control-body-diagnosis-not-service-level-os-attribution)
now supplies a checked identical-kernel diagnostic: similarly slow GPU body
times support prioritizing optimized arithmetic/prefill, not an OS speedup.
What would settle the remaining D1/D5 question is repeated, correctness-
qualified whole-service comparison with the same core, kernels, resource and
request boundaries, followed by the strongest eligible engine comparison.
The frozen HTTP/SSE client and shape references in the
[owner plan](../gpu-serve/l1.md#throughput-recovery-whole-path-protocol-and-same-arithmetic-control)
prepare that measurement; they are not executed TCP/SLO results. No operator
decision is requested; the coordinator chooses from the evidence (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).
Historical experiments below retain their original scope and source snapshots.

## Current Q54 production-source admission

The [source and capture audit](decisions-review.md#q54-source-and-capture-audit-production-reuse-is-not-yet-native-acceptance)
independently verifies the copied source against pinned upstream bytes. This
settles source identity for the retained files, not model execution, a complete
binary export or performance. Published production launch/token/measurement
results remain pending at that snapshot. The audit identifies module-binding,
graph-dependency/argument and launch-attribute capture boundaries from the
tools themselves, without alleging an observed native miscompute.

The open D1/D5 question is settled by executed-binary/graph provenance,
independent numerical acceptance, native execution and matched same-engine
service evidence. Neither a unique-name inventory label nor a completed job
with failed token checks satisfies those conditions. The owner chooses the
export route and the coordinator makes the design decision under Q40 (the operator's instruction log (private)); no operator
question or new tenant-isolation gate is introduced. Source/license retention
advances the artifact under Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q54 (the operator's instruction log (private)); the binding performance target
is unchanged.

## Current Q54 BF16 numerical-contract evidence

The [new baseline review](decisions-review.md#q54-bf16-baseline-follow-up-numerical-contract-before-native-attribution)
independently validates the stock server's failed short reference streams,
passing long subset and retained request/metric arithmetic. This supersedes
source-only measurement-pending status at the older snapshot. It does not
supply native model acceptance. Prefix agreement, equal positions and complete
streams stay separate, and completed guest/measurement flags do not waive the
numerical failure. New capture metadata code remains distinct from witnessed
production module/graph coverage.

The settling evidence is a justified common numerical/quality contract,
stock/native fidelity and quality checks, followed by matched client-level
performance. Keep the strong production observations and failed arrays visible
while eligibility is unresolved; do not obtain an easier denominator by
silently excluding that engine. the coordinator owns the decision under Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)),
Q54 (the operator's instruction log (private)); the test plan already records the failure. No operator question, invented
tolerance or new hardware run is introduced by this review.

## Current alternative-backend numerical gate

The [FP32 alternative review](decisions-review.md#q48q49-alternative-fp32-alpindale-passes-the-actual-input-gate)
independently reparses the console and compares the unchanged actual-input
references: explicit FP32 AlpinDale passes **53/53** distinct inputs and
**2,640/2,640** outputs (V). It also matches the retained source, extension,
harness and reference hashes. This advances its earlier short-suite-only
qualification; it neither repairs DPS nor establishes native performance.
Both new eligible-rate fields remain `null`; the source uses separate
body/head launches and ordinary host token coordination.

**Target: regression of the demonstrated numerical gate**, preserving those
same inputs/outputs, exact source/extension and BF16-weight/FP32-state mode.
For native admission, preserve the typed ABI, body/head dependency and counter
state, and qualify position/KV ownership, cancellation/reuse and completion
on that engine. A passing native gate must then use the unchanged service
protocol and matched Linux/production controls before its rate can be an
OS or strongest-system claim. No producer throughput floor, B16, training,
GB10 or recovery target is inferred from this result (Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)),
Q48 (the operator's instruction log (private)), Q49 (the operator's instruction log (private))). the coordinator decides any engine switch under Q40 (the operator's instruction log (private)), Q55 (the operator's instruction log (private)).

## Current broader-input and clean-public service evidence

The [coverage review](decisions-review.md#q49q54-broader-inputs-a-pinned-dps-rejection-and-a-separate-public-service-pass)
independently checks a repeated stock-CUDA numerical rejection of the older
native-compatible DPS cubin on a new serving input. It does not revoke the
previous bounded suite or establish the same failure in newer static/TMA
variants. The settling evidence is actual serving-input qualification for each
selected variant, followed by its own native/service/lifecycle acceptance.
Precision versus implementation cause remains unresolved; no golden or
tolerance change is proposed (Q40 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

The separate handwritten service has [later clean-public runtime/SLO acceptance](decisions-review.md#public-tcp-follow-up-accepted-tails-and-exact-input-body-control),
with **304** balanced releases and an owner-reported **13,852-output**
acceptance. This review independently re-compares **13,752** retained IDs;
the other **100** one-output checks are runtime assertions in the hash-matched
client, with console counts but no retained ID arrays. All **192** HTTP
requests meet the chosen latency profile.
These V observations supersede candidate-pending status for this image;
historical B4 failures remain visible. The selected cubin's exact-input CUDA
control checks **7,920** outputs across **53** sequences, but lacks a Linux
TCP endpoint. Settling the OS claim still requires a same-policy/protocol
service control and the strongest eligible service; no DPS acceptance or
OS-causal gain follows (Q41 (the operator's instruction log (private)), Q42 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

**Proposed regression target, not D5 performance acceptance:** preserve this
public image's exact-output and balanced-release suite, immediate same-socket
cancel/reuse, zero live arenas, and its existing latency profile on the frozen
request corpus. The recorded request/output counts above identify that run;
cancellation races can change the produced prefix length, which must be
reported and checked rather than forced to the historical total. Preserve
separate connection-setup/cold-upload timing and warm whole-request accounting.
Sustainable offered-load capacity, energy and strongest-baseline advantage
remain missing; this review adds no fabricated rate target (Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

## Current Q54 capture and production-operator admission

The [executed-capture review](decisions-review.md#q54-executed-capture-and-native-reuse-copy-passes-attention-abi-stays-open)
closes the older published-inventory gap. CPU-only analysis of retained raw
files reproduces the committed inventory byte-for-byte, including **51**
loaded modules and **153** replayed graph kernel classes (V); neither is a
throughput or GPU-memory figure. Function/module/ABI binding is stronger,
while DAG edges, graph-exec updates and buffer contents remain uncaptured.

One unchanged SGLang copy kernel passes **three rounds of 96-word** native
runtime assertions (V), using repeated fixture data. The output arrays are
not retained; this review verifies boot/receipt/binary identities, not those
words independently. Its timing includes submission, wait and verification.
Production attention still reports **Xid 13 / `0x65`** (V), despite a passing
stock arithmetic control and byte-identical stock instruction readback.
Static-audit success and normal guest exit do not turn that native failure
into a pass. The resource/stack ABI cause is not yet established.

Settling evidence: admit the attention/operator ABI with a matching stock
control, compose and qualify the model under explicit export-fidelity and
independent numerical/quality contracts, then preserve streaming/lifecycle
semantics in matched service measurements. Proposed manifest refinements
name loaded text/container identity, constant banks/relocations, typed
arguments and local/stack/TLS resources; unknown requirements cannot inherit
a smoke fixture's defaults. The existing strict BF16 CPU-reference failure,
strongest-service performance gap and same-engine OS claim remain open
(Q26 (the operator's instruction log (private)), Q40 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q54 (the operator's instruction log (private)), Q55 (the operator's instruction log (private))).

## Current C2 matched-recovery follow-up

The [matched recovery review](decisions-review.md#d2-follow-up-linux-also-retains-request-state-across-kernel-replacement)
now closes the compatible Linux control for the frozen correctness backend:
both targets retain actual KV/cursor, replace the kernel and resume without
prefix replay. Token/marker arithmetic and the stronger Linux block-root
profile were independently checked, including read-only retained-log evidence
for actual root engagement. The observed ModelOS pause advantage belongs to
C2's declared profiles; it does not pass D5's service metric. Optimized-engine
state integration, Linux tuning, gateway delivery, multiple requests/jobs and
K2 remain missing. Historical serial-replay and cache-control results retain
their own timing matrices and cannot be pooled with the new comparison.

## Current C2 external TCP recovery

The [sequenced TCP review](decisions-review.md#c2-external-tcp-follow-up-retained-requests-duplicate-suppression-and-a-linux-control)
now closes the earlier gateway-delivery/multiple-active-Requests gap for the
bounded selected-engine profile: six Requests park at checked token boundaries,
then the same external client reconnects and finishes them on either successor.
V raw client events independently reconstruct **2,688** correct logical tokens
across **six** guests, including **1,536** newly generated receiver tokens.
The duplicate frames are identical cached sequences and cause no extra GPU
commands; stale-generation resume is rejected before fresh submission.
This is live data-plane/request continuity, not driver/RM lifecycle adoption.

**Proposed frozen-fixture regression target:** preserve **448** logical outputs,
**450** received frames with the declared **two** duplicate receipts, exactly
**256** fresh commands and balanced final emitted/ACKed/budget state per guest.
These V counts identify the existing injected disconnect/ACK pattern, not a
universal retry count or new production target. Keep source/receiver/client
sequence state, actual IDs and generation rejection in the acceptance record.
Do not infer durable exactly-once from the trusted process-local client.

First-new-token pause is shorter in the recorded ModelOS profile, but full
remaining completion improves only a calculated **1.117015x** and command
wall time is higher. Settling stronger claims requires comparable boot/console/
network tuning, per-command CPU/device attribution and qualified service/
lifecycle measurements. Repeated handoff, arbitrary crash/job recovery, GPU
resource release and general image-generation compatibility remain missing;
the existing D5 target is unchanged. Preserve the slow-HELLO preflight and
corrected console-observation failures (Q35 (the operator's instruction log (private)), Q40 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q55 (the operator's instruction log (private))).

## Current C2 source-free RAM reuse

The [capacity review](decisions-review.md#c2-capacity-follow-up-source-free-ram-reuse-with-a-surviving-gpu-instance)
independently decodes all retained free-page snapshots, reparses numerical
and arena records, and checks the source/receiver exclusion rules. Whole-RAM
quarantine now has a demonstrated source-free reuse alternative. GPU-owned resources still remain retained;
this closes neither their lifecycle nor the proposed full image/request ABI.

The settling evidence for a stronger claim is safe GPU-owned resource
allocation/release, repeated handoff and checked external-service recovery,
plus measured model/KV/offload admission if that capacity benefit is claimed.
The observed host arena is not GPU VRAM or a GB10 result. Keep allocation work
inside the applicable pause and preserve policy-off/corrupt controls; no
throughput or recovery-speed advantage follows automatically. This advances
bounded C2 evidence without adding a current tenant-isolation gate (Q35 (the operator's instruction log (private)),
Q40 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

## Current A18 qualification follow-up

The [page-selection oracle review](decisions-review.md#page-selection-oracle-narrow-the-admitted-claim)
now narrows the earlier paged-addressing wording: native execution/output
consistency and source table use remain observed, but the full-set attention
oracle cannot independently establish correct page selection. Its published
CPU table-bypass counterexample reproduces without a GPU. No native wrong-
mapping run or product miscompute is inferred. Serve/test/audit own a stronger
semantic control and its rerun; this ordinary correctness gap does not resume
deferred C3 or change the performance target. Earlier positive fixture records
remain historical evidence within this corrected scope.

## 1. What the new evidence settles

| Area | Current evidence | Consequence for the design |
| --- | --- | --- |
| L1 mechanism | [L1 acceptance](../gpu-serve/l1.md#qwen-acceptance-results-pass), [independent token check](../gpu-serve/l1-qwen-checked.json): kernel-only guest, no libcuda/ioctl frontend, full Qwen3-0.6B GPU graph, 320/320 reference tokens, 441 steps on one persistent CTA, release/free and healthy teardown. | RM API-level recording, reconstruction and replay is **demonstrated for this workload**, not merely a proposed GPU path. Preserve that positive result. Later GPU/TCP and recorded kernel-node graph acceptances extend functionality on separate images. They do not establish a mature parallel backend, generic CUDA replay, training or performance advantage. |
| L1 replay coverage | [Normalization and omission experiments](../gpu-serve/l1.md#l1-normalization-and-omission-experiments) and [remaining boundaries](../gpu-serve/l1.md#remaining-boundaries): accepted execution uses a typed workload resource plan with fresh bindings; the complete ioctl audit candidate remains incomplete. | Do not describe acceptance as blindly replaying all captured calls, or as a complete generic checkpoint implementation. Unused opaque schemas do not invalidate the narrower demonstrated mechanism. |
| L2 | [Later native reductions](../gpu-serve/l2.md#continuation-removing-the-cpu-graphics-code-dependency) run checked cubins without the three CPU graphics shadows/linkage, retaining GSP allocations and RM bootstrap/context mapping/transport. Separate doorbell/FECS variants are bounded in the current review. | The remaining question is **what a working independent replayer replaces**. Runtime bookkeeping and bounded linked-code reduction are demonstrated; stable packet bytes are a different metric. No “most RM removed,” RM-free or speedup claim follows. |
| Kexec | RAM receiver acceptance is followed by [K1 first-token success](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token) after normal old-context release. [K2](../gpu-serve/kexec.md#2026-11-01-k2-precise-negative-result) fails at the fresh RM WPR2 bootstrap guard before adoption. | Weight/cubin reconstruction and later bounded GPU KV/cursor continuation are demonstrated. The matched functional-backend Linux control now passes and has a bounded pause comparison. The [resident DPS review](decisions-review.md#independently-checked-resident-dps-continuity-cost-and-admission-limits) adds selected-engine new-request execution with retained GPU resources. The later sequenced-TCP review adds bounded six-Request client recovery; job/crash recovery, RM lifecycle adoption and tuned external-service benefit remain unqualified. Do not keep the old receiver-link failure or “GPU not run” as current status. |
| Trim | [Published direct-RM test](../kernel-trim/README.md#runnable-direct-rm-test-and-serve-lane-handoff): public forks, complete built-in store fixture and hardware entry; no-GPU fixture/boot checks pass. The hardware marker is explicitly expected, not observed. | The 1025-write contract is an available **target**, not an existing hardware pass. The separate L1 test does not retroactively run this fixture. |
| CPU/test | [Late report](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-summary.md): unit and twenty-patch kernel checks pass; integration fails the serving source/pin consistency gate before an ELF/guest exists. | Latest full CPU acceptance is FAIL at this publication boundary. Historical passing CPU images remain valid; current serving static/runtime are not reached. The native DPS image has its own independent source/audit/result identity. |

L1's accepted public implementation is
[`f929f7155`](https://github.com/yunwei37/linux/commit/f929f7155e173f59f50f889d69af499f7f4f8683),
using the driver bridge pinned in its report. The trim fixture has its own
published Linux/driver pins. Results are attached to those exact artifacts;
they must not be combined as though all passed on one final image.

## 2. The five previously operator-facing questions

These correspond one-for-one to the original draft Section 15. **None now
requires an operator answer:** Q40 (the operator's instruction log (private)) explicitly delegates evidence-based
decisions to the coordinator, and the updated `AGENTS.md` says lanes do not ask or wait.
The quote column preserves the governing constraints and identifies the
recorded choice and reversal condition. A delegated policy choice is not a
measurement; implementation and claim acceptance still need the evidence below.

| Original draft question | Current evidence | Evidence that would settle the technical part | Recorded decision, quotation and reversal |
| --- | --- | --- | --- |
| Ancillary prefill/backward/optimizer kernels alongside a mature megakernel? | L1 runs the full inference graph in one CTA, but its custom lowering is functional. No mature-backend training/target-platform qualification is published. | A pinned selected engine executes its claimed inference or LoRA scope on the target, with code/resource manifests, independent numerical checks and explicit kernel boundaries; inference alone does not qualify LoRA. | **D1, decided by the coordinator under [Q40]:** several checked load-time kernels are allowed; no runtime JIT/libcuda. Current Section 0 prefers a qualified mature framework, otherwise a standard fast-kernel Graph engine (Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))). Reversal: a mature whole-model inference/training backend with acceptable resource pressure. This does not adopt custom L1 as the final mature backend. |
| May retained-data reconstruction be the first C2 delivery, with live context adoption separate? | K1 now validates transferred weights/cubin and produces a checked first token after context release. K2 has a precise pre-adoption bootstrap failure. | Extend the bounded request-state pass to the optimized backend, multiple requests/jobs, optimized-backend/tuned Linux recovery controls and complete ownership/lifetime accounting. The matched functional-backend control is now available. K2 needs a driver-owned adoption ABI, not just old handles and skipped shutdown. | **D2 under [Q40]:** retained data/reconstruction remains first delivery, now with bounded GPU evidence. K2 is separate and full C2 remains unqualified (Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private))). Reversal: working K2 with checked continuity and measured resume time. |
| What later GB10 execution method is viable if passthrough is unsupported? | g485 passthrough and L1 SM120 work. The [platform evidence](../research/feasibility.md#gb10-passthrough-and-io) does not establish supported Spark passthrough. No GB10 ModelOS result is published. | Native arm64 kernel/driver bring-up, allocation/coherence behavior, checked execution, teardown and model comparison on the actual GB10 platform. Desktop success cannot supply it. | **D3 under [Q40]:** native-host ModelOS for GB10; g485 passthrough remains development first (Q21 (the operator's instruction log (private)), Q22 (the operator's instruction log (private)), Q27 (the operator's instruction log (private))–Q29 (the operator's instruction log (private))). Reversal: an accepted Spark passthrough method. This records the architecture and authorizes no host deployment or recovery action by this lane. |
| Does production isolation admit only untrusted data with validated images, or hostile custom/native code? | No accepted adversarial GPU cancellation/DMA suite exists. Q41 (the operator's instruction log (private)) now removes isolation from current requirements. | No current C3 acceptance required. If resumed: generated-code access checks, initialized extents, generation/cancel/delayed-DMA/recovery tests and TCB review; hostile native code needs additional mechanisms. | **D4 relaxed by [Q41]:** current execution assumes one trusted tenant; the validated-image multi-tenant contract is deferred. Its earlier reversal condition was extended native-code verification with its own evidence. No current isolation claim follows from CPU accounting or L1 equality. |
| Which SLO/recovery/overhead numbers become release criteria? | The binding target is >=1.3x performance over the strongest eligible same-hardware baseline; no qualifying matched result exists. The fetched D5 paragraph still lists older targets. | Correctness-qualified repeated strongest-baseline and same-core comparisons, with frozen primary workload/SLO, uncertainty, failure accounting and timing attribution; checked model recovery measured separately. | **D5 under Q40 (the operator's instruction log (private))–[Q41]:** keep the adopted performance gate, not merely the functional counts. the coordinator reconciles the stale canonical paragraph. Isolation is deferred; no extra recovery-time or overhead threshold is invented here. |

**Questions the operator must decide: none currently.** No earlier quote forces
escalation after Q40 (the operator's instruction log (private)) delegates these choices. A future conflict with an
explicit direction must be recorded for the coordinator; lanes do not reinterpret the
quote or invent operator approval. GB10 feasibility, L2 reduction, GPU receiver
integration and removal of known serving symbols remain engineering/evidence work.

## 3. The eight open engineering questions

This covers every bullet in draft Section 14, in the same order. These
questions are not erased by a delegated decision or a narrower milestone.

| Draft issue | Current evidence | Evidence that settles it / acceptable result |
| --- | --- | --- |
| Backend feasibility | L1 custom SM120 Qwen and ordinary tensor-core/attention/concurrent-queue fixtures work within separate scopes. The paged fixture has output consistency but A18 limits independent page-selection qualification. DPS FP16 and patched AlpinDale FP32 now pass bounded stock B1 numerics; DPS is selected for native integration. DPS native B1 numerical execution now passes within the declared compatible variant; same-core serving, GB10 and backward/optimizer execution remain unqualified. | Target/backend/model/precision pins and real same-core serving plus training numerics. A negative port result is recorded as such; it does not convert an inference-only demo into the requested mature backend (Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private))). |
| Replay completeness and compatibility | L1 bounded symbolic replay works; L2 closes named launch-capture gaps and runs checked native variants, while retaining RM bootstrap/compute services. | Declare supported compatibility envelopes and test fresh bindings/error/lifetime paths. For L2, qualify actual independent replay and matched retained/replaced RM accounting. Keep executable sections, full ELF, firmware and selected inputs separate; small diagnostic removal is not protocol replacement (Q26 (the operator's instruction log (private)), Q32 (the operator's instruction log (private))–Q34 (the operator's instruction log (private))). |
| Kexec safety | Receive-only RAM and bounded K1 first-token reconstruction pass; held-context K1/K2 fail at WPR2 bootstrap. The PAT repair removed the earlier startup interpretation. A new matched Linux retention/kernel-replacement matrix now supplies bounded pause evidence with a root-packaging control; it does not isolate an OS-abstraction effect. | Test full retained request/job state and matched recovery controls. For K2, serialize/adopt the actual RM/GSP/mapping/DMA/IRQ state under an explicit ABI; old-handle control was never reached in the failed test. Keep the literal failure stage and avoid claiming generic adoption impossible (Q24 (the operator's instruction log (private))–Q26 (the operator's instruction log (private)), Q35 (the operator's instruction log (private))). |
| Isolation and fault containment — deferred by Q41 (the operator's instruction log (private)) | Private CPU arenas and sequential GPU state do not establish adversarial tenant separation. The current contract is one trusted tenant. | Future C3: threat model/compiler contract plus wrong-generation, failed-prefill, delayed-DMA, cancel/reuse and recovery tests with paired overhead. No current isolation gate. Correct cancellation/DMA lifetime remains necessary for one tenant; completion/free success alone is not a cancel-race proof. |
| Allocator forward progress | CPU accounting returns to zero at tested checkpoints. Trim documents possible indefinite waits for no-fail allocations without reclaim. | Exhaustion/fault-injection runs proving admission bounds, emergency/recovery progress and safe release/quarantine without unbounded allocation. Balanced arena counters alone do not prove every kernel allocation or GPU DMA lifetime is safe (Q9 (the operator's instruction log (private)), Q12 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))). |
| Causal benefit | CPU and one-CTA GPU timings are functional observations. There is no matched optimized same-backend Linux/ModelOS experiment. | Freeze semantics, capacity, protocol/load and timing boundary; record uncertainty and total CPU/device/memory/energy costs at the same SLO. Report a Linux tie/win as a negative result for that condition. Do not promise a gain percentage beforehand (Q8 (the operator's instruction log (private)), Q16 (the operator's instruction log (private))–Q18 (the operator's instruction log (private)), Q22 (the operator's instruction log (private))). |
| Production coverage | Latest CPU functional/static acceptance and separate GPU/TCP concurrency/cancel/reuse pass. Training, failover, soak and broader GPU qualification remain open. | Preserve image-specific source/audit/functional evidence; qualify optimized GPU operators/backend, training/checkpoint, overload, long-context and reliability. Preserve source deletion (Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))); Q41 (the operator's instruction log (private)) defers isolation, not numerical or lifetime correctness. |
| Platform/recovery coupling | g485 reference and L1 guests complete with healthy post-exit device checks. This is not a reset/recovery qualification for all failures or GB10. | Platform-specific initialization, failure detection, safe teardown and approved recovery evidence; preserve firmware/binding/device identity. K2 adoption and unsupported Spark passthrough remain distinct questions. Device recovery authority belongs to the operator/platform owner, not this documentation lane (Q27 (the operator's instruction log (private))–Q29 (the operator's instruction log (private))). |

The historical [serving call-site record](../kernel-trim/kho/serving-four-symbol-refs.json)
narrowed the earlier static-audit problem: `vm_mmap_pgoff` calls
`do_mmap`; `__get_user_pages` and `exc_page_fault` call `handle_mm_fault`.
That scan finds no direct callers for `start_thread` or `user_mode_thread`,
which does not prove their source or symbols have been removed. The passing
receive-only KHO ELF is a different artifact and does not pass the serving
image's audit. The latest serving owner/test rerun now supplies its own
passing common audit and functional acceptance; the historical call-site scan
must not be treated as a current four-symbol failure.

### Quantifying L2's actual RM replacement

The useful numerical result is the difference between a working replayer image
and its matched full-RM control, with the same GPU, firmware, compiler/linker,
config, workload and correctness requirement. Identify the functions/objects
replaced and every retained RM dependency, and publish linked bytes by category.
Record firmware and replayer code separately. A claimed reduction must include
a real GPU output/completion and teardown in the reduced image; no `nvidia.ko`
process/module label alone proves that statically linked RM was removed.

The [current L2 boundary review](decisions-review.md#current-l2-boundary-replacement-code-size-and-packet-stability)
supersedes the earlier diagnostic-only/one-compute-object status. It admits
all three CPU graphics-shadow/linkage replacements and the separately tested
direct-doorbell and explicit-FECS entry paths. GSP allocations, bootstrap,
memory/mapping/context ownership and transport remain. The named-text fraction
has its own precise denominator; full-stack control-byte stability has another.
Neither is a whole-driver reduction percentage or a performance result.
Earlier diagnostic byte deltas remain in their original source reports.

The [runnable-substrate/artifact review](decisions-review.md#runnable-substrate-and-artifact-provenance)
adds the reusable TCP trim acceptance and current per-artifact rebuild pins.
The kernel-only socket/iterator path has actual consumers and independent
source/audit/payload evidence; it is no longer an unclosed TCP port. Runtime
performance, the Rust model core and mature GPU backend remain unqualified.

## 4. Evidence-based numeric targets

These are sourced regression numbers plus the adopted performance policy.
**Target** is future acceptance, while **observed** describes the linked run.
Keep the exact model, image, reference and protocol attached to each target.
Counts and source precision below are not converted into new performance
estimates or synthetic aggregate results.

| Contract | Target for the next accepted artifact | Existing lab evidence / current attainment | What is not promised |
| --- | --- | --- | --- |
| Binding performance gate | **Target:** ModelOS serving SLO-goodput / strongest eligible baseline SLO-goodput >=1.3, or strongest eligible training baseline step time / ModelOS step time >=1.3, at matched work/correctness. | Adopted [performance focus](../history/design-2026-11-01.md#0-performance-focus-quote-41-2026-11-01); [test plan](../test-plan.md#performance-protocol-exact-matrix-not-run) defines the metric/protocol and is NOT RUN. | No achieved gain, blanket platform coverage or OS attribution from a changed backend. Same-core Linux control is separately necessary. |
| CPU numerical correctness | **Target:** reproduce all 320 greedy tokens, five prompts with 64 outputs each, against the pinned independent reference. Preserve the separate layer/arena checks in the test plan. | [CPU summary](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md), unit/numerics links: 320-token equality and 252 layer-numerics checks pass. | Exhaustive model accuracy, training correctness or all future precisions. |
| L1 numerical/mechanism correctness | **Target:** reproduce 320/320 matching outputs on the pinned five cases and 441 complete GPU steps on one persistent launch, followed by acknowledged release, successful RM free and normal guest teardown. | [L1 results](../gpu-serve/l1.md#qwen-acceptance-results-pass); [JSON fields](../gpu-serve/l1-qwen-checked.json): `gpu_steps=441`, `pass=true`. The steps include prefill; generated tokens are a different count. | High throughput, generic CUDA replay or a ring-wrap result for another image. Later multi-CTA TCP/concurrent-cancel acceptance is a separate artifact, not this single-CTA target. |
| Selected engine numerical acceptance | **Target:** the native DPS export reproduces the existing five-by-64 reference suite and each of the three recorded 128-output timing references, with declared FP16 semantics, checked completion and resource release. Re-run precision-appropriate references after any arithmetic change. | [Stock model review](decisions-review.md#stock-model-acceptance-dps-selection-is-now-evidence-backed-within-b1): stock arrays and the later native same-cubin gate pass; see the [native review](decisions-review.md#q49-selected-dps-now-runs-natively-with-a-bounded-same-cubin-control). Service/state contracts remain pending. | No native 511.241 tokens/s floor, B16, longer-context coverage or transfer of the old decoder's cancellation/C2 acceptance. The stock median is a rounded warm direct observation, not goodput. |
| Selected native DPS regression | **Target:** reproduce all six pinned cases over the existing four rounds (24 B1 requests / 1792 token comparisons per execution path), the manifested compiled engine/image, kernel-only audit, completion and teardown. Keep the original numerical reference and explicit FP16 identity. | [Native review](decisions-review.md#q49-selected-dps-now-runs-natively-with-a-bounded-same-cubin-control): recorded stock, unrecorded stock and native logs pass; 448 distinct reference positions are repeated. | No B16/long-context/service qualification, 360.061 tokens/s floor, causal +0.686% gain or transfer of the previous engine's checkpoint ABI. |
| Direct-RM store/ring fixture | **Target, hardware pending:** 1025 real GPU-written outputs and unique completions, one wrap of the 1024-entry ring, checked drain/cleanup and the fixture's exact output marker. | [Trim report, expected marker and per-launch protocol](../kernel-trim/README.md#exactly-what-the-serve-lane-should-run). No-GPU run says fixture PASS then SKIP; no accepted hardware PASS. | This number is **not a measured hardware result**. L1's 441 persistent steps are not interchangeable with 1025 GPFIFO launches. |
| CPU domain lifecycle | **Target:** preserve four complete concurrent streams plus a fifth cancelled reference prefix; after the existing 100 additional requests, 110 admitted equals 110 released with active/live/bytes all zero; final checkpoint 115/115 and zero live state. | [October 31 runtime JSON](../../results/archive/docs/test-results/2026-10-31-0012-runtime/evidence/integration-results.json), [November 1 summary](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md). Passed for the CPU service. | General kernel leak freedom, GPU arena/DMA reclamation or production tenant isolation. |
| Reusable source-series regression | **Target:** reproduce application of the current 17 core commits, or 18 including receive-only KHO, to the pinned upstream tag; retain warnings and rebuild/audit the selected consumer image. | [Application record](../kernel-trim/controls/series-application.json), [TCP acceptance](../kernel-trim/controls/sysfs/serve-client.json) and [publication limits](../kernel-trim/controls/publication.json). The later independent 17-patch full CPU run and its source-tree match are linked in the [review](decisions-review.md#reproduction-and-pin-policy-proposed-for-adoption). | A source-only tree is not the full application fork or a GPU pass. Current public rebuild is incremental and not byte-identical; independent test artifacts have their own image identities. Sizes are observations, not performance guarantees. |
| Source-deletion regression | **Target:** common audit reports zero forbidden user-entry/user-MM symbols for the actual serving image, while numerics/runtime still pass. | [Summary](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md): latest trim C/Rust and serving images pass their common audits and functionality; historical four-symbol failures remain recorded. | A static result borrowed from another ELF or a runtime scan substituted for the common audit. |
| KHO RAM prerequisite | **Target:** reproduce individual validation of 2097152 bytes, actual warm-KHO marker, matching producer/receiver FNV32 `6f9c9dc5`, and kernel-only receiver entry audit. | Historical stock control and later [trim warm result](../kernel-trim/kho/warm-result.json) pass. The ordinary Linux producer and trimmed receiver use the same physical `0x13ba00000` region; four workers then run at CPL 0/mm-none, with normal QEMU exit. | Retained weights/KV, GPU context, GSP adoption, or any recovery-time ceiling. |
| K1 reconstruction prerequisite | **Target:** reproduce weight/cubin integrity, kernel-only GPU reconstruction and the checked reference first token with normal prior context release; report the full timing boundary. | [K1](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token): checked first token after context release. The [later PAT control](../gpu-serve/kexec.md#cache-state-attribution-and-corrected-gpu-default) records the cache-state conditions of historical startup contrasts; see the decision review for repeated timings and exact boundaries. | No strongest-baseline speedup or invented recovery-time ceiling. Later bounded KV/cursor continuation is separate acceptance; jobs, multiple requests and K2 adoption remain unqualified. |
| Matched recovery regression | **Target:** retain the existing eight exact successor-token checks, valid state/cursor and acknowledged release on both declared kernel-replacement paths; preserve all samples, profile-engagement evidence and complete-pause boundaries when re-running that matrix. | [Matched recovery review](decisions-review.md#d2-follow-up-linux-also-retains-request-state-across-kernel-replacement): 15 positive guests / 120 checked successors, plus separate RAM-root rejection; optimized-engine port pending. | No promised 1.354x recovery floor, C1 acceptance, P99, K2 adoption or extrapolation of the block-root result to the unmeasured later checkpoint. |
| CPU functional rate reporting | **Target:** publish rates with the existing single-stream 64-token and four-stream 256-token timing boundaries and raw durations; use the measured anchors below for investigation, not hard pass floors. | [Historical service table](../minimal-serve/README.md#kernel-specialization-and-evidence-s5): 5.525 tokens/s from 64 tokens / 11.583 s; 13.889 tokens/s from 256 / 18.432 s, at the report's displayed precision. Fresh raw values appear below. | Production TTFT/ITL percentiles, optimized same-backend speedup or guaranteed minimum throughput on a shared host. |

### Receiver image size anchors

The [receiver measurements](../kernel-trim/README.md#kho-receiver-integration-2026-11-01)
also provide size anchors: bzImage 644096 bytes for the same-source CPU control
and 648192 bytes for the receiver, reported difference +4096 bytes. **Target:**
retain the kernel-only audit and RAM correctness while reporting matched image
sizes against these anchors; do not turn one compiler/configuration result into
a universal size ceiling. These are compressed image sizes, not RAM residency.
These are historical anchors. The [earlier network checkpoint](../kernel-trim/net/final-summary.json)
records CPU/KHO compressed files of 623616/627712 bytes and RM/KHO files of
7398400/7402496 bytes; each pair still differs by 4096 bytes. The RM profiles
have no firmware/GPU acceptance. That separate CPU TCP image is 988160 bytes,
with its own config/toolchain and payload record. These figures must not be
combined into a universal runtime footprint or a size-only speedup claim.
The later [controller/sysfs review](decisions-review.md#runnable-substrate-and-artifact-provenance)
supersedes the current trim size/series labels: RM KHO has no compressed-size
increment at that pin despite additional ELF bytes. A later independent CPU
run now closes the 17-patch functional reproduction gap at its own source/
build/image identities. The dedicated hardware fixture remains pending;
ordinary object compatibility, CPU acceptance and a small image cannot
substitute for that GPU result. Performance acceptance remains the same-engine/strongest-engine
comparison under Q41 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private)).
The earlier measured receiver excludes the verification probe; its warm acceptance
uses the separate test image named in its manifest. No GPU or first-token timing
was measured in this experiment.

The kexec lane's [separate acceptance](../gpu-serve/kexec.md#2026-11-01-receiver-link-and-stock-to-modelos-ram-acceptance)
also supersedes its own historical link failure. Its [measurement JSON](../../results/archive/experiments/gpu-kexec/results/receiver-20261101/result.json)
records bzImage 721920 to 726016 bytes, reported delta +4096 bytes, with the
RAM-check initcall included. It uses its recorded receiver-draft hash and base
configuration, rather than the trim lane's probe-free production receiver.
Keep the two pairs separate: neither size pair is a GPU-image cost or a
first-token result. Both runs validate RAM, not retained model objects.

### CPU rates and why one sample is not a promise of a floor

The October 31 [runtime JSON](../../results/archive/docs/test-results/2026-10-31-0012-runtime/evidence/integration-results.json),
`functional_rates`, records:

| Profile | Tokens | Seconds | Reported tokens/s |
| --- | ---: | ---: | ---: |
| Single stream | 64 | 13.951137928059325 | 4.587439413904693 |
| Four-stream aggregate | 256 | 18.43630062090233 | 13.88564903903539 |

These are historical copied field values, not the latest November 1 rates or
newly derived numbers. Both this run and the historical CPU table include
prefill and TCP delivery and exclude
model loading/boot/client tokenization under the documented functional
protocol. Shared-host variation and differing acceptance snapshots prevent
turning the historical 5.525 figure into an established minimum: the newer
single-stream measurement is already lower. The design can promise to measure
and report this contract, not to guarantee a production floor from these runs.

For L1, [the report](../gpu-serve/l1.md#qwen-acceptance-results-pass) displays
491.600 seconds for the 441-step workload including prefill; its checked JSON
stores `inference_seconds_including_prefill=491.599743092`. This is elapsed
workload time, **not kexec recovery time or a production latency bound**. The
per-case decode rates in that report exclude prefill, so they are not a matched
CPU/GPU throughput comparison with the CPU service table.

### Numbers in the original draft that were taken out

`c7d65a9` Sections 2 and 11 proposed unsupported absolute/percentage targets:
P99 TTFT 1 s and ITL 50 ms; C1 improvement 10%; runtime/kexec pauses 1 s/5 s;
C3 overhead 5%; 24-hour soak and 10000 reuse cycles; and LoRA numerical error
thresholds without a repository training/reference study. Those were proposals,
not fabricated observations, but they lack the lab basis required by this
request and are not in the maintained draft; they remain in commit `c7d65a9`. Rank/
batch/accumulation numbers without a run behind them are likewise not presented
as a measured training recipe.

No new measured values are invented. Production tail SLO, C1 resource benefit,
C2 recovery pause, C3 overhead, long-duration reliability and LoRA error budgets
remain **unmeasured**. Canonical D5's selected policy numbers are not lab facts;
neither is the 1.3x threshold selected in canonical Section 0 under Q41 (the operator's instruction log (private)). That
threshold is nevertheless **binding policy** and remains the performance gate;
absence of measured support does not revoke an adopted target. The current
test plan retains initial SLO/profile choices as protocols, not observations.
Correctness/fixture counts remain necessary regressions. Actual gain, recovery
and future isolation claims need their own evidence; this review supplies no
additional unmeasured performance or recovery threshold.

## 5. Adoption checklist for the coordinator

- Preserve the original functional single-CTA L1 result, plus separate
  GPU/TCP and recorded kernel-node graph acceptance. Retain mature-backend,
  efficient multi-SM execution, broader graph-operation and training gaps.
- Split L1 persistent/TCP/graph images, L2 CPU-object replacement/retained
  bootstrap, the pending direct-RM fixture, KHO RAM, bounded K1 first-token
  success and K2's precise negative. The old receiver failure is superseded;
  the PAT experiment repairs the startup control without proving a C2 gain.
- Record the latest serving-image static/functionality **PASS** for its pinned
  image and preserve historical failures. Do not borrow it for another image.
- Preserve Section 4's binding performance gate and sourced lab regressions.
  Reconcile old D5/Section 2 text without replacing >=1.3x by functional counts;
  keep planned SLO profiles and unsupported outcome claims distinct.
- Preserve D1–D3, D4's relaxation and the performance priority under Q41 (the operator's instruction log (private));
  record any evidence-based numerical-policy revision through the coordinator under
  Q40 (the operator's instruction log (private)). Ask no operator question or wait for an answer to delegated choices.
  Continue performance research, L2/K evidence and source deletion; C3 is
  deferred and does not block performance.
  Neither this note nor a lane brief goes into the operator's quotation log
  (Q37 (the operator's instruction log (private)), Q44 (the operator's instruction log (private))). Preserve the artifact/reproduction and implementation-audit
  requirements in Q42 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)).

## Direction references
