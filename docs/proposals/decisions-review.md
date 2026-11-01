# Review of the adopted decisions

Proposal for Claude's targeted review; this lane does not edit the canonical
design or quotation log ([Q37], [Q44]). Repository evidence was read at
[`41ae219`](https://github.com/yunwei37/modelos/tree/41ae219bd093a982ff0bacd4314c131a6e828343)
on 2026-11-01. The [maintained draft](design-draft.md) follows the current task's
decisions and the canonical [performance focus](../design.md#0-performance-focus-quote-41-2026-11-01).
The [paper outline](paper-outline.md) maps them to experiments.

**Decision** means the selected engineering/acceptance policy. **Observed**
means a committed lane result, not rerun here. **Target** means work must
still meet that requirement. Evidence can support trying an architecture
without demonstrating its performance or production readiness. Claude decides
from the evidence under [Q40]; no operator answer is pending.

## D1: a load-time execution set, with launch mechanism measured

**Decision.** Several compiled kernels are permitted; a whole-model kernel is
not mandatory. Use a mature backend and retain the no-runtime-JIT/no-libcuda
ModelOS boundary ([Q14], [Q21], [Q26]). Under [Q45], compare persistent execution,
host-created CUDA Graph replay through RM, device-side graph launch, and their
combination. The first working mechanism does not predetermine the winner.

**Support: partial implementation evidence, adequate grounds for the choice.**
The [backend audit](../research/feasibility.md#megakernel-backends-and-the-target-gpus)
does not qualify a mature whole-model inference/training backend across the
targets. [L1 acceptance](../gpu-serve/l1.md#qwen-acceptance-results-pass) proves a
custom single-CTA Qwen3-0.6B workload: **320/320 reference tokens, 441 persistent
steps**, no libcuda, checked release/free and guest exit. These are functional
counts for that pinned artifact, not a performance comparison.

The [reusable-resource follow-up](../gpu-serve/l1.md#follow-up-1-reusable-resource-replay-and-two-guest-configurations)
and [matrix](../gpu-serve/l1-replay-matrix.json) strengthen fresh-binding evidence:
the same binary and resource trace produce **320/320 tokens in each** of the
reported guest configurations. They do not establish graph support, a general
CUDA recorder, tensor-core execution, multi-stream service or backward kernels.

**Evidence that changes implementation selection.** A pinned mature backend
must pass actual model operators and numerics on each supported GPU. Then
compare the launch candidates using identical compiled work/math/layouts where
possible, recording device activity, host work, memory traffic, synchronization,
resident resources and end-to-end goodput. Graph tests need executable upload,
dynamic bindings/updates, dependencies, completion and teardown; recording API
names is insufficient. A qualified whole-model backend with better measured
resource/performance behavior could reverse the multi-kernel choice. A graph
or hybrid win could reverse persistent execution as the implementation default
without reversing the model-native OS boundary.

**Overstatement to correct.** D1 says replay already removes launch-rate
dependence. The demonstrated workload avoids per-token RM allocation/relaunch;
that is narrower than removing launch costs for arbitrary multi-kernel graphs.
Section 0's statement that standard optimizations are cubins and RM calls is
an implementation hypothesis and requirement, not coverage evidence. No
ModelOS graph acceptance is published in this snapshot.

The [engineering audit](../audit/README.md) also leaves image-contract admission
(A03) and failed-RM-free ownership (A05) open. Successful token/release paths
do not prove those failure cases. These are compatibility/lifecycle gaps even
for the trusted-image experiment, not grounds to restart deferred isolation.

## D2: retained data first, reconstructed execution

**Decision.** First deliver retained model data plus reconstructed execution
(K1); report live device-context adoption (K2) independently. Do not call full C2
complete from RAM continuity alone ([Q32]–[Q35], canonical D2).

**Support: RAM and bounded K1 reconstruction work; full C2 is unproved.**
The [trim receiver](../kernel-trim/README.md#kho-receiver-integration-2026-11-01)
now links and boots without restoring user MM/VFS. Its
[warm result](../kernel-trim/kho/warm-result.json) validates **2097152 bytes**
from an ordinary Linux producer, then executes kernel-only workers.
The [separate K-lane receiver run](../gpu-serve/kexec.md#2026-11-01-receiver-link-and-stock-to-modelos-ram-acceptance)
also passes RAM continuity. The probe-free trim receiver and the K lane's
probe-containing image are distinct artifacts; their image costs must remain
separate. Neither RAM run uses a GPU or retained model objects.

The later [K1 GPU experiment](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token)
does transfer checked weights/cubin and produces first token **59039** after
normal release of the old CUDA context. Host-observed K1 time is **30.548 s**,
with **100-ms polling**; the cold observation is **82.893 s**, starting at QEMU
spawn rather than a prepared producer's kexec marker. Prior hardware state and
image hashes differ, so this is not a controlled speedup. No prefix/KV/request
or job-state continuation is demonstrated. The
[K2 result](../gpu-serve/kexec.md#2026-11-01-k2-precise-negative-result) is now a
measured failure before adoption: fresh RM rejects already-live WPR2 state.
The old-handle control query never executes; its printed fallback is not an
old-handle RM.Control error. This supports retaining K1 as first delivery.
The report still describes private GPU measurement hooks being separated into
test-only changes; full public source/recipe provenance is part of artifact
closure, distinct from the retained successful result manifest.

**Evidence that changes the decision.** Extend the passing weight/cubin/first-
token path to the declared request/job continuation contract. Validate layout,
KV/prefix/cursor and checkpoint state. Preserve hashes, schema/epoch/ownership,
input cursor and output position; measure host time from initiating kexec to
receipt and validation of resumed work, as the
[K1 suite](../test-plan.md#gpu-suites-gpu-owners-only) specifies. Compare cold
reload and retained-data reconstruction on matched images/state at the same
boundary. A working K2 with
verified mappings, DMA lifetime and context adoption plus measured resume time
could change the first-delivery preference. An unsuccessful device adoption
experiment is useful evidence and must retain its literal failure stage.

**Overstatement/staleness to correct.** Canonical D2 and its milestone table
still say the receiver does not link. The receive-only RAM results supersede
that failure, and K1 adds checked weight/cubin handoff plus GPU first-token
execution. Request-state preservation remains planned. Fresh-boot L1 and RAM
correctness cannot replace the actual K1 evidence or establish a recovery gain;
the unmatched single K1/cold observations do not establish one either.

## D3: native GB10, passthrough development on RTX 5090

**Decision.** Develop on the existing g485 passthrough environment; the later
GB10 target runs its own ModelOS kernel natively, with an arm64 configuration
and distinct memory contract ([Q21], [Q27]–[Q29], canonical D3).

**Support: platform constraint supports the route, not a completed port.**
The [platform audit](../research/feasibility.md#gb10-passthrough-and-io) records
vendor support limitations for Spark GPU passthrough. The
[reference](../gpu-serve/reference-result.json) and L1 report establish the
desktop development route. No native GB10 ModelOS execution, mature target
backend, allocation/coherence study or serving comparison is published here.
Being unsupported is not a proof of hardware impossibility.

**Evidence that changes the decision.** An accepted Spark passthrough method
could reopen that route. Native-port qualification needs actual boot, driver/
firmware bring-up, checked execution, resource lifetime and recovery results on
GB10. Physical-memory accounting must distinguish shared model pages, staging,
KV/scratch, reservations and access paths; discrete-GPU results cannot supply
those measurements. The native architecture decision does not authorize this
documentation lane to deploy or change a host.

**Overstatement to avoid.** Neither “unified memory” nor an enumerated PCI
device/IOMMU group establishes supported passthrough, coherence for every
allocation, zero-copy serving or additional usable KV capacity. Native GB10
performance and C2 remain unmeasured, not inherited from RTX 5090.

## D4: isolation deferred

**Decision.** Current performance work assumes one trusted tenant. Multi-tenant
isolation and its overhead are deferred under [Q41]; they are not acceptance
gates. Keep D4's validated-image threat model as future scope, not an active
claim. This scope choice follows the direction; it is not an experimental
finding that isolation is unnecessary in other deployments.

**Support and boundary.** The
[current test summary](../test-results/2026-11-01-summary.md) reports C3 deferred
and not demonstrated. Ordinary CPU arena balance and correct GPU tokens do not
prove containment of hostile native code. Rust does not itself establish GPU
access safety; the [research record](../research/motivation-numbers.md#cross-request-kv-exposure-primary-incident-and-advisories)
explains the distinct initialized-state and temporal-lifetime risks.

**Evidence that changes the decision.** Claude would need to record a changed
scope/priority under the governing directions before resuming C3 as a gate.
If resumed, the compiler/TCB contract, adversarial spatial/temporal tests,
delayed-DMA/cancel/reuse evidence and paired overhead measurements must support
the advertised threat model. A successful ordinary run cannot make that change.

**Overstatement to correct.** Canonical sections 1, 2, 3, 12 and the milestone
table retain active isolation language despite Section 0/D4 deferral. They need
targeted status reconciliation. Deferral does not waive numerical correctness,
initialized KV extents, cancellation/drain, stale-work exclusion or DMA lifetime:
these also prevent corruption and leaks of capacity for one trusted tenant.
Do not add tenant-isolation work to the performance critical path by relabeling
all future security mechanisms as current correctness requirements.

## D5: binding performance acceptance

**Decision.** The current task and canonical Section 0 make **at least 1.3x**
over the strongest eligible same-hardware baseline the binding performance
target ([Q40]–[Q41]). The draft now accepts that gate; it no longer recommends
replacing it with functional counts. **Target is not attained performance.**
No qualifying matched comparison is published in the evidence snapshot.

For a declared serving profile, report
`ModelOS SLO-goodput / max(eligible baseline SLO-goodput)`.
For a declared training profile, report
`min(eligible baseline step time) / ModelOS step time`.
These express the adopted target's direction, not new measurements. Freeze the
primary profile and serving/training metric before comparison. If the eligible
baseline goodput is zero, the ratio is undefined; show absolute results and
revisit the profile rather than announcing an infinite gain.

Eligibility requires the same hardware, model/tokenizer, precision/quality,
context/output contract, offered work and SLO, with documented best tuning.
Include vLLM, SGLang, TensorRT-LLM and a qualified mature megakernel where
supported. Record unsupported/failed rows with evidence and preserve work
needed to qualify them; missing engines cannot silently become weak controls.
The **same-core/same-compiled-kernel Linux comparison is separate and necessary**
to attribute the OS effect. A backend gain over eager Python does not establish
that effect or the strongest-baseline gate.

**Support: policy established, outcome missing.** The
[test plan's performance protocol](../test-plan.md#performance-protocol-exact-matrix-not-run)
defines the metric, comparison systems and uncertainty reporting; its
[machine-readable result](../test-results/2026-11-01-performance.json) is
`not_run`, not a benchmark pass. CPU functional rates and L1's single-CTA timing
have different work/transport/numerical boundaries. Neither supplies the
required ratio. See the [paper matrix mapping](paper-outline.md#evaluation-and-matrix-mapping)
for the separate, still-unpublished perf-lane exploratory harness.

**Evidence that changes selection or acceptance.** Real correctness-qualified
measurements may reject a mechanism or falsify the present performance story.
Publish paired runs, uncertainty, raw timing, admission/failure counts, total
host/gateway/device/memory/energy costs and a time breakdown. A negative result
does not automatically lower the gate. Claude must record any changed target,
its evidence and reversal condition; this lane cannot waive it. The current
protocol specifies uncertainty reporting but does not separately define whether
the acceptance line applies to a point estimate or an interval bound; Claude
should record that statistical policy before claim evaluation, without
inventing another percentage in this proposal.

**Canonical mismatch to fix, not reinterpret.** At the read snapshot, D5 still
lists the earlier background-training/recovery/isolation targets; Section 0
already states the performance gate. This review follows the current task's
binding D5 interpretation and flags that exact paragraph for Claude. Older
absolute latency/profile values retained in the test plan are protocol choices,
not measured results or independent replacements for the binding gate. Recovery
and source-deletion correctness still need evidence even though they do not
constitute the headline speedup.

## Targeted canonical adoption list

| Location | Observed mismatch or unsupported implication | Proposed targeted correction |
| --- | --- | --- |
| Section 0, standard GPU optimizations | “Cubins and RM calls” can read as blanket replay support. | State required coverage; list each candidate as pending until checked ModelOS execution, with performance measured separately ([Q45]). |
| D1, launch-rate dependence | Broad removal claim rests on one persistent workload. | Bound it to absence of per-token RM allocation/relaunch in the accepted L1 path. |
| D2 and M3 status | Receiver-link failure and “GPU untested” are superseded. | Link RAM and bounded K1 first-token acceptance; label K2's pre-adoption failure precisely and keep full state continuity/recovery performance unqualified. |
| D4 and older requirements/milestones | Active C3 gates survive in older sections. | Mark isolation deferred consistently; retain the future contract and present resource correctness. |
| D5 and Section 2 | Earlier targets coexist with the binding performance gate. | Record Section 0/current-task precedence explicitly and keep policy targets distinct from measurements. |
| Sections 2/13, test status | “Fresh results not yet published” and unqualified CPU-service completion are stale. | Link November 1 results: functional passes, serving static audit FAIL on the four named symbols. |
| Section 16 contributions | Planned general RM replacement and recovery benefit can sound already established. | L1 works; L2's small diagnostic removal retains RM; K1 has bounded first-token evidence and K2 a precise negative. Full state continuation and headline advantage remain unqualified. |

These are proposals for evidence-linked sentence edits by Claude, not changes
to the canonical files ([Q37], [Q44]). Public forks, a clean boot or generated
protocol are not artifact acceptance. [Q42]–[Q43] require reproducibility and
the engineering-audit loop described in the paper outline. The now-published
[audit index](../audit/README.md) supplies the owner/deviation record; its
source-level failure findings must remain distinct from GPU fault experiments
that have not been run.

## Direction references

[Q14]: ../user-instruction.md
[Q21]: ../user-instruction.md
[Q26]: ../user-instruction.md
[Q27]: ../user-instruction.md
[Q28]: ../user-instruction.md
[Q29]: ../user-instruction.md
[Q32]: ../user-instruction.md
[Q33]: ../user-instruction.md
[Q34]: ../user-instruction.md
[Q35]: ../user-instruction.md
[Q37]: ../user-instruction.md
[Q40]: ../user-instruction.md
[Q41]: ../user-instruction.md
[Q42]: ../user-instruction.md
[Q43]: ../user-instruction.md
[Q44]: ../user-instruction.md
[Q45]: ../user-instruction.md
