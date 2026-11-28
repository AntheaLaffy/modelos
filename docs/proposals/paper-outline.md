# ModelOS paper outline

Working outline for the coordinator, following canonical
[Section 16](../history/design-2026-11-01.md#16-osdi-form-and-artifact-contract-quotes-42-43) and
Q42 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)). This is not a completed paper or evidence of venue acceptance.
Repository evidence snapshot:
[`52b1e7b`](https://github.com/yunwei37/modelos/tree/52b1e7b8fcc988d1713185dc5714cec1f4295383),
read on 2026-11-01. [Decisions review](decisions-review.md) records policy,
counterevidence and canonical sentences needing targeted updates.

The binding target is **at least 1.3x** on the selected primary metric against
the strongest eligible same-hardware baseline, from canonical
[Section 0](../history/design-2026-11-01.md#0-performance-focus-quote-41-2026-11-01) and this task.
It is not an achieved result. Isolation C3 is deferred under Q41 (the operator's instruction log (private)); the third
paper contribution below is model-state lifetime, not isolation.

## Title candidates

- **ModelOS: Making Model Execution the Operating System's Resource Boundary**
- **ModelOS: A Model-Native Operating System with Replay-Based GPU Bring-Up**
- **From Processes to Model Objects: Kernel-Only Execution and Recovery in ModelOS**

Prefer the first while the decisive performance result is pending. A title
promising faster recovery or a measured speedup requires the corresponding
qualified experiment. The retained Linux substrate should be explicit in the
abstract; avoid implying that no kernel or hardware page tables remain.

## Abstract draft: truthful at the current evidence stage

Model-dedicated machines expose a mismatch between model execution objects and
the process abstractions used to manage their resources. ModelOS explores an
operating-system boundary in which model instances, inference requests and
training jobs own memory, scheduling and device execution. It trims Linux into
a kernel-only substrate and reconstructs GPU bring-up from a symbolic recording
through a modified NVIDIA resource manager, without libcuda in the serving
kernel. A prototype executes Qwen3-0.6B on an RTX 5090 and matches all **320**
reference output tokens over **441** persistent GPU steps. A separate
recorded three-node kernel graph reproduces the same token/step acceptance
without libcuda. Separate ordinary-CUDA operator and concurrent-queue
fixtures pass. A later DPS port runs a selected existing framework in the
kernel-only image and matches all six reference cases over four repetitions;
its same-cubin Linux comparison measures submission through completion.
Streaming service/state integration remains open. A separate
ordinary-Linux-to-trimmed-kernel experiment preserves and checks **2097152
bytes** of RAM across kexec. A later K1 experiment transfers checked model
weights/cubin and reconstructs GPU execution to a reference first token after
releasing the old context. A later request-state experiment continues a request
from retained GPU KV and cursor in fresh device resources, without prefix
replay. The later selected DPS engine also executes new whole requests after
kexec through its retained resident data plane. These establish bounded
mechanisms; they do not establish production performance, job recovery,
interrupted DPS Request continuation or RM lifecycle adoption. A later
cache-state experiment repairs the cold recovery control and rejects the
earlier startup-advantage interpretation. A subsequent matched kernel-handoff
experiment shows that Linux also restores the same retained KV/cursor without
prefix replay. ModelOS has a shorter observed pause in the tested profiles;
root-packaging and remaining initialization differences bound attribution.
The evaluation compares tuned serving engines, qualified existing GPU engines
and a Linux control with the same execution core, separating backend gains from
the OS contribution. The proposed attribution extension includes request-path,
copy/placement and CPU-offload costs under Q46 (the operator's instruction log (private))–Q47 (the operator's instruction log (private)). Handwritten TCP
prefill/counter diagnostics now exist; matched causal attribution and the
offload scene remain unmeasured. It also compares persistent and graph-based execution and
measures reconstruction from retained model objects. The performance acceptance
target is at least **1.3x** over the strongest eligible baseline; that target
has not been demonstrated.

Abstract evidence: [L1 acceptance](../gpu-serve/l1.md#qwen-acceptance-results-pass),
[checked tokens](../gpu-serve/l1-qwen-checked.json),
[graph check](../gpu-serve/l1-launch-graph-checked.json),
[standard-operation fixture scope](../gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3),
[corrected recovery control](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results.md),
[trim warm handoff](../kernel-trim/kho/warm-result.json),
[K1 first-token result](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token),
[request-state continuation](../gpu-serve/kexec.md#actual-request-state-continuation-through-k1),
[matched Linux recovery](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results.md),
[native DPS and timing scope](decisions-review.md#q49-selected-dps-now-runs-natively-with-a-bounded-same-cubin-control);
target source above.
Before submission, replace planned-evaluation wording with actual results and
their qualified scope. Do not fill a missing result with an estimated speedup.

The [publication follow-up](decisions-review.md#publication-follow-up-production-kernels-and-resident-dps)
adds the new resident DPS report to F6/F7's mechanism evidence, without
equating new-request completion with interrupted-request recovery. Under Q54 (the operator's instruction log (private)),
production-kernel reuse is the implementation direction; F4 must carry the
reused code/precision/ABI and matched Linux control. Native import and its
performance remain to be demonstrated.

## Thesis and contribution contract

**Thesis.** For a machine dedicated to models, make model execution objects the
OS's owners rather than implementing those owners above a process boundary.
This is the architectural proposal under Q8 (the operator's instruction log (private))–Q10 (the operator's instruction log (private)), Q24 (the operator's instruction log (private)). Its value must be
shown against strong alternatives; a small kernel image, ring-0 execution or
fused kernels alone does not establish that value.

| Contribution candidate from canonical Section 16 | Mechanism and falsifiable claim | Decisive experiment | Current evidence / rejection condition |
| --- | --- | --- | --- |
| Model-native OS boundary | One ownership/scheduling path for model instances, requests and jobs improves useful work at a fixed serving contract. | Best-tuned engine/backend comparison for the binding performance target, plus Linux/tuned Linux/ModelOS with the same core and compiled kernels; mix inference with real checked LoRA and measure total machine costs. | CPU ownership tests and a native DPS same-cubin submission/completion comparison exist; matched whole-service performance and training do not. If gains vanish with the same backend or stronger tuning, report that negative OS result. |
| GPU bring-up by symbolic record/replay without libcuda | Reconstruct resources with fresh bindings and execute checked model work in the kernel-only image; compare retained-RM L1, reduced-control L2 and prepared-state K boundaries. | Fresh replay across the declared placement/configuration envelope, complete numerics and lifecycle; exercise graph/standard-kernel coverage; for L2, working RM-free output followed by matched linked-image/RM accounting. | L1 persistent, GPU/TCP service and a recorded kernel-node graph pass within separate scopes. L2 replaces three CPU graphics shadows/linkage and selected entry paths, with separate runtime/code/packet accounting; RM/GSP ownership services remain. Selected DPS framework replay now passes with typed constant resources and explicit copy/scheduler compatibility. General graph ABI, RM-free bootstrap and optimized production serving remain unqualified. |
| Model state as an OS object, architectural C2 | Valid model state outlives runtime/kernel execution and can reconstruct useful work with a measured pause. | Actual retained weight/code/layout/KV or job-state manifest, checked continuation and matched cold/reload controls. Separate K1 reconstruction from K2 context adoption. | RAM and bounded K1 weight/cubin-to-first-token reconstruction pass. K2 fails at WPR2 bootstrap before adoption. Bounded GPU KV/cursor continuation now passes; a matched Linux retention/kernel-replacement control now passes with bounded pause evidence. Resident selected-engine new-request continuity now passes with independently checked matched rates and RAM-quarantine cost. Interrupted DPS Request, optimized external-service recovery, multi-request/job recovery and RM lifecycle adoption remain unqualified. |

The first contribution needs both a practically competitive result and causal
attribution. Under Q48 (the operator's instruction log (private)) and the adopted Section 0, use a qualified mature
megakernel framework where available, otherwise a standard fast-kernel Graph
engine. The hand-written decoder supplies functional and size controls. This
is engine-selection policy; the later stock model gate below now passes,
and the later port-compatible DPS native gate now passes. Whole-service
qualification remains missing. The
[admission contract](decisions-review.md#q48-engine-selection-and-evidence-to-admit-a-backend)
requires a reproducible export and actual native model acceptance before the
same-engine service experiment completes F3/F4; native DPS supplies an
intermediate same-cubin submission/completion comparison. Kernel or compiler novelty is not
claimed as a substitute for the OS contribution (Q46 (the operator's instruction log (private))).

The replay contribution must be distinguished from compiling a
custom kernel or replaying a fixed pointer tape. The state contribution must
show semantics after recovery, not merely the continued existence of bytes.
Closest-work comparisons come from the [competitor matrix](../research/competitors.md)
and [prior-work analysis](../research/prior-work-bpf-gpu-server.md); reuse their
baseline and scope limitations. No “first system” claim is justified here.

The later [candidate/source and numerical review](decisions-review.md#branch-specific-source-eligibility-and-a-bounded-numerical-defect)
can fill F10's backend-qualification history: older pinned Mirage exclusions,
a newer branch's frontend eligibility, and an independently checked reduction
defect in a separate Qwen implementation. Keep the earlier failed full-model
tokens alongside the repair hypothesis. F3/F4 still require a correct engine;
frontend success and a CPU selection witness do not admit diagnostic timing
as a competitive result. Effective compiler tuning and checkpoint semantics
must accompany every engine revision and numerical reference (Q43 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))).

The [stock acceptance follow-up](decisions-review.md#stock-model-acceptance-dps-selection-is-now-evidence-backed-within-b1)
adds a concrete F10 transition: failed original/reduction-only variants,
passing DPS FP16 and passing explicitly patched FP32. The lane selects DPS
for native integration; it remains a model-specific B1 candidate. Actual
short-suite/timed-shape arrays and receipt/script/log hashes were checked,
with direct warm rate arithmetic recomputed. These data fill a backend
qualification record, not F3's SLO curve or F4's native OS ablation. Different
precision modes and whole-request versus per-token host delivery also prevent
attributing their rate difference to a scheduler alone. Keep unsupported
B16 and the aborted padded-variant timing visible (Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))).

For F3/F4, the next decisive records are matched Linux/ModelOS whole-service
runs of the accepted native engine variant described below. The full-request
launch still needs a checked cancellation/drain, streaming and retained-state
contract before it can fill the existing TCP or F7 continuation cells. The
old functional model engine's state handoff is not that evidence. This
proposal does not count stock token qualification as another completed paper
contribution or repeat hardware work owned by the integration lane.

The [native DPS follow-up](decisions-review.md#q49-selected-dps-now-runs-natively-with-a-bounded-same-cubin-control)
now fills the selected-framework part of the replay contribution and an
intermediate F4 point. Report repeated token comparisons separately from
distinct reference positions. Compare the same compatible cubin on both
systems, and keep the faster original TMA/CLC Linux path visible. The
submit/completion timers exclude host output copying/validation and client
delivery; the capsule's delivery wording needs correction. An apparent
cross-engine jump or a small unlocked-clock difference cannot establish C1.
For F5, label the persistent request engine separately from host Graph/RM
submission: this pair holds the engine fixed, rather than comparing those
as mutually exclusive execution bodies.

The next workload scenes follow Q50 (the operator's instruction log (private))–[Q53]: prefill-only comparisons, NVFP4
candidates, and low-precision Flash-Next within the requested host/GPU budget.
Keep rare weights on disk and experts in RAM/VRAM for the corrected scene;
do not substitute expert streaming from NVMe or infer capacity from active
parameter count. Model/quantizer identity and measured physical tier use
must precede F3/F9 performance claims. These are unqualified workloads,
not extra executed cells or inherited DPS capabilities.

## Proposed paper structure

| Section | Argument and evidence to present |
| --- | --- |
| Introduction | Concrete dedicated-model workload; current runtime/OS boundary; thesis; contribution candidates and qualified results. Lead with the eventual measured result only after it exists. |
| Motivation and closest work | Residual host/device costs after current tuning; why a different owner boundary could help; request-centric OS, in-process runtimes, GPU-resident execution and loading/recovery precedents. Published numbers retain their source conditions. |
| ModelOS design | Model Image/Instance/Request/Job/Task, scheduling and ownership; trimmed Linux boundary; gateway split; discrete versus unified memory; single-trusted-tenant scope. |
| GPU execution and replay | Recording boundary, symbolic resources, supported operation envelope, mature backend, launch alternatives, completion/drain and resource reconstruction. Distinguish L1, L2 and K artifacts. |
| Model lifetime and implementation | Retained-data ABI, compatibility/epochs, checkpoint semantics, K1 versus K2; source pins, retained subsystems and actual Rust/C implementation boundary. |
| Evaluation | Questions and matrix below, with failed/unsupported results and uncertainty. No performance result from a protocol stub. |
| Limitations and discussion | Unsupported features/platforms, native GB10 port, shared-host effects, device failure, deferred C3 and negative results. |
| Artifact and conclusion | Reproduction map and audit closure; state only contributions whose decisive experiments passed. |

## Evaluation and matrix mapping

### Source and publication status

The committed [test plan](../test-plan.md#performance-protocol-exact-matrix-not-run)
and [protocol JSON](../../results/archive/docs/test-results/2026-11-01-performance.json) define the broad
acceptance matrix. They explicitly say **NOT RUN**. The
[earlier CPU summary](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md)
retains its passing verdict. The [late full CPU report](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-summary.md)
passes unit/kernel but fails the serving source/pin consistency gate before
building an ELF or guest. Current serving static/runtime were not reached;
the CPU lane accessed no GPU. Preserve that failure beside the accepted,
separately pinned native DPS image; the release's clean-checkout serving gate
needs owner repair and rerun.

The perf lane now publishes its [baseline report](../perf/baselines.md),
[measured matrix](../perf/results/matrix.md), [breakdown](../perf/breakdown.md),
[graph controls](../perf/graph-controls.md) and [reproduction guide](../perf/reproduce.md).
These committed inputs supersede the earlier untracked-harness fingerprints.
The Linux sweeps and diagnostic profiles do not execute the broad matched OS
acceptance matrix. Preserve failed numerics/startup rows, tuning and transport/
goodput boundary limitations; their existence is not a ModelOS performance win.

### Two complementary matrices

All values below are **protocol choices**, not observed performance. Perf
values come from the published baseline/reproduction protocols above; acceptance values come
from the linked test-plan performance table and metric definitions.

| Layer | Existing axes and boundaries | Paper use / gap to close |
| --- | --- | --- |
| Perf exploratory serving sweep | RTX 5090/Qwen3-0.6B; vLLM, SGLang, TRT-LLM; prompt/output lengths `(32,32)`, `(128,128)`, `(512,128)`; synchronized batches `1,4,16,64`; three repeats. | Establish supported configurations, tuning and candidate bottlenecks. Closed-loop batches are not the offered-load/SLO experiment. Require owner-published correctness and run status. |
| Perf exploratory offered loads | Equally spaced arrivals at `8,32,128` requests/s with the harness's request/timestamp records. | Diagnostic fixed loads; not substitutes for calibrated fractions of strongest-baseline capacity. Preserve client dispatch delay and authoritative token counts. |
| Perf specialized backend/control | Linux specialized SM120 Qwen kernel and eager control; same prompt/output shapes, but the specialized adapter is batch-one, non-HTTP greedy ID delivery, and declares no continuous batching/LoRA. | Qualify numerics and separate code/backend potential from HTTP service performance. This research kernel is not automatically the selected mature backend. |
| Committed acceptance platform/workload matrix | RTX 5090 with Qwen3-0.6B, Llama-3.2-1B, Qwen3-8B; GB10 with Qwen3-30B-A3B; same-core Linux, tuned Linux and ModelOS, strong engines and a mature megakernel; fixed prompts and pinned BurstGPT; inference alone/with LoRA. | Decides the qualified workload envelope. Native GB10, larger models, LoRA and same-core implementations are prerequisites, not completed rows. |
| Committed acceptance sampling | Offered load at `25%,50%,75%,90%` of tuned-Linux isolated capacity; five independent paired repetitions; `1000` warmup then `10000` offered arrivals; seed `0`; plan reports **2240 logical cells**. | These are planned cells, not executed experiments. Retain every unsupported/not-run cell and failed/rejected request; do not derive a completed coverage count from this table. |
| Committed launch ablation | The test plan separately crosses persistent/host-graph/device-graph/hybrid with the same-core systems and workload axes: **3840 logical launch cells, all not run**. | Do not add these to the primary matrix as executed runs. Shared cells require identical frozen manifests. Ordinary standard-operation fixtures now pass at their declared scope; these do not execute the service-level launch matrix or qualify the actual optimized model. |

The perf draft applies TTFT **1 s** and maximum token gap **0.05 s** in
`request`; the committed plan's initial warm Qwen3-0.6B profile uses TTFT
**1 s**, ITL **50 ms**, with prompt/output up to **128/128** tokens. These are
documented SLO choices, not measured latency. The exploratory **512-token**
prompt row lies outside that initial envelope: freeze an appropriate profile
before comparing its goodput. Other test-plan profiles use their stated
calibration rule. This outline invents no additional threshold.

The perf source currently uses token-based goodput fields, while the committed
test plan defines request SLO-goodput as successful requests per arrival-window
second. Normalize the binding metric before headline evaluation. Output tokens,
request goodput, cancelled prefixes and completed training updates must remain
separate. Synthetic fixed lengths can aid attribution; variable-length traces
are required to test scheduling/generalization and avoid a fixed-workload win.

### Whole-path attribution and offload extension

The [new canonical performance account](../history/design-2026-11-01.md#where-a-win-can-come-from-and-what-counts-as-an-os-win-quote-46)
and Q46 (the operator's instruction log (private))–Q47 (the operator's instruction log (private)) add the following proposed evaluation extension, read at
[`bc60a93`](https://github.com/yunwei37/modelos/tree/bc60a93622b7d09e68d9bcf5d64d4315418386f7). The existing perf sweep and test-plan cell counts
above retain their original definitions. The current test plan now separately
publishes this extension: **7280 additional primary logical cells and 12480
extension launch cells, all not_run**, with unfrozen model/input/placement
manifests explicitly blocked. These are declared protocol counts, not executed
runs. Source: [required-scene extension](../test-plan.md#performance-protocol-exact-matrix-not-run),
read at the current D1/D2 snapshot above; its primary count is
`(4*3+1)*7*2*2*4*5`, and its launch count is `(4*3+1)*3*4*2*2*4*5`.
They do not retroactively turn baseline sweeps or fixture checks into acceptance.

| Scene / question | Required matched controls and records | Claim decision / figure use |
| --- | --- | --- |
| Prefill-heavy and request-path cost | Operator example 64 input / 1 output plus declared short/mixed request profiles; fixed tokenizer and protocol boundary, offered arrivals, queue/admission/reject accounting, TTFT, completed requests, input/output tokens and total CPU. Preserve decode-heavy controls. | F2/F3: decide whether gains survive realistic request/transport costs. A single output has no within-request ITL sample; output-token rate alone is an incomplete capacity account. |
| Which layer changes the critical path? | Per-request dependency events for arithmetic, copies/placement, launch/submission, scheduling, protocol/TCP and allocation/fault work. Record clock identities, transfer bytes/directions, active resource owners, CPU/device unions, overlap and uninstrumented external latency. | F2/F4: show where time changes without double-counting overlapping spans. Do not subtract CPU and GPU clocks without calibration or turn source exclusion into measured overhead removal. |
| Kernel gain versus OS gain | Strongest qualified service and same-core/kernel Linux/ModelOS; carry the winning kernels to tuned Linux, then compare identical placement/scheduling policy where possible. Keep dtype, quality, capacity and offered work matched. | F4: a kernel swap or portable policy that reproduces the gain on Linux limits the OS-specific claim. Best-system performance and OS attribution are separate results under the unchanged >=1.3x target. |
| CPU-offload ownership/placement | First qualify model/dtype/context/batch and host/device capacity. Record resident/moved weights and KV, staging/reservations, bytes per request/step and transfer direction, queue depth, completions, CPU work and measured copy/compute overlap. Compare competent pinned/asynchronous/prefetched Linux offload with equal memory and semantics; include CPU execution where useful. | F4/F9: show whether ModelOS changes ownership/placement cost or merely uses a different algorithm/budget. Failed feasibility is recorded; no particular model is presumed to fit or saturate PCIe. |

Freeze the primary scene, quality/SLO and acceptance estimator before outcome
selection. Do not replace a losing decode result with only a favorable new
scene; report the qualified envelope and negative controls. New offload-capable
comparison systems must be admitted by actual support/numerics and tuning,
not omitted because the current small-model engine sweep lacks that mode.

In the offload timeline, identify source-ready, submission, device-visible,
consumer execution, last use and reuse. Count physical allocations by owner
and tier, including host staging, page-cache mappings where present and
firmware/code/KV reserves. Report loading separately from warm service; CPU
BAR copy is not a DMA-bandwidth observation, and GB10 shared physical memory
does not establish a zero-copy speedup. These operator fixtures do not establish a full
asynchronous copy engine, offloaded model serving or migration of live KV.

This extension makes the first contribution falsifiable where copies, arrivals
and ownership might matter; it does not promise that they dominate or that an
OS change wins. The test lane owns executable protocol updates and counts.
This lane maintains the proposed contract and figure-data requirements;
the test lane's separately published extension remains unexecuted.

### New F2/F4 evidence and the next admission boundary

At [snapshot 4113465](https://github.com/yunwei37/modelos/tree/41134650a2fcb727507a2d50a2547203ebf457ff),
the [same-cubin review](decisions-review.md#same-cubin-control-body-diagnosis-not-service-level-os-attribution)
admits the stock token/step log and guest receipt against the earlier native
manifest. The result fills a device-body diagnostic in F4: the expensive
compiled work is reproduced under stock CUDA. F2 can separately show the
native request's token-by-token prefill and decode wait. This is bounded
counterevidence to a host-launch-only explanation of this decoder's deficit,
not a confidence interval, an additive six-layer breakdown, a new ModelOS
speedup or a completed same-core serving experiment (Q46 (the operator's instruction log (private))).

The [new prefill and whole-path review](decisions-review.md#q46q50-prefill-progress-and-a-bounded-whole-path-ceiling)
now admits a real HTTP/SSE service gate on the handwritten fast backend,
including per-repeat arrays and launch/copy counters. F2 should show prefill
phase ablations and GPU-body versus whole-host intervals, keeping overlapping
CPU/GPU fields separate. A stacked exclusive six-layer chart would misstate
the data. Add the conditional unchanged-body ceiling to explain why removing
outside-body time alone cannot produce a 1.3x trace-local speedup. Show every repeat,
including the slower rate/tail, and label nearest-rank tails from the small
closed-loop sample as descriptive observations, not capacity certification.

For Q50 (the operator's instruction log (private)), 64/1 output-token throughput is also requests/s; it is not input
prefill tokens/s or attention-only throughput. Prefill includes the first
generated token and last-prompt head. Report phase duration and admitted
input work with that definition; one output has no within-request ITL sample.
F3 still needs offered-load goodput curves against the strongest qualified
service, and F4 still needs same-core/backend/transport causal attribution.
The ModelOS route includes an external gateway and QEMU user networking;
older Linux baselines use guest loopback. No estimated subtraction closes it.

The [DPS optimization-target review](decisions-review.md#dps-optimization-target-is-separate-from-d5-acceptance)
keeps the new unchanged stock reference and local target separate from D5.
Original and native-compatible DPS rates remain no-network GPU-request
measurements. Neither supplies the handwritten service's rate, lifecycle or
checkpoint evidence. Figure F10 should show the instrumented GPU candidate's
parent-plus-patch provenance separately from a clean public-pin rerun; the
[CPU source-gate failure](decisions-review.md#cpu-source-gate-follow-up-the-new-serving-pin-also-fails)
is historical; the [later full run](decisions-review.md#late-cpu-closure-clean-synchronized-source-and-full-acceptance)
passes after source synchronization. These additions fill
bounded F2 diagnostics and artifact status, not C1 or a new OS speedup
(Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))–Q50 (the operator's instruction log (private))).

### DPS scheduling data for F2, F4 and F10

The [independent scheduling review](decisions-review.md#q49-scheduling-follow-up-qualified-stock-gain-native-pair-and-source-closure-pending)
now admits the stock optimization ledger. F2 can plot the correctness-qualified
configuration sweep, marking numerical/resource failures and profiling builds
as ineligible rather than zero speed. Keep per-request samples visible; a
search across configurations is not a set of independent winner repetitions.
The phase panel uses the separate profiling builds, with first-output and
continuation intervals and a mixed host-minus-GPU residual. It cannot label
that residual pure OS time or equate first output with service TTFT.

The [later optimized-gate review](decisions-review.md#q49-optimized-gate-stock-gain-native-body-parity-and-service-input-rejection)
closes the optimized native-pair gap for the original workload. F4 should show
stock TMA backend improvement, identical-adapted-cubin OS parity and missing
whole-service comparison as separate panels. Selected new runner/source
hashes match their manifest; historical source gaps remain versioned and no
clean regeneration is newly claimed. Do not multiply this result by the
different atomic resident queue's copy/barrier contrast. D5 remains unpassed.

F2's phase panel needs all three parent configurations: CLC, static, and
static plus parallel prefill. The new V medians are **41.604128 ms** through
first output and **130.339360 ms** for continuation. Relative to static,
these are a calculated **55.250% reduction / 3.701% increase**; relative to
CLC they are **61.742% / 7.604% reductions** (percentages rounded to three
decimals). Do not mix parent denominators or call device first-output time
streaming TTFT. Raw phase URLs and actual-request interval checks are in the
review; separate profile builds are excluded from winning-rate selection.

F10 must also show actual-input rejection: the immutable stock static and
parallel-prefill extensions each pass **51/53** complete cases, with the same
two witnesses (V). The native cubin's **1792/1792** narrow acceptance does
not fill its broader-input gate. F3 has no eligible full-corpus mature-backend
service rate from these records. The decisive next evidence is a qualified
actual-input engine with native streaming/lifecycle semantics and matched
same-policy/protocol service controls; retain negative results and the
strongest eligible engine rather than changing corpus or quality after
seeing outcomes (Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

### Actual-input alternative: evidence for F10 before F3/F4

The [explicit FP32 AlpinDale review](decisions-review.md#q48q49-alternative-fp32-alpindale-passes-the-actual-input-gate)
adds **53/53** distinct inputs and **2,640/2,640** exact output IDs (V) to
F10's versioned backend-qualification panel. Show it beside the rejected DPS
variants with precision, source/extension identity and tested input envelope;
keep original BF16 failures visible. The new gate has `eligible_rate: null`.
Its older producer timing does not fill F3's SLO curve or F4's OS ablation.

D1 permits exporting the observed body/head execution set; source-level host
coordination is not a whole-request persistent or native-Graph measurement.
F4 remains empty for this engine until the same arithmetic, typed state and
request protocol run on both OSes. Report FP32 KV's changed payload budget
separately from measured VRAM occupancy; do not use a precision/launch change
as an OS effect. Native lifecycle/streaming acceptance and strongest-service
measurements can change the selected engine, through the coordinator's recorded
process (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q55 (the operator's instruction log (private))).

### Production-kernel reuse: evidence for F4 and F10

The [executed-capture and native-reuse review](decisions-review.md#q54-executed-capture-and-native-reuse-copy-passes-attention-abi-stays-open)
now supplies reproducible loaded-module and replayed-template identity to
F10, with each binding method and remaining graph/ABI fields explicit. Its
V counts of **51** loaded modules and **153** replayed graph kernel classes
are extraction coverage, not dynamic execution frequency, memory footprint
or performance. The unchanged copy fixture passes native runtime checks;
attention fails against a successful stock control. Show those separate
verdicts before composed model/export-fidelity, independent quality and
whole-service acceptance. No native copied-kernel Qwen throughput point is
available for F3/F4.

F1/F10 should expose loaded ELF/text versus compiler-cache identity, parameter
and buffer ownership, graph updates/dependencies, constants/relocations and
local/stack/TLS backing. The review independently regenerates the capture
inventory and hashes retained modules plus stock instruction readback;
native output words remain owner runtime assertions, not retained tensors
reparsed by this review. Copy elapsed windows include output verification;
plotting them as a serving-rate or exclusive GPU-body result would be wrong.
The stock-success/native-failure attention pair is a decisive ABI boundary,
not an OS-performance loss or proof that arithmetic must be rewritten.

F10 needs the pinned source/license ledger, executed module hashes bound to
functions and graphs, explicit missing capture fields, reconstructed argument/
workspace ownership and reference-output checks. F4 then needs the same
qualified exported work on Linux and ModelOS with matched precision, resources
and client boundaries. Keep instrumentation-heavy capture separate from clean
performance runs. An `all_equal: false` capture cannot become a numerical pass
because the job completed. Numerical tolerance changes require their own
model-quality evidence; this outline supplies none. No new source count or
capture speed is a substitute for D5's primary-metric advantage (Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)),
Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

### Production BF16 baseline: observed speed and unresolved quality

The [independent BF16 review](decisions-review.md#q54-bf16-baseline-follow-up-numerical-contract-before-native-attribution)
now supplies stock production output rates for decode-heavy and short-output
shapes. F3 may show these as closed-loop observations with numerical
eligibility explicitly unresolved; they are not a native point or a
sustainable offered-load curve. Keep all repeats and the noisy short-output
range. The frozen client uses submission TTFT and exact streamed intervals;
request P99 remains a small-sample maximum. Do not mix this client contract
with older arrival-to-first-output labels or invent an open-loop denominator.

F10 should place strict-reference failure beside the completed measurement:
matching prefixes, equal token positions and full matching streams are
different counts. Long golden matches are a separate subset from random
timed traffic. F4 requires native/stock fidelity with the same exported work,
then a fair model-quality contract and matched client boundaries; stock BF16
divergence alone cannot be attributed to the native loader. Keep the strongest
production baseline visible while the coordinator resolves quality eligibility; do not
replace it silently with a slower contender. Capture-tool source improvements
advance provenance only until actual graph/module/ABI coverage is published.
These distinctions preserve Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q50 (the operator's instruction log (private)) and Q54 (the operator's instruction log (private)) without changing
numerical tolerances or D5's target.

### Broader-input rejection and the public service tail gap

The [new admission review](decisions-review.md#q49q54-broader-inputs-a-pinned-dps-rejection-and-a-separate-public-service-pass)
adds a DPS counterexample to F10: exact cubin/input/first-difference identity,
passed cases before the stop, planned-but-unrun cases and unsupported context.
Preserve older accepted suites and keep static/TMA variants separate. F3/F4
must not assign a service rate to the rejected port or borrow the handwritten
service's correctness/lifecycle evidence for it. A qualified shape and several
repeated prompt streams do not qualify all inputs of that shape.

F10 can also mark the separate handwritten image's clean-public-pin owner
acceptance, with the later missing full ELF recorded explicitly. F3 should
show its output throughput beside SLO goodput and per-request misses. The
B4 discrepancy arises even with a low pooled ITL P99: acceptance checks each
request's maximum gap. F2/F4 may use a future matched same-cubin scheduling
comparison to test that policy explanation. The compiled policy candidate is
not an accepted result at this snapshot. Maintain closed-loop and client-path
boundaries and keep strongest-service curves/mature-backend qualification
pending (Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

### F2–F4 update: service tails pass; body parity is not an OS win

The [public TCP and exact-input review](decisions-review.md#public-tcp-follow-up-accepted-tails-and-exact-input-body-control)
supersedes the preceding candidate-only status for the later public image.
F3 should plot all repeated output/SLO-goodput pairs, with the old failing
image and later all-request-passing image labeled separately. The new B4
values are **331.905 / 333.282 / 328.398 tokens/s** (V, three decimals),
with no SLO rejection in those samples. Use **192** actual HTTP requests and
**three** closed-loop repeats per shape/concurrency cell as the sample unit;
these are not independent boots, open-loop capacity or a production SLO.
The linked review gives frozen primary URLs, individual maxima and exact
metric boundaries. Both the phase policy and session lifetime changed, so
F4 cannot assign their separate causal effects from this before/after alone.

F2 can show the first B1 cycle's **659.442 ms** mean GPU work inside
**664.553 ms** whole-cycle time per completed request (V, three decimals),
with overlapping CPU spans drawn as timelines rather than an additive stack.
Startup sessions and cold weight staging have separate panels. F4's new
body-only control uses all **53** actual input sequences and **7,920** exact
output comparisons (V); plot prefill and decode brackets by shape, never a
Linux service-goodput point. F10 binds both accepted artifacts to their own
pins/hashes and numerical/lifecycle scope. Strongest-service curves and
same-core, same-policy, same-protocol Linux/ModelOS service data remain
required for C1 and the binding performance gate (Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

### Evaluation questions and decisive records

| Question | Perf lane matrix / data | Test-plan mapping and conclusion rule |
| --- | --- | --- |
| Is ModelOS practically faster? | Owner-published tuned vLLM/SGLang/TRT-LLM and qualified mature-backend rows, followed by the same workload under ModelOS. | `performance`: strongest-baseline serving-goodput or training-step-time ratio must meet the binding **1.3x target**. Report all paired runs and uncertainty; do not choose only successful cells after the fact. |
| What is the OS contribution? | Matched core, cubins/math, capacity/admission and protocol across Linux, tuned Linux and ModelOS. | `performance`, plus CPU `unit/kernel/integration` correctness prerequisites. Backend-only gains do not establish the OS claim; a winning Linux control is a valid negative result. |
| Which execution mechanism wins, and why? | Q45 (the operator's instruction log (private)) persistent, CUDA Graph, device-side graph and persistent+graph, with standard-operation coverage and separate uninstrumented timing/activity traces. | Extend the owner-qualified GPU execution/performance records; no existing GPU wrapper automatically passes graph support. Compare launch gaps, busy intervals, memory traffic, CPU work, synchronization and retained resources. |
| Does replay reconstruct resources correctly? | L1 resource/placement matrix; future graph-operation and failure/release coverage; L2 standalone replayer with matched full-RM control. | `gpu-l1` exact reference arrays and lifecycle; `gpu-l2` real RM-free output. Report linked text/data/bss/full image and firmware separately; capture volume is not RM removal. |
| Does retained model state resume useful work? | Real object manifest, reconstructed resources and first checked output; native GB10 memory/capacity where qualified. | `gpu-k1` measured kexec-to-checked-token interval with retained-state integrity; compare cold/reload. K2 adoption remains independent. RAM-only KHO cannot pass it. |
| Do mixed work and accounting remain correct? | LoRA loss/gradient/update and checkpoint reference, then inference+training at the frozen serving SLO. | Training-owner acceptance and `performance`; current domain cancel/balance regressions are CPU prerequisites. LoRA adapter serving is not optimizer training; unsupported training cells stay explicit. |
| Can another contributor reproduce the artifact? | Public pins, manifests, documented command set, trace compiler and replay tools. | Clean source reconstruction, full common static audit and actual guest/runtime checks, followed by independent reproduction. Use Q43 (the operator's instruction log (private))'s audit loop to fix or record deviations. |

Metric definitions and the planned uncertainty procedure remain those in the
test plan: external monotonic TTFT/ITL, offered-work accounting, paired results,
and **95% bootstrap intervals with 10000 resamples** (protocol, not an interval
already measured). Report total host/gateway CPU, device/physical-memory use
and power state. Board-only energy, where that is all the meter provides,
cannot be labeled whole-machine tokens/J. CPU/CUDA/device spans overlap: do
not sum them as disjoint time; use activity unions and critical-path evidence.
Separate instrumented trace runs from uninstrumented latency/throughput runs.

The [published audit](../audit/README.md) identifies current draft-harness
issues A07–A09: TTFT arrival/submission conflation, open-loop arrival-window
versus drain denominators, and incomplete clipping of overlapping intervals.
Owner fixes and qualified reruns must precede use of those metrics as paper
evidence. This outline records the defects; it does not change perf code or
reinterpret existing results as corrected.

## Figures and the data needed to draw them

Figure labels below are outline identifiers, not counts of completed artifacts.
No missing measurement should be replaced with a synthetic bar or curve.

| Figure | Intended message | Data and status |
| --- | --- | --- |
| F1: ownership and execution boundary | What moves from process/runtime policy into ModelOS; gateway, builder, model objects and device ownership. | Design and actual call-path/config/source inventory. Draw the proposed architecture with implemented versus pending paths marked; mark the implemented recorded kernel-node graph subset separately from unqualified graph operations and the future Rust core. |
| F2: optimized baseline token critical path | Where small-model time remains after normal tuning. | Perf-owner uninstrumented token times plus separately captured CPU/CUDA/device intervals, launch gaps, memory transfers and transaction counters. The published breakdown supplies a profile-local diagnostic; full service correlation and same-core attribution remain missing. |
| F3: strongest-baseline goodput/latency curves | Whether the binding performance target holds under offered load. | Per-request timestamps/token counts, errors/rejects, frozen SLO, tuning and repetition manifests for all eligible systems; **1.3x reference line is a target**, not a measured bar. |
| F4: same-backend ablation | Separate model-kernel gains from OS effects. | Custom-decoder body controls and the newer DPS same-cubin submission/completion pair provide bounded diagnostics. Plot samples with variant/run/clock identity, and label post-completion readback and network delivery as excluded. Qualified whole-service same-core implementations, repeated goodput/latency, total CPU and energy remain missing. |
| F5: launch-mechanism comparison | Whether persistent, graph, device-graph or hybrid execution is better for each shape/load. | Correctness-qualified matched execution variants; activity intervals, kernel occupancy/resource use, host work and goodput. L1 has functional persistent/TCP and recorded graph points plus a 120-sample fixed-position native launch comparison. The later multi-CTA single-pass comparison favors finite Graph for that decoder, while service-level selection stays open; graph-aware persistent is a software interpreter. Native device-side CUDA Graph and true persistent+graph remain unqualified. |
| F6: replay reconstruction and RM boundary | Supported symbolic bindings and the actual cost/reduction of each replay boundary. | L1 persistent/TCP/graph manifests and ordinary-CUDA operator/concurrent-queue fixtures, with the failed captured chain retained; L2 graphics-shadow/catalog/linkage and separate doorbell/FECS variants, with runtime-object and attributed-text/section accounting, firmware separate. Plot stock packet stability on its own denominator. Independent RM-free bootstrap remains unqualified; object reduction is not static-code reduction. |
| F7: retained model-object recovery timeline | K1 reconstruction versus matched cold reload; K2 failure stage or adoption if later demonstrated. | Use the corrected PAT experiment to show original/fixed cold and K1 copy/target-boot/startup intervals with all samples, explicitly distinguishing host timing origins. Add actual request-state restore versus serial replay with complete pause, per-sample ranges, corruption rejection and missed target. Matched functional-backend Linux retention/reconstruction now passes, including a stronger block-root profile at the earlier checkpoint; show all samples and the separate unpack interval. Optimized-backend/tuned Linux resume, gateway delivery and multi-request/job continuation remain missing. Add the [independently checked resident DPS panel](#f7-admission-three-different-recovery-properties): new-request completion, polling resolution, matched TMA/emulated paths and RAM quarantine. Show fresh-RM K2's measured bootstrap negative separately; no inferred interrupted-DPS recovery. |
| F8: mixed inference/training tradeoff | Useful training progress at the same inference contract. | Checked optimizer updates, inference goodput/tails, admission and machine costs across the shared load. No completed LoRA evidence at this snapshot. |
| F9: platform memory and KV capacity | Discrete and unified memory have different physical accounting. | Unique physical model/KV/scratch/staging/reserved bytes, access-path measurements and maximum correct admitted work on RTX 5090 and native GB10. No inferred duplicate-weight or extra-KV percentage. |
| F10: artifact/audit evidence map | What is reproducible and which design deviations remain. | Source/config/image/firmware hashes, independent command results, static audits and owner fixes. Historical CPU source/static failures remain; the [later synchronized-source full CPU run](decisions-review.md#late-cpu-closure-clean-synchronized-source-and-full-acceptance) passes its own static/functionality gates. Keep its pins separate from native DPS and public GPU service acceptance. Add DPS stock/native passing arrays, distinct original/compatible variants, constant-bank/FP16 image and source-patch identities, paired timer boundaries and unsupported B16; service/state qualification stays pending. |

L1's **320/320 tokens and 441 steps** and the RAM **2097152-byte** result can
already fill bounded correctness/mechanism annotations using the abstract's
linked sources. They cannot fill performance curves or a full model-recovery
comparison. CPU functional token rates belong in artifact diagnostics with their
timing boundary, not as a competitive GPU baseline.

The [D1 operation-coverage review](decisions-review.md#standard-cuda-operations-fixture-coverage-model-integration-pending)
can fill F6's functional coverage entries for tensor cores, tiled online
attention and concurrent queues. Paged-fixture output consistency and source
table use are recorded, while [A18](decisions-review.md#page-selection-oracle-narrow-the-admitted-claim)
leaves independent page-selection qualification pending. Keep library/model
integration, service throughput, the failed initial captured chain and native
device-graph loading as separate evidence rows. No fixture supplies F3/F4's
missing strongest-baseline or same-core service result.

The [launch/recovery admission review](decisions-review.md#launch-and-recovery-evidence-admission)
supplies bounded data for F5/F7: recorded graph correctness, the fixed-position
launch comparison and the repaired PAT control, not a service-level launch
winner or C2 speedup. In the
[cache experiment](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results.md),
MTRR/PAT-enabled cold/K1 target-boot first-token medians are **29.654/29.720 s**;
CSV-derived weights-ready-to-token medians are **25.704880/25.704450 s**
(cold/K1, rounded to six decimal places; log arithmetic, not clock accuracy).
The owner's narrative rounds both to 25.705 s, which does not reproduce the
K1 median at that precision.
Full QEMU-spawn to token is **32.982/39.741 s**, including Linux preparation
for K1. There are three repetitions per condition, on a shared host with no
frequency lock; this is not a population tail or equivalence estimate.
That historical cache-control prototype reruns prefill and retains no KV/cursor;
the separate request-state experiment now demonstrates bounded continuation. Keep different host
timing origins visible and do not form a startup-speedup ratio from them.
K2 remains a bootstrap negative on its earlier image.

The [current L2 boundary review](decisions-review.md#current-l2-boundary-replacement-code-size-and-packet-stability)
updates F6 to actual CPU graphics-shadow/linkage and selected resource-entry
replacement, with retained GSP/bootstrap/mapping/transport ownership. Named
RM text, total sections/firmware, CPU/GSP object censuses and stock control-byte
stability have separate denominators and snapshots. Do not render stable bytes
as a fraction of RM replaced or combine independently tested variants into one
accepted image. None of these accounting results supplies the C1 speedup.

The [current D1/D2 admission review](decisions-review.md#current-d1d2-evidence-launch-choice-and-request-continuation)
supplies updated F5/F7 data with exact source links: a local finite-Graph
selection on the custom multi-CTA decoder, and real GPU KV/cursor restore with
checked successor outputs. F5 must show its large normal-engine gap and
unmatched boundaries, not call it an OS win. F7 must distinguish complete pause
from preparation and gateway delivery, preserve the serial control's limited
role, and show that every restore sample misses the proposed target. Neither
figure can substitute these results for F3/F4's strongest-baseline/same-core
service comparison.

The [matched recovery review](decisions-review.md#d2-follow-up-linux-also-retains-request-state-across-kernel-replacement)
supplies a new F7 panel: complete host-clock pauses for Linux RAM-root, Linux
block-root and ModelOS, grouped by saved cursor, with every sample and range.
Show the missing block-root/later-cursor cell explicitly. The boot-relative
unpack observations belong in a separate diagnostic panel, not an additive
component subtracted from host pause. Root-profile proof and exact source/
image identities accompany the figure; the proposal retains full-log hashes
and read-only mount evidence omitted by the original public excerpts.
Use the control to state that Linux also reconstructs retained state. An
observed pause ratio cannot populate F3's SLO-goodput curve or F4's steady-state
OS effect; a ratio above the design's numeric target on a different metric
does not pass that target. The functional backend and additional boot/frontend
tuning remain explicit limits (Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))).

### F7/F8 update: client-visible retained-Request recovery

The [external TCP recovery review](decisions-review.md#c2-external-tcp-follow-up-retained-requests-duplicate-suppression-and-a-linux-control)
adds a distinct F7 panel with client HANDOFF to first **new** token and to all
remaining Requests complete, with all raw samples. V profile medians are
**0.475357 / 1.355082 s** for first-new-token pause and **2.560228 /
2.859812 s** for full remaining completion, ModelOS / same-core full Linux
(six decimals). The calculated full-completion ratio is **1.117015x**;
first-token pause is not D5's serving metric. V command-wall medians are
**7.377211 / 4.639583 ms** in the same order. No device timer isolates their
cause, and console/boot/network tuning is unmatched. Keep this negative
steady-command observation alongside the shorter ModelOS handoff pause.

F7's boundary diagram should include source publication, boot/reclaim,
NIC/TCP recreation, HELLO/retry, stale-generation rejection, cached duplicate
and first new GPU output. Preparation/preload, prefix generation and text
HTTP/TLS/tokenization lie outside this profile. Put console-polled markers
in a separate diagnostic layer; do not add independent component medians.
The Linux control uses the same retained-request core and modified KHO/DMA
path, not an ordinary strongest-engine reload. Avoiding kernel replacement
for application-only upgrades is a separate availability alternative.

F8 can show the two deliberate unacknowledged-token replays and stale-generation
rejection as bounded connection-fault correctness. V counts are **448** logical
outputs, **450** received frames and **256** fresh GPU commands per guest;
all primary URLs and independently reconstructed sequence/event checks are
in the review. This is cooperative token-boundary recovery with one trusted,
volatile external client, not arbitrary crash durability, cancellation or
multi-client exactly-once. F10 binds the fixed source/cubin/images and
preserved slow-HELLO/original-checker records. F3/F4 and full C2 resource
lifecycle remain unqualified by this result (Q35 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

### F7 admission: three different recovery properties

The [independent resident DPS review](decisions-review.md#independently-checked-resident-dps-continuity-cost-and-admission-limits)
supplies a selected-engine panel for F6/F7 and a matched warm diagnostic for
F4. Keep separate panels for K1 restored KV/cursor, resident DPS serving a new
whole request, and the earlier fresh-RM WPR2 failure. Draw source preparation,
image preload, quiescence/publication/probes, kexec and first complete request
with included/excluded boundaries. Report every guest, marker polling resolution,
and retained versus allocatable memory. Do not connect these endpoints into
one recovery speedup bar or label a complete new request as resumed-token TTFT.

F4 should show the same-cubin TMA OS near-parity result alongside the
copy/barrier contrast that also occurs on Linux. This is counterevidence to
an OS-throughput interpretation of the compatibility-path gain. F7 should
label the descriptor's implemented queue checks separately from the proposed
image/request/epoch ABI and keep conservative quarantine visible. Figure F10
needs tested receiver/cubin/config provenance; a later public merge is not a
separately run image. GPU resource release, repeated upgrade and interrupted selected-
engine Request recovery require their own records (Q35 (the operator's instruction log (private)), Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

### F7/F9 capacity evidence: reclaim versus retention controls

The [independently checked buddy-reuse result](decisions-review.md#c2-capacity-follow-up-source-free-ram-reuse-with-a-surviving-gpu-instance)
adds a supporting C2 capacity panel. F9 should show returned host RAM,
remaining non-scratch reservations, scratch and the actually filled/held arena
for each positive and negative-control guest. Keep free-page reuse separate
from GPU-owned allocation release and actual KV/model admission capacity.
The corrupt snapshot and policy-off controls demonstrate rejected release and
arena denial, not incorrect model output.

F7 should bracket snapshot/reclaim/arena fill and later scan/free separately,
with the first complete new-request endpoint and polling resolution explicit.
A control that cannot fill the arena does different work, so its shorter pause
is not a recovery-speedup baseline. F4 retains the matched resident-engine
throughput near parity; this capacity result supplies no strongest-service
performance point. F10 needs the exact tested source/receiver/config/snapshot
identities, rather than a later untested integrated tree. Full GPU lifecycle,
repeated upgrades and external-service recovery remain open (Q35 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)),
Q46 (the operator's instruction log (private))).

## Threats to validity and rejection criteria

- **Oracle sensitivity:** a reference comparison must distinguish the claimed
  mechanism from the specified wrong behavior. A18's full-set attention fixture
  is invariant to joint K/V permutation, so both existing page permutations
  can agree with a host-model table bypass. This is a qualification gap, not
  an observed native GPU miscompute. Retain independent logical-state outputs
  and a semantically discriminating rejected wrong-mapping control before
  claiming page-selection qualification. The [review](decisions-review.md#page-selection-oracle-narrow-the-admitted-claim)
  supplies exact source, counterexample and closure boundaries.

- **Attribution:** a different backend, dtype/math, sampling path, transport,
  batch/capacity or algorithm can dominate the result. Keep both strongest-system
  and same-core comparisons; do not turn a backend gain into an OS gain.
- **Baseline selection:** failed builds, unsupported architectures and missing
  tuning are limitations to report, not grounds to call the remaining weak
  engine the strongest available system. Freeze eligibility and the primary
  metric/profile before looking at outcomes.
- **Measurement boundary:** local token IDs, HTTP streaming chunks, GPU-only
  decode and gateway TTFT are different metrics. Verify token-event cardinality,
  include offered queueing/failure accounting and do not invent per-token ITL
  from multi-token chunks. Keep prefill, load/boot and decode boundaries explicit.
- **Protocol drift:** the exploratory perf sweep and broad test-plan matrix
  differ in lengths, arrivals, repetition and goodput units. Owner-published
  manifests must reconcile them before a headline ratio is evaluated.
- **Interference and instrumentation:** shared-host scheduling, thermals,
  power limits, profiling overhead and coarse utilization/board-energy sampling
  can bias results. Retain the recorded state and repeated uninstrumented
  comparisons; report missing counters rather than estimating them as facts.
- **Backend selection and numerical changes:** a library's target support,
  successful compilation and operator fixtures do not qualify its whole-model
  export. Record engine/source/layout identities and precision-appropriate
  correctness/quality on both systems. A new math/packing choice on only one
  side cannot establish an OS effect; training and native GB10 remain separate
  qualifications (Q48 (the operator's instruction log (private))).
- **Generality:** L1 persistent/TCP and recorded kernel-node graph acceptances
  are bounded desktop-GPU artifacts; changed guest placement is not cross-
  architecture qualification. Larger models, long context, efficient multi-SM
  kernels, training and native GB10 need their own data.
- **Recovery semantics:** retained RAM, preserved VRAM, reconstructed driver
  resources and live context continuity are distinct. Byte equality does not
  establish resumed requests/jobs, crash consistency or shorter recovery.
- **Scope and engineering fidelity:** isolation is deferred, and the Rust core,
  mature backend remain incomplete; source deletion passes on the latest
  pinned CPU image and has separate GPU image audits. An implementation
  deviation must be fixed by its owner or recorded by the coordinator; it cannot be hidden
  in an artifact appendix while the main text claims the final architecture.

If strongest-baseline performance misses the binding target, or the same-core
control explains the whole gain, report it and revise the paper claim through
coordinator. If only replay works, the paper currently has a bounded mechanism
result; this outline does not assert that result alone meets the intended
OSDI contribution bar. K2 failure and unsupported matrix rows remain publishable
negative evidence within an honestly scoped account.

## Artifact and engineering-audit loop

Under Q42 (the operator's instruction log (private))–Q44 (the operator's instruction log (private)), each contribution has a source pin, build/run entry point,
prerequisite/hardware manifest, numerical acceptance, result JSON and bounded
raw evidence. Keep large model/build/firmware inputs outside Git with exact
retrieval/version/licensing requirements. Preserve recorder/compiler inputs
needed to regenerate the replay plan, rather than distributing only an accepted
binary. A successful source build is distinct from a successful GPU run.

Audit records should connect requirement, owner, code/source pin, test result,
deviation, corrective change and rerun. The latest serving image has its own
passing common audit and functional rerun; a trim/KHO ELF cannot supply that
acceptance. Retain the earlier failed artifacts. the coordinator alone records targeted canonical
changes with evidence and reversal conditions. This lane adds no new release
automation, experiments, fixtures or implementation files.

The [runnable-substrate and pin review](decisions-review.md#runnable-substrate-and-artifact-provenance)
now records the 17-core / 18-with-KHO source export and trim-owned TCP/RAM
acceptance after the controller/sysfs cuts. The later independent 17-patch CPU
run also passes at the recorded source tree. Figure F10 should distinguish
these build/image identities and the historical byte-equivalence proof:
the current public CPU rebuild is incremental with a different ELF hash.
Plot source/config/image/run provenance and failures, not a mutable branch
marker. Figure F1 can show kernel-only TCP integration and the specific
removed control roots, alongside retained probing/registration/notification
and remaining receive/sysfs roots. Ordinary Linux object compilation is a
compatibility control; it supplies no F4 service performance point. Neither
annotation fills F3/F4's missing competitive curves or admits the pending
direct-RM hardware fixture. This updates engineering evidence, not C1.

The current [audit index](../audit/README.md) records independent clean CPU
build/integration closure of the former source-ref provisioning and static
audit failures. Its L1 TCP clean offline build and read-only GPU artifact
checks are separate from the GPU owner's runtime acceptance. Preserve the
[historical reproduction failure](../audit/2026-11-01-reproducibility.md)
alongside closure evidence; do not substitute a successful build for a fresh
GPU run. Image admission, failed-free ownership and performance metric findings
remain explicit owner work.

## Direction references
