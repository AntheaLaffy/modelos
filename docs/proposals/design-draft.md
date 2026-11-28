# Proposed complete ModelOS design

**Proposal for the coordinator's review; not the canonical design.** Only the coordinator may
edit the operator's words, `docs/design.md`, or `docs/design/` (Q37 (the operator's instruction log (private))). This
document maintains proposals for targeted canonical edits without changing
those files (Q44 (the operator's instruction log (private))). The
the operator's instruction log (private) govern; the lane's
brief and this proposal are not operator quotations. Requirements trace to
those quotations below. New interfaces and policies are proposed engineering
choices, not new operator instructions. Numerical lab targets retain their
sources and boundaries. The adopted performance gate is **at least 1.3x over
the strongest supported same-hardware baseline**; it is a binding target, not
an achieved result. [Decisions review](decisions-review.md) distinguishes policy
from evidence and records canonical inconsistencies for the coordinator's targeted edits.
[Review notes](review-notes.md) retain the question-by-question evidence map.

Evidence snapshot: ModelOS main
[`52b1e7b`](https://github.com/yunwei37/modelos/tree/52b1e7b8fcc988d1713185dc5714cec1f4295383),
read on 2026-11-01. Implementation reports remain authoritative for their
specific revisions, configurations and test boundaries. **Done** below means
the named milestone has evidence, not that ModelOS is production-ready.

## 0. Current priority: performance (quote 41)

Q41 (the operator's instruction log (private)) makes best performance with a significant advantage the current goal
and removes isolation from the current requirements. the coordinator makes the final
technical decisions (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))). The current execution assumption is one
trusted tenant, as recorded in the canonical design's performance-focus section.
C3 and the future multi-tenant contract below are deferred, not current release
gates. Cancellation, initialized-state validity, DMA lifetime and balanced
resource ownership remain correctness/recovery requirements even for one tenant;
they do not imply a current tenant-isolation claim.

Evaluate against the strongest tuned serving engines and a mature megakernel
backend on the same hardware/workload; use Linux with the same core and compiled
kernels to attribute any OS contribution. Prioritize parallel execution,
scheduling/batching and memory/transfer costs beyond the functional L1 result.
The canonical [performance focus](../history/design-2026-11-01.md#0-performance-focus-quote-41-2026-11-01)
sets a binding **at least 1.3x** primary-metric target. It is a decision under
Q40 (the operator's instruction log (private))–Q41 (the operator's instruction log (private)), not a measured gain or a number supplied verbatim by Q41 (the operator's instruction log (private)). Serving
compares SLO-constrained goodput; training compares baseline/ModelOS step time,
at matched work and correctness. Strong production-engine comparisons decide
the headline; the same-core/same-kernel Linux control attributes any OS effect.
The [decisions review](decisions-review.md#d5-binding-performance-acceptance)
defines ratios, scope and missing evidence. Functional regressions remain
necessary and cannot substitute for this gate.

Under Q45 (the operator's instruction log (private)), the execution mechanism is an experiment: persistent kernel,
host-created CUDA Graph replayed through RM, device-side graph launch, and
persistent plus graph. Required standard operations include attention, fused
GEMMs, tensor cores, paged KV and multiple streams. The
[ordinary-CUDA fixtures](../gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3)
now demonstrate tensor-core launch/shared-memory ABI, tiled online attention
and actual concurrent queues on ModelOS. The paged fixture executes source-
visible table accesses, but its permutation-invariant oracle does not yet
independently qualify page selection (A18). Their bounded tests
do not qualify a mature optimized model backend, production attention library
or service-level benefit. Being expressible as cubins and RM calls alone
does not establish coverage. A [recorded straight-line kernel-node graph](../gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed)
now executes in ModelOS: three nodes, 441 steps and 320/320 reference tokens.
This is functional support for that pinned subset. Device-side graph launch,
true persistent+CUDA-Graph launch remain unqualified. A later fixed-position
native microbenchmark compares finite, recorded graph, persistent and a
software graph interpreter; it does not qualify end-to-end launch selection.
See the [sample-based decision review](decisions-review.md#fixed-position-launch-evidence-and-its-decision-limit).
The [decision review](decisions-review.md#launch-and-recovery-evidence-admission)
records the supported operations and the corrected C2 control.

### Performance attribution and CPU offload (quotes 46–47)

The governing record now also contains Q46 (the operator's instruction log (private))–Q47 (the operator's instruction log (private)); canonical Section 0 adds
whole-path attribution, prefill-heavy scenes and CPU offload. This targeted
addition follows [ModelOS snapshot bc60a93](https://github.com/yunwei37/modelos/tree/bc60a93622b7d09e68d9bcf5d64d4315418386f7); earlier mechanism
results keep their own evidence snapshots and do not become new measurements.
The following is a proposed implementation/evaluation contract for the coordinator,
not an assertion that these paths already run.

Report arithmetic work, copies/placement, launch/submission, scheduling/batching,
TCP/protocol/tokenization boundaries, and allocation/fault handling separately
(Q46 (the operator's instruction log (private))). Identify byte counts and owners alongside intervals. GPU activity,
CPU work and transfer overlap cannot be added as disjoint latency; reconstruct
the request's dependency path and use unions within each clock domain. Record
uncalibrated cross-clock intervals as unknown. Full request latency/goodput
comes from uninstrumented external measurement, with profiling in separate runs.

Use both the strongest eligible engine and a tuned-Linux control with the same
core, compiled work, precision/quality, resource envelope and request boundary.
If replacing kernels on Linux reproduces a gain, report that as a kernel/backend
gain. Test placement/scheduling policy on both systems where implementable;
do not label a policy that works equally on tuned Linux an OS-only benefit.
Keep negative/tied controls and total host/gateway/device costs visible (Q46 (the operator's instruction log (private))).

Retain decode-heavy controls while adding the operator's **64 input / 1 output**
example as a proposed prefill-heavy shape, many short concurrent requests and
mixed prefill/decode. The example is an experiment parameter, not a measured
result or universal SLO. For short outputs, report request throughput, input
work and TTFT as well as output-token rate; one output token does not support
a within-request ITL distribution. Freeze the primary profile/metric and SLO
before comparison. These additions do not silently enlarge the published
[test-plan matrix](../test-plan.md#performance-protocol-exact-matrix-not-run).
The test lane now declares a separate required-scene extension; its counts
and blocked inputs are [mapped in the paper outline](paper-outline.md#whole-path-attribution-and-offload-extension),
with every extension cell still not_run.

New directions Q50 (the operator's instruction log (private))–Q53 (the operator's instruction log (private)) add prefill-only comparisons, NVFP4 candidates and
the requested low-precision Flash-Next scene within **32 GB host RAM + 32 GB
GPU** (Q52 (the operator's instruction log (private))). In that scene, rare weights such as N-gram/cold-vocabulary data
belong on disk while experts stay in RAM/VRAM; **2–3 bit** quantization is an
allowed candidate (Q53 (the operator's instruction log (private))). These are requested exploration constraints, not
measured capacity or claims that a named checkpoint/engine already fits.
Pin actual model/quantizer/operator support and measured tier occupancy before
admitting a result. The DPS B1 result qualifies none of these new scenes.

For CPU offload (Q47 (the operator's instruction log (private))), a Model Instance owns its host/device weight tiles,
KV and bounded staging pool. A transfer Task identifies source/destination
extents, image/request generation, device epoch and completion fence; a CPU
producer finishing a copy submission is not permission to reuse staging.
Prefetch creates an in-flight destination, not immediately readable GPU state.
GPU consumers wait for visibility/completion; cancellation drains or quarantines
the outstanding users before physical reuse. For mutable KV/training state,
publish the new authoritative generation only after the dependency completes.
These are correctness/ownership rules for one trusted tenant, not resumed C3.

Choose an offload profile from measured memory feasibility: pinned model/dtype/
context/batch, real host and device budgets, resident versus moved weights/KV,
staging and kernel/firmware reservations. A model-name/parameter-count example
does not establish fit or a copy bottleneck. Compare competent Linux offload
(pinned staging, asynchronous transfers/prefetch and CPU compute where useful),
with equal work, host capacity and quality. Separate cold loading from steady
serving and transfer-engine traffic from CPU `memcpy`/BAR writes. Shared DRAM
on GB10 needs its own placement/cache contract; it does not imply zero cost.
No offload throughput, copy bandwidth, memory-capacity gain or OS advantage is
accepted yet. The [paper mapping](paper-outline.md#whole-path-attribution-and-offload-extension)
specifies the decisive records; the binding >=1.3x target remains unchanged.

### Current launch and recovery acceptance

The [D1/D2 evidence review](decisions-review.md#current-d1d2-evidence-launch-choice-and-request-continuation)
updates the earlier mechanism snapshots: the multi-CTA decoder favors finite
Graph in its single-pass measurements; the old persistent default is not
universal (Q40 (the operator's instruction log (private)), Q45 (the operator's instruction log (private))). This remains custom arithmetic and is far behind the
normal-engine reference. A later
[same-cubin stock CUDA control](decisions-review.md#same-cubin-control-body-diagnosis-not-service-level-os-attribution)
reproduces its slow GPU body with checked outputs. This supplies an identical-
kernel diagnostic, while the matched service/core/scheduling/transport OS
comparison remains missing. Favor integration of the selected mature
framework or standard fast kernels under CUDA Graph, including efficient
prefill, before reselecting the launch mechanism (Q48 (the operator's instruction log (private))); neither body timings
nor cross-clock residuals establish an OS gain (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).
That original multi-CTA image had no TCP. The later handwritten fast TCP
profile now has checked prefill ablations and complete launch/copy counters;
it remains separate from the selected DPS service. The
[whole-path review](decisions-review.md#q46q50-prefill-progress-and-a-bounded-whole-path-ceiling)
records phase improvements, all repeats and a conditional trace-local bound:
with its GPU body unchanged, eliminating all outside-body time cannot produce
even a 1.3x speedup over these B1 traces themselves. D5 still requires the
strongest eligible baseline on its primary metric. This is a measured diagnostic,
not a cap on future changed kernels, scheduling or offload policies. Six-layer
windows overlap and must not be plotted as additive exclusive time (Q46 (the operator's instruction log (private)), Q50 (the operator's instruction log (private))).
The [DPS target review](decisions-review.md#dps-optimization-target-is-separate-from-d5-acceptance)
separates the unchanged stock reference and local optimization target from
the strongest-baseline SLO gate. The [CPU source-gate failure](decisions-review.md#cpu-source-gate-follow-up-the-new-serving-pin-also-fails)
is historical: the [later synchronized-source run](decisions-review.md#late-cpu-closure-clean-synchronized-source-and-full-acceptance)
passes its own build, entry audit and functional acceptance. The actual
five-node optimization chain also passes; its earlier timeout is retained
as historical evidence.

K1 now restores actual GPU KV/state and a request cursor into fresh resources
and produces checked successor tokens without replaying the prefix (Q35 (the operator's instruction log (private))).
This is bounded request-data continuity, not live device-context adoption or
production recovery; full pause still misses the proposed handoff-time target.
The linked review provides exact conditions, sample counts and numerical
results. These positive results do not pass the binding performance gate.

## 1. Summary

ModelOS is a model-specialized operating system constructed from Linux source.
The service executes in one privileged address space. Its scheduling,
accounting, memory ownership and lifecycle are expressed as Model Instances,
Requests and training Jobs, rather than user processes. It removes the
user/kernel service boundary and traditional process virtual-memory services;
it retains or replaces hardware mechanisms according to actual callers
(Q9 (the operator's instruction log (private)), Q10 (the operator's instruction log (private)), Q11 (the operator's instruction log (private)), Q13 (the operator's instruction log (private)), Q15 (the operator's instruction log (private)), Q24 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))).

The target runtime consists of a Rust core, load-time-compiled GPU code from a
mature backend, and a specialized device-control path. vLLM is a comparison
system, not a runtime dependency; GPUOS is prior art, not the selected backend
(Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))). The existing C CPU service is a functional prototype,
not completion of the Rust/GPU architecture.

The GPU paths investigate symbolic replay at the RM API boundary (L1), at the
GSP/RM hardware boundary (L2), and Linux preparation followed by kexec (K).
These implement the experiments requested in Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private)). L1 has demonstrated
workload-specific RM-level bring-up replay and persistent Qwen3-0.6B execution:
320/320 reference tokens match over 441 GPU steps, with no libcuda. Its
single-CTA functional implementation is not a mature production backend.
Independent RM-free L2 bootstrap and RM lifecycle adoption remain open.
The later [resident DPS follow-up](decisions-review.md#publication-follow-up-production-kernels-and-resident-dps)
now admits selected-engine data-plane continuity, including the TMA helper,
for new whole requests after kexec. Interrupted DPS Request continuation,
reclamation and full C2 service semantics remain separate and unqualified.
Under Q54 (the operator's instruction log (private)), reuse production kernel code through the replay path with pinned
source, licenses and checked ABI; these integration/performance results are
not implied by the handwritten prefill ablations.
Receive-only KHO RAM continuity works; the later K1 experiment also hands over
weights/cubin and reconstructs GPU execution to a checked first token after
normal context release. K2 fails before adoption at the GSP WPR2 bootstrap
guard. These are bounded mechanism results, not full C2 or controlled speedups.
After entry into
the intended ModelOS kernel, no guest user program runs (Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))). Linux
userspace used by the builder, recorder, external gateway or K preparation
stage is outside that boundary. A [historical full CPU rerun](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md)
passed functionality and the common source-deletion audit; the earlier
four-symbol failure remains historical. Subsequent source-gate failures are
retained, and the [later synchronized-source run](decisions-review.md#late-cpu-closure-clean-synchronized-source-and-full-acceptance)
now passes source binding, the serving image's own audit and runtime checks.
The separate GPU/TCP image also has its own passing entry audit and functional
results. Execution and
complete source removal remain separate, image-specific acceptance conditions.

Two active claims remain to establish: **C1**, model-aware ownership improves
machine resource use at a fixed serving SLO; **C2**, model state has a lifetime
independent of the execution component and kernel. **C3**, load-time checks and
runtime ownership isolating request state in one privileged address space, is
retained as a deferred design under Q41 (the operator's instruction log (private)).
Faster GPU kernels, a small boot image, retained RAM and Rust code alone do
not establish these claims. The [research survey](../research/README.md)
provides the evidence and attribution limits behind this distinction.

## 2. Goals, measurable targets and non-goals

### 2.1 Proposed acceptance targets

Architectural constraints follow the cited quotations. **Targets** below
retain observed lab acceptance counts or the trim lane's published fixture
contract, with their exact boundaries. They are not universal production
guarantees. The [review notes' numeric contract](review-notes.md#4-evidence-based-numeric-targets)
records sources, attainment and missing measurements. The earlier speculative
SLO, recovery-time, isolation-overhead and soak values are not independent
acceptance promises here. The adopted 1.3x performance gate remains binding.
The [test plan](../test-plan.md) owns executable protocols and result
records (Q36 (the operator's instruction log (private))); the latest [CPU summary](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md)
reports overall PASS for its pinned CPU source/image, superseding the earlier
four-symbol serving-image failure.

| Goal | Target and measurement boundary | Direction / status |
| --- | --- | --- |
| Kernel-only service | **Target:** zero guest user executables/user `mm` after entry, no libcuda, and zero forbidden user-entry/user-MM symbols under the common image audit. | Q11 (the operator's instruction log (private)), Q15 (the operator's instruction log (private)), Q24 (the operator's instruction log (private))–Q26 (the operator's instruction log (private)). CPU trim and latest CPU serving images pass their own common audit; L1 TCP/graph images have separate entry audits. No image inherits another image's acceptance. |
| CPU numerical/service regression | **Target:** five prompts times 64 generated tokens, all 320 equal; four concurrent streams plus a fifth cancelled prefix; balanced ownership after the existing 100-request test. | Observed functional acceptance in [CPU summary](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md). Not production or GPU concurrency acceptance. |
| L1 mechanism regression | **Target:** 320/320 tokens over the pinned five-prompt workload, 441 complete GPU steps on one persistent launch; release acknowledged, RM free successful, normal guest exit and healthy post-exit device. | Observed in [L1](../gpu-serve/l1.md#qwen-acceptance-results-pass) and [token JSON](../gpu-serve/l1-qwen-checked.json); single CTA, sequential prompts, not a throughput promise. |
| Direct RM ring wrap | **Target:** 1025 checked GPU writes/completions across the fixture's 1024-entry ring, one wrap, checked drain/cleanup, no libcuda. | [Trim fixture](../kernel-trim/README.md#runnable-direct-rm-test-and-serve-lane-handoff). Published contract; hardware run is still pending. Do not label 1025 as an observed pass. |
| CPU functional-rate anchors | **Target:** measure/report the matched single-stream and four-stream rates using the existing protocol; investigate changes against reported 5.525 and 13.889 tokens/s anchors, retaining every fresh value. | [CPU report](../minimal-serve/README.md#kernel-specialization-and-evidence-s5). Fresh rerun rates differ; these are diagnostic anchors, not guaranteed floors or GPU SLOs. |
| KHO byte continuity | **Target:** reproduce 2097152-byte continuity, actual warm KHO boot and the receiver's no-user-entry audit before using retained state. | Stock-to-stock and ordinary-Linux-to-trimmed-receiver RAM tests pass. [Trim receiver result](../kernel-trim/kho/warm-result.json), [entry audit](../kernel-trim/kho/receiver-entry.json). No weights/KV/GPU continuity inferred. |
| Reliability/accounting | **Target:** reproduce zero live arenas/descriptors/bytes and admitted equals released at the recorded quiescent CPU checkpoints: 110/110 after the additional requests and 115/115 at the final checkpoint. | [Fresh CPU results](../../results/archive/docs/test-results/2026-10-31-0012-runtime/evidence/integration-results.json). GPU DMA accounting and long-duration qualification remain unmeasured. |
| Binding performance acceptance | **Target:** serving goodput ModelOS / strongest eligible baseline >=1.3, or strongest eligible training baseline step time / ModelOS step time >=1.3, for the declared primary profile and equal correctness/work/SLO. Publish uncertainty, attribution, P50/P99 and tokens/J. | Adopted [performance focus](../history/design-2026-11-01.md#0-performance-focus-quote-41-2026-11-01), Q40 (the operator's instruction log (private))–Q41 (the operator's instruction log (private)). No qualifying result yet. Same-core/same-kernel Linux attribution is also required; this cannot be passed by CPU functional rates. |
| C2 and deferred C3 measurements | **Target:** validate retained model objects and time actual checked resumption. No additional recovery-time ceiling is invented. C3 isolation/overhead qualification is deferred. | Q35 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)). RAM correctness is partial C2 evidence; isolation does not block current performance work. |

These functional profiles do not define the final supported workload
envelope. Every advertised model, precision, context bound and concurrency
level needs its own checked resource contract. Admission failures and overload
are reported rather than hidden by selecting only successful requests.

### 2.2 Explicit non-goals

- A general OS-construction framework, POSIX application host, Linux container
  environment or drop-in CUDA userspace replacement is outside the target
  artifact (Q9 (the operator's instruction log (private)), Q11 (the operator's instruction log (private)), Q14 (the operator's instruction log (private)), Q24 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))).
- Removing hardware page tables, all kernel tasks, or every Linux instruction
  on serving cores is not the defining property (Q21 (the operator's instruction log (private)), Q24 (the operator's instruction log (private))). Retained
  mechanisms still need an inventory and can be replaced; this is not a
  permanent exemption from further source trimming (Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))).
- Accepting arbitrary tenant-supplied native CPU code or unchecked CUDA cubins
  is outside the first isolation contract. Tenants supply data and approved
  model/adapter inputs through checked interfaces; Section 10 states the
  trust boundary. Q41 (the operator's instruction log (private)) and the canonical design defer D4's multi-tenant
  contract; current performance work assumes one trusted tenant.
- A CPU prototype, reference CUDA guest, replay smoke kernel or image-size
  reduction is not a substitute for production GPU inference and training
  (Q9 (the operator's instruction log (private)), Q14 (the operator's instruction log (private)), Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))).
- The first LoRA design is not distributed pretraining. Broader training,
  multi-device execution and the existing four-Spark failover goal remain
  later milestones, not silently removed requirements (Q9 (the operator's instruction log (private))).

## 3. Requirements and scientific argument

### 3.1 Requirements

| Requirement | Design consequence | Acceptance evidence |
| --- | --- | --- |
| Model specialization and real workloads (Q9 (the operator's instruction log (private)), Q20 (the operator's instruction log (private)), Q25 (the operator's instruction log (private))) | Admit actual tokenized requests against pinned weights; preserve model semantics and support variable inputs, streaming, cancellation and concurrency. | Reference numerics, end-to-end serving and workload-specific resource limits. |
| Inference and training (Q9 (the operator's instruction log (private)); both domains are requested by this design brief) | Requests own inference state; Jobs own mutable training state. They share a device/resource manager without sharing private tensors. | Real inference plus the LoRA workflow in Section 11, including concurrent operation. |
| Ring 0 without process/VM service abstractions (Q11 (the operator's instruction log (private)), Q15 (the operator's instruction log (private)), Q24 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))) | No user processes, per-request address spaces, user VMA/fault/swap service, libc or libcuda in the ModelOS image. | Selected-source/ELF audit plus boot and real-service context checks. |
| Continue source reduction; driver changes permitted (Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))) | Delete user-facing paths at source/build boundaries; replace driver dependencies with model-owned interfaces where feasible. | Public-fork revision, resolved config, retained-caller inventory and regression evidence. |
| Robust, production-capable execution (Q9 (the operator's instruction log (private)), Q12 (the operator's instruction log (private))) | Bounded admission, cancellation/drain, backpressure, health reporting, explicit recovery and rollback semantics. | Overload, disconnect, allocation pressure, device fault, recovery and soak tests. |
| Request-level isolation: deferred (Q10 (the operator's instruction log (private)), Q11 (the operator's instruction log (private)), superseded for current priority by Q41 (the operator's instruction log (private))) | Retain the future multi-tenant design; current execution assumes one trusted tenant. Keep resource lifetime and cancellation correctness. | No current C3 release gate or isolation claim. Future resumption needs invariant/adversarial/overhead evidence. |
| Mature load-time backend; no GPUOS dependency (Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))) | Separate compilation/recording from execution; pin supported architecture, code, resource manifest and driver/firmware compatibility. | Accepted target-model backend and kernel-only execution, not a compiler README alone. |
| Required experiments and source publication (Q27 (the operator's instruction log (private))–Q30 (the operator's instruction log (private)), Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private))) | First GPU work uses the existing g485 KVM/VFIO environment; investigate L1, L2 and K; source changes live in public forks. | Platform record, lane reports, trace/manifest artifacts and public source pins. |
| Usable open-source artifact and OSDI-quality evidence (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))) | Keep source pins, documented entry points, protocol boundaries and implementation/design deviations reviewable. | Reproduction using the documented recipes, claim-to-evidence mapping and owner reports of deviations; publication intent does not establish a claim or acceptance. |

These requirements are the destination. Their presence in a design document
does not certify the current prototype, hardening settings or operational
availability. Device failures may require node recovery; production isolation
does not imply that a firmware or privileged-core defect is contained locally.

### 3.2 Thesis and story

Serving systems already implement request scheduling, KV allocation, sharing,
preemption and recovery inside general-purpose processes. Training runtimes
add graph scheduling, activation planning and checkpoints. A separate OS
controls CPU scheduling, physical memory and devices without directly owning
the model execution objects. ModelOS changes that abstraction boundary:
Model Instance, Request and Job become the OS's resource owners (Q8 (the operator's instruction log (private))–Q10 (the operator's instruction log (private))).

The argument is architectural, not that every existing runtime lacks useful
control or request isolation. Existing Linux runtimes can pin cores, reserve
memory, bypass kernel I/O and improve lifecycle handling. ModelOS must show
what joint ownership adds beyond those alternatives. The survey documents
direct precedents in [related work](../related-work.md), including UKL,
request-centric dataplanes, Pie, MPK and GPU-resident execution.

Load-time specialization makes code, tensor layouts, resource envelopes and
checked device interactions explicit. Dynamic request arrivals, token counts,
routing, cache lifetimes and failures still require runtime decisions. The
runtime does not disappear when the graph is compiled. Its decisions are made
on model objects rather than a second layer of process abstractions
(Q9 (the operator's instruction log (private)), Q10 (the operator's instruction log (private)), Q14 (the operator's instruction log (private)), Q24 (the operator's instruction log (private))).

Three observations motivate experiments rather than predetermined speedups:

- Host/framework overhead and CPU interference exist, but the residual
  Linux-only share after tuning is not established for the target small model.
- Allocation and access paths differ by platform; shared physical memory does
  not establish uniform coherence, a permanent duplicate weight footprint or
  a fixed extra-KV benefit.
- Engine initialization, warm model activation, retained-data recovery and
  device-context adoption have different timing boundaries. Published cold
  starts cannot be used as a universal upgrade baseline.

The [motivation evidence](../research/motivation-numbers.md) supplies exact
conditions and missing numbers. Existing results are reused where applicable
(Q22 (the operator's instruction log (private))); ModelOS measures the remaining causal and implementation-specific gaps.

## 4. System model and interfaces

The following is a proposed internal contract, not a declaration that these
APIs already exist. Model-specific Rust interfaces are the target (Q14 (the operator's instruction log (private)));
the C prototype supplies executable semantics to preserve. The object names
retain the current design's vocabulary (Q9 (the operator's instruction log (private)), Q10 (the operator's instruction log (private)), Q24 (the operator's instruction log (private))).

### 4.1 Objects, ownership and operations

| Object | Owns / identifies | Conceptual operations and result |
| --- | --- | --- |
| Model Image | Immutable weight/code hashes, architecture/precision, tensor layouts, allowed kernels, resource bounds, firmware/driver/trace compatibility, checkpoint schema. It is a versioned model artifact, not a process executable. | `validate(image, platform) -> ImageHandle`; reject incompatible code/layout/trace before acquiring live device resources. |
| Model Instance | One loaded image generation; immutable base weights/code; backend resources and shared prefix-cache objects; reference counts for Requests/Jobs. | `load`, `activate`, `quiesce`, `retain`, `restore`, `retire`; readiness requires validated mappings and completion path. |
| Request | Tenant/session identity, request generation, model/adapter version, prompt and output budget, deadline class, private KV/scratch, output sequence and cancellation state. | `admit -> RequestHandle or rejection`; `advance`, `cancel`, `poll/stream`, `release`. No operation accepts a tenant-supplied raw address. |
| Job | Tenant-owned training configuration, dataset cursor, RNG, private adapter/gradient/optimizer state and checkpoint generation; references immutable base weights. | `admit_job`, `run_microbatch`, `commit_step`, `checkpoint`, `pause/cancel`, `publish_adapter`, `release`. |
| Task | One bounded unit of CPU, GPU or I/O work; references its owner and exact buffer generations; completion fence and device epoch. | `submit(owner, typed inputs, output capability)`, `complete`, `abort/drain`; no arena is freed merely because a CPU submission function returned. |

Handles contain object identity and generation; tenant authorization is checked
against the gateway-bound session and node ownership table. A handle is not a
kernel pointer. An invalid or retired handle fails without allocating work.
No operation lets the network frontend choose kernel/GPU addresses or RM IDs.

The device manager is the exclusive software owner of a GPU's channels,
queues, mappings, firmware lifecycle and reset epoch. Requests and Jobs receive
checked resource capabilities, not ownership of the device itself. The same
rule applies to NIC queues and persistent-storage buffers. Device sharing
policy may evolve without exposing processes as the tenant boundary.

### 4.2 State machines

```text
Model Image:    candidate -> validated -> available -> retired
                           \-> rejected

Model Instance:
  unloaded -> loading -> ready -> quiescing -> drained -> retained
                 |         |                      |          |
                 v         v                      v          v
               failed    failed                 retired   restoring -> ready
                                                            \-> failed

Request:
  received -> validated -> admitted -> prefill -> decode -> completing -> done
      \----------> rejected                 |         |
                                          +---------+-> cancelling -> draining
                                                                      -> cancelled
  Any admitted state may fail; failure still drains or quarantines resources.

Job:
  admitted -> runnable -> forward -> backward -> accumulate -> optimizer commit
                  ^                                |               |
                  |                 next microbatch+---------------+
                  +---------------- next step ---------------------+
  At a supported boundary: checkpoint -> paused -> runnable, or drain -> done.

Task: prepared -> queued -> executing -> completed -> references released
                       \-> cancelled-before-submit -> references released
  Executing work: cancel requested -> draining -> completed or quarantined.
```

`received` is gateway/control-plane work; it need not allocate a node Request.
Admission reserves the complete declared resource envelope or rejects the
operation. `ready` cannot be inferred from a loaded image or successful PCI
probe. Loading failure releases only resources whose completion/lifetime is
known; uncertain device users cause quarantine.

A Request has one scheduler owner at a time. Its model/adapter version remains
fixed across all emitted tokens. A shared prefix is immutable, reference-counted
and keyed by model, tokenizer/layout, tenant-sharing policy and adapter version;
a cache hit does not bypass ownership validation. Request completion and
descriptor reclamation are distinct when transport buffers remain in flight.

### 4.3 Admission, scheduling and cancellation

The first proposed scheduler uses deadline-aware inference queues with fair
tenant accounting and background training quanta. It reserves worst-case KV,
scratch and descriptor capacity from the image's supported shape bounds.
Accounting covers physical memory, device memory where separate, work queued
on each device, and output buffers. Tokens consume the admitted budget rather
than triggering unbounded allocation. Unknown worst-case cost is a reason to
withhold an SLO guarantee, not to claim an exact resource prediction.

Inference advances by bounded token/layer work. Training yields at declared
microbatch/layer/optimizer boundaries. Persistent GPU execution must implement
cooperative quiescence and publish completion fences; a persistent kernel is
not automatically preemptible. The maximum non-yielding work must fit the
advertised deadline envelope. A training task cannot consume slack already
reserved for an admitted inference deadline.

Cancellation first stops new submissions and marks the Request generation as
cancelling. Queued work is removed; executing work drains or is quarantined.
Output already transmitted can race with cancellation, so the protocol carries
token sequence numbers and a terminal state. After terminal acknowledgement,
the gateway rejects late output from that generation. Physical reuse waits for
CPU, GPU and NIC references to retire, not just cancellation acknowledgement.

The current [minimal service](../minimal-serve/README.md#request-domains-and-transport-s3s4)
has eight admitted domains, per-domain arenas, four workers and round-robin
token steps. That is working CPU behavior, not the proposed deadline scheduler
or a secure multi-tenant protocol.

## 5. Trimmed Linux substrate

### 5.1 Execution boundary and source ownership

ModelOS enters a built-in service supervisor after kernel initialization. The
final service kernel does not exec init or provide a userspace syscall ABI;
user execution support is removed from the selected source/build, rather than
guarded by panic stubs (Q11 (the operator's instruction log (private)), Q15 (the operator's instruction log (private)), Q24 (the operator's instruction log (private))–Q26 (the operator's instruction log (private))). A kernel task with an
internal PID is not a user process. The destination remains a Rust model
runtime; a C supervisor/engine is an intermediate implementation (Q14 (the operator's instruction log (private)), Q25 (the operator's instruction log (private))).

Linux and NVIDIA modifications belong to the public forks requested in Q30 (the operator's instruction log (private)).
The implementation's [source pins](../../kernel/sources.env) and
[publication record](../kernel-trim/README.md#public-fork-publication-quote-30)
are the rebuild authority. The design does not create a second patch stack or
require an unchanged NVIDIA driver (Q26 (the operator's instruction log (private))).

| Retained mechanism / proposed boundary | Why it remains | Removed service abstraction |
| --- | --- | --- |
| Kernel tasks, stacks, context switching and executors | Current worker/driver/workqueue callers; later replacements must preserve their lifecycle contracts. | User process creation/exec, per-request PID/address space and POSIX process policy. |
| IRQ/NMI, timers, locking and RCU | Device completion, asynchronous progress, timeouts and safe reclamation. | Signals and syscall/user-return paths for application execution. |
| Physical pages, slab/per-CPU allocation and explicit kernel mappings | Runtime/driver storage, kernel stacks, BARs, DMA and code mappings. | User VMAs, demand paging, COW, swap and process memory accounting. |
| Kernel page tables and text-patching root | CPU execution and kernel text patching; `vmap`/`ioremap` remain where actual drivers require mappings. | Process address spaces and a virtual-memory service exposed to Requests/Jobs. |
| PCI, DMA/IOMMU and modified NVIDIA RM or L2 replacement | Enumerate devices, constrain/translate DMA, manage GPU queues/MMU and completion. | Character devices, ioctl/mmap/user pinning and the CUDA userspace interface. |
| Built-in firmware lookup and explicit image storage | Matching signed GPU firmware and immutable model/code inputs without a root filesystem. | Firmware user helpers, executable/rootfs dependency and implicit page-cache loading. |
| Kernel network/device support in a serving profile | Token transport and flow control, initially kernel TCP and a supported NIC/virtio path. | User socket ABI; network support is not required in a boot-only profile. |
| Console and bounded diagnostics | Boot/fault evidence and recovery visibility. | A general userspace administration environment on the model node. |

The trim profiles and independently built CPU serving image are different
artifacts. The [reusable TCP specialization](../kernel-trim/network.md)
now removes socket files/fds/sockfs and user iterators/GUP/frontends while
retaining actual kernel TCP, buffer, wait/RCU and virtio consumers. Its
[CPU serving result](../kernel-trim/net/final-serving-result.json) and
[fresh test-lane acceptance](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md) pass
functionality and their own final-image static audits.
The earlier four-symbol failure is retained in historical runs rather than
reported as current (Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)), Q36 (the operator's instruction log (private))). Separately, the trim lane's complete direct-RM store fixture
has a hardware test entry but no accepted hardware run; its expected ring-wrap
marker is not an observed pass. L1 uses its own pinned kernel/bridge and does
demonstrate GPU replay and Qwen execution. Neither image inherits the other's
static, hardware or serving acceptance. See the [trim fixture](../kernel-trim/README.md#runnable-direct-rm-test-and-serve-lane-handoff)
and [L1 acceptance](../gpu-serve/l1.md#qwen-acceptance-results-pass). The
[artifact review](decisions-review.md#runnable-substrate-and-artifact-provenance)
maps current profile sizes, consumer exclusions and exact tested pins;
small image size is not a performance result. The later
[controller/sysfs checkpoint](../kernel-trim/controls.md) deletes specialized
controller query/policy and bus/driver attribute roots while retaining automatic
probing, registration/release and internal notifications. Its remaining-control
inventory still names Netlink receive/command and device/class/kobject dispatch
roots; the draft does not claim every legacy interface has been deleted.
Normal-Linux object builds preserve callbacks, but do not supply the same-core
performance comparison. Trim-owned CPU/TCP and RAM runs, the later
independent CPU run, and pending dedicated RM hardware acceptance remain
separate evidence (Q24 (the operator's instruction log (private))–Q26 (the operator's instruction log (private)), Q36 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))).

The existing implementation has a service mapping plus a separate kernel-only
text-patching root, and driver `vmap`/`ioremap` can populate mappings. The old
design's absolute “one static mapping that never changes” statement is
therefore inaccurate. The proposed service contract is stable mappings for
admitted object lifetimes, with explicit privileged mapping changes at
load/unload/recovery boundaries. This retains the operator's absence of a
traditional process/VM abstraction (Q24 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))); it does not claim that all
page-table mechanisms have disappeared.

## 6. Architecture, gateway and network

```text
Build / record environment (ordinary Linux; outside ModelOS execution)
  pinned model + mature backend -> cubins + layouts + resource/check manifests
  full NVIDIA stack -> normalized symbolic L1/L2 bring-up and compatibility data
                                     |
                              validated Model Image
                                     v
ModelOS kernel-only node
  Rust core: Instances / Requests / Jobs, admission, scheduling, ownership
  CPU tasks: protocol, required local control, completion and accounting
  GPU path: L1 RM replay | L2 GSP/MMIO replay | K preparation/handoff
  selected executor (persistent/graph/hybrid) + compiled model work
  retained or replaced Linux device/hardware mechanisms
                                     ^
                         private checked token/job protocol
                                     |
External gateway (ordinary Linux)
  TLS/auth, tokenizer/text API, quotas, routing, stream sequencing, telemetry
```

This separates external integration from the model-specialized node while
preserving the kernel-only runtime boundary (Q9 (the operator's instruction log (private)), Q11 (the operator's instruction log (private)), Q24 (the operator's instruction log (private))–Q26 (the operator's instruction log (private))). The
gateway is a proposed architecture component already present in the design,
not an authorization to deploy a public service. The full stack used for
recording or K preparation is not allowed to remain as a hidden node-side
userspace helper after ModelOS takes control (Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)), Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private))).

The gateway binds tenant identity to an authenticated node session, resolves
model/adapter versions, tokenizes inputs, applies external quotas and exposes
text APIs. The node independently validates lengths, budgets, capabilities and
ownership; it never trusts a gateway-supplied address or treats external quotas
as its physical-memory admission policy. Frame size, outstanding requests and
stream buffers are bounded. Slow or disconnected readers trigger backpressure
and eventual cancellation rather than unlimited retained KV.

The initial transport is kernel TCP with compiled-in network configuration;
RDMA is a later path with explicit buffer registration and lifetime rules.
The current [wire protocol](../minimal-serve/README.md#request-domains-and-transport-s3s4)
is a functional single-request-per-connection token protocol. Tenant/session
capabilities, replay-safe identities and recovery sequencing require a
versioned extension; this proposal does not claim the existing frames provide
those properties.

Management operations use image/object lifecycle requests over the checked
control plane. They do not introduce a shell, process launcher or filesystem
interface into ModelOS. Gateway and node health records distinguish accepted,
queued, executing, completed, cancelled and failed requests, including overload
and rejected admissions.

## 7. Megakernel and load-time specialization

Q48 (the operator's instruction log (private)) prioritizes a mature megakernel framework for performance work. The
adopted [Section 0 engine choice](../history/design-2026-11-01.md#0-performance-focus-quote-41-2026-11-01),
now selects Qwen DPS under Q49 (the operator's instruction log (private)), with optimization on top of it. The
[native qualification review](decisions-review.md#q49-selected-dps-now-runs-natively-with-a-bounded-same-cubin-control)
records the accepted port-compatible variant separately from the faster
original TMA/CLC stock reference. The standard fast-kernel Graph fallback is
the coordinator's recorded design choice; Q48 (the operator's instruction log (private)) itself does not select a library. The hand-written decoder
remains the functional path and smallest-size experiment. Performance work
should integrate the selected existing engine rather than continue building
a competing hand-written model backend (Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)), Q40 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))). GPUOS
remains excluded by Q21 (the operator's instruction log (private)).

The pinned [backend survey](../research/feasibility.md#megakernel-backends-and-the-target-gpus)
provides candidates and historical support limits, not current target-model
qualification. Mirage MPK, narrower model implementations and standard
library kernels each need their own model/precision/platform evidence. No
sm_120 acceptance transfers automatically to sm_121; no fallback is already
qualified on both. The [engine-admission review](decisions-review.md#q48-engine-selection-and-evidence-to-admit-a-backend)
defines the separate stock, export, native and service evidence boundaries.
A later [branch-specific qualification review](decisions-review.md#branch-specific-source-eligibility-and-a-bounded-numerical-defect)
admits Mirage `mocha` as a frontend candidate while retaining the inspected
`mpk`/`main` exclusions. It also bounds a separate Qwen argmax defect and the
still-failed model checks. Select by pinned revision, effective build/model
configuration and accepted workload, rather than project name. Neither
frontend dispatch nor a local reduction repair qualifies the replacement
engine's model numerics, native execution or performance (Q43 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))).

The [optimized DPS gate review](decisions-review.md#q49-optimized-gate-stock-gain-native-body-parity-and-service-input-rejection)
now admits layer-major parallel prefill's narrow stock-Linux gain and its
optimized native-compatible OS pair under Q49 (the operator's instruction log (private)). The selected published
runner/source hashes match their manifest; clean regeneration is not rerun
here. The identical-cubin OS comparison remains near parity, and both
immutable stock static/parallel extensions fail the wider strict serving-input
gate. The local backend target is distinct from the strongest-service gate;
matched whole-service performance remains missing. Do not combine this gain
with another resident queue's copy/barrier contrast or transfer its recovery/
lifecycle acceptance to this static launch (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

The later [stock model review](decisions-review.md#stock-model-acceptance-dps-selection-is-now-evidence-backed-within-b1)
supersedes queued-token status: DPS FP16 and an explicit AlpinDale FP32 mode
both match the pinned short and timed-shape reference streams. Q49 now
records DPS as the selected reference engine. Its port-compatible cubin also
has bounded native numerical acceptance and a same-cubin Linux comparison;
this advances the old native-pending status without asserting production
generic-framework maturity. Cancellation/drain, streaming, batching and
retained-state interfaces still need engine-specific acceptance. The paired
launch/completion rates exclude post-completion host readback and service
delivery; older L1/TCP/C2 passes do not transfer to the DPS request launch
automatically (Q26 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q49 (the operator's instruction log (private))).

The [actual-input FP32 alternative review](decisions-review.md#q48q49-alternative-fp32-alpindale-passes-the-actual-input-gate)
now qualifies the explicitly patched AlpinDale mode on all **53** distinct
frozen service inputs and **2,640** output IDs (V, raw arrays linked there).
This is a stock numerical pass, separate from DPS's failures; the earlier
BF16 mode remains unqualified. Its source path uses separate model-body/head
kernels and host token coordination, which D1 permits the builder to export
without retaining Python/libcuda. Native loading, streaming/lifecycle and
matched performance remain pending. Keep DPS selected under Q49 (the operator's instruction log (private)) until
the coordinator records a change supported by those gates; do not relabel the older
producer rate as a native or full-service result. Preserve FP32 KV/hidden/RoPE
and the resulting memory budget in the export and Linux control (Q40 (the operator's instruction log (private)),
Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private)), Q55 (the operator's instruction log (private))).

L1 now establishes a functional SM120 implementation for the pinned Qwen3
workload: its custom offline lowering runs the full graph on one persistent
CTA. This settles that workload's kernel-only GPU-execution feasibility; it
does not establish a mature general backend, sm_121 support, efficient
multi-SM execution or training. The later four-CTA TCP service adds checked
concurrency/cancellation, separately from the recorded three-node graph.
Those distinctions preserve Q14 (the operator's instruction log (private)) and Q21 (the operator's instruction log (private)) without discarding
the demonstrated mechanism.

The [broader-input admission review](decisions-review.md#q49q54-broader-inputs-a-pinned-dps-rejection-and-a-separate-public-service-pass)
now limits the older native-compatible DPS qualification: that exact cubin
fails a newly checked serving input under stock CUDA. Its previous accepted
suite remains valid, while broader service eligibility fails. The later
optimized-gate review also rejects the immutable stock static and
parallel-prefill extensions on the complete actual-input corpus; it does not
transfer those witnesses to a different native-compatible cubin. Bind
numerical acceptance to actual inputs and the exact scheduler/precision/launch
variant. The separate clean
public TCP image now has a [later accepted tail-SLO profile](decisions-review.md#public-tcp-follow-up-accepted-tails-and-exact-input-body-control):
fair phase turns plus persistent sessions close the earlier observed B4 tail
loss for its frozen closed-loop suite. The same selected cubin now has an
exact-input CUDA body control, but no matched Linux TCP service comparison.
Neither backend's results transfer to the other; the strongest-baseline
performance gate remains unmet (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

The builder emits architecture-specific cubins, immutable constants, tensor
layouts, launch/resource metadata and the set of allowed memory operations.
The node checks them against the image/platform identity before allocating
resources. Recording libcuda does not by itself extract cubin relocation,
module globals, stack/local-memory or compiler resource requirements; those
must become explicit manifest data.

A selected GPU execution path consumes checked Request/Job tasks and executes
the compiled model work. L1 has functional persistent and recorded three-node
graph paths. The graph reconstructs QMD dependencies and posts one root
submission per step, with fixed argument addresses and mapped mutable request
state. It does not restore an opaque host graph executable. Allocation/free
nodes, node-update APIs, device-side graph launch and persistent+graph remain
unqualified. The current pinned multi-CTA decoder favors finite Graph in
single-pass measurements; service-level selection remains open under Q45 (the operator's instruction log (private)). Prefill, decode, backward and optimizer work can have
different shapes and quiescence boundaries. Dynamic arrivals and batching are
runtime scheduling inputs; they do not justify a runtime JIT, tenant code
loader or libcuda dependency (Q14 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))). Reset, recovery, image replacement
or a deliberately drained reconfiguration can require a new launch. “One
launch forever” is not a reliability contract.

The selected engine emits a checked load-time execution set; D1 permits
separate prefill, decode, backward and optimizer kernels. The newly adopted
standard-kernel Graph option broadens the earlier mature-megakernel-only
wording, while preserving no runtime JIT or libcuda in ModelOS (Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)),
Q26 (the operator's instruction log (private)), Q40 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))). Library algorithm selection, compilation and graph
preparation belong to the builder/recorder. The export must identify every
runtime dependency, workspace, constant, relocation and launch ABI the node
must reconstruct; unresolved requirements remain unsupported. This does not
imply that recording a library API call captures a runnable kernel set.

The [executed-capture and native-reuse review](decisions-review.md#q54-executed-capture-and-native-reuse-copy-passes-attention-abi-stays-open)
now advances Q54 (the operator's instruction log (private)) beyond source retention: actual graph-template/node and
loaded-binary identity is published, and one unchanged production copy
operator passes its native fixture. Attention still fails; native model
serving remains unqualified. The builder contract must preserve actual
module/text identity, graph dependencies and updates, typed argument/buffer
bindings, constant banks/relocations and register/shared/local/stack/TLS
requirements. Unknown required resources block operator admission; smoke
kernel defaults are not a generic production ABI. Launch classes and tool
completion remain separate from completed GPU work and model numerical
acceptance. This refines the existing export contract; no new runtime or
replacement operator is proposed (Q26 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q45 (the operator's instruction log (private))).

The [BF16 baseline follow-up](decisions-review.md#q54-bf16-baseline-follow-up-numerical-contract-before-native-attribution)
now provides stock production measurements and a strict CPU-reference failure
before native import. Treat export fidelity against the pinned stock engine
and independent model/task quality as explicit, separate qualification
questions. Stock output agreement can diagnose the native port, but cannot
waive the CPU gate. Keep the strongest production observations visible with
pending eligibility until the coordinator records a common justified quality contract;
a precision/accumulation change needs a new baseline (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)),
Q46 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

Extend Model Image metadata with the selected upstream engine revision,
compiler/options, kernel and graph identities, shape/precision envelope,
tensor packing and workspace layout. These proposed fields refine the
existing compatibility manifest rather than create a second image format.
Compare the same exported engine on Linux and ModelOS for OS attribution,
with the same numerical acceptance, input work and resource budget (Q46 (the operator's instruction log (private))).
Optimized arithmetic needs a declared precision-appropriate independent
reference; the strict functional decoder's bitwise token checks alone cannot
qualify a changed backend's operators or model quality. Training requires
separate backward/update qualification; an inference port cannot supply it.

For every launch candidate, test the same compiled work, math, layouts and
load where feasible; separately report a fully tuned backend comparison when
those differ. Record graph creation/upload/update dependencies, fresh resource
bindings, executable state and ordering, completion, cancellation/drain and
teardown. A graph prepared on full Linux may be an input to ModelOS replay;
libcuda still does not execute inside ModelOS. Attention/GEMM/tensor-core,
paged-KV and multi-stream tests need real outputs, not API enumeration. The
[D1 fixture review](decisions-review.md#standard-cuda-operations-fixture-coverage-model-integration-pending)
records the positive small-workload results, the initial chain failure and
its separately accepted published-source follow-up. Qualification must extend to the actual model and resource
lifecycle, with separate library/shape/backend acceptance. The
[A18 qualification review](decisions-review.md#page-selection-oracle-narrow-the-admitted-claim)
requires a page-selection oracle that rejects the declared semantic wrong
mapping; current permutation/output equality is insufficient. This does not
assert a native miscompute or add deferred tenant-isolation work. Select
the candidate by measured end-to-end goodput and costs, including resident
resources and interference, rather than by kernel-launch count alone (Q45 (the operator's instruction log (private))).

## 8. GPU bring-up by record/replay and kexec

### 8.1 Common contract

The operator requested trying recording/replay and Linux-then-kexec approaches
(Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private))). L1/L2 are the current design's proposed recording boundaries.
The end product submits through the modified kernel driver or replacement
without libcuda or CUDA userspace (Q26 (the operator's instruction log (private))). A recorded userspace ioctl is an
observation of an RM operation, not a requirement to restore a character
device/ioctl layer inside ModelOS.

Normalize handles, device/channel IDs, GPU/CPU addresses, allocation results,
firmware-dependent values and output references into typed symbols. Rebind
them to resources acquired during replay. Trace operations carry dependencies,
expected replies, bounded waits, failure cleanup and permitted memory ranges.
Captured memory/register contents are not blindly trusted executable state.
Trace compatibility includes GPU identity/architecture, firmware/VBIOS,
driver/RM revision, reset state, object classes and image/code hashes.

Production GPU admission requires initialization, mappings, checked output and
completion, synchronization and cleanup. Ring wrap, cancellation and fault/
drain behavior need their own acceptance before declaring the complete service
qualified. L1's functional model result is accepted within its narrower tested
boundary. A GSP response or PCI enumeration alone is not launch acceptance.

### 8.2 Paths and acceptance boundaries

| Path | Preparation and ModelOS action | Required retained state / acceptance | Current evidence |
| --- | --- | --- | --- |
| L1: RM API | Record context/resource creation, mappings, cubin setup and submission memory on the full stack. Replay a workload-specific symbolic resource/submission plan through the built-in RM; retain RM, omit libcuda and user frontends. | Fresh bindings for handles/addresses/work tokens; checked persistent computation, release and free; token comparison for the pinned model. | **Demonstrated mechanism:** [L1](../gpu-serve/l1.md#qwen-acceptance-results-pass), 320/320 tokens, 441 GPU steps on one persistent CTA, no libcuda. Not generic replay, high-performance serving, concurrency or mature-backend acceptance. |
| L2: GSP RPC/MMIO | Record RM-to-GSP messages, replies, register accesses and the memory/DMA structures they reference. Replay the necessary state machine with matching firmware and a smaller control layer. | Dynamic replies, timers/IRQs, DMA addresses and reset/firmware state reconstructed safely. Any retained RM portion must be accounted for. | [Later native reductions](../gpu-serve/l2.md#continuation-removing-the-cpu-graphics-code-dependency) replace all three CPU graphics shadows and constructor/RTTI linkage while retaining GSP objects, live mappings/bootstrap/transport and teardown. Separate direct-doorbell and explicit-FECS variants also pass. The [boundary review](decisions-review.md#current-l2-boundary-replacement-code-size-and-packet-stability) separates actual replacement from packet stability; independent RM-free cold boot remains unqualified. |
| K1: Linux preparation, normal kexec shutdown | Prepare compatible image/state under Linux; quiesce devices, preserve selected RAM, enter ModelOS, reinitialize through its own device path. | Validate retained data; reconstruct driver objects, mappings and GPU contents as needed. Record actual shutdown/reset branches and include their cost in recovery time. | [K1 result](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token) passes weight/cubin integrity and first token after normal context release. The later [request-state acceptance](../gpu-serve/kexec.md#actual-request-state-continuation-through-k1) restores GPU KV/cursor without prefix replay. The [matched recovery review](decisions-review.md#d2-follow-up-linux-also-retains-request-state-across-kernel-replacement) adds a compatible Linux retention/kernel-replacement control and bounded pause measurements. Optimized/tuned recovery benefit remains unqualified; held-context K1 fails at GSP bootstrap. |
| K2: Linux preparation, live device-context adoption | Preserve compatible device/firmware context while changing kernels, with explicit old/new ownership transfer. | Retain all DMA-visible memory and translation dependencies; stop old owners; prove new RM/replayer adoption, stale-work exclusion and rollback behavior. | [Measured negative](../gpu-serve/kexec.md#2026-11-01-k2-precise-negative-result): skipping the producer NVIDIA shutdown callback leaves WPR2 up; fresh RM bootstrap rejects it before adoption. The old-handle query is never reached. Not a proof that adoption is impossible. |
| Resident data-plane handoff, no new RM | Resolve/load the selected engine in old Linux, preserve its GPU executor/mappings and parked command queue, then issue new whole requests from the kernel-only receiver. | Proven source probes, compatible queue descriptor and conservative retention; safe reclaim, image/generation compatibility and interrupted Request restore are separate acceptance. | The [independent DPS review](decisions-review.md#independently-checked-resident-dps-continuity-cost-and-admission-limits) checks all recorded arrays, matched TMA/compatibility timing and RAM-quarantine cost. Selected-engine continuity works; fresh RM lifecycle, full C2 service and strongest-baseline advantage remain unqualified (Q35 (the operator's instruction log (private)), Q49 (the operator's instruction log (private))). |

For L1/L2, fresh guest boot and compatible reset state are the initial replay
boundary. K is a separate experiment and must not inherit that fresh-reset
assumption. For both K variants, the post-handoff image remains kernel-only
(Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)), Q35 (the operator's instruction log (private))). K1 retaining bytes is useful, but does not establish
K2 retaining a live GPU context or zero-copy VRAM continuity.

### 8.3 Development platform and prior art

First GPU tests belong on g485 through the existing KVM/VFIO Workspace, with
both GPU and Thunderbolt assigned, as directed in Q27 (the operator's instruction log (private))–Q29 (the operator's instruction log (private)). The
[server-manage platform record](https://github.com/agent-sight/server-manage/blob/main/docs/configuration-decisions/2026-10-31-vfio-dev-template-g485.md)
documents template deployment and PCI enumeration. The subsequent
[ordinary Linux reference](../gpu-serve/README.md#step-1-ordinary-linux-reference--passed)
adds checked sm_120 computation. This supersedes the old design's statement
that GPU bring-up is planned only on dedicated bare metal. It does not prove
the final ModelOS GPU path or universal reset reliability.

The single-GPU experiment lock and host recovery policy belong to the platform
and GPU lanes; they are not the runtime tenant scheduler. This design lane
does not change host bindings, reset a device or start a guest. Known FLR and
Thunderbolt reset limitations remain in the platform record and
[feasibility report](../research/feasibility.md#rtx-5090-vfio-reset-defect).

[GPUReplay, ASPLOS 2022](https://par.nsf.gov/servlets/purl/10325027), Sections
1–3, is a close record/replay precedent for integrated client GPUs. ModelOS's
proposed distinction is symbolic NVIDIA/GSP bring-up plus dynamic persistent
serving and object lifecycle across kernel boundaries. That distinction needs
evidence; replay alone is not a new contribution or proof of C2.

## 9. Memory model and C2 persistence

### 9.1 Platform-specific placement

| Property | RTX 5090, discrete GPU | GB10, unified physical memory |
| --- | --- | --- |
| Physical accounting | Host DRAM and GPU VRAM are separate capacity budgets. Code/weights/KV/scratch and any staging copies are charged explicitly. | CPU and GPU consume shared physical capacity; count each physical allocation once, plus metadata/reservations. CUDA free memory and OS available memory are not additive pools. |
| Default proposed placement | Immutable code/weights and active KV in VRAM; CPU queue/control and bounded pinned staging in host RAM. Exact copies follow the chosen submission path. | Explicit node-owned allocations with declared CPU/GPU access, coherence and DMA attributes; no assumption that all allocation APIs are interchangeable. |
| Access contract | PCIe movement, pinned host mappings, ordering and device completion are explicit. A shared address value is not shared storage. | Shared DRAM does not imply coherent CPU/peripheral access to a CUDA-style device allocation. The modified RM/system-memory path needs its own platform validation. |
| Mapping lifetime | CPU kernel mapping, GPU VA and IOMMU ownership are tied to the allocation generation/device epoch. | Kernel/GPU/SMMU mappings and cache maintenance obey the actual platform contract; process-MM/SVA dependencies must be removed or replaced, not hidden behind a user process. |
| kexec/recovery | Preserved host RAM is not automatically preserved VRAM or a valid GPU context. Reload/rebind costs are measured. | Preserved physical model bytes still need validated mappings, ownership and device-context reconstruction/adoption. |

These are proposed placement contracts supporting the operator's unified-memory
interest and absence of a process VM service (Q1 (the operator's instruction log (private)), Q3 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)), Q24 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))).
The [memory evidence](../research/motivation-numbers.md#unified-memory-allocation-and-access-path-matter)
explains why GB200 HBM results cannot be copied to GB10. It also records that
Spark GPU passthrough is unsupported by NVIDIA. That does not cancel the
explicit g485-first direction; a later Spark execution method needs separate
acceptance (Q27 (the operator's instruction log (private))–Q29 (the operator's instruction log (private))).

At admission, a Request receives a stable, bounded KV/scratch arena or an
equivalently checked layout from the selected compiler. Mapping tables are
internal device mechanisms, not a process paging service. First implementation
uses direct arena bounds; any more elaborate KV layout must preserve the same
ownership and no-fault/no-swap contract. Model loading owns its buffers and
can release temporary copies explicitly. No universal permanent duplicated
weight size or extra-KV percentage is claimed.

### 9.2 Persistence contract

C2 separates three properties: retained **data**, reconstructed **execution
resources**, and continuously valid **device context**. The full target keeps
Model Instance lifetime independent of runtime/kernel lifetime; partial
implementation is labeled by the property actually demonstrated.

The proposed retained-state manifest contains image/compiler/layout hashes,
physical regions and lengths, schema version, model/adapter generations,
request token/KV extents, training checkpoint identifiers, RNG/cursors,
completion sequence, ownership counts, device epoch and integrity metadata.
It stores reconstructible identifiers/offsets, not live kernel locks, task
pointers, CPU virtual addresses or function pointers from the old image.

A planned handoff proceeds as follows:

1. Stop admissions and communicate the recovery boundary to the gateway.
2. Quiesce Requests/Jobs at declared boundaries and drain tenant GPU/NIC/DMA
   work. The first K2 design retains an idle compatible device context and its
   pinned firmware/control buffers, not tenant transfers in flight across the
   handoff. The selected executor must acknowledge quiescence: a persistent
   loop reaches safe idle, while graph work completes its outstanding fences.
   Unknown outstanding work prevents a clean-handoff claim.
3. Commit a versioned manifest only after its data and completion state are
   consistent. Reserve every referenced region in both kernels' memory maps.
4. Enter the new kernel; validate manifest/schema, images, integrity and platform
   compatibility before rebuilding ownership tables or exposing memory.
5. Reconstruct mappings/resources for K1, or validate/adopt the exact device
   epoch for K2. Invalidate stale descriptors and reconnect the gateway.
6. Resume only validated instances; otherwise fail closed and use an explicit
   reload/restart path with its own recovery timing.

KHO/LUO provide mechanisms for selected memory/resource handoff, not automatic
NVIDIA device adoption; the general source evidence is in
[feasibility](../research/feasibility.md#kexec-handover-and-live-update-orchestrator).
The version-specific [K report](../gpu-serve/kexec.md#versions-and-mechanism)
confirms KHO in Linux 6.18.57, with a different API from newer documentation.
Its stock-to-stock named-region RAM test passes. The later [receive-only trim
integration](../kernel-trim/README.md#kho-receiver-integration-2026-11-01) resolves
the former link failure at public Linux commit `ce804470d`: incoming FDT,
scratch allocation, page restore and named reservation revival remain, while
outgoing loading/serialization, debugfs and CMA/migration paths stay excluded.
The ordinary-Linux-to-trimmed-kernel test checks all 2097152 retained bytes,
then runs kernel-only workers. Its measured receiver has no test probe; the
warm verification uses a separate test image. This establishes the RAM receiver
mechanism without restoring user MM/VFS (Q24 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)), Q35 (the operator's instruction log (private))). GPU-profile
integration and actual model-state validation were prerequisites beyond this
RAM-only result, not properties established by it. The later K1 result below
adds bounded GPU reconstruction evidence; full C2/LUO remains unqualified.

The kexec lane's [separate receiver run](../gpu-serve/kexec.md#2026-11-01-receiver-link-and-stock-to-modelos-ram-acceptance)
also validates RAM handoff on its pinned receiver draft. Its image includes a
RAM-check initcall and has different source/configuration pins; it is not the
trim lane's probe-free measured ELF. Those RAM runs are separate from the
later [K1 GPU experiment](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token),
which checks transferred weights/cubin and reconstructs a first generated token.
The later [cache-state experiment](../gpu-serve/kexec.md#cache-state-attribution-and-corrected-gpu-default)
repairs the cold control: original cold used UC-minus while the warm path
inherited WC; explicit MTRR/PAT initialization gives WC on both paths without
restoring process VM. Earlier cold/warm startup contrasts must not support a
recovery advantage. The [decision review](decisions-review.md#launch-and-recovery-evidence-admission)
records the repeated measurements and their timing boundaries. The prototype
in that cache experiment reruns prefill and retains no KV/cursor. The later
[request-state experiment](../gpu-serve/kexec.md#actual-request-state-continuation-through-k1)
now restores actual KV/cursor into fresh GPU resources and checks successor
tokens. Its full-pause boundary and unmet target are recorded in the D1/D2
review. The [matched Linux follow-up](decisions-review.md#d2-follow-up-linux-also-retains-request-state-across-kernel-replacement)
now checks the same retained state and cubin across both kernel-replacement
paths, including a Linux root-packaging control. Linux also resumes without
prefix replay. ModelOS has a shorter observed pause for these profiles;
boot/config/frontend effects and the unoptimized engine bound that finding.
It does not meet C1's service-performance gate. Other engine variants, tuned recovery and job recovery remain open;
the external TCP follow-up below separately adds bounded Request delivery. [K2](../gpu-serve/kexec.md#2026-11-01-k2-precise-negative-result)
now has a precise negative at the fresh RM bootstrap guard, not an untested
adoption path or a returned old-handle control error. Full request/job recovery
and a driver-owned live-context adoption ABI remain open.

The [independently checked resident DPS path](decisions-review.md#independently-checked-resident-dps-continuity-cost-and-admission-limits)
adds selected-engine new-request execution across the kernel switch. It keeps
old GPU code/mappings and resolves the TMA helper before handoff, while the
receiver has no RM or libcuda. Its small queue descriptor and conservative
RAM quarantine implement a narrower contract than the proposed image/request/
epoch manifest above. Treat that manifest as future work; do not describe the
fixture as validated arbitrary Model Image replacement, safe GPU resource release,
interrupted DPS Request continuation or full C2 service acceptance (Q35 (the operator's instruction log (private))).

The [source-free RAM capacity follow-up](decisions-review.md#c2-capacity-follow-up-source-free-ram-reuse-with-a-surviving-gpu-instance)
now demonstrates selective RAM reuse while the same resident GPU instance
continues serving its bounded input suite. It snapshots old buddy-free pages,
protects new boot reservations and scratch, validates metadata, and returns
only eligible free ranges to the new allocator. Invalid metadata keeps the
old quarantine. This advances conservative whole-RAM retention; it does not
free old in-use GPU allocations or implement their lifecycle. Charge remaining
reservations explicitly and keep GPU resource release, interrupted Requests
and service recovery separate (Q35 (the operator's instruction log (private)), Q40 (the operator's instruction log (private)), Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))).

The [external TCP recovery follow-up](decisions-review.md#c2-external-tcp-follow-up-retained-requests-duplicate-suppression-and-a-linux-control)
now extends selected-engine continuity to six already-active Requests parked
at checked token boundaries. The client reconnects, deduplicates cached
sequence/token replay and receives correct newly generated suffixes; the
same-core full-Linux receiver also passes. The receiver commits cursor/budget
and output cache before sending, and tracks client ACK separately. This
implements bounded volatile sequence recovery, not durable exactly-once,
in-flight GPU-command recovery or driver/RM lifecycle adoption. Smaller
observed pause and slower subsequent command walls do not establish a tuned
service or OS advantage; retain full completion as well as first-new-token
timing. The tested request generation/layout is not arbitrary Model Image
upgrade compatibility (Q35 (the operator's instruction log (private)), Q40 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

Controlled runtime reinitialization is not recovery from arbitrary corruption
of the privileged kernel. After a panic or uncertain device writes, retained
mutable state is accepted only with a validated consistency boundary;
otherwise the node reloads/checkpoints or reports failure. Power loss destroys
ordinary DRAM retention. Durable training checkpoints and, later, replicated
state support node failover; local KHO does not replace them.

The gateway retains request identity and token sequence/acknowledgement state.
Reconnection can retry work, but cannot claim exactly-once token delivery
without a compatible durable/replicated acknowledgement protocol. The initial
proposal uses sequence-based duplicate suppression and explicit failed/resumed
states; it never silently presents a different model generation as a resumed
Request. The TCP follow-up implements the bounded volatile subset; durable
and generalized recovery remain proposed reliability semantics motivated by
Q9 (the operator's instruction log (private)), Q12 (the operator's instruction log (private)).

## 10. Deferred C3 design: spatial and temporal ownership

**Deferred by Q41 (the operator's instruction log (private)).** This section preserves the future multi-tenant proposal
and its evidence requirements. It does not impose isolation work on current
performance milestones. The current one-trusted-tenant runtime still needs
correct initialized extents, cancellation/drain and DMA/resource lifetimes;
whether a particular check helps that correctness or costs performance must be
reported explicitly. The remaining tenant-protection mechanisms apply when C3
is resumed, rather than being assumed present in the accepted L1 image.

### 10.1 Threat and trust boundary

The proposed first production threat model treats tenant prompts, token
budgets, training data, request timing and cancellation as untrusted. Only
validated Model Images and compiler-approved code enter the privileged node.
The compiler/verifier, Rust ownership core, explicit `unsafe`/FFI code,
modified driver, firmware and hardware form the trusted computing base.
Malicious native code is not admitted merely because it is packaged as a model.
This makes the request-level boundary in Q10 (the operator's instruction log (private)) concrete without claiming that
one address space isolates arbitrary kernel or firmware defects.

The load-time checker must establish the allowed tensor regions, offsets,
shape-dependent bounds, executable targets and submission resources for each
compiled operation. Runtime checks bind those operations to the actual tenant,
Request/Job generation, image generation, budget and device epoch. Trusted
library kernels need an equivalent validated access contract; “Rust core” does
not establish GPU memory safety. An unsupported operation rejects the image or
request rather than silently entering an unchecked path.

### 10.2 Required invariants

| Invariant | Consequence |
| --- | --- |
| Immutable sharing is explicit | Base weights/code and authorized prefix entries can be shared read-only; private KV, activations, adapters under update and gradients cannot be reused as another tenant's live state. |
| Every work item carries ownership and generation | Dispatch validates tenant, instance/request/job generation, arena extents and device epoch; stale handles cannot name new objects occupying the same slot. |
| Initialized extent bounds are separate from capacity | Decode cannot read KV that prefill failed to produce, even when the allocated address is in bounds. Failed admission/prefill cannot advance to decode. |
| Reference lifetime includes asynchronous users | CPU tasks, queued/executing GPU work, DMA/RDMA and NIC transmission references all retire before reclamation. A CPU cancellation flag is not proof that a transfer stopped. |
| Reuse requires quiescence | Generation checks reject stale logical work; outstanding DMA must also be drained, cancelled with acknowledgement or confined to quarantined storage. A generation increment alone cannot stop a stale physical write. |
| Unknown completion fails closed | Device timeout, abort or transport failure stops new submissions to affected resources; mappings stay pinned/quarantined until safe release or reset/recovery. |
| Recovery changes the epoch | The new owner cannot accept old descriptors, completions or output as current work; retained state is revalidated before publication. |

The request lifecycle in Section 4 and the C2 manifest use these same
invariants. A cancellation may become terminal for the client while resources
remain quarantined; accounting must expose both states. Quarantine consumes
capacity and triggers bounded admission/backpressure, not an unreported leak.
Once safe, buffers are initialized or sanitized before exposure to a new owner.

The [KV incident evidence](../research/motivation-numbers.md#cross-request-kv-exposure-primary-incident-and-advisories)
shows why bounds alone are insufficient. Tests need adversarial admission,
failed prefill, cancel/reuse races, delayed completion/DMA, wrong generations,
cache-key separation, malformed frames and recovery with stale work. Passing a
finite suite is evidence for the stated threat model, not a formal proof or
permission to claim arbitrary multi-tenant isolation.

## 11. Training domain: first concrete LoRA design

Production capability includes real training work rather than a placeholder
background loop (Q9 (the operator's instruction log (private))). The first proposed configuration is Qwen3-0.6B LoRA on
the same immutable base checkpoint as the CPU reference, beginning on RTX 5090
under the required g485 development path (Q20 (the operator's instruction log (private)), Q25 (the operator's instruction log (private)), Q27 (the operator's instruction log (private))–Q29 (the operator's instruction log (private))).

**Proposed first implementation:** frozen BF16 base matrices; LoRA on the
query and value projections; FP32 adapter master parameters, gradients and
AdamW state. A Job specifies rank, sequence shape, microbatch and accumulation
settings; those numeric choices are not yet qualified by a repository training
run and are not promised here. The image manifest must establish their actual
memory needs and checked forward/backward support before admission. This
preserves a concrete ownership/update design without treating an invented
recipe as measured training capacity.

The gateway supplies tenant-authorized token/label batches and a reproducible
dataset cursor. It does not run the training computation. A Job owns input
buffers, activations or declared recomputation state, low-rank parameters,
gradients, optimizer state, RNG and step counter. Shared base weights stay
immutable. The load-time backend must supply checked forward, backward,
gradient accumulation and optimizer kernels without a user-space framework in
ModelOS (Q14 (the operator's instruction log (private)), Q26 (the operator's instruction log (private))); inference-only backend support does not complete this.

At each microbatch boundary, the scheduler may yield the Job to inference.
Partial gradients remain Job-owned. An optimizer commit publishes a complete
step generation only after all participating updates finish. A checkpoint
contains adapter parameters, optimizer state, RNG and data cursor from the
same committed step; cancellation either finishes that commit or restores the
previous one. There is no half-updated checkpoint presented as resumable.

Publishing an adapter creates an immutable adapter generation. A serving
Request retains one adapter generation for its entire token sequence; training
never modifies that generation in place. New requests can use the new adapter
after validated publication, while old requests drain before its predecessor
is reclaimed. Prefix sharing includes the adapter generation in its identity.

Numerical acceptance compares loss, gradients, updates and resumed execution
against a pinned independent framework reference outside ModelOS. The Job
configuration records learning rate, AdamW coefficients/epsilon/decay, seeds,
batch order and precision. Loss, gradient and update tolerances must come from
a declared precision/reference study before qualification; the repository has
no LoRA measurements supporting the previous draft's numerical thresholds.
They are withdrawn rather than reused from unrelated CPU forward tests. A
real step must change the adapter and pass reload/checkpoint-resume comparison.
Training and inference then run together under
the C1 workload; isolated training throughput alone does not establish C1.

## 12. Claims and evaluation contract

The architecture is the operator's objective (Q8 (the operator's instruction log (private))–Q11 (the operator's instruction log (private)), Q24 (the operator's instruction log (private))); C1–C3 are
research claims to test, not operator promises of a performance outcome.
The [test plan](../test-plan.md) owns test implementation and acceptance
records (Q36 (the operator's instruction log (private))); this proposal does not edit it or report unrun suites.

| Claim | Testable statement and decisive comparison | Failure / partial result |
| --- | --- | --- |
| C1: model-native resource ownership | Higher SLO-constrained serving/background work efficiency from joint resource ownership. Compare tuned Linux plus the **same core, model code, numerical semantics, request protocol, capacity and admission envelope**; then compare current optimized vLLM/SGLang/TRT-LLM as service references. Measure P99 TTFT/ITL, goodput, training progress, CPU, memory and energy. | A megakernel-only improvement, lower application CPU with higher total CPU, or an unmatched batch/capacity result does not establish the OS claim. A matching/winning Linux control is a negative result for that condition. |
| C2: persistent model-object lifetime | Validated instance/request/job data survive controlled reinitialization and planned kernel handoff; measure total pause and resumed correctness. Separate K1 data retention/reconstruction from K2 live-context adoption. Compare like timing boundaries with reload and compatible checkpoint/restore alternatives. | Retained bytes alone are partial; lost GPU context is reported. No fixed extra-KV percentage or “minutes to seconds” improvement is inferred from unrelated models/engines. |
| C3: request isolation in one privileged address space — deferred by Q41 (the operator's instruction log (private)) | Future load-time checking plus runtime ownership prevents cross-request/tenant spatial and temporal state access within the stated TCB. Future evaluation compares faults/races and paired overhead using identical kernels/workloads. | No current C3 claim or performance gate. Ordinary token correctness, Rust compilation and bounds-only checks would still be insufficient if C3 resumes. |

The initial workload matrix retains the existing design: Qwen3-0.6B,
Llama-3.2-1B and Qwen3-8B on RTX 5090; Qwen3-30B-A3B on GB10; variable-length
real request traces such as BurstGPT; and background LoRA. Model/precision/
context/platform combinations become qualified separately. The first working
CPU configuration is a control and integration artifact, not evidence of all
these workloads (Q9 (the operator's instruction log (private)), Q20 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)), Q25 (the operator's instruction log (private))).

Use literature for known motivation numbers (Q22 (the operator's instruction log (private))); measure current artifact
behavior, missing attribution and acceptance. A run records source/config/
firmware/image hashes, kernel/backend versions, tokenization, prompt/output
lengths, concurrency, arrival trace/rate, tuning, warm/cold state, load boundaries
and rejected requests. Repeated independent runs and appropriate uncertainty
are required for performance claims; single shared-host boot/service samples
remain functional observations.

ServerlessLLM/BlitzScale are loading/scaling precedents; Caladan-style policies
and LithOS are scheduling precedents where compatible artifacts permit fair
comparison. They do not all become mandatory reimplementations. The
[competitor matrix](../research/competitors.md) records actual author baselines
and reproducibility limits. The same-backend Linux comparison is essential to
separate OS contribution from a changed execution engine.

## 13. Milestones and evidence-backed status

This table refines, rather than discards, the current M0–M4 roadmap. M1's
working C CPU service, Rust boot entry and future Rust/GPU runtime are separate
deliverables. **In progress** identifies an incomplete selected track; it does
not assert that a process is currently running. **Blocked** identifies a
specific unmet dependency, not abandonment of the goal.

| Milestone | Status at snapshot | Evidence and remaining boundary |
| --- | --- | --- |
| M0: literature and baseline map | **Done** for the published survey; gaps remain explicit. | [Research index](../research/README.md), [competitors](../research/competitors.md), [numbers](../research/motivation-numbers.md). No target-specific OS residual fabricated. |
| M0: source-trimmed kernel and Rust entry | **Done** for the tested no-GPU profiles. | [Trim current result](../kernel-trim/README.md#trim-checkpoint-before-the-runnable-gpu-test), [publication boot](../kernel-trim/forks/publication-boot.log). Four CPL-0/mm-none workers and actual source/ELF audits; not GPU operation. |
| M0: public source/build pins | **Done** for the recorded rebuild profiles; advancing branch heads are separate observations. | [Publication](../kernel-trim/README.md#public-fork-publication-quote-30), [sources.env](../../kernel/sources.env). Publication and no-GPU rebuild are distinct from hardware execution (Q30 (the operator's instruction log (private))). |
| CPU serving functional checkpoint | **PASS for the synchronized-source full run; earlier failures retained.** | The [late CPU closure](decisions-review.md#late-cpu-closure-clean-synchronized-source-and-full-acceptance) records all CPU suites passing at their exact tested project/serving pins, with the serving image's own static and numerical/lifecycle acceptance. No GPU or performance result is inherited (Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)), Q36 (the operator's instruction log (private))). |
| GPU development platform | **Done** for deployed template, passthrough enumeration and reference computation. | [Read-only infrastructure record](https://github.com/agent-sight/server-manage/blob/main/docs/configuration-decisions/2026-10-31-vfio-dev-template-g485.md), [reference result](../gpu-serve/reference-result.json). Ordinary Linux, not ModelOS (Q27 (the operator's instruction log (private))–Q29 (the operator's instruction log (private))). |
| M1: Rust core plus qualified target GPU engine | **In progress**: selected DPS has bounded native B1 model acceptance and a same-cubin Linux submission/completion control. Rust core and same-core service integration remain unmet; the standard-kernel Graph fallback remains eligible (Q48 (the operator's instruction log (private)), Q49 (the operator's instruction log (private))). | [Backend audit](../research/feasibility.md#megakernel-backends-and-the-target-gpus), [GPU report](../gpu-serve/README.md#l1-and-l2-recordreplay). The [native qualification review](decisions-review.md#q49-selected-dps-now-runs-natively-with-a-bounded-same-cubin-control) records the accepted variant and remaining service/state boundaries. Neither this nor a Rust boot hook completes the same-core/backend service milestone (Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private))). |
| M2 prerequisite: L1 RM-level mechanism | **Done** for the pinned functional single-CTA workload. | [L1 report](../gpu-serve/l1.md#qwen-acceptance-results-pass), [independent token check](../gpu-serve/l1-qwen-checked.json): kernel-only replay, 320/320 output tokens, 441 persistent steps, release/free and guest teardown. No libcuda or CPU inference fallback (Q26 (the operator's instruction log (private)), Q32 (the operator's instruction log (private))–Q34 (the operator's instruction log (private))). |
| L1 reusable replay follow-up | **Done** within the bounded resource-table/workload format. | [Follow-up report](../gpu-serve/l1.md#follow-up-1-reusable-resource-replay-and-two-guest-configurations), [matrix manifest](../gpu-serve/l1-replay-matrix.json): the same binary/resource trace matches 320/320 tokens in each guest configuration with changed memory placement. This expands binding evidence, not generic CUDA/graph coverage. |
| M2: complete GPU service and launch selection | **Partial functional acceptance; performance selection in progress.** | [GPU/TCP acceptance](../gpu-serve/l1.md#tcp-acceptance-and-remaining-work) passes token/concurrency/cancel/reuse and its own static audit; [recorded graph](../gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed) passes the bounded model workload. These are separate images. Ordinary tensor-core/attention/concurrent-queue fixtures pass; paged output consistency passes but independent page-selection qualification remains limited by A18. Efficient parallel/mature-model-backend integration and matched service-level persistent/graph/device-graph/hybrid performance remain open under Q45 (the operator's instruction log (private)). |
| L2: measured RM replacement | **CPU graphics-shadow/linkage replacement demonstrated; independent RM-free bootstrap open.** | [Current boundary review](decisions-review.md#current-l2-boundary-replacement-code-size-and-packet-stability): all three CPU graphics shadows and their linkage are replaced; separate doorbell/FECS variants pass checked cubin/2D/root-free gates. Named-text reduction has a bounded denominator; GSP allocations/bootstrap/mappings/transport remain. Packet equality is not RM removal or a steady-state speedup (Q32 (the operator's instruction log (private))–Q34 (the operator's instruction log (private))). |
| Direct-RM hardware fixture | **In progress**: implementation, fixture parsing, no-GPU boot and public forks published; hardware acceptance pending. | [Trim handoff](../kernel-trim/README.md#runnable-direct-rm-test-and-serve-lane-handoff). The 1025-write ring-wrap test is expected, not observed; L1's separate 441-step result cannot pass it by substitution (Q26 (the operator's instruction log (private)), Q30 (the operator's instruction log (private))). |
| M3 prerequisite: KHO RAM continuity into a trimmed receiver | **Done** for stock control and ordinary-Linux-to-trimmed-receiver RAM tests. | [Trim integration](../kernel-trim/README.md#kho-receiver-integration-2026-11-01), [warm JSON](../kernel-trim/kho/warm-result.json), [entry audit](../kernel-trim/kho/receiver-entry.json). All 2097152 bytes checked; no model/GPU involved (Q35 (the operator's instruction log (private))). |
| M3: ModelOS GPU K1/K2 and C2 | **K1 and resident selected-engine continuity pass within separate scopes; fresh-RM K2 remains negative; full C2 is in progress.** | [K1](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token) validates retained weights/cubin and checked first token after context release. [K2](../gpu-serve/kexec.md#2026-11-01-k2-precise-negative-result) fails at WPR2 bootstrap before adoption. Bounded KV/cursor continuation now passes in the [request-state experiment](../gpu-serve/kexec.md#actual-request-state-continuation-through-k1); the [matched Linux review](decisions-review.md#d2-follow-up-linux-also-retains-request-state-across-kernel-replacement) adds a functional-backend retention/pause control with root-packaging evidence; the [resident DPS review](decisions-review.md#independently-checked-resident-dps-continuity-cost-and-admission-limits) now adds selected-engine new-request continuity and its ownership/timing limits. The [sequenced TCP review](decisions-review.md#c2-external-tcp-follow-up-retained-requests-duplicate-suppression-and-a-linux-control) now adds cooperative six-Request continuation and client delivery. Tuned service benefit, arbitrary crash/job recovery, repeated handoff and GPU resource release remain unqualified (Q35 (the operator's instruction log (private))). |
| M3: C3 spatial/temporal protection | **Deferred** by Q41 (the operator's instruction log (private)); not a current performance milestone dependency. | [CPU domain scope](../minimal-serve/README.md#what-remains-for-the-gpu-path), [incident evidence](../research/motivation-numbers.md#cross-request-kv-exposure-primary-incident-and-advisories). Checked GPU code and asynchronous ownership evidence would be needed to resume the isolation claim. |
| Unified CPU acceptance | **Latest full run FAIL at serving source consistency; unit/kernel PASS.** | [Late summary](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-summary.md), [source provenance](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-030716Z-2750891/source-provenance.json). Serving static/runtime checks were not reached; serve/trim own a matching source/pin publication and rerun. No GPU was accessed by that CPU test run (Q36 (the operator's instruction log (private))). |
| M4: real LoRA, mixed workloads, soak and failover | **Blocked** on GPU forward/backward, checkpoint and correct resource/recovery paths; isolation is not a current prerequisite (Q41 (the operator's instruction log (private))). | Section 11 is a proposed first design; current [CPU report](../minimal-serve/README.md#what-remains-for-the-gpu-path) and [research gaps](../research/README.md#evidence-still-missing) contain no completed training/failover result. The four-Spark goal remains future work (Q9 (the operator's instruction log (private))). |

As other lanes publish further L1/L2/K and test artifacts, the coordinator can update this table
from their recorded results. No lane's working tree or GPU is required to
adopt the design text, and this proposal creates no competing runtime or
experiment (Q37 (the operator's instruction log (private))).

## 14. Risks and open engineering questions

- **Backend feasibility.** A compiler may support datacenter Blackwell without
  supporting RTX/GB10 instructions, model features or the kernel-only loader.
  L1 proves the selected custom SM120 workload works, not mature compiler or
  GB10 qualification. Training/backward support is not implied by decode.
- **Replay completeness and compatibility.** CPU-written submission memory,
  asynchronous GSP behavior, hidden allocation and firmware dependencies may
  defeat a general reduced trace. L1's workload-specific replay is demonstrated
  while retaining RM; L2 still has no executable RM-free replay. The measurable
  question is which RM functions/linked bytes a working L2 replayer replaces,
  not whether trace capture alone looks small. Neither outcome authorizes
  silently retaining libcuda (Q26 (the operator's instruction log (private))).
- **Kexec safety.** Driver shutdown, IOMMU teardown, active DMA, firmware state
  and crash consistency can invalidate retained objects. K2 may remain
  infeasible; report that result without relabeling K1 as context continuity.
- **Isolation and fault containment.** An error in trusted native code or
  firmware can corrupt the node. Load-time verification must cover actual
  generated code and layouts, not just a high-level graph. Prototype hardening
  reductions and no-reclaim allocation paths need production review.
- **Allocator forward progress.** The trim report records that no-fail callers
  can wait indefinitely without reclaim. Reserved emergency capacity, bounded
  admissions and replacing such callers are proposed remedies; a small boot
  footprint does not certify pressure/recovery behavior.
- **Causal benefit.** Tuned Linux with the same execution backend may match
  ModelOS. Queue capacity, protocol and graph/code changes can dominate tails.
  Keep negative results and total resource costs visible.
- **Production coverage.** Longer contexts, numerical edge cases, tokenizer
  compatibility, multi-tenant protocol/authentication, training durability,
  power/thermal variation and long-term operation remain beyond current
  functional checks. CPU prototype throughput is not a GPU production SLO.
- **Platform/recovery coupling.** g485 passthrough is now evidenced, but FLR
  failures can still require host recovery. Spark passthrough support does not
  follow from the desktop result. The design must not assume safe automatic
  recovery on either platform without its own evidence.

The earlier draft's venue-timing remark is not a technical acceptance criterion.
No publication deadline is inferred from it; claims are governed by evidence.

## 15. Recorded decisions and operator questions

**No operator answer is currently required.** Since the original proposal,
Q40 (the operator's instruction log (private)) delegates these choices to coordinator: read the evidence, decide, record and
continue. The [canonical decisions](../history/design-2026-11-01.md#15-decisions-taken-2026-11-01)
are authoritative; this lane records their effect and proposes evidence-based
updates for the coordinator's review. Only the coordinator changes that design, by targeted
modifications with evidence and reversal conditions (Q37 (the operator's instruction log (private)), Q44 (the operator's instruction log (private))).

| Original question | Direction and research tension | Recorded decision / evidence still required |
| --- | --- | --- |
| Does load-time megakernel execution allow ancillary kernels? | Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)); no qualified whole-model inference/training backend yet. | D1 permits a checked load-time kernel set with separate stages. Current Section 0 prefers a qualified mature framework, otherwise standard fast kernels under CUDA Graph (Q48 (the operator's instruction log (private))); qualify the selected engine's actual scope. Reverse through the coordinator's recorded process when new support or performance evidence changes the choice (Q40 (the operator's instruction log (private))). |
| Is retained data plus reconstructed execution the first C2 delivery? | Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private)); fresh-RM K2 fails, while resident DPS now preserves a working GPU data plane. | D2 selects K1 retained data/reconstruction first and K2 context adoption separately. Full C2 is not complete from RAM retention alone. A working K2 with measured resume time is the recorded reversal condition. |
| How does the later GB10 phase execute? | Q21 (the operator's instruction log (private)), Q22 (the operator's instruction log (private)), Q27 (the operator's instruction log (private))–Q29 (the operator's instruction log (private)); Spark passthrough is unsupported by the cited vendor evidence. | D3 selects native-host ModelOS for GB10, with a separate arm64/memory qualification; g485 passthrough remains the development path. An accepted Spark passthrough method could reverse that choice. This document authorizes no host change. |
| What is the initial isolation threat model? | Q9 (the operator's instruction log (private))–Q11 (the operator's instruction log (private)); Q41 (the operator's instruction log (private)) removes isolation from current requirements. | The canonical Section 0 relaxes D4 to one trusted tenant; multi-tenant protection is deferred. D4's future validated-image contract and the unrun C3 evidence remain documented, not current gates. |
| Which numerical targets become release criteria? | Q16 (the operator's instruction log (private)), Q19 (the operator's instruction log (private)), Q36 (the operator's instruction log (private)); adopted Section 0 and the current task make >=1.3x binding under Q40 (the operator's instruction log (private))–Q41 (the operator's instruction log (private)). | Keep the performance gate and sourced functional regressions; label both as targets, not gains already measured. The fetched canonical D5 still contains older targets, so [the decisions review](decisions-review.md#d5-binding-performance-acceptance) identifies the specific reconciliation needed from coordinator. |

The [question-by-question review](review-notes.md#2-the-five-previously-operator-facing-questions)
records the adopted decisions, reversal evidence and remaining engineering
work. No quote forces an operator escalation for these choices after Q40 (the operator's instruction log (private)).
A failed static audit or missing GPU test remains an implementation task.

## 16. OSDI form, artifact contract and audit loop

The [paper outline](paper-outline.md) follows the adopted
[OSDI contract](../history/design-2026-11-01.md#16-osdi-form-and-artifact-contract-quotes-42-43)
under Q42 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)). Its contribution candidates are the model-native OS boundary
with measured performance, no-libcuda GPU bring-up/replay, and model-state
lifetime with checked recovery. These are contribution plans with explicit
decisive experiments, not three completed research results. Deferred isolation
C3 is not the third paper contribution.

The artifact must expose documented build/run commands, exact source/config/
firmware/model pins, recording/compilation inputs, executable test entry points,
machine-readable results and bounded raw evidence. Public source is necessary;
independent reproduction of CPU serving and the qualified GPU paths is the
usability evidence. Missing hardware support and prerequisite failures are
reported explicitly, rather than converted to pass results (Q42 (the operator's instruction log (private))).

Tested snapshots are recorded per artifact: the trim source-only export is
distinct from the full application fork, and a moving public branch head is
not an accepted rebuild pin. The current exporter records 17 core commits,
or 18 with receive-only KHO, against the upstream tag; the
[artifact review](decisions-review.md#reproduction-and-pin-policy-proposed-for-adoption)
links exact tree IDs, measurements and publication correspondence. The latest
public CPU rebuild is incremental and not byte-identical; earlier equivalence
proofs and independent tests retain their own pins. A changed source/config/
backend pin needs its affected image audit and
payload rerun. No CPU trim build certifies another graph, GPU/TCP or Kexec
image (Q30 (the operator's instruction log (private)), Q42 (the operator's instruction log (private))–Q44 (the operator's instruction log (private))).

The engineering-audit loop maps each design requirement to its implementation
owner, pinned artifact and test result; deviations are reported, fixed by that
owner or resolved by the coordinator's targeted design decision, then re-audited
(Q43 (the operator's instruction log (private)), Q44 (the operator's instruction log (private))). This lane owns proposals only. The [decisions review](decisions-review.md)
records stale canonical statements and the evidence that would change each
decision; it does not edit another lane's implementation or canonical files.
The [published audit](../audit/README.md) records the present owner/deviation
map, including image-admission/failure-cleanup gaps and published performance-
metric issues. CPU source/bootstrap and static-audit defects now have
independent closure evidence; their earlier failures remain historical. Its source findings are not GPU
fault tests; successful L1 execution does not close those separate cases.

## Direction references

Each reference opens the governing numbered list. The number, rather than a
lane's paraphrase, identifies the operator direction. Current engineering
proposals and externally verified facts are labeled separately above.
