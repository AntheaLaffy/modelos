# ModelOS paper outline

Working outline for Claude, following canonical
[Section 16](../design.md#16-osdi-form-and-artifact-contract-quotes-42-43) and
[Q42]–[Q43]. This is not a completed paper or evidence of venue acceptance.
Repository evidence snapshot:
[`41ae219`](https://github.com/yunwei37/modelos/tree/41ae219bd093a982ff0bacd4314c131a6e828343),
read on 2026-11-01. [Decisions review](decisions-review.md) records policy,
counterevidence and canonical sentences needing targeted updates.

The binding target is **at least 1.3x** on the selected primary metric against
the strongest eligible same-hardware baseline, from canonical
[Section 0](../design.md#0-performance-focus-quote-41-2026-11-01) and this task.
It is not an achieved result. Isolation C3 is deferred under [Q41]; the third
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
ordinary-Linux-to-trimmed-kernel experiment preserves and checks **2097152
bytes** of RAM across kexec. A later K1 experiment transfers checked model
weights/cubin and reconstructs GPU execution to a reference first token after
releasing the old context. These establish bounded mechanisms; they do not
establish production performance or full request/job-state recovery. The
evaluation compares tuned serving engines, mature GPU backends
and a Linux control with the same execution core, separating backend gains from
the OS contribution. It also compares persistent and graph-based execution and
measures reconstruction from retained model objects. The performance acceptance
target is at least **1.3x** over the strongest eligible baseline; that target
has not been demonstrated.

Abstract evidence: [L1 acceptance](../gpu-serve/l1.md#qwen-acceptance-results-pass),
[checked tokens](../gpu-serve/l1-qwen-checked.json),
[trim warm handoff](../kernel-trim/kho/warm-result.json),
[K1 first-token result](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token);
target source above.
Before submission, replace planned-evaluation wording with actual results and
their qualified scope. Do not fill a missing result with an estimated speedup.

## Thesis and contribution contract

**Thesis.** For a machine dedicated to models, make model execution objects the
OS's owners rather than implementing those owners above a process boundary.
This is the architectural proposal under [Q8]–[Q10], [Q24]. Its value must be
shown against strong alternatives; a small kernel image, ring-0 execution or
fused kernels alone does not establish that value.

| Contribution candidate from canonical Section 16 | Mechanism and falsifiable claim | Decisive experiment | Current evidence / rejection condition |
| --- | --- | --- | --- |
| Model-native OS boundary | One ownership/scheduling path for model instances, requests and jobs improves useful work at a fixed serving contract. | Best-tuned engine/backend comparison for the binding performance target, plus Linux/tuned Linux/ModelOS with the same core and compiled kernels; mix inference with real checked LoRA and measure total machine costs. | CPU ownership/functional tests exist; matched performance and training do not. If gains vanish with the same backend or stronger tuning, report that negative OS result. |
| GPU bring-up by symbolic record/replay without libcuda | Reconstruct resources with fresh bindings and execute checked model work in the kernel-only image; compare retained-RM L1, reduced-control L2 and prepared-state K boundaries. | Fresh replay across the declared placement/configuration envelope, complete numerics and lifecycle; exercise graph/standard-kernel coverage; for L2, working RM-free output followed by matched linked-image/RM accounting. | L1 works. L2 runs checked native cubins with small host-diagnostic removals but retains RM bootstrap/compute services. Graph support, general RM-free replay and full GPU serving remain pending. |
| Model state as an OS object, architectural C2 | Valid model state outlives runtime/kernel execution and can reconstruct useful work with a measured pause. | Actual retained weight/code/layout/KV or job-state manifest, checked continuation and matched cold/reload controls. Separate K1 reconstruction from K2 context adoption. | RAM and bounded K1 weight/cubin-to-first-token reconstruction pass. K2 fails at WPR2 bootstrap before adoption. Full request/job-state continuity and a controlled recovery gain remain unqualified. |

The first contribution needs both a practically competitive result and causal
attribution. The replay contribution must be distinguished from compiling a
custom kernel or replaying a fixed pointer tape. The state contribution must
show semantics after recovery, not merely the continued existence of bytes.
Closest-work comparisons come from the [competitor matrix](../research/competitors.md)
and [prior-work analysis](../research/prior-work-bpf-gpu-server.md); reuse their
baseline and scope limitations. No “first system” claim is justified here.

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
and [protocol JSON](../test-results/2026-11-01-performance.json) define the broad
acceptance matrix. They explicitly say **NOT RUN**. The
[CPU summary](../test-results/2026-11-01-summary.md) reports functional passes
but overall serving static-audit failure; the test lane has not rerun a GPU.

The perf lane's exploratory files were also read, without running them, in
`yunwei356/modelos-vfio` at checkout HEAD
`7e71dd5ebc9a4b8797af9ae0e4da14f63fe4d0ce`. At read time `docs/perf/` and
`serve/perf/` were **untracked** and no perf README/matrix was published.
Consequently the mapping below is provisional, not a citation to an accepted
benchmark or a claim that any named engine passed. Exact source fingerprints:

| Read-only perf input | Location for the mapped protocol | SHA256 |
| --- | --- | --- |
| `serve/perf/bench.py` | `serving`, `eager`, `request`, `summarize` | `d861cc013fb965f8d81c7c7683a1c936ac3ecf3b5d84e6dc3d02620848cd55e6` |
| `serve/perf/megakernel.py` | `run`, numerical checks and backend boundary manifest | `408a6a148a0388a3e76dbe8170482471340715abe93cbdf1551863451d2e71ee` |
| `serve/perf/trace.py` | GPU-interval union and per-step activity summary | `ea132c1af737e8f404d88c2c6d493787c942b6a94ccc12ae025a843a0e87c961` |

These hashes identify inspected draft inputs, not reproducible published Git
objects. Replace this provisional provenance with the perf lane's pinned
report/manifest links after its owner commits them. Never stage those files
from this lane or reuse unreviewed live metrics as paper results.

### Two complementary matrices

All values below are **protocol choices**, not observed performance. Perf
values come from the fingerprinted functions above; acceptance values come
from the linked test-plan performance table and metric definitions.

| Layer | Existing axes and boundaries | Paper use / gap to close |
| --- | --- | --- |
| Perf exploratory serving sweep | RTX 5090/Qwen3-0.6B; vLLM, SGLang, TRT-LLM; prompt/output lengths `(32,32)`, `(128,128)`, `(512,128)`; synchronized batches `1,4,16,64`; three repeats. | Establish supported configurations, tuning and candidate bottlenecks. Closed-loop batches are not the offered-load/SLO experiment. Require owner-published correctness and run status. |
| Perf exploratory offered loads | Equally spaced arrivals at `8,32,128` requests/s with the harness's request/timestamp records. | Diagnostic fixed loads; not substitutes for calibrated fractions of strongest-baseline capacity. Preserve client dispatch delay and authoritative token counts. |
| Perf specialized backend/control | Linux specialized SM120 Qwen kernel and eager control; same prompt/output shapes, but the specialized adapter is batch-one, non-HTTP greedy ID delivery, and declares no continuous batching/LoRA. | Qualify numerics and separate code/backend potential from HTTP service performance. This research kernel is not automatically the selected mature backend. |
| Committed acceptance platform/workload matrix | RTX 5090 with Qwen3-0.6B, Llama-3.2-1B, Qwen3-8B; GB10 with Qwen3-30B-A3B; same-core Linux, tuned Linux and ModelOS, strong engines and a mature megakernel; fixed prompts and pinned BurstGPT; inference alone/with LoRA. | Decides the qualified workload envelope. Native GB10, larger models, LoRA and same-core implementations are prerequisites, not completed rows. |
| Committed acceptance sampling | Offered load at `25%,50%,75%,90%` of tuned-Linux isolated capacity; five independent paired repetitions; `1000` warmup then `10000` offered arrivals; seed `0`; plan reports **2240 logical cells**. | These are planned cells, not executed experiments. Retain every unsupported/not-run cell and failed/rejected request; do not derive a completed coverage count from this table. |
| Committed launch ablation | The test plan separately crosses persistent/host-graph/device-graph/hybrid with the same-core systems and workload axes: **3840 logical launch cells, all not run**. | Do not add these to the primary matrix as executed runs. Shared cells require identical frozen manifests; required standard-operation coverage remains pending until implemented and checked. |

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

### Evaluation questions and decisive records

| Question | Perf lane matrix / data | Test-plan mapping and conclusion rule |
| --- | --- | --- |
| Is ModelOS practically faster? | Owner-published tuned vLLM/SGLang/TRT-LLM and qualified mature-backend rows, followed by the same workload under ModelOS. | `performance`: strongest-baseline serving-goodput or training-step-time ratio must meet the binding **1.3x target**. Report all paired runs and uncertainty; do not choose only successful cells after the fact. |
| What is the OS contribution? | Matched core, cubins/math, capacity/admission and protocol across Linux, tuned Linux and ModelOS. | `performance`, plus CPU `unit/kernel/integration` correctness prerequisites. Backend-only gains do not establish the OS claim; a winning Linux control is a valid negative result. |
| Which execution mechanism wins, and why? | [Q45] persistent, CUDA Graph, device-side graph and persistent+graph, with standard-operation coverage and separate uninstrumented timing/activity traces. | Extend the owner-qualified GPU execution/performance records; no existing GPU wrapper automatically passes graph support. Compare launch gaps, busy intervals, memory traffic, CPU work, synchronization and retained resources. |
| Does replay reconstruct resources correctly? | L1 resource/placement matrix; future graph-operation and failure/release coverage; L2 standalone replayer with matched full-RM control. | `gpu-l1` exact reference arrays and lifecycle; `gpu-l2` real RM-free output. Report linked text/data/bss/full image and firmware separately; capture volume is not RM removal. |
| Does retained model state resume useful work? | Real object manifest, reconstructed resources and first checked output; native GB10 memory/capacity where qualified. | `gpu-k1` measured kexec-to-checked-token interval with retained-state integrity; compare cold/reload. K2 adoption remains independent. RAM-only KHO cannot pass it. |
| Do mixed work and accounting remain correct? | LoRA loss/gradient/update and checkpoint reference, then inference+training at the frozen serving SLO. | Training-owner acceptance and `performance`; current domain cancel/balance regressions are CPU prerequisites. LoRA adapter serving is not optimizer training; unsupported training cells stay explicit. |
| Can another contributor reproduce the artifact? | Public pins, manifests, documented command set, trace compiler and replay tools. | Clean source reconstruction, full common static audit and actual guest/runtime checks, followed by independent reproduction. Use [Q43]'s audit loop to fix or record deviations. |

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
| F1: ownership and execution boundary | What moves from process/runtime policy into ModelOS; gateway, builder, model objects and device ownership. | Design and actual call-path/config/source inventory. Draw the proposed architecture with implemented versus pending paths marked; do not depict an implemented Rust core or graph path prematurely. |
| F2: optimized baseline token critical path | Where small-model time remains after normal tuning. | Perf-owner uninstrumented token times plus separately captured CPU/CUDA/device intervals, launch gaps, memory transfers and transaction counters. Published breakdown pending. |
| F3: strongest-baseline goodput/latency curves | Whether the binding performance target holds under offered load. | Per-request timestamps/token counts, errors/rejects, frozen SLO, tuning and repetition manifests for all eligible systems; **1.3x reference line is a target**, not a measured bar. |
| F4: same-backend ablation | Separate model-kernel gains from OS effects. | Identical core/cubin/math and work on Linux, tuned Linux and ModelOS; goodput, latency, total CPU and energy. Missing qualified same-core implementations. |
| F5: launch-mechanism comparison | Whether persistent, graph, device-graph or hybrid execution is better for each shape/load. | Correctness-qualified matched execution variants; activity intervals, kernel occupancy/resource use, host work and goodput. Current L1 is a functional persistent point only. |
| F6: replay reconstruction and RM boundary | Supported symbolic bindings and the actual cost/reduction of each replay boundary. | L1 manifests; L2's checked diagnostic-removal variants with linked-byte/function accounting, firmware separate. Independent RM-free bootstrap replacement remains zero; diagnostic shrinkage is not bootstrap replacement. |
| F7: retained model-object recovery timeline | K1 reconstruction versus matched cold reload; K2 failure stage or adoption if later demonstrated. | Existing K1 first-token timestamps/weight/cubin hashes supply a functional annotation only. Full KV/checkpoint continuation and matched image/device-state recovery data are still needed. Show K2's measured bootstrap negative separately. |
| F8: mixed inference/training tradeoff | Useful training progress at the same inference contract. | Checked optimizer updates, inference goodput/tails, admission and machine costs across the shared load. No completed LoRA evidence at this snapshot. |
| F9: platform memory and KV capacity | Discrete and unified memory have different physical accounting. | Unique physical model/KV/scratch/staging/reserved bytes, access-path measurements and maximum correct admitted work on RTX 5090 and native GB10. No inferred duplicate-weight or extra-KV percentage. |
| F10: artifact/audit evidence map | What is reproducible and which design deviations remain. | Source/config/image/firmware hashes, independent command results, static audits and owner fixes. Latest CPU functionality passes but serving static deletion fails; preserve both statuses. |

L1's **320/320 tokens and 441 steps** and the RAM **2097152-byte** result can
already fill bounded correctness/mechanism annotations using the abstract's
linked sources. They cannot fill performance curves or a full model-recovery
comparison. CPU functional token rates belong in artifact diagnostics with their
timing boundary, not as a competitive GPU baseline.

The [K1 report](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token)
adds single functional observations of **30.548 s** from the prepared producer's
kexec marker to checked first token versus **82.893 s** from cold QEMU spawn,
with **100-ms polling**. Prior device state and image hashes differ. Those
points can annotate F7 with these limits; do not form a recovery-speedup ratio
from them. K2 reaches no token and has no first-token interval. The
[L2 native report](../gpu-serve/l2.md#incremental-native-replayer-and-measured-removals)
adds **11136 linked bytes** of diagnostic text/rodata removal with checked
cubin/free, but no bootstrap/compute RPC, register-offset or resource-class
reduction. These are source-bounded mechanism results, not the binding
performance result.

## Threats to validity and rejection criteria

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
- **Generality:** current L1 is single-CTA Qwen execution on the desktop GPU;
  changed guest placement is not cross-architecture qualification. Larger models,
  long context, parallel kernels, training and native GB10 need their own data.
- **Recovery semantics:** retained RAM, preserved VRAM, reconstructed driver
  resources and live context continuity are distinct. Byte equality does not
  establish resumed requests/jobs, crash consistency or shorter recovery.
- **Scope and engineering fidelity:** isolation is deferred, and the Rust core,
  mature backend and serving source deletion remain incomplete. An implementation
  deviation must be fixed by its owner or recorded by Claude; it cannot be hidden
  in an artifact appendix while the main text claims the final architecture.

If strongest-baseline performance misses the binding target, or the same-core
control explains the whole gain, report it and revise the paper claim through
Claude. If only replay works, the paper currently has a bounded mechanism
result; this outline does not assert that result alone meets the intended
OSDI contribution bar. K2 failure and unsupported matrix rows remain publishable
negative evidence within an honestly scoped account.

## Artifact and engineering-audit loop

Under [Q42]–[Q44], each contribution has a source pin, build/run entry point,
prerequisite/hardware manifest, numerical acceptance, result JSON and bounded
raw evidence. Keep large model/build/firmware inputs outside Git with exact
retrieval/version/licensing requirements. Preserve recorder/compiler inputs
needed to regenerate the replay plan, rather than distributing only an accepted
binary. A successful source build is distinct from a successful GPU run.

Audit records should connect requirement, owner, code/source pin, test result,
deviation, corrective change and rerun. The common serving static audit remains
a failure until its own tested image removes the forbidden paths; a passing
trim/KHO ELF cannot be borrowed. Claude alone records targeted canonical
changes with evidence and reversal conditions. This lane adds no new release
automation, experiments, fixtures or implementation files.

The current [audit index](../audit/README.md) and
[clean-reproduction report](../audit/2026-11-01-reproducibility.md) already provide
that loop's initial evidence. In particular, clean CPU bootstrap has a separate
source-ref provisioning failure, while an offline L1 build succeeded after
documented prerequisites; neither is a fresh GPU runtime result. Preserve those
different boundaries when stating the open-source usability contribution.

## Direction references

[Q8]: ../user-instruction.md
[Q9]: ../user-instruction.md
[Q10]: ../user-instruction.md
[Q24]: ../user-instruction.md
[Q41]: ../user-instruction.md
[Q42]: ../user-instruction.md
[Q43]: ../user-instruction.md
[Q44]: ../user-instruction.md
[Q45]: ../user-instruction.md
