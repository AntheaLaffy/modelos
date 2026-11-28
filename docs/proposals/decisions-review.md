# Review of the adopted decisions

Proposal for the coordinator's targeted review; this lane does not edit the canonical
design or quotation log (Q37 (the operator's instruction log (private)), Q44 (the operator's instruction log (private))). Repository evidence was read at
[`52b1e7b`](https://github.com/yunwei37/modelos/tree/52b1e7b8fcc988d1713185dc5714cec1f4295383)
on 2026-11-01. The [maintained draft](design-draft.md) follows the current task's
decisions and the canonical [performance focus](../history/design-2026-11-01.md#0-performance-focus-quote-41-2026-11-01).
The [paper outline](paper-outline.md) maps them to experiments.

**Decision** means the selected engineering/acceptance policy. **Observed**
means a committed lane result, not rerun here. **Target** means work must
still meet that requirement. Evidence can support trying an architecture
without demonstrating its performance or production readiness. the coordinator decides
from the evidence under Q40 (the operator's instruction log (private)); no operator answer is pending.

## Current D1/D2 evidence: launch choice and request continuation

Read at [snapshot 907c062](https://github.com/yunwei37/modelos/tree/907c062a6595c3fd3df9f98df66a5d30df9a6b13). This targeted update supersedes
older "no KV/cursor continuation" and "no measured launch selection" status
below, while preserving the earlier experiments as historical evidence.
Neither result meets the binding strongest-baseline performance gate.

### D1: a measured local choice, with a large backend gap

The [multi-CTA report](../gpu-serve/l1.md#multi-cta-decoder-and-measured-selection-quote-45-step-4),
[measurement capsule](../gpu-serve/l1-parallel-measurements.json) and
[strict image audit](../gpu-serve/l1-parallel-strict.json) qualify the pinned
ordinary-nvcc decoder on RTX 5090: 170 CTAs, 256 threads each, BF16 checkpoint
weights but strict FP32-order reductions and FP64 exp. Graph and persistent
each match five 64-token cases plus a separate 128-token output, **896/896
tokens total**. This is custom arithmetic, not the mature optimized backend.

| Native mode | Five-case decode tokens/s | 128/128 decode tokens/s | 128/128 output tokens/s, including prefill | 128/128 TTFT, ms |
| --- | ---: | ---: | ---: | ---: |
| Recorded one-node Graph | 32.052 | 10.926 | 7.980 | 4416.6 |
| Cooperative persistent queue | 28.423 | 9.630 | 7.043 | 4985.7 |

Values are rounded from the linked capsule to three decimals for rates and
one for TTFT. Four vCPUs/8192 MiB, batch one, unlocked clocks, one acceptance
pass per mode, Graph first; upload is excluded and one CPU busy-polls. Decode
rates exclude the first output; output rates include token-by-token prefill.
The image has **no TCP** and does not replace the existing four-stream service.
It is neither a randomized repeated comparison nor a serving SLO result.

**Proposed implementation default for the coordinator under Q40 (the operator's instruction log (private)), [Q45]:** use the
finite Graph path for this decoder/configuration, and reselect after backend,
shape or service integration changes. The previous one-warp tie does not make
persistence universal. True native device-side CUDA Graph remains loader-
blocked; the software graph interpreter is a different mechanism.

At the matching batch-one 128/128 shape, the capsule cites **757.306 output
tokens/s** from the pinned SGLang matrix versus **7.980** here. Arithmetic,
prefill, prompts, RAM, repetitions and HTTP/internal boundaries differ: this
is a visible engineering gap, not a matched OS ratio or achieved target. The
Graph decode GPU interval is **91.516 ms** versus **91.523 ms** CPU submission-
through-completion (capsule means, rounded to three decimals). These different
clocks do not calibrate queue/transport latency. The later same-cubin control
below tests whether the expensive device work also occurs on stock CUDA.

#### Same-cubin control: body diagnosis, not service-level OS attribution

Read at [snapshot 4113465](https://github.com/yunwei37/modelos/tree/41134650a2fcb727507a2d50a2547203ebf457ff).
The [checked decomposition](../gpu-serve/l1-throughput-baseline.json),
[stock step/token log](../gpu-serve/l1-throughput-baseline-reference-boot.log)
and [guest receipt](../gpu-serve/l1-throughput-baseline-reference-result.json)
add a narrower comparison than the required whole-service same-core test.
The stock receipt's cubin SHA256 equals the
[native graph manifest](../../serve/gpu-l1/launch/graph-parallel.json)'s
`cubin_sha256`; it is the same compiled cooperative entry, not just the same
model name. Stock CUDA matches **448/448** golden tokens over **696 steps**.
RTX 5090, driver **615.78.08**, **8192 MiB / four vCPUs**, batch one and unlocked
clocks bound this observation; the native values remain the earlier run.

| Decode window | Stock GPU body mean, ms | Earlier native Graph GPU body mean, ms |
| --- | ---: | ---: |
| Original five prompts, 315 steps | 31.369 | 31.191 |
| 128 input / 128 output, 127 decode steps | 91.963 | 91.516 |

Means are rounded to three decimals from the linked capsule. Stock long-decode
host submission median is **11.899 us**, with mean launch-through-synchronize
window **91.975 ms** (same rounding). Per-step printing follows the stop time;
recorder checkpoints occur only in the first two prefill steps, outside these
decode windows. The reference is still an instrumented stock guest, with one
acceptance pass and no randomized pairing or uncertainty. Similar slow body
times reproduce on normal CUDA; their small difference is not an OS win.
The body includes memory access and cooperative barriers, not arithmetic alone.

The earlier native warm **128/128** request took **16040.122 ms**: prefill to
first output **4416.617 ms**, remaining decode wait **11623.479 ms**, loop
residual **0.027 ms**, independently rounded to three decimals. GPU body totals
**11622.562 ms** overlap that wait; do not add them as another component or
interpret the cross-clock residual as measured Linux/OS overhead. The image
has no TCP, HTTP or gateway. Cold upload, request scheduling, allocation/fault
duration and exact PCIe traffic are missing from this record. No OS-removal
ceiling or end-to-end service speedup follows from that subtraction (Q46 (the operator's instruction log (private))).

**D1/D5 consequence:** keep finite Graph as this decoder's local default;
prioritize the mature-framework or standard-kernel Graph integration adopted
under Q48 (the operator's instruction log (private)), including efficient prefill, before reselecting launch mode.
This control partially fills F4's identical-kernel diagnostic,
not the matched request/core/placement/scheduling/transport comparison or the
strongest-engine acceptance. Reconsider the diagnosis if matched repeated runs
show critical-path host/transfer costs instead. The binding **>=1.3x target**
is unchanged (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

The [standard-operation follow-up](../gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3)
also passes the actual five-node optimization dependency chain after combined
fixture/ABI fixes, rebuilt from the public pin. This supersedes the earlier
chain-timeout status. Keep the historical failure; these fixes do not isolate
its single cause or qualify a generic graph ABI/production attention library.

### D2: real request data now survives reconstructed execution

Source: [request-state method/results](../../results/archive/experiments/gpu-kexec/runs/request-state/results.md),
[all samples](../../results/archive/experiments/gpu-kexec/runs/request-state/results/samples.csv),
[run admission](../../results/archive/experiments/gpu-kexec/runs/request-state/results/runs.json)
and [artifact pins](../../results/archive/experiments/gpu-kexec/runs/request-state/results/artifacts.json).
Linux quiesces and snapshots GPU-produced FP32 KV/state plus cursor into a
versioned pointer-free KHO record, closes the old context, then ModelOS creates
fresh RM resources and restores into a zeroed allocation at a different GPU
VA. **58782728 arena bytes** are copied, including unused capacity; FNV detects
accidental corruption, not hostile-checkpoint authenticity. No old GPU context,
queue or pointer is adopted. This supports D2's retained-data/reconstruction
route under Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private)), rather than only byte retention or a fresh first token.

| Checkpoint after emitted outputs | Restore full-pause median, s | Serial-prefix-replay full-pause median, s | Successor steps: restore / replay |
| --- | ---: | ---: | ---: |
| 8 | 6.024 | 39.233 | 8 / 41 |
| 32 | 6.234 | 65.969 | 8 / 65 |

These are medians of three separate guests per cell, rounded to three decimal
places: **12 positive guests / 96 checked new tokens** in total. Restore skips
prefix recomputation; its next eight outputs match the reference at the saved
cursor. A separate one-bit corruption control rejects before inference and
has no successor outputs. Public-source rebuild/restore is an additional
functional acceptance outside these timing samples.

Pause starts at quiescence and includes snapshot, context teardown, publication,
shutdown/kexec, new RM, validation/copies and first correct new token. Immutable
preparation occurs before the old request starts and is excluded. Polling is
100 ms; gateway delivery/reconnection is not measured. **Every restore sample
misses the canonical proposed 5-s handoff target.** The serial control is a
same-artifact mechanism ablation, not tuned-Linux checkpoint recovery or a
normal-engine baseline; earlier cold-start numbers use a different boundary.

**Admission:** bounded request-data continuity now passes; full C2, K2/context
adoption, multiple requests/generations, cancellation, training-state resume,
gateway delivery and production recovery remain unqualified. Extend this ABI
to the optimized backend and compare tuned Linux checkpoint/reload at the
same complete-pause/service-delivery boundary. The matched functional-backend
Linux control below is now published. Do not label reconstruction as live adoption or
use a serial-recompute ratio as the paper's OS performance result.

### D2 follow-up: Linux also retains request state across kernel replacement

Read at [snapshot 502f1f2](https://github.com/yunwei37/modelos/tree/502f1f2fb6d69eb829e02164c335787572741f3b).
The [matched handoff report](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results.md)
adds a Linux receiver that retains the same GPU-created KV/cursor and unchanged
cubin, normally releases the old context, replaces the kernel and reconstructs
execution without prefix replay. This closes the missing *compatible Linux
reconstruction control* for this functional backend. It does not close the
optimized-engine, tuned-baseline, gateway or live-context-adoption gaps.
Data retention is therefore not a property that Linux lacks.

The [plan and revision](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/plan.md)
retain the initial two-receiver/two-checkpoint comparison, then add a stronger
Linux root-packaging control at the earlier checkpoint. The
[sample table](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results/samples.csv),
[run map](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results/runs.json) and
[source/config/image pins](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results/artifacts.json)
identify **15 positive guests**, three per row below. Both receivers use
Qwen3-0.6B on RTX 5090 with four vCPUs/16 GiB, the frozen handwritten
correctness cubin and FP32 state. Full Linux is 6.18.57 with NVIDIA 615.78.08,
minimal BusyBox startup and no distro services. Linux userspace belongs to
the control; ModelOS remains CPL 0, `mm=none`, without user init/initramfs
(Q24 (the operator's instruction log (private))–Q26 (the operator's instruction log (private)), Q35 (the operator's instruction log (private))). None is a DPS recovery result.

| Receiver profile | Outputs before handoff | Full pause median [min,max], seconds |
| --- | ---: | ---: |
| Linux, full RAM root | 8 | 8.242 [8.147, 8.256] |
| Linux, tiny bootstrap / read-only block root | 8 | 8.167 [7.463, 9.275] |
| ModelOS | 8 | 6.030 [6.029, 6.143] |
| Linux, full RAM root | 32 | 8.141 [8.140, 8.279] |
| ModelOS | 32 | 6.138 [6.138, 6.234] |

Values are independently recomputed from host marker differences and rounded
to three decimals. All **120 successor token checks** match the frozen
reference, along with producer prefixes, state/cursor identity and release.
The separate damaged-state RAM-root Linux control rejects before receiver
CUDA initialization; it contributes no positive timing. Each positive guest
exits normally with the recorded vendor/VFIO ownership intact.

**Timing/attribution.** Pause is host-monotonic `KEXEC_REQUEST_QUIESCE_BEGIN` through the
first correct successor console token, including stop/export, context release,
publication, shutdown/kexec, receiver kernel/driver/GSP, validation, allocation/
copies and one new step. Immutable preparation and kexec loading precede the
old request; gateway reconnection/delivery is excluded. Polling is **100 ms**.
Using the lower observed Linux median at emitted 8 gives **1.354x**, calculated
from unrounded medians, not the displayed rounded table. It is a ratio of
medians of different guest runs, not a paired per-request ratio or uncertainty
bound. The block-root Linux profile was not measured at emitted 32.
**0/6 ModelOS samples meet the inherited proposed 5-s console-pause target.**
That historical recovery target is separate from D5's binding service metric.

The full-root versus tiny-bootstrap unpack intervals have medians **0.788 s**
across six full-root Linux logs and **0.012 s** across three block-root logs
(rounded to three decimals). Their complete-pause medians at emitted 8 differ
by only **0.075 s**, below polling resolution, with overlapping ranges.
Do not subtract unpack intervals from total pause or claim that moving the
root improves total pause. Full Linux still differs in kernel/config,
firmware/module and frontend initialization; boot/validation tuning remains
possible. Shared-host scheduling changed as recorded in the plan; the added
block-root guests ran later. These samples establish neither a pure process/
VM-abstraction effect, P99 nor best-tuned Linux superiority (Q41 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

**Independent readback and its boundary.** This review checks the committed
JSON receipts and console excerpts, reference outputs, CSV arithmetic, shared
producer/target receipt identities, analysis/bootstrap source and full-Linux
config hashes, and the RAM-root rejection.
The published excerpts omit the actual block-root mount line. A read-only
inspection of the three already-retained full `boot.log` files confirms
`EXT4-fs (vdb): mounted filesystem 8fe32499-6bc5-4896-9cb3-78e91748e0f5 ro`
in every successor. Their raw directories are mapped by the linked `runs.json`;
the full-log SHA256 values from that readback are:

| Block-root repetition | Retained full `boot.log` SHA256 |
| --- | --- |
| 1 | `daa84e279e365681d1f9b8c44c7242299a890a137a3cd9d844a8acd53d82e482` |
| 2 | `4fa1fd02e20ba4162d50d75ebff559481c7577b4dd5c3c2f7d1fa768575ec4bd` |
| 3 | `fffb43f5a94dbd2d4f7a7ab5babee6ee05fa4001ab4a897fac8da38416ab09cd` |

The colocated raw `result.json` hashes match the published receipts. This
closes the profile-engagement readback gap without booting a guest. For an
independently downloadable artifact, the owning lane should retain these
mount lines with its public excerpts; access to large retained binaries/full
logs is still a separate reproduction requirement (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))). No image,
driver or kernel was rebuilt or executed by this review.

**Proposed adoption.** D2's retained-data/reconstructed-execution route has a
compatible Linux comparison and an observed shorter ModelOS pause in these
profiles. Report that bounded result in C2/F7, with all samples and packaging
controls. It is not C1's >=1.3x SLO-goodput/step-time acceptance: a recovery
pause is a different metric, and combined boot/frontend choices remain.
Next evidence that changes the design is accepted optimized-engine KV/cursor
export/import on both sides, like-for-like tuned boot/recovery paths and
complete service delivery. Multi-request/job state, repeated generations,
cancellation and K2 remain open. the coordinator retains the decision; neither the
pause ratio nor a passing token suite changes D5 or resumes C3 (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))).

## D1: a load-time execution set, with launch mechanism measured

**Decision.** Several compiled kernels are permitted; a whole-model kernel is
not mandatory. Prefer a qualified mature megakernel framework; the current
Section 0 also permits a standard fast-kernel set under CUDA Graph. Retain
the no-runtime-JIT/no-libcuda ModelOS boundary (Q14 (the operator's instruction log (private)), Q21 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))).
Under Q45 (the operator's instruction log (private)), compare persistent execution,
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
reported guest configurations. The later recorded CUDA Graph and GPU/TCP
acceptances extend coverage, on separate images, as bounded below. A general
CUDA recorder, optimized tensor-core execution of the actual model and
backward kernels remain unqualified. The later ordinary-CUDA operator fixtures
below add positive mechanism evidence, not a mature model backend or a
service-level performance win.

### Q48: engine selection and evidence to admit a backend

Read at [snapshot c4d70b0](https://github.com/yunwei37/modelos/tree/c4d70b0489c82d25ce757cd6e4a54d4faecfff7b).
Q48 (the operator's instruction log (private)) calls the current kernel a functional prototype and prioritizes a mature
megakernel framework. the coordinator's adopted [Section 0](../history/design-2026-11-01.md#0-performance-focus-quote-41-2026-11-01)
adds a standard fast-kernel CUDA Graph option when no mature framework is
qualified for the target. Keep that option distinct from the operator's quote.
The older Section 7/D1 mature-backend wording needs a targeted cross-reference
to this decision; it must not silently block the newly adopted option.

The [pinned survey](../research/feasibility.md#megakernel-backends-and-the-target-gpus)
does not qualify a target-model port. The
[same-cubin control](#same-cubin-control-body-diagnosis-not-service-level-os-attribution)
reproduces the current decoder's expensive body on stock CUDA, supporting
replacement of its performance role with an existing optimized engine.
The [ordinary-CUDA fixtures](../gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3)
support pursuing replay of standard operators, but do not qualify a full
library, model or training backend. No new engine had been accepted at
that reading; the later stock-only acceptance below advances this boundary.

#### Branch-specific source eligibility and a bounded numerical defect

Read at [snapshot a222426](https://github.com/yunwei37/modelos/tree/a2224269d443ee2372fe2c73d57c7339acd786f4).
The [megakernel lane's source qualification](https://github.com/yunwei37/modelos/blob/a2224269d443ee2372fe2c73d57c7339acd786f4/docs/megakernel/README.md#step-1-live-source-eligibility-2026-11-02-utc)
and [pinned source/dispatch capsule](../megakernel/mirage-source-audit.json)
change the candidate inventory, without qualifying a replacement engine.
The older survey remains evidence for its inspected revisions; an exclusion
at one branch does not exclude the whole project (Q21 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))).

| Pinned Mirage source | Observed frontend behavior | Admitted consequence |
| --- | --- | --- |
| `mpk` at `2edbcf4035d61b66fc16a1d36ffab41c4c401549`; `main` at `ffe38dff251017cdddeb1891cc808b43e7f51f25` | Both linear methods reject capability 120 with CUTLASS enabled or disabled. | Preserve the exclusions for these revisions and methods. |
| `mocha` at `5b3acb6c11d986cedfa099c47f5f6e77b8183865` | Both methods return the `linear` / `linear_with_residual` task names at capability 120; source also contains SM120a compiler flags. | A real candidate for target compilation and model tests. Inert graph/tensor dispatch establishes neither compilation nor numerical/GPU acceptance. |

The capsule records the branch scan, its source hashes and missing-path
statuses. This review verified the three tabled source hashes and their
extracted dispatch methods against immutable upstream bytes; other branch
rows were read as capsule accounting. The new candidate does not establish
SM121, all Qwen operators, training or a libcuda-free export. No new stock or
native GPU acceptance was published in this snapshot's candidate report.

A [later build follow-up at 0ad927a](https://github.com/yunwei37/modelos/blob/0ad927a51c2e6057e8e151f3a547f2314680f667/docs/megakernel/README.md#step-2-reproducible-builds-and-model-semantic-gates)
reports successful `mocha` framework runtime/Cython builds and import, plus
the original, block-size-control and padded-reduction Qwen builds. Its
[build manifest](https://github.com/yunwei37/modelos/blob/0ad927a51c2e6057e8e151f3a547f2314680f667/docs/megakernel/builds/manifest.json)
records outputs/logs and explicitly labels the boundary as CPU build. This
advances build eligibility; it does not show that a generated Qwen graph or
an accepted token stream ran on stock CUDA or ModelOS. Token gates remain
queued in that report; no model repair or performance result is admitted.

Separately, the [AlpinDale investigation](https://github.com/yunwei37/modelos/blob/a2224269d443ee2372fe2c73d57c7339acd786f4/docs/megakernel/README.md#alpindale-numerical-investigation)
and [CPU witness](../megakernel/qwen-reduction-check.json) identify a selection
defect at upstream `5030e154d39ecd054df03eb4dd9c8aa8185414d1`.
Its [build tuning](https://github.com/AlpinDale/qwen_megakernel/blob/5030e154d39ecd054df03eb4dd9c8aa8185414d1/qwen_megakernel/build.py#L21)
defaults `LDG_LM_BLOCK_SIZE` to **384**, whereas the
[CUDA source fallback](https://github.com/AlpinDale/qwen_megakernel/blob/5030e154d39ecd054df03eb4dd9c8aa8185414d1/csrc/kernel.cu#L39)
is **256**. The fused LM head's
[halving reduction](https://github.com/AlpinDale/qwen_megakernel/blob/5030e154d39ecd054df03eb4dd9c8aa8185414d1/csrc/kernel.cu#L1169)
omits **128 of 384 thread-local maximum candidates**. An independent set-
coverage reconstruction matches the committed unique-peak witness. The
**256/512** power-of-two cases and a **384-to-512** padded reduction retain
all candidates in that CPU model. These counts are structural coverage, not
a token-error probability or GPU performance measurement.

The earlier [whole-model check](../perf/results/20261101T193737Z-megakernel/correctness.json)
fails all **five** streams against both FP32 golden and independent HF/BF16
outputs. That failed artifact already records corrected checkpoint RoPE
configuration. The reduction defect supplies a further repair hypothesis;
the later block-size control below narrows the error but does not pass
the full model. The separately declared FP32 mode subsequently passes.
Preserve the failed tokens and keep its diagnostic timing out of eligible
performance ratios. Acceptance
still needs the selected configuration's full model numerics and lifecycle,
then native replay and same-engine service evidence. Log effective build
tuning and model configuration alongside source hashes: a source fallback
alone does not identify the code that ran (Q40 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))).

#### Stock model acceptance: DPS selection is now evidence-backed within B1

Read at [snapshot 07610cd](https://github.com/yunwei37/modelos/tree/07610cdc6df2f1f060ce61cc481b0834704895dd).
This historical stock-gate snapshot superseded the earlier queued-token
status. The later Q49/native review below supersedes its native-pending cells;
failed historical variants remain failed. The megakernel lane's [stock qualification](https://github.com/yunwei37/modelos/blob/07610cdc6df2f1f060ce61cc481b0834704895dd/docs/megakernel/README.md#step-3-first-real-gpu-qualification)
and [explicit FP32 follow-up](https://github.com/yunwei37/modelos/blob/07610cdc6df2f1f060ce61cc481b0834704895dd/docs/megakernel/README.md#step-4-alpindale-numerical-failure-resolved-in-an-explicit-fp32-mode)
now establish two bounded model-specific numerical passes. They do not
establish a production generic compiler, native replay, training or C1.

| Engine and effective configuration | Observed short-suite acceptance | Observed warm direct B1 output tokens/s | Remaining scope |
| --- | --- | ---: | --- |
| Qwen DPS, upstream `5bb05f54c1339a8d1ccc8968ca2278772f38b120`, FP16, auto/CLC | Five complete 64-token streams: 320/320 CPU/FP32 tokens; all five also match independent HF/FP16. | 511.241 median; 511.201–511.455 sample range | One sequence/request launch. B16 unsupported; decode-only timing unknown. Native L1 export/execution not accepted. |
| AlpinDale `5030e154d39ecd054df03eb4dd9c8aa8185414d1`, padded argmax plus FP32 activation/KV/barrier patch | The same 320/320 CPU/FP32 tokens and all five HF/FP32 streams match. | 470.491 median; 470.312–470.523 sample range | Explicit new precision mode, not qualification of the old BF16 mode. B16 unsupported; native execution not accepted. |

Sources: DPS [actual/expected/HF arrays](../megakernel/results/qwen-dps/correctness.json),
[three timing rows](../megakernel/results/qwen-dps/metrics.json) and
[guest receipt](../megakernel/results/20261102T011008Z/manifest.json);
FP32 [arrays](../megakernel/results/qwen-fp32/correctness.json),
[three timing rows](../megakernel/results/qwen-fp32/metrics.json) and
[receipt](../megakernel/results/20261102T013149Z/manifest.json).
Rates/ranges are rounded to three decimals, recomputed as `128 / elapsed_seconds`.
Each rate includes prefill and generated-ID delivery for the pinned
[128-input/128-output reference](../gpu-serve/l1-parallel-128-reference.json),
with one warmup excluded and three retained repeats. Every timed output also
matches all 128 reference tokens. These are repeated requests in each engine's
single stock guest, not independent randomized guest trials or tail estimates.
Both guests use RTX 5090, stock Linux 6.12.113, driver 615.78.08, four vCPUs
and 24 GiB; `-net none` excludes TCP, HTTP and gateway costs. Loading/building
is outside these warm timings. No energy, offered-load goodput or streaming
TTFT/ITL result is supplied by these rates.

This review independently checked actual arrays against both frozen reference
files, rather than trusting `qualified` flags; checked all timing arithmetic;
and matched guest job, console and executed adapter SHA256 values. The
receipts record repository HEAD and per-file hashes; both are needed to
identify executed working-tree content. Frozen published script bytes match
those selected receipt hashes. The
[build capsule](../megakernel/builds/manifest.json) additionally names extension
hashes, but extension binaries and model tensors were not rebuilt/read here.
Neither this verification nor the guest's healthy teardown is native acceptance.

The [lane selects DPS for the native port](https://github.com/yunwei37/modelos/blob/07610cdc6df2f1f060ce61cc481b0834704895dd/docs/megakernel/README.md#step-4-alpindale-numerical-failure-resolved-in-an-explicit-fp32-mode).
**Proposed design adoption:** treat DPS as the selected integration candidate
for this checkpoint/SM120/B1 envelope, with the coordinator retaining the final engine
decision (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))). Do not generalize this to a mature generic
framework, sm_121, longer contexts, batching or backward/optimizer support.
The comparison between these precision modes supports a port priority, not
an isolated scheduler/precision effect or a strongest-baseline win. Keep the
standard fast-kernel Graph option available if native compatibility or matched
service performance rejects the candidate. No measured native DPS speedup or
binding >=1.3x result exists in this snapshot.

**What changed in the numerical diagnosis.** The original
[BF16 variant](../megakernel/results/qwen-original/correctness.json) still
fails all five streams; the [256-thread control](../megakernel/results/qwen-lm256/correctness.json)
and [padded reduction](../megakernel/results/qwen-padded/correctness.json)
each pass only three against CPU/FP32 and one against HF/BF16. On the forced
common input, the original selects token **40864** while a full projection of
its own final hidden state selects **14582**; the 256-thread control selects
14582. This is a direct GPU witness for selection loss, separate from body
drift. The padded guest's [aborted timing receipt](../megakernel/results/20261102T010153Z/manifest.json)
remains a failure with no rate. The FP32 mode changes precision and initial
barrier handling together: its successful run does not isolate which change
removes the stall or prove universal race freedom. Its
[patch and adapter contract](../../experiments/megakernel/README.md#qualified-fp32-mode-for-alpindale)
must accompany the precision/layout identity in a Model Image; a BF16/FP32
label alone is insufficient. Mirage `mocha` separately stops at a model/
Transformers compatibility error before graph compilation in this report;
this does not reverse its frontend eligibility or qualify/reject SM120 execution.

**Decisive evidence still missing.** A reproducible export of the selected
compiled engine and all device-runtime, packing, workspace and launch
dependencies; actual kernel-only numerical acceptance with fresh bindings and
checked teardown; then the same-engine Linux/ModelOS whole-service comparison
and strongest eligible serving controls. The DPS full-request launch does
not yet provide the node's cancellation/drain, intermediate-token delivery or
retained-KV/cursor checkpoint contract. Those interfaces need observed engine-
specific evidence before inheriting the older TCP/C2 passes. This is a
correctness/lifecycle boundary, not resumption of deferred C3. A native port
failure or a matched performance reversal changes the selection; no new
operator question or artificial throughput floor is introduced (Q40 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

#### Q49: selected DPS now runs natively, with a bounded same-cubin control

Read at [snapshot 7a3c131](https://github.com/yunwei37/modelos/tree/7a3c131c5c9774fb0abb80ae7fd72f66e0062789).
Canonical [Section 0](../history/design-2026-11-01.md#0-performance-focus-quote-41-2026-11-01)
and the [engine optimization baseline](../history/design-2026-11-01.md#engine-optimization-baseline-quote-49-2026-11-02)
now select DPS and optimization on top of it under Q49 (the operator's instruction log (private)). This replaces this
draft's earlier *proposed integration candidate* status. The
[native report](../megakernel/native.md) and [pairing capsule](../megakernel/paired-results.json)
also supersede earlier stock-only/native-pending status for the accepted
configuration. Production serving and generic framework maturity remain
separate obligations; the accepted artifact is model-specific B1 inference.

**Mechanism and accepted scope.** The selected upstream remains
`5bb05f54c1339a8d1ccc8968ca2278772f38b120`. Original SM120 TMA depends on the
unresolved bank-4 device builtin `__cuda_syscall_cp_async_bulk_unicast`.
The [compatibility patch](../../experiments/megakernel/dps-sm120-native-copy.patch)
selects the upstream emulated-copy/barrier and atomic-scheduler paths instead
of TMA/CLC, while compiling for SM120a. The wrapper retains whole-request
prefill/decode/head/token-feedback fusion; it does not replace the framework's
GEMM/attention with handwritten model arithmetic. A
[typed loader patch](../../experiments/megakernel/linux-constant2.patch) binds the
entry's immutable bank-2 jump table using newly allocated memory. This
qualifies this constant resource, not arbitrary device-runtime linking.
The original unresolved TMA cubin was not submitted on ModelOS.
The Linux host Graph and native one-node replay both launch the same
whole-request persistent grid. This holds the device engine's lifetime fixed;
it is not a Graph-versus-persistent-body ablation or device-side Graph result.
The grid exits between requests rather than remaining resident for arrivals.

The [compiler receipt](../megakernel/native/compiler.json),
[one-node graph](../megakernel/native/graph.json) and
[FP16 image manifest](../megakernel/native/fp16-image.json) identify the
compiled engine and data. The model image has explicit FP16 identity;
checkpoint conversion rounds values and must not be called lossless.
The accepted wrapper has **256-token context capacity**, B1, no B16, and one
whole-request launch. The stock run with recording, separate unrecorded
Linux timing run and ModelOS run each check **24 requests / 1792 token
comparisons**: six cases, four repetitions, including warmup. This is
**448 distinct reference output positions repeated four times**, not a new
long-context corpus or concurrent-request acceptance.

| Configuration / measurement boundary | Warm 128/128 B1 tokens/s | What the comparison supports |
| --- | ---: | --- |
| Original Linux DPS auto/CLC + TMA, Python `generate_ids` return | 511.241 | Historical stock reference; different adapter/configuration and host bracket. |
| Linux port-compatible cubin, Graph launch through stream synchronization | 357.607 | Unrecorded matched-cubin submission/completion control. |
| ModelOS identical port-compatible cubin, RM submit through release acknowledgement | 360.061 | Kernel-only execution and matched-cubin submission/completion observation. |

Rates are medians of the three retained 128/128 repetitions after warmup,
rounded to three decimals. Sources: the pairing capsule, original
[stock timing rows](../megakernel/results/qwen-dps/metrics.json),
[unrecorded Linux receipt/log](../megakernel/dps-request-linux-timing-result.json),
[native receipt](../megakernel/l1-parallel-dps-request-r0-result.json) and
[native output/timer log](../megakernel/l1-parallel-dps-request-r0.log).
The two port-compatible timing guests use RTX 5090, four vCPUs/8 GiB and
identical cubin SHA256
`ceb6c01effa2562cea605c9e64b4b8fbffeddedc2e629d64fda8baef229c02fa`.
Native execution has no initrd, user process or libcuda; its
[ELF audit](../megakernel/native/entry-audit.json) and observed CPL 0/`mm=none`
support that boundary (Q24 (the operator's instruction log (private))–Q26 (the operator's instruction log (private))). The private Linux export and retained
patch are distinct from a new public-fork integration or byte-identical rebuild.

**A source-level timing correction for adoption.** The report calls these
rates complete generated-ID delivery. In the retained
[Linux C adapter](../megakernel/native/stock-reference.c), `end=ticks()` follows
`cuStreamSynchronize` and precedes copying/validating `samples[].ids`. In the
native loader patch, `sample->cpu` stops after `wait_counter`, before
`READ_ONCE` copies and validation. Logging occurs later in both. Thus both
paired brackets cover full prefill/decode and GPU output stores through
completion acknowledgement, while host input population, post-completion ID
copy/validation, API/event delivery and networking lie outside. They do not
measure per-token streaming, TTFT/ITL or full service goodput. Use this narrower
label in the design and F4; reserve delivery terminology for a measured
consumer boundary (Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

The independently recomputed native/Linux median-rate ratio is **1.006862x**,
or **+0.686%** (rounded to six and three decimals respectively). Unlocked
clocks, sequential boots, shared-host effects and different submission paths
prevent a causal OS speedup claim. Device globaltimer covers almost all of
each measured request; subtracting CPU and device clocks does not isolate OS
cost. Original-versus-compatible DPS also changes copy/barrier/scheduler,
context/configuration and host timing boundaries. The observed lower rate is
not an isolated cost of removing libcuda, nor can its components be apportioned
without controls. Keep the original faster Linux configuration as a baseline.
The separate handwritten fast TCP profile in [the L1 report](../gpu-serve/l1.md#fast-image-integrated-with-in-guest-tcp)
does not supply DPS streaming/batching or the same-core service experiment.

**Review and next evidence.** This lane independently parses all three logs'
actual output arrays, checks the frozen references, receipt/log/cubin-manifest
chain, timing arithmetic, final audit and source-level timing stops. It does
not rebuild large binaries/model images or rerun GPU work. Contribution 2 can
now include replay of the selected existing framework in this envelope.
C1, the strongest-baseline >=1.3x gate, DPS cancellation/streaming/multi-request
state, LoRA, GB10 and DPS KV/cursor recovery remain unqualified. Next decisive
evidence is a competitive qualified engine variant and a repeated same-core,
same-kernel whole-service comparison at a declared SLO, followed by optimized-
engine recovery. A failed port is no longer the blocker for this accepted
variant; unsupported TMA/runtime dependencies and service/state contracts are.


#### Late artifact check: current CPU serving source gate fails

The later [CPU report](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-summary.md),
[machine result](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-cpu-summary.json) and
[source provenance](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-030716Z-2750891/source-provenance.json)
record a complete-run FAIL: unit checks and the twenty-patch C/Rust kernel
checks pass, but the unchanged serving builder rejects a project/fork source
mismatch at its pinned revision. No serving ELF or guest is produced;
serving static/runtime, concurrency and lifecycle acceptance are not reached.
This is not a new four-user-symbol failure or a network error. Earlier CPU
passes and the separately pinned native DPS image retain their verdicts.
The current clean-checkout artifact contract remains blocked until serve/trim
publish a consistent source/pin pair and the full CPU gate is rerun (Q42 (the operator's instruction log (private)),
Q43 (the operator's instruction log (private))). This proposal records the failure without bypassing or changing the
product's consistency gate. It does not reinterpret it as a DPS numerical
regression or a new performance measurement.

**Proposed evidence contract for the selected engine:**

| Boundary | Evidence that admits the claimed scope | Current limit |
| --- | --- | --- |
| Candidate and model support | Pinned upstream source/license, target GPU/compiler, model/operators, precision, shapes and supported workload. Retain unsupported paths and port failures. | The survey supplies leads; a build target or datacenter-GPU result is not target-model acceptance. |
| Builder to Model Image | Regenerable compiled kernels, graph dependencies, constants/relocations, tensor packing, workspace and launch metadata; enumerate host/device runtime dependencies and their replacements. Check bindings before resource use. | Existing replay qualifies bounded compiler/graph subsets. A library call recording alone is not this export. |
| Stock to native correctness | The exported model work executes with fresh bindings, independent precision-appropriate numerics/quality, real request state and checked completion/release. Preserve inputs, outputs and source/config/image identities. | Operator fixtures and the strict decoder do not qualify changed optimized arithmetic. Device-runtime, page-selection and image-admission gaps retain their own scope. |
| Same engine to service claim | Matched core/exported kernels, precision, work, memory and request boundary on tuned Linux and ModelOS; report repeated whole-path latency/goodput, CPU and energy, then compare strongest eligible engines. | The same-cubin body diagnostic fills only part of this comparison. The binding >=1.3x target remains unproved. |

These are evidence obligations, not a prescribed porting sequence or new
implementation limits. Serve/perf choose the integration route; the coordinator
selects and records the engine from their results (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))). Keep
hand-written L1 as a functional/size control. Kernel counts and a framework's
name do not decide acceptance. A qualified port, a compatibility failure or
a reversal in matched performance supplies evidence for the coordinator to revise
the selection. An unqualified candidate changes neither the default nor the
paper's completed-contribution count.

**Evidence that changes implementation selection.** A pinned selected engine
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
generic ModelOS graph ABI is qualified in this snapshot. The straight-line
kernel-node subset now has functional acceptance, described below.

The [engineering audit](../audit/README.md) also leaves image-contract admission
(A03) and failed-RM-free ownership (A05) open. Successful token/release paths
do not prove those failure cases. These are compatibility/lifecycle gaps even
for the trusted-image experiment, not grounds to restart deferred isolation.

### Q46/Q50: prefill progress and a bounded whole-path ceiling

This follow-up reads snapshot [`964e7de4`](https://github.com/yunwei37/modelos/tree/964e7de4e1384cc5574ea8877b53e73ae8ead193).
The [L1 report](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/gpu-serve/l1.md) ("Prefill and six-layer accounting"
and "Selected public image and complete launch/copy counters") now supplies
real TCP service evidence, superseding the earlier future-only path description.
It uses the handwritten fast backend, not the selected DPS engine. Its
numerics and counters cannot be inherited by a future DPS streaming service
(Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private))–Q50 (the operator's instruction log (private))).

The [prefill stage record](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/gpu-serve/l1-throughput-prefill-stages.json),
`stages`, gives the following **CPU prefill means**, each over three repeats
of sixteen B1 requests on RTX 5090. The phase includes GPU-lock waits,
metadata/submission/completion and the last prompt token's head/first output;
it is not attention-only GPU time. Values below are rounded to three decimals.

| Formulation / stage key | 64 input / 1 output, ms | 1024 input / 16 output, ms |
| --- | ---: | ---: |
| Exact SIMT, `qualified-public-base` | 35.015 | 1091.953 |
| Shared SIMT, `tree64-batch-fixed` | 27.083 | 816.961 |
| Three-component TF32, `tree64-tensor-batch-fixed` | 21.790 | 768.409 |
| Three-component BF16, `tree64-bf16-batch` | 15.212 | 647.341 |
| Pooled BF16 tensor storage, `tree64-bf16-pool` | 10.723 | 573.925 |

Dividing the unrounded first/last means gives **3.265x** and **1.903x**
(rounded), respectively. These are within-backend phase ratios with changed
kernel implementation, not OS speedups, DPS improvements, or strongest-engine
prefill comparisons. The latter remain missing. BF16 components accumulate
in FP32 and still require independent token acceptance; this is not generic
qualification of arbitrary BF16 accumulation or longer contexts.

The later instrumented
[checked record](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/gpu-serve/l1-throughput-tcp-measured-public-candidate-checked.json)
has **302 requests / 13,784 output comparisons** and balanced final admission/
release. Its `rows` report these closed-loop output rates, rounded to three
decimals, with **sixteen requests per repeat**:

| Shape / concurrent streams | Repeat rates, output tokens/s | Largest observed per-repeat TTFT P99, ms |
| --- | --- | ---: |
| 128/128, B1 | 192.793 / 189.125 / 192.923 | 197.119 |
| 64/1, B1 | 84.553 / 85.913 / 84.905 | 12.126 |
| 1024/16, B1 | 19.803 / 19.771 / 19.762 | 576.670 |
| 128/128, B4 | 337.495 / 337.815 / 313.269 | 1062.401 |

These rates are not automatically SLO goodput. Preserve the per-request SLO
classification and the slower repeat; do not display only the fastest run.
The [protocol](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/serve/gpu-l1/throughput/protocol.py), `percentile`,
uses nearest rank: with sixteen requests, P99 is the sample maximum, not a
well-supported population tail estimate. B4 here is four concurrent streams
with runtime coalescing, not a fixed four-sequence kernel launch throughout.
The frozen [client timing source](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/serve/gpu-l1/throughput/bench.py)
sets `elapsed` before equality checks; HTTP/SSE completion and drain remain
inside, post-run token comparison outside. One-output requests have no
within-request ITL observation.

For **128/128 B1 repeat 0**, the host window is **10622.781904 ms** for the
sixteen requests; summed GPU body is **10543.144160 ms** (`rows[0]`). Their
ratio is **99.250%** (rounded). Holding this serialized GPU work fixed and
ideally removing *all* time outside its body gives a diagnostic ceiling
`host_window / gpu_body = 1.007554x` (rounded). The same calculation for the
other B1 shapes across all repeats yields **1.092069–1.110902x** at 64/1 and
**1.003016–1.003336x** at 1024/16 (rounded). This is a conditional bound for
these traces, not a prediction, OS attribution, or bound on changed kernels,
placement/batching policies or future offload workloads. GPU body contains
memory traffic, barriers and arithmetic. Counter sums are not an exclusive
six-layer time stack; do not apply this serialized inference to B4 overlap.

The first 128/128 repeat also has **1.852858 ms** same-GPU-clock front-end
time over **129 submissions/request**: **14.363 microseconds/submission**
(derived, rounded). This includes timestamp-to-body startup/ABI/grid-barrier
work, not pure hardware launch latency. CPU submission is separately
**0.050540625 ms/request**. The cold record reports **1,193,283,584 bytes**,
**128.256785 ms CPU staging**, **25.215360 ms copy-kernel brackets** and
**156.897588 ms total upload**. Chunk staging/copy is sequential, warm rates
exclude upload, and no tuned-Linux copy advantage follows. Keep counters and
their overlap/clock identities visible rather than subtracting unlike clocks.

Artifact scope matters: the
[guest receipt](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/gpu-serve/l1-throughput-tcp-measured-public-candidate-result.json)
records **4 vCPU / 8192 MiB**, Linux parent
`208ee80f8861d13fdfea0a614651b22af4f34536` plus patch SHA256
`f3d951093d4921f7a765650817ffbbcdaf198fe1ba213987f4ba5e02898aaa0f`,
with `linux_dirty=true`. The report maps that patch to public Linux
[`a2eec0eca`](https://github.com/yunwei37/linux/commit/a2eec0eca9ca30319bf8529fca26d5925873c7e3);
this is an accepted pre-publication candidate, not an independently rerun
clean public-pin image. A clean rebuild and its own runtime receipt would
settle that reproduction boundary. Cancellation/reuse checks on this backend
do not settle DPS cancellation, checkpoint ABI, or service attribution.

### DPS optimization target is separate from D5 acceptance

The [optimization report](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/megakernel/optimization/README.md)
and [reference result](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/megakernel/optimization/reference/result.json)
now retain a fresh unchanged DPS reference: **511.89847415182265 output
tokens/s** median of three warm 128/128 B1 repeats, with **320/320** short
tokens, warm output and every timed output passing. Its
[manifest](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/megakernel/optimization/reference/manifest.json)
records **4 vCPU / 24 GiB**, Linux **6.12.113**, NVIDIA **615.78.08**;
original auto/CLC/TMA remains distinct from the native-compatible variant.
No optimized candidate or fresh native pair is published in this snapshot.

The report's **664.56 output tokens/s** is the local optimization target
`1.3 * 511.2`, using its rounded historical DPS reference. The words
"operator target" in that report must not imply a new verbatim quote:
Q49 (the operator's instruction log (private)) requests DPS optimization; D5's adopted significant-advantage line is
over the strongest eligible system on the primary metric (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))).
For orientation only, `664.56 / 757.31 = 0.877527` (rounded), using the
[perf matrix](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/perf/results/matrix.md)'s observed SGLang 128/128
B1 output-rate point. Thus even reaching that local DPS target would not
beat that older serving-rate point, let alone establish D5 SLO goodput.
Different transport, precision, seeds and guest shapes preclude an OS ratio.
Revisit engine selection using qualified whole-service performance; retain
both the faster original Linux reference and the identical-cubin OS control.

### Q49 scheduling follow-up: qualified stock gain, native pair and source closure pending

At [snapshot 403a63e](https://github.com/yunwei37/modelos/tree/403a63e38fb2fdadb4e89d3a9781b5b6ce2d245e),
the [optimization report](../megakernel/optimization/README.md) and
[ledger](../megakernel/optimization/summary.json) supersede the earlier
reference-only snapshot above. This review independently checked every
configuration's parent/changed axis, manifest console/job hashes, guest shape
and PCI before/after identities, and every retained result's reference arrays,
qualification flags, elapsed-time rates and median. No GPU run was performed.
There are **20 configurations**, **19 numerical receipts**, **18 full numerical
passes** and **16 eligible rates** after excluding the **two profiling builds**.
Each full pass checks **320 short + 128 warm + 3 x 128 timed = 832 positions**;
there are **14,976 passing comparisons** across those configurations, not that
many distinct prompts or independent performance repetitions. These counts
come from the per-directory `config.json`, `manifest.json`, `result.json` and
`console.log` linked by the ledger.

| Recomputed observation | Value and boundary | Consequence |
| --- | --- | --- |
| Fresh CLC reference | **511.89847415182265 output tokens/s**, median of three warm 128/128 B1 requests in [reference/result.json](../megakernel/optimization/reference/result.json). | Preserve the new denominator separately from the rounded historical reference. |
| Static cooperative scheduler, full resident grid | **585.0708192116838 output tokens/s**, median of **585.0708192116838, 585.0186058768955, 585.1491272665301** in [static/result.json](../megakernel/optimization/static/result.json). | **1.142943081x** the fresh reference; **1.144504732x** the historical **511.2** denominator, ratios rounded to nine decimals. This is a stock-Linux scheduling result, not an OS speedup. |
| Local optimization target | **664.56 output tokens/s**, the report's historical-reference target; `664.56 / 585.0708192116838 = 1.135862494` (rounded). | Still requires that multiplicative improvement over the selected point. It is not D5's strongest-system primary-metric acceptance line. |
| Numerically rejected width | [threads576/result.json](../megakernel/optimization/threads576/result.json) matches **246/320** short positions; no timed samples. | Ineligible, without a relaxed correctness waiver. |
| Resource-rejected stage count | [ring-three/console.log](../megakernel/optimization/ring-three/console.log) records `qwen_dps_info failed: invalid argument`; no numerical result. | Retain the failure as unavailable, not zero throughput. |

The [static manifest](../megakernel/optimization/static/manifest.json) records
**4 vCPU / 24 GiB**, stock Linux **6.12.113**, NVIDIA **615.78.08** and no guest
network. The accepted shape is Qwen3-0.6B FP16 **128 input / 128 output, B1**;
the owner report includes prefill and generated-ID delivery, excluding TCP,
tokenization and cold loading. Reference and static receipts name identical
kernel-source SHA256 `ba3e1737429cb9154998da82f5cabe8e62022faaf2eb3cc786216034ff1b50fc`
and extension SHA256 `7d946f418394012dd1d0dd636f184afad1909aaaac2a2c74b62a33cbb40c2803`.
Their recorded launch modes differ; identical extension bytes do not mean the
same scheduling path. The [default patch](../../experiments/megakernel/dps-static-default.patch)
changes constructor policy, not CUDA arithmetic. Resident CTA-slot limits
are not physical SM affinity. The selected static configuration has only one
recorded guest with within-guest request repeats; the configuration search
does not provide independent repeats of the winner or a confidence interval.

Separate [reference-profile](../megakernel/optimization/reference-profile/result.json)
and [static-profile](../megakernel/optimization/static-profile/result.json)
builds pass numerics but remain excluded from selection. Their recomputed
median GPU intervals, respectively, are **108.745728 / 92.970880 ms** through
first output and **141.065952 / 125.688192 ms** for the remaining **127 outputs**.
Median tail is **0.000416 / 0.000384 ms**; the host-minus-GPU residual is
**0.049406 / 0.052262 ms**. These are per-field medians of the stored
`phase_ns` rows, converted exactly from nanoseconds. Per-request GPU intervals
sum correctly; independently computed medians need not sum to a representative
request. The residual combines CPU/copy/allocation/launch effects and clock
boundaries, not an isolated Linux cost. Improvement in both GPU phases
supports the device-scheduling explanation; the first-output interval includes
prompt processing and the first head, not attention-only prefill or TCP TTFT.

Source reproducibility remains a separate open boundary. This review confirms
the [A20 audit](../audit/2026-11-01-dps-continuity.md)'s concrete example:
`static/manifest.json` records `optimize-dps.py` SHA256
`216547e9c5baaa6ba9cee9d9c53955828385b83cbbd8970ab158cdb9c1afdede`, while
[the published runner](../../experiments/megakernel/optimize-dps.py) hashes to
`f8f1a24d593ab0322af456279a12786dae0e781c6a53ce914fb8542c2fc984a1`.
The tracked snapshot also lacks `prepare-dps-experiment.py`, `dps-warps.py`
and `dps-chunks.py` named by the manifests. Valid retained arrays/rates do not
establish clean regeneration from the published scripts. Preserve the receipts;
close the gap by publishing the exact required source bytes and bindings,
without rewriting historical hashes (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))).

For D1, static is a qualified local stock candidate under Q49 (the operator's instruction log (private)), not a generic
scheduler policy for all hardware. For D5, it supplies neither strongest-engine
SLO goodput nor optimized identical-engine Linux/ModelOS service evidence.
Do not multiply this gain by the resident TMA/emulated contrast: that experiment
uses a different atomic resident queue and already produces its copy/barrier
gain on Linux. A source-bound optimized native pair and matched client-level
measurements would change the performance assessment. Existing K1/request
recovery and resident new-request acceptance do not transfer automatically to
this static launch/lifecycle configuration (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q49 (the operator's instruction log (private))).

### Q49 optimized gate: stock gain, native body parity and service-input rejection

Read at [snapshot 296cbb3](https://github.com/yunwei37/modelos/tree/296cbb3aa2697e4971307b0ca57cf90cc80599fe).
This supersedes the earlier **optimized-native-pair pending** statement for
the selected parallel-prefill configuration. **V** marks primary committed
records read and independently reparsed here; derived ratios/percentages are
identified separately. This review runs CPU-only checks over existing evidence,
not a new GPU experiment, compilation or clean reproduction.

**Keep three results separate.** The backend's local optimization passes its
original numerical workload; its adapted cubin also runs in ModelOS; the
optimized stock backend fails the wider strict serving-input gate. Those
statements are compatible. None supplies the strongest-baseline service
advantage required by D5 (Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

| Evidence boundary | Recomputed observation | Admission consequence |
| --- | --- | --- |
| Stock Linux, selected TMA backend | **740.8842656295825 output tokens/s**, median of **740.6213112683018 / 741.5495017488422 / 740.8842656295825** (V). | Local engine gain, including prefill and generated-ID delivery; no TCP, tokenization, cold load or continuous batching. |
| Linux, identical native-compatible cubin, recording disabled | **546.1697260058071 output tokens/s** (V). | Eligible body-timing control for the native cubin, distinct from the faster TMA extension. |
| ModelOS, that same compatible cubin | **550.2915866142879 output tokens/s** (V). | Optimized kernel-only numerical/replay gate passes; whole-service qualification remains absent. |
| Stock immutable optimized extension, actual service inputs | **51/53** complete cases, **2534/2640** equal output positions, **two** first-divergence witnesses; `eligible_rate: null` (V). | No accepted rate for the full strict serving corpus. Narrow producer timings remain valid. |

The first row is from [parallel-prefill-v3/result.json](https://github.com/yunwei37/modelos/blob/296cbb3aa2697e4971307b0ca57cf90cc80599fe/docs/megakernel/optimization/parallel-prefill-v3/result.json),
`timings` and `eligible_rate`; its [manifest](https://github.com/yunwei37/modelos/blob/296cbb3aa2697e4971307b0ca57cf90cc80599fe/docs/megakernel/optimization/parallel-prefill-v3/manifest.json)
binds the console/job hashes and **four vCPUs / 24 GiB**, stock Linux
**6.12.113 / NVIDIA 615.78.08** (V). Original qualification checks **320**
short-reference positions plus **128** warm and **three times 128** timed
outputs, **832** comparisons in total (V, summed here), with only the original
**six** distinct input sequences. The selected patch adds layer-major prompt
scheduling with private position workspaces and shared KV; its source
explicitly invalidates shared mbarriers before continuation. It does not add
multi-request batching. The [patch](../../experiments/megakernel/dps-parallel-prefill.patch)
and report describe the mechanism; the phase traces support the scheduling
explanation but do not independently measure cache-hit rates. The selected
point has one guest with within-guest timing repeats; the configuration search
does not supply independent winner repetitions or a confidence interval.

The calculated engine ratios are **1.449304119x** versus historical **511.2**,
**1.447326576x** versus the fresh **511.89847415182265** CLC reference, and
**1.266315532x** versus static-only **585.0708192116838** (ratios rounded to
nine decimals; denominators in [reference](../megakernel/optimization/reference/result.json)
and [static](../megakernel/optimization/static/result.json) results). The
local **664.56 tokens/s** target is exceeded; that target comes from the
optimization report and is **not** D5's strongest-service goodput threshold.
Do not multiply alternative scheduler/configuration gains or borrow a
resident-executor speed ratio from another binary.

**Phase percentages need the right parent.** The following V values are
per-field medians of the separate `phase_ns` timestamp builds, converted
from nanoseconds and rounded to **six decimals**. Those builds pass tokens
but are excluded from winning-rate selection; these are device first-output
intervals, not streamed TTFT or attention-only prefill. Each actual request's
intervals sum correctly; separate medians need not describe one request.

| Profile parent | Through first generated output, ms | Remaining 127 outputs, ms |
| --- | ---: | ---: |
| CLC reference | 108.745728 | 141.065952 |
| Static cooperative | 92.970880 | 125.688192 |
| Static plus parallel prefill | 41.604128 | 130.339360 |

Sources: [reference-profile](https://github.com/yunwei37/modelos/blob/296cbb3aa2697e4971307b0ca57cf90cc80599fe/docs/megakernel/optimization/reference-profile/result.json),
[static-profile](https://github.com/yunwei37/modelos/blob/296cbb3aa2697e4971307b0ca57cf90cc80599fe/docs/megakernel/optimization/static-profile/result.json)
and [parallel profile](https://github.com/yunwei37/modelos/blob/296cbb3aa2697e4971307b0ca57cf90cc80599fe/docs/megakernel/optimization/parallel-prefill-v3-profile/result.json),
`timings[].phase_ns`. Calculated relative to **static**, first-output time
falls **55.250%** and continuation rises **3.701%**. Relative to **CLC**, they
fall **61.742%** and **7.604%**, respectively (percentages rounded to three
decimals). Mixing CLC absolute times with static-relative percentages gives
the wrong direction for continuation. The mixed host/copy/allocation/launch
residual is not a measured OS cost; neither phase attribution nor source
trimming establishes an OS speedup (Q46 (the operator's instruction log (private))).

**The optimized OS pair is real, with bounded timing.** The
[paired record](https://github.com/yunwei37/modelos/blob/296cbb3aa2697e4971307b0ca57cf90cc80599fe/docs/megakernel/optimization/native-paired-results.json),
`linux_stock`, `modelos_kernel_only` and `stock_recorded_correctness`, links
three raw logs. This review rechecks every raw ID against the original CPU
reference arrays: **1792/1792 positions over 24 requests per gate** (V),
**six** cases repeated **four** times. Performance uses only the last
**three** repeats' **128/128 B1** case; the full-recorded Linux run is a
correctness control, excluded from the eligible OS ratio. Both OSes use
**four vCPUs / 24 GiB** (V). The native receipt has no initrd and emits
`cpl=0 mm=none no_libcuda=1`; its own static audit passes. This is a
workload-specific L1 replay result, not generic CUDA support, streaming,
cancel/reuse, allocator lifecycle, training or C2 continuation.

The recorded matched cubin is
`ad2d7c716c0ba0996066528a4cd6df8fdc47948a69ef5527375d828f0360a321`,
with the same FP16 image on both OSes. [Compiler](../megakernel/optimization/native/compiler.json)
and graph records bind **170 CTAs / 320 threads / 81,920 allocated dynamic
shared bytes** (V), static scheduling and the upstream emulated copy/barrier
path. ModelOS uses source export `805e7ba2d809bc1d2993153850cbc5ce9868345b`
and driver `3751c47901dccc668830e38f8970c06788a4e314`; image SHA256 is
`e3eefb11d541369e0862f1bd96bd5ec75b2451ae5b37b5bb66711ab1b76e76d0`.
These identities are recorded by the producer; this review cross-checks
metadata and log hashes, without rehashing the large binary artifacts or
independently inspecting the ELF.

The recomputed ModelOS/Linux ratio is **1.007546849x**, an observed
**0.755%** difference (ratio rounded to nine decimals; percentage to three).
Median CPU request brackets are **234.359383 / 232.603956 ms** and GPU
brackets **234.356544 / 232.594464 ms**, Linux / ModelOS (V, six decimals,
paired record). [Stock timer code](../../experiments/megakernel/prepare-record.py)
and [native timer code](../../experiments/megakernel/patch-native.py) begin after
mapped queue input writes and stop at graph/GPU completion; host output
readback/comparison follows the timer. This is not a client-visible request
rate. Sequential boots and unlocked clocks do not establish causality.
The faster Torch extension and this cubin differ in copy/barrier backend,
ABI/context layout and timer scope; their calculated **26.281%** rate gap
cannot be charged wholly to copying or to the OS. Its presence on Linux
rules out attributing that whole gap to ModelOS.

For the selected new configuration, this review hashes the published
`optimize-dps.py`, `prepare-dps-experiment.py` and `dps-prefill.py` and matches
all **three** to its manifest (V). This closes the earlier blanket
selected-runner-missing description for these files, while preserving the
historical A20 finding at its frozen snapshot. Source identity is progress,
not a fresh clean build or proof that every historical runner is reproducible.

**Wider inputs reject service admission.** The consumer
[parallel-input checked record](https://github.com/yunwei37/modelos/blob/296cbb3aa2697e4971307b0ca57cf90cc80599fe/docs/gpu-serve/l1-throughput-dps-parallel-inputs-checked.json)
and [raw console](https://github.com/yunwei37/modelos/blob/296cbb3aa2697e4971307b0ca57cf90cc80599fe/docs/gpu-serve/l1-throughput-dps-parallel-inputs-boot.log)
(`DPS_STATIC_INPUT_RESULT`) bind exactly the producer's source SHA256
`dce361d17602f5ad31d37118eec08194dab9f4f8341e9f974714e3027d42ea0e`
and extension SHA256
`4f8581b455f555bffad623ac3bd40f3b1c69f6682b3640f33235581994511b25`.
Independent comparison here confirms every planned input ran, using the
stock engine's **2048-position** allocation (V). Original short prompts
all pass; **14/16** of the **128/128** cases pass, while **16/16** each of
**64/1** and **1024/16** pass (V). Both mismatch locations are zero-based:
case **11**, output **10**, actual **1**, expected **198**; case **15**,
output **0**, actual **69**, expected **288** (V). The separate immutable
static extension has the same full-corpus verdict and witnesses in its
[checked arrays](../gpu-serve/l1-throughput-dps-static-inputs-checked.json),
also independently compared here. Completion of all inputs is not numerical
acceptance. Diagnostic elapsed times are not eligible service rates.

This directly rejects the **stock extensions** under the current strict
corpus contract. It does not demonstrate the same new witnesses in the
different native-compatible cubin, whose broader-input qualification is
still missing. Nor does it revoke the narrow passing native pair. Precision,
accumulation path and implementation cause remain unresolved; no golden,
tolerance or corpus change is authorized by this review. Replacing the
handwritten service requires resolving the mismatch or an independently
justified common quality contract adopted by the coordinator, followed by native
streaming/cancel/lifecycle and matched-service acceptance (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)),
Q43 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

**Proposed targeted corrections to current canonical Section 16.** the coordinator
alone edits the canonical text (Q37 (the operator's instruction log (private)), Q44 (the operator's instruction log (private))); no operator answer is needed
(Q40 (the operator's instruction log (private)), Q55 (the operator's instruction log (private))).

| Current phrase / issue | Proposed correction and reversal evidence |
| --- | --- |
| “time to first output 108.7 -> 41.6 ms (-55.3%)” and “continuation 141.1 -> 130.3 ms (+3.7% slower)” mix parents. | Use static's 92.970880 / 125.688192 ms for the quoted static-relative percentages, or retain CLC times with the correctly derived CLC-relative reductions above. Recompute if the raw phase records change. |
| “the engine now beats the SGLang B1 point” conflicts with its own 740.88 versus 757.31 comparison. | State that the quoted DPS point remains below that quoted SGLang point. This is not a matched service comparison; a comparable eligible run would settle competitive performance. |
| “all five short streams” and the pair's 1792/1792 can read as general backend qualification. | Add the later 51/53 actual-input rejection and exact extension identities. Keep narrow producer success, stock service admission and the native cubin's untested broader inputs separate. Reversal requires actual-input numerical acceptance for the proposed default. |
| Rejected controls described as passing tokens include the resource-rejected stage count and numerically rejected CTA width. | Keep resource failure, numerical rejection and slower qualified controls separate, as in the versioned optimization ledger. A later passing rerun changes only its own configuration verdict. |
| The approximate compatibility “cost” can read as a pure copy penalty. | Report the calculated 26.281% rate gap with copy/barrier/ABI/context and timer-scope differences; no exclusive copying attribution is measured. A controlled same-boundary ablation would settle that component. |
| Local optimization target reached can read as project performance acceptance. | Preserve the achieved local backend target while keeping D5's strongest eligible service metric and OS-attribution comparison unpassed. Reversal requires those matched end-to-end measurements, not another kernel-only ratio. |

### CPU source-gate follow-up: the new serving pin also fails

The [latest CPU report](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/test-results/2026-11-01-summary.md)
and [machine summary](https://github.com/yunwei37/modelos/blob/964e7de4e1384cc5574ea8877b53e73ae8ead193/docs/test-results/2026-11-01-cpu-summary.json)
retain run `2026-11-01-034256Z-2845124` at tested project
`cd07278dd05cd5da454cc319bed1eeeac880d85b`: unit/kernel pass, integration
fails source consistency at serving pin `a2eec0eca9ca30319bf8529fca26d5925873c7e3`.
The new pin therefore does not close the previous CPU artifact blocker.
No serving ELF/guest/static/runtime result was produced. Preserve the equality
gate and let serve/trim publish matching sources and rerun; this is separate
from the accepted instrumented GPU candidate (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))).

### Publication follow-up: production kernels and resident DPS

The later the operator's instruction log (private), Q54 (the operator's instruction log (private)),
directs examining and reusing SGLang's kernel code. Carry production-kernel
source identity, license/attribution, model/dtype/resource ABI and correctness
through the existing replay path; the handwritten backend's prefill results
are diagnostics, not a reason to keep inventing replacement model operators.
Reuse is a direction, not demonstrated import, tuned performance or a native
SGLang service. the coordinator decides the integration from the evidence (Q40 (the operator's instruction log (private))).

The concurrently published [DPS handoff report](https://github.com/yunwei37/modelos/blob/9df5feb/serve/gpu-kexec/experiments/dps/README.md)
now demonstrates the selected engine's **resident data-plane continuity**,
including the original TMA helper resolved by libcuda before handoff. The
receiver submits new whole requests to retained code, weights, mappings and
executor, with no post-handoff libcuda or rebuilt RM. This supersedes a blanket
selected-engine-continuity-pending statement. It does **not** demonstrate an
interrupted DPS Request resuming, RM allocation/free or lifecycle adoption,
streaming, cancellation/reuse, or complete C2 service acceptance. Retain the
fresh-RM WPR2 negative separately; that failed mechanism does not refute this
resident path. The report's matched copy/barrier variants diagnose engine
compatibility costs, not an OS or strongest-system advantage. This follow-up
reads the owner report; it does not claim independent recomputation of that
new experiment's raw arrays. The earlier prefill/DPS-rate analysis above stays
explicitly tied to its frozen snapshot.

### Q54 source and capture audit: production reuse is not yet native acceptance

At [snapshot b5dc962](https://github.com/yunwei37/modelos/tree/b5dc962a13200094eb69bc5c1f2b457549ceaf0d),
the [kernel reuse report](../kernels/README.md) and
[source ledger](../kernels/sources.json) advance Q54 (the operator's instruction log (private)) from a direction to
retained, inspectable production source. This review independently recomputed
SHA256 for **15 copied files** and compared every file byte-for-byte with its
pinned upstream URL in that ledger. All matched upstream SGLang commit
`297e54fd105e974cdf401e5b4d20253a22c16f90`. The ledger's wheel RECORD equality
flags are owner-recorded evidence; this review did not reopen the installed
wheel. This count is source coverage, not executed operators, launch coverage
or accepted ModelOS tokens. The preserved package license and original
notices are linked in [PROVENANCE](../kernels/PROVENANCE.md).

The snapshot's tracked `docs/kernels/` contains the report, provenance and
source ledger, with no published `inventory.json`, capture-result token arrays
or measurement result. That establishes **published execution evidence
pending**, not that the owner has never run a capture outside Git. No native
SGLang model or speedup is admitted here. The target configuration in the
report is the existing stock SGLang BF16 attention path; copied Python host
wrappers are not a self-contained node backend. For example,
[`unquant.py`](https://github.com/yunwei37/modelos/blob/b5dc962/serve/kernels/upstream/sglang/srt/layers/quantization/unquant.py)
imports PyTorch and multiple backend dispatch paths. Only witnessed execution
can identify which path the actual model uses; source presence cannot assign
its GEMMs to a particular library or license.

The following are source-level limits of the committed builder tools, not
observed incorrect GPU output or reasons to reintroduce libcuda into ModelOS
(Q26 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))):

| Evidence boundary | What the committed tools establish | What remains to admit the stronger claim |
| --- | --- | --- |
| Executed binary identity | [`capture.c`](https://github.com/yunwei37/modelos/blob/b5dc962/serve/kernels/capture.c), `callback`, saves module-load cubins and queries a launch's module handle, but does not emit that handle or a launch-to-module-ID relation. [`inventory.py`](https://github.com/yunwei37/modelos/blob/b5dc962/serve/kernels/inventory.py), `main`, joins `.text` names to dumped modules and labels a single candidate hash `exact module`. | Treat that label as a unique name/hash candidate within the dumped set. A demonstrated module/function identity binding and capture-gap accounting are needed for actual executed-binary attribution; a unique name does not establish completeness. |
| Launch classes versus execution | `callback` records driver API entry and deduplicates by phase, function, geometry and shared-memory size. [`sitecustomize.py`](https://github.com/yunwei37/modelos/blob/b5dc962/serve/kernels/sitecustomize.py), `launch`, likewise retains the first specialization/phase/grid observation. | Counts are witnessed classes, not dynamic launch counts, durations or successful completions. Changed argument values at the same class are not a request timeline. Bind them to completed work and outputs before claiming coverage or overhead. |
| Graph reconstruction | `callback` enumerates node types and kernel names/geometry at instantiation and separately records graph-launch handles/phases. It does not serialize dependency edges, kernel-node argument bytes or non-kernel-node payloads. `inventory.py` analyzes only `event == launch` rows. | A graph node list is not a replayable dependency graph. Link the executed graph and its bindings, dependencies and relevant node payloads to the exported image. Existing straight-line native graph fixtures do not supply missing production-graph metadata. |
| ABI and resources | Eager capture records parameter offsets/sizes/bytes where `kernelParams` and the parameter query work, and notes whether `extra` exists. Extended launches retain geometry/shared-memory fields. | An empty parameter list can mean unavailable introspection, not a no-argument kernel; `extra` payloads and extended launch attributes are not serialized. Reconstruct pointer ownership, workspaces, constants/relocations, synchronization and required launch attributes, or mark the operation unsupported. Raw pointer bytes alone are not symbolic replay. |
| Numerical and performance admission | [`experiment.py`](https://github.com/yunwei37/modelos/blob/b5dc962/serve/kernels/experiment.py), `main`, writes independent-reference comparisons and distinguishes instrumented capture from measurement. Its final `complete` flag can be true with `all_equal` false; it does not abort on a recorded token mismatch. | Job completion is not numerical acceptance. Preserve and review actual/expected arrays, including precision-dependent differences. Use correctness-qualified uninstrumented results for performance; capture includes instrumentation and forced compilation. No change to quality tolerance is inferred from an import succeeding. |

For D1, the source package supports pursuing the adopted multiple-kernel
execution set without replacing production operators with new handwritten
ones. It does not qualify the set's model ABI, full operator closure, native
Graph, device-side launch or persistent-plus-Graph. For D5, no rate from this
publication fills the strongest-service comparison or same-engine OS
ablation. Carry separate provenance for CUDA/cuBLASLt, PyTorch and FlashInfer
where executed; the SGLang package license does not establish permission to
redistribute every loaded binary (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

The next evidence that would change this assessment is a published capture
with explicit unknowns, executed binary/graph bindings and independent output
checks, followed by native numerical acceptance of that exported work and a
matched same-engine service measurement. These are admission conditions for
claims, not a prescribed implementation route or a new workload/count/SLO.
The implementation owner chooses how to close them; the coordinator decides adoption
from the evidence (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))). Keep the selected DPS path and its bounded
acceptance separate until a production-kernel replacement qualifies.

### Q54 BF16 baseline follow-up: numerical contract before native attribution

At [snapshot 90197e5](https://github.com/yunwei37/modelos/tree/90197e53adedcfa04fa56183f94a1837eb599fa0),
the [exact-flags baseline](../kernels/BASELINE.md) advances the earlier
source-only snapshot: stock production serving now has measured output and
independent-reference checks. This review independently reparsed all arrays
in [token-checks.json](../../results/archive/docs/kernels/results/20261102T045851Z-measure/token-checks.json)
against the existing CPU references, recomputed throughput and latency tails
from the [metrics](../../results/archive/docs/kernels/results/20261102T045851Z-measure/metrics.json), and read the
owner's retained raw requests and benchmark source without running a GPU.
The raw request and benchmark files match their hashes in
[evidence.json](../../results/archive/docs/kernels/results/20261102T045851Z-measure/evidence.json).
Do not infer native execution or completed binary extraction from this stock
measurement (Q26 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

The decisive numerical observations are:

| Reference subset | Independently checked result | Interpretation |
| --- | --- | --- |
| Short CPU/FP32 suite | **320 returned IDs** checked; **2/5 full streams** match. Cases **0/1/3** first differ at one-based positions **9/46/18**. | The strict full-stream gate already fails in stock BF16 SGLang. No native-loader fault is established by that difference. |
| Prefix versus position counts | Matching prefixes total **198/320**; equal positions total **199/320**. | These are different statistics: the first failed case has a later equal position after divergence. `result.json.short_tokens_equal` counts positions, not an exact prefix or full model pass. |
| Long golden subset | The first **four 128/128** cases in the throughput reference match **512/512 IDs**. | These separate checked requests do not cancel short-suite failure or qualify all timed random traffic. |
| Completion versus correctness | [result.json](../../results/archive/docs/kernels/results/20261102T045851Z-measure/result.json) has `complete: true`, `all_equal: false`; the [guest manifest](../../results/archive/docs/kernels/results/20261102T045851Z-measure/manifest.json) has `pass: true`. | Guest/job completion and numerical acceptance are distinct. All failed arrays remain part of the evidence. |

The [server command](../../results/archive/docs/kernels/results/20261102T045851Z-measure/server-command.json)
is byte-identical to the retained original SGLang command: BF16, Triton
attention and the same model path/configuration. This is stock SGLang on
RTX 5090 VFIO, **4 vCPU / 24 GiB**, Linux **6.12.113**, NVIDIA **615.78.08**;
it is not the native ModelOS service. The report records CUDA Graph and radix
cache enabled and no capture library or capture-mode hooks in the measure job.
The committed experiment runner's SHA256 matches the measured manifest;
benchmark source and raw request hashes were verified in the owner's retained
run, rather than substituted with the active perf lane's current files.

There are **three repeats of 32 requests** for each shape/batch, **384 timed
requests** in total. Independently recomputed client output rates are below;
all table values are rounded to **three decimals** from the per-repeat metric
rows, with no averaging across different workloads.

| Input/output, concurrent synchronized batch | Median output tokens/s | Min–max across the three repeats |
| --- | ---: | ---: |
| 128/128, B1 | **759.012** | **758.905–759.713** |
| 128/128, B4 | **2349.911** | **2332.621–2352.411** |
| 64/1, B1 | **179.518** | **176.484–182.301** |
| 64/1, B4 | **299.366** | **284.674–345.540** |

Raw-request checks confirm complete single-token streams and no request
errors in these **12 cells**, recompute output-count/elapsed rates, and
reproduce nearest-rank request TTFT and pooled ITL tails. Each request meets
the frozen metric contract's **TTFT <= 1 s** and **maximum ITL <= 0.05 s**
conditions, so reported closed-loop SLO goodput equals output throughput in
this run. This is observed performance under complete synchronized batch
cycles, including final response drain; it does not establish the maximum
sustainable offered load or an open-loop SLO curve. Request P99 is the maximum
of only **32 samples per cell**. One-output requests have no within-request
ITL observations; their output tokens/s also equals requests/s. Random
throughput requests have returned IDs but no independent expected arrays in
this run. The golden checks are a separate numerical subset. These bounds
matter for F2/F3 and Q46 (the operator's instruction log (private)), Q50 (the operator's instruction log (private)); neither the small tail sample nor the
`all_equal: false` result is hidden by the throughput table.

**Proposed decision for coordinator.** Keep two explicit qualification questions.
For **export fidelity**, compare native execution against the pinned stock
engine's own outputs and intermediate/operator references with the same
image, precision, layouts and declared numerical contract. That can diagnose
an import defect even when both engines differ from the strict CPU reference;
it cannot turn the CPU gate into a pass. For **model/task quality and D5
eligibility**, retain the strict suite's failure until the coordinator records an
independently justified precision/quality contract applied to all contenders.
Changing precision or accumulation requires new code/provenance and a fresh
stock control. Do not edit golden IDs to make the current variant pass, waive
failed cases after seeing results, or silently remove the strongest production
baseline because its numerical contract is unresolved. Keep its measured rates
visible and label eligibility pending; selecting only weaker passing systems
would not settle best performance (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

The evidence that would change that decision is a supported numerical/quality
contract with independent checks, a source/binary-bound native export that
passes it, and matched same-engine and strongest-service measurements under
that contract. No new error tolerance or performance target is invented here.
The [test plan](../test-plan.md) already retains this BF16 failure; its owner
and the coordinator decide the numerical resolution. Small copied-operator fixtures
can progress independently while full-model acceptance remains pending.

The capture implementation has also changed since the frozen source audit
above. Current [capture.c](https://github.com/yunwei37/modelos/blob/90197e5/serve/kernels/capture.c)
uses ELF metadata instead of querying CUDA inside callbacks and serializes
recognized extended-launch attributes; the
[Triton hook](https://github.com/yunwei37/modelos/blob/90197e5/serve/kernels/sitecustomize.py)
registers its function/cubin binding. These are source-level improvements,
not a witnessed capture acceptance. Graph records currently carry
`nodes: null`, while the inventory now counts graph-launch events separately.
The old audit's API-query/node-enumeration/attribute omissions describe its
old pinned source, not these newer tools. Full graph dependency/binding
closure and executed module coverage still need a published capture; the
stock baseline does not supply them.

### Q54 executed capture and native reuse: copy passes, attention ABI stays open

Read at [snapshot 929f80a](https://github.com/yunwei37/modelos/tree/929f80aecf71fd41d08c25fa71f2fd3766da772c).
This supersedes the earlier **published capture pending** and `nodes: null`
status for the new capture tools/results. **V** means read in the primary
records; the independent checks below are CPU-only reads of retained files.
No GPU guest, CUDA call, compilation or new experiment was run by this review.
The unchanged production copy operator now has native fixture acceptance;
production attention and a composed model service do not. That distinction
matters before treating the standard-kernel option as a performance backend
(Q26 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

**Executed identity, not a cache inventory.** Capture
`20261102T061714Z-capture` uses the stock SGLang BF16 Triton-attention path.
This review reruns the frozen [inventory logic](../../serve/kernels/inventory.py)
against existing raw module/CUPTI/Triton/graph files in the retained
`modelos-vfio` Workspace, replacing only its report write with an in-memory
capture. The generated JSON is byte-identical to the committed
[inventory](https://github.com/yunwei37/modelos/blob/929f80aecf71fd41d08c25fa71f2fd3766da772c/docs/kernels/inventory.json):
SHA256 `ea0271c4228b2d7fb6aee83a45a1322891047c52b4da68584394849b87dbc707`.
Every retained loaded module's hash and byte length is independently read.
This is reproducibility of the recorded capture analysis, not a second
independent observation of GPU execution.

| Primary inventory field / evidence | V result | Interpretation |
| --- | ---: | --- |
| `module_count`, `module_bytes` | **51 modules / 191,708,784 bytes** | Loaded ELF containers, not live GPU memory, an OS footprint or all executed text bytes. |
| `triton_launch_classes` | **142** | Phase/specialization/geometry observations; not per-request dynamic kernel counts. |
| `cuda_launch_classes` | **1066** | Retained launch classes across startup/direct calls and graph templates. |
| `replayed_graph_kernel_classes` | **153** | Classes from graph templates actually replayed outside startup; not a full request DAG or a throughput measure. |
| `module_dump_gaps`, `other_gaps`, `graph_template_errors`, `unresolved_launches` | Empty / **0** | No reported gap or unresolved candidate within this observer's recorded scope; not proof of a complete export ABI. |

The [Triton hook](../../serve/kernels/sitecustomize.py) binds the function
handle to a single module-load callback during initialization; **all 142**
retained Triton rows report that single-load observation (V). ELF entry and
parameter-layout checks strengthen the binding. Other CUDA entries are
selected by symbol and parameter ABI among loaded containers; their unique
candidate hashes are not an independent direct function-to-module query.
The inventory marks all retained launch classes `exact module` under those
rules. Keep the identification method visible instead of treating that label
as a stronger universal capture guarantee.

The [graph hook](../../serve/kernels/graph-capture.py) inspects live templates
after instantiation and links later replay to them. Parameter bytes are
observed at instantiation; DAG edges, graph-exec updates and device-buffer
contents remain uncaptured, as `graph_parameter_scope` explicitly states.
Non-kernel node types are not complete serialized operation payloads. Thus
this advances executed-node identity without providing a portable whole-model
replay recipe or qualifying device-side graph launch/persistent-plus-graph.
The observer's CUDA queries run outside CUPTI callbacks; builder use of
libcuda does not introduce libcuda into ModelOS (Q26 (the operator's instruction log (private)), Q45 (the operator's instruction log (private))).

The [family ledger](https://github.com/yunwei37/modelos/blob/929f80aecf71fd41d08c25fa71f2fd3766da772c/docs/kernels/families.json)
and [extraction report](../kernels/EXTRACTION.md) now identify the actual
operator mix: SGLang Triton extend/decode attention; cuBLAS/cuBLASLt GEMM/GEMV;
FlashInfer norm/fused-add-norm; SGLang RoPE, QK norm, activation and KV-store;
and PyTorch argmax. No Triton GEMM path is established by this capture. Reuse
must preserve that actual dependency set, not substitute a generic list of
fast kernels. The source/license and installed-wheel differences remain
separate in [provenance](../kernels/PROVENANCE.md); a SGLang source license
is not provenance for every loaded library binary (Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

**Native copy passes with runtime assertions, not model tokens.** The
[copy binding](https://github.com/yunwei37/modelos/blob/929f80aecf71fd41d08c25fa71f2fd3766da772c/docs/kernels/native-copy-binding.json)
uses the exact loaded `_small_copy_kernel` cubin
`e51b6b5828220e7a7bf8bda6211b92d9e985f909a4dab17076127bad71a4c65b`,
text SHA256 `2bbf0beffe6f35a249ebbbe00d141adc56d79bc7c82c7e59e8b05dc016a30ce8`.
This review rehashes both retained driver and compiler binaries and extracts
the loaded text independently; driver/compiler container identities differ
and must not be silently exchanged. `kernel_patch: none` names unchanged
operator instructions, not unchanged loader/resource handling.

The [boot log](https://github.com/yunwei37/modelos/blob/929f80aecf71fd41d08c25fa71f2fd3766da772c/docs/kernels/native-copy-boot.log)
and [receipt](../kernels/native-copy-result.json) report **three**
`L1_PRODUCTION_COPY_PASS` rounds, each checking **96 int64 words**: **three
32-element vectors**, with expected value `3*i+7` (V). That is **288 reported
word comparisons**, calculated across repeated identical fixture inputs,
not distinct model cases or independently reparsed output arrays; the words
are checked in the native code and not dumped in the log. The
[generator](../../serve/kernels/bind-native.py) confirms the verification loop.
Its elapsed fields are **190,166 / 8,858 / 8,760 ns** (V); the logging timer
covers submission, completion wait **and the output checks**. These are not
GPU-only timings, independent boots, Qwen throughput or a matched OS result.

This fixture uses **four vCPUs / 8 GiB** (V, receipt command), no initrd,
`cpl=0 mm=none no_libcuda=1` markers and its own passing static entry audit.
QEMU exits normally and before/after device ownership stays healthy. This
review verifies the receipt/log hashes and runtime markers, not a new ELF
inspection. The original binary is reused with fresh argument buffers and
fixture values; a single-operator export does not execute a captured model.

**Attention is a specific, still-unresolved negative.** The
[attention binding](https://github.com/yunwei37/modelos/blob/929f80aecf71fd41d08c25fa71f2fd3766da772c/docs/kernels/native-prefill-binding.json)
uses unchanged `_fwd_kernel` cubin
`c609cd92cead2f539d3e2e4b380ccbfe6d05b754d89fd5db0d1fde6b2d367000`.
The [native log](../kernels/native-prefill-boot.log) records **Xid 13** and
completion status **`0x65`**, with no successful attention-output marker (V).
Normal QEMU exit and a passing static audit in its
[receipt](../kernels/native-prefill-result.json) do not change `pass: false`.

The separate [stock control](https://github.com/yunwei37/modelos/blob/929f80aecf71fd41d08c25fa71f2fd3766da772c/docs/kernels/results/20261102T062124Z-fixture/result.json)
reports **262,144 BF16 words** equal to one, zero bad words (V), for
`Q=K=0`, `V=1`, a causal **128-token** fixture. This is an owner runtime
assertion, not a retained output tensor independently re-compared here.
Its [runtime ABI/readback record](https://github.com/yunwei37/modelos/blob/929f80aecf71fd41d08c25fa71f2fd3766da772c/docs/kernels/results/20261102T062124Z-fixture/runtime-abi.json)
records **52,608** instruction bytes matching loaded ELF text, with zero
differences (V). Here the raw retained GPU readback file is available: this
review rehashes it and verifies byte-for-byte equality to that loaded entry.
It excludes a hidden stock text rewrite for **this entry and run**, not every
possible CUDA loader transformation.

The [native report](../kernels/NATIVE.md#what-was-fixed-and-what-remains-unresolved)
records a **24-byte** attention stack frame, production QMD/local-memory
settings, a moved nonoverlapping host arena and **512 MiB** local backing (V).
The copy fixture passes but these adaptations do not make attention pass.
Local-memory/stack/resource ABI remains a hypothesis, not an established sole
root cause or evidence that production attention cannot run without libcuda.
The existing [loader/resource diffs](../../serve/kernels/native-launch.patch)
are distinct from rewriting the imported operator's arithmetic.

**Proposed design/evaluation consequence.** Tighten the existing Model Image
resource manifest to name loaded container and executable text identity,
constant-bank/relocation requirements, typed scalar/pointer bindings,
register/shared/local/stack/TLS requirements and the submission template.
Required resources left unknown must block that operator's admission rather
than inherit smoke-kernel zeros. A node's name, cubin presence and geometry
do not establish that ABI. Keep buffer ownership and graph mutations explicit;
this refines the existing export contract without another runtime abstraction
(Q26 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

The evidence that would change admission is a native attention/operator result
matching its stock binary/input/resource control, followed by a composed
model's export-fidelity and independent quality checks, then native streaming/
lifecycle and same-engine client-level performance. The unchanged BF16
engine's existing strict CPU-reference failure remains a separate numerical
boundary. Neither the copy fixture, capture completion, nor loaded-module
byte count fills D5, C1 or the missing native SGLang model/throughput row.
Preserve the stock success and native failure together. the coordinator can adopt
these targeted corrections under Q40 (the operator's instruction log (private)), Q55 (the operator's instruction log (private)); no operator answer is pending.

### Q49/Q54 broader inputs: a pinned DPS rejection and a separate public service pass

At [snapshot 097a2b3](https://github.com/yunwei37/modelos/tree/097a2b37fa925ae17666c143912f73c706892f5f),
the [broader-input report](../gpu-serve/l1.md#mature-backend-substitution-new-input-rejection)
adds a numerical rejection to the selected backend's qualification record.
This review independently reconstructs the planned input list from the
existing CPU references, reparses both committed guest logs and checks the
[witness](../gpu-serve/l1-throughput-dps-shape-witness-checked.json). A past
short-suite pass remains valid; it does not qualify a larger input envelope
(Q9 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

| Boundary | Independently checked evidence | Consequence |
| --- | --- | --- |
| Exact variant | Both [control receipt](../gpu-serve/l1-throughput-dps-shape-control-result.json) and [witness receipt](../gpu-serve/l1-throughput-dps-shape-witness-result.json) identify cubin `ceb6c01effa2562cea605c9e64b4b8fbffeddedc2e629d64fda8baef229c02fa`. Logs show **170 CTAs x 320 threads**, **81,920 shared bytes**, stock Linux **6.12.113 / NVIDIA 615.78.08**, **4 vCPU / 8 GiB**. | This is the older atomic/emulated-copy whole-request port, not the newer static scheduler or resident TMA queue. No failure is inferred for untested variants. |
| Planned versus run | **37 cases / 2,384 expected output IDs** were planned: the original **five short** cases plus **16 x 128/128** and **16 x 64/1** cases. The reproduced log contains outputs for only **12 cases**. | The final **25 planned cases** were not run after rejection; **1024/16** is outside this wrapper's **256-token** context and was never in this plan. Missing execution is not zero throughput or another failure. |
| Accepted prefix of the suite | The first **11 complete cases / 1,088 output IDs** match independently. | These are the original short cases and first six long-shape inputs, not the full broader suite. |
| Reproduced counterexample | Combined zero-based case **11**, shape case **6**, seed **4700128**, at **zero-based output index 10**: actual **1**, CPU reference **198**. Both guest logs contain that same first mismatch; the reproduced log contains the full actual array. | One-based output position **11** fails. No serving rate is eligible for this failed variant/input suite. |
| Exit versus acceptance | Both QEMU exits are **0**, but the reference program logs `L1_REFERENCE_EXIT=7` and receipts have `reference_pass: false`; post-exit vendor is **0x10de**. | A clean VM shutdown is not a numerical pass. No new hardware execution was performed by this review. |

The [producer](../../serve/gpu-l1/throughput/prepare-dps-control.py) keeps the
qualified cubin and expands only the golden requests; the
[analyzer](../../serve/gpu-l1/throughput/analyze-dps-control.py) retains the
mismatch rather than qualifying a rate. The checked record names FP16 image
SHA256 `191b151da365da620a5e553dcf2ec8ea87bcd9e7af9c02505ec69cfd4cffbef0`
as unchanged before/after. That historical model-digest assertion is owner
recorded: this review did not recover the old before/after digest files at
the recorded build path or rehash the live model. Committed arrays, variant
identities and the two failure receipts are independently checked here.
Precision, internal operator behavior and other possible causes remain
unisolated; the result alone neither identifies a loader bug nor establishes
that every DPS implementation fails the same input.

**Proposed admission change.** Bind “qualified” to source/binary, numerical
contract, actual input set, context, precision and scheduler/launch variant.
Keep the existing DPS stock/native and resident-queue results inside their
accepted suites. A replacement engine must satisfy the actual serving inputs
before inheriting the service's numerical claim. The newer static/TMA variants
need their own broader-input evidence; do not transfer either the old port's
failure or its earlier success to them. Apply the same rule to the unresolved
SGLang BF16 contract above. the coordinator decides backend/quality policy from this
evidence; no reference edits or tolerance waiver are proposed (Q40 (the operator's instruction log (private)), Q41 (the operator's instruction log (private)),
Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

The same publication also closes an older artifact boundary for the
**separate handwritten service**. The
[clean-public receipt](../gpu-serve/l1-throughput-tcp-fast-final-public-result.json)
records Linux `a2eec0eca9ca30319bf8529fca26d5925873c7e3`, driver
`3751c47901dccc668830e38f8970c06788a4e314`, `linux_dirty: false`, an empty
source-patch hash, and image SHA256
`7947fe09a1d9c75ebdf86892ecaf1106207e6014947652d075607784a7cb4d2c`.
It is now an owner-run public-pin acceptance, superseding candidate-only
status for this profile, not an independent clean rebuild by this review.
The [report](../gpu-serve/l1.md#build-cache-recovery-and-pending-scheduling-check)
explicitly records that the original full `vmlinux` later became unavailable;
its historical audit/hash is not a new static inspection of a missing file.

CPU-only parsing of the frozen [full acceptance record](../gpu-serve/l1-throughput-tcp-fast-final-public-acceptance.json),
console and [checked counters](../gpu-serve/l1-throughput-tcp-fast-final-public-checked.json)
reproduces **13,784 output comparisons**, **302 releases**, reference/cancel
prefixes, zero final live arenas, all per-repeat output/goodput rates, TTFT
tails and per-request counters. These results belong to that service, not DPS.
The B4 **128/128** rows expose a concrete tail-latency loss:

| Repeat | Output tokens/s | SLO goodput tokens/s | Passing requests | TTFT failures / maximum-ITL failures |
| --- | ---: | ---: | ---: | --- |
| 0 | **336.116** | **252.087** | **12/16** | **0 / 4** |
| 1 | **311.162** | **272.267** | **14/16** | **1 / 1**, on different requests |
| 2 | **339.062** | **233.105** | **11/16** | **0 / 5** |

Rates above are rounded to **three decimals** from checked/acceptance rows;
miss counts were recomputed from actual request events against **TTFT <= 1 s**
and **every ITL <= 50 ms**. Pooled ITL P99 can stay below the limit while a
request's maximum gap fails it. These are **16-request closed-loop repeats**,
not an offered-load capacity curve or an OS advantage. The owner's prefill/
decode turn-policy candidate is compiled/static-audited only at this snapshot;
GPU/SLO acceptance is pending. A matched same-cubin policy experiment can
test whether scheduling recovers this observed tail loss. Integration of mature
backends and comparison with the strongest service remain separate requirements (Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private)),
Q54 (the operator's instruction log (private))). No speedup or new target is inferred from that candidate's source.

### Public TCP follow-up: accepted tails and exact-input body control

Read at [snapshot f645cc7](https://github.com/yunwei37/modelos/tree/f645cc7d230805ee3c4e2bb5e45e8044a08a9374).
This supersedes the earlier candidate-pending status above for the **handwritten
TCP service only**. The previous image's tail failures remain valid historical
observations. **V** below means read in committed primary records and checked
by CPU-only parsing here; it does not mean an independent rebuild or GPU rerun.
No experiment, GPU guest or host change was needed for this review.

**Artifact and acceptance.** The [public receipt](https://github.com/yunwei37/modelos/blob/f645cc7d230805ee3c4e2bb5e45e8044a08a9374/docs/gpu-serve/l1-throughput-tcp-persistent-public-result.json)
(`build_metadata`, image and exit fields) binds clean Linux
`d6deb5692e3ea5fe4d792997f3b6e262057b95a8`, driver
`3751c47901dccc668830e38f8970c06788a4e314`, an empty source patch and image
`401f86032393bfc996bf0d2a9a303bb5172f4355d021f062ddba797f5f8ecd93`.
The guest has **8 GiB / four vCPUs** (V). The
[acceptance record](https://github.com/yunwei37/modelos/blob/f645cc7d230805ee3c4e2bb5e45e8044a08a9374/docs/gpu-serve/l1-throughput-tcp-persistent-public-acceptance.json)
(`golden`, `concurrency_cancel`, `persistent_cancel_reuse`, `rows`, `final`)
and [console](https://github.com/yunwei37/modelos/blob/f645cc7d230805ee3c4e2bb5e45e8044a08a9374/docs/gpu-serve/l1-throughput-tcp-persistent-public.log)
(`L1_TCP_ACCOUNT`) reproduce **304 balanced releases** and the owner's
**13,852-output** acceptance total (V), including immediate same-socket
cancel/reuse and **100** one-output arena cycles (V). Of that total, this
review re-compares **13,752 retained output IDs** to reference arrays; the
remaining **100** are individually asserted by the hash-matched
[client source](../../serve/gpu-l1/throughput/bench.py) (the one-output loop)
and counted in the console, but their output arrays are not retained. Thus
independent raw-ID comparison and owner runtime assertions have different
coverage; the analyzer's total alone must not conceal that distinction. Canaries and final active/live/arena counters
pass; the receipt records its own static audit, healthy device and normal
exit. This review does not newly inspect the retained ELF.

The HTTP matrix contains **192 requests**, arranged as **three repeats of
16 requests per row** (V). Recomputed event-to-submission TTFT and every
adjacent-token gap satisfy the recorded **TTFT <= 1 s / maximum ITL <= 50 ms**
profile in every request. That profile is a chosen regression SLO, not a new
measurement-derived production guarantee; the long-prompt diagnostic remains
outside the test plan's initial short-prompt acceptance envelope.

| Input/output, concurrency | Output = SLO-goodput tokens/s, repeats in order | Largest TTFT across repeats, ms | Largest ITL across repeats, ms |
| --- | --- | ---: | ---: |
| 128/128, B1 | 192.611 / 192.659 / 192.749 | 25.504 | 6.364 |
| 64/1, B1 | 87.096 / 88.110 / 87.066 | 11.742 | Not applicable |
| 1024/16, B1 | 19.538 / 19.766 / 19.769 | 615.067 | 18.553 |
| 128/128, B4 | 331.905 / 333.282 / 328.398 | 137.844 | 32.327 |

All table values are V, rounded to **three decimals** from `rows[].requests`
and elapsed windows in the acceptance record; they reproduce the
[checked rows](https://github.com/yunwei37/modelos/blob/f645cc7d230805ee3c4e2bb5e45e8044a08a9374/docs/gpu-serve/l1-throughput-tcp-persistent-public-checked.json).
These are warm synchronized closed-loop cycles including final response
drain, with tokenization excluded and an external token-ID HTTP/SSE gateway
through QEMU TCP forwarding. Four binary sessions are established before warm
timing; their connect-plus-handshake costs are separately **0.109 / 0.092 /
0.087 / 0.106 ms** (V, three decimals, `gateway_connect_records`). All **192**
request acquisitions are recorded and no replacement connection occurs (V).
Connection reuse moves startup outside the steady-state boundary; request
pool waiting, forwarding and client drain remain inside it. This is not an
open-loop capacity curve, energy measurement or independent-boot uncertainty.

**Where time still goes.** In the first **128/128 B1** repeat, the mean
charged GPU body is **659.442 ms** inside **664.553 ms per completed request**
(V, three decimals; `rows[0]` GPU sum and whole-cycle window divided by its
request count). Their calculated fraction is **99.231%**; eliminating only
work outside this unchanged serialized body would cap this particular
cycle's improvement at **1.007751x** (derived here as host window / GPU sum,
rounded to six decimals). This conditional bound does not apply to a changed
kernel, overlap, batching or another workload. GPU decode is **5.005 ms per
step** (V, three decimals, `request_mean_ms.gpu_decode / 127`); it still
dominates this path. GPU body includes device-memory traffic and barriers,
not just arithmetic. CPU compute, submission, scheduler, GPU-lock waiting,
allocation and send spans overlap; neither their sum nor the host/body
residual is an exclusive TCP or OS-overhead account. Batched GPU work is
charged once and cannot be subtracted as each request's latency.

The cold record separately reports **1,193,283,584 bytes**, **154.914 ms**
upload, **126.559 ms** CPU staging and **24.958 ms** GPU copy brackets, using
**285** submissions of at most **4 MiB** (V, three decimals for times;
`cold_copy_record`, `cold_upload_ms`). These windows are outside warm serving;
the component clocks do not supply a nonoverlapping cold-time partition.
Do not turn their removal into a warm-throughput improvement (Q46 (the operator's instruction log (private))).

**The input-matched CUDA control closes a different gap.** Its
[checked record](https://github.com/yunwei37/modelos/blob/f645cc7d230805ee3c4e2bb5e45e8044a08a9374/docs/gpu-serve/l1-throughput-matched-selected-checked.json)
(`provenance`, `per_request`, `rows`) and
[raw log](https://github.com/yunwei37/modelos/blob/f645cc7d230805ee3c4e2bb5e45e8044a08a9374/docs/gpu-serve/l1-throughput-matched-selected-boot.log)
(`CUDA_MATCH_TOKEN`, `CUDA_MATCH_STEP`) cover all **53 input sequences**:
the original **five** plus **48** shape inputs, repeated **three** times,
**7,920 exact output comparisons / 159 requests / 8,688 graph submissions**
(V). Parsing here compares actual outputs to the committed independent
reference arrays, not only to each log line's printed expected token.
The recorded cubin is identical to the TCP image:
`dc7a9463a543f1b5d8b668d409ad863ae32fc4c1af031427d22ce66830a69123`;
weight/header/RoPE hashes, **170-CTA / 256-thread** geometry and **64-token**
prefill tile are bound by provenance (V). Frozen binary hashes are recorded,
not independently rehashed by this review.

| Input/output | Stock / ModelOS mean GPU prefill, ms | Stock / ModelOS mean GPU decode per step, ms |
| --- | --- | --- |
| 128/128 | 23.905 / 23.856 | 5.024 / 5.004 |
| 64/1 | 10.681 / 10.672 | Not applicable |
| 1024/16 | 572.348 / 571.676 | 15.752 / 15.678 |

Values are V, rounded to **three decimals**; each mean covers **48 requests**
per shape from `rows`, independently reconstructed from raw brackets. Stock
runs sequential B1 CUDA Graph without a TCP endpoint, recording or timed
initialization. ModelOS B1 values come from the accepted TCP run above.
Unlocked clocks and sequential boots make these small body differences
noncausal. This supplies neither a Linux HTTP/SSE goodput baseline nor B4
policy attribution. The [generator](../../serve/gpu-l1/throughput/matched-control.py)
explicitly preserves this body-only boundary.

**Decision consequence.** D1's replay path now has accepted streamed service
behavior for this image; D5's significant-advantage gate is still unmet. The
fair phase policy and persistent sessions changed together across the old
and new public versions, so their individual effects are not identified; the public kernel parent/configuration
also changed.
The next decisive performance evidence is the selected mature backend's
actual-input streaming/lifecycle qualification and an eligible same-core,
same-policy, same-protocol Linux service comparison, followed by the strongest
production-service comparison. Single-variable policy/session controls would
settle their attribution if that becomes a paper claim. Do not relabel this
handwritten regression closure as DPS acceptance or an OS advantage
(Q40 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q48 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)), Q54 (the operator's instruction log (private))).

### Q48/Q49 alternative: FP32 AlpinDale passes the actual-input gate

Read at [snapshot 8696ff2](https://github.com/yunwei37/modelos/tree/8696ff22783ecd46ddc40e552d51f15a3e9cc2a5).
The [lane report](../gpu-serve/l1.md#fp32-mature-backend-alternative-full-input-gate),
[complete checked arrays](../gpu-serve/l1-throughput-alpin-fp32-inputs-checked.json)
(`raw.cases`, `provenance`, `eligible_rate`),
[original console](../gpu-serve/l1-throughput-alpin-fp32-inputs-boot.log)
(`ALPIN_INPUT_RESULT`, `ALPIN_INPUT_DONE`) and
[guest receipt](../gpu-serve/l1-throughput-alpin-fp32-inputs-result.json)
now qualify an existing alternative on the **actual** frozen serving inputs.
This advances its earlier short-suite-only acceptance. It does not repair or
requalify a DPS binary (Q43 (the operator's instruction log (private)), Q48 (the operator's instruction log (private)), Q49 (the operator's instruction log (private))).

**V, independently recomputed from the console and independent references:**
**53/53 distinct complete inputs and 2,640/2,640 generated IDs** agree exactly.
The corpus is the unchanged [five short references](../minimal-serve/reference.json)
plus [48 serving references](../gpu-serve/l1-throughput-reference.json),
`cases`: **16** each at **128/128**, **64/1** and **1024/16**; the five
short inputs each generate **64** IDs. These are sequential B1 cases, not
concurrent clients. The earlier DPS witnesses also pass: zero-based
`case:output-index` **11:10 -> 198**, **15:0 -> 288** and **20:30 -> 6169**
(V, the corresponding `raw.cases[].actual` entries). These finite inputs do
not establish arbitrary-context or model/task accuracy.

The tested mode is AlpinDale's pinned upstream
[`5030e154d39ecd054df03eb4dd9c8aa8185414d1`](https://github.com/AlpinDale/qwen_megakernel/tree/5030e154d39ecd054df03eb4dd9c8aa8185414d1)
with the already-published [padded argmax](../../experiments/megakernel/qwen-padded-argmax.patch)
and [FP32 hidden/KV/barrier patches](../../experiments/megakernel/qwen-fp32-activations.patch).
It keeps BF16 weights and explicitly uses FP32 hidden state, KV and RoPE;
the original BF16 execution mode remains unqualified. The
[actual-input adapter](../../serve/gpu-l1/throughput/alpin-control.py), `guest`,
imports the producer's existing extension directly, casts the buffers and
supplies checkpoint-derived RoPE. It checks source/extension hashes before
and after the run. The checked provenance identifies kernel source SHA256
`7c9e21571cddec0416c1573d98e586640ec9ab1472338f244645c61cedafdaed`
and extension SHA256
`18988de4bad204bf5cef4d42458cfa1311038d0dc9dee1a770b9af4fc2ed3d3e`.
A read-only review of the retained producer files independently matches all
**seven** file hashes and all **five** harness-artifact hashes in the receipt
(V, `provenance.files` and `artifacts`); the retained adapter and golden arrays
also equal the frozen repository copies. No CUDA import, build or GPU run was
performed by this review. Current hash equality is not a clean rebuild or
independent observation of every runtime assertion.

**Execution and memory consequences for D1.** The retained, hash-identified
`qwen_megakernel/model.py`, `Decoder.step`, calls the extension once per token
and returns `_out_token.item()`; `reset` resets the cursor and clears KV.
`csrc/torch_bindings.cpp`, `decode`, selects `launch_ldg_decode_direct`.
The corresponding `csrc/kernel.cu` entry launches the model-body grid, clears
the head counter and launches the separate fused LM head. This is a
source-derived control-flow observation, not a dynamic launch trace or a
whole-request single-launch result. The numerical gate uses Python/ordinary
CUDA to coordinate prompt and output steps; it does not validate native
Graph, device-side Graph or a persistent whole-request loop (Q45 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).
D1 already permits several checked load-time kernels: no new runtime or
megakernel definition is needed to admit this candidate for porting.

The retained model's KV dimensions are **28 layers x 8 KV heads x 2,048
positions x 128 elements**, and both K and V are cast to FP32 by the adapter
(V, the hash-identified `model.py` constants/allocation and adapter `guest`).
**Calculated payload, not measured allocation or usable capacity:**
`2 * 28 * 8 * 2048 * 128 * 4 = 469762048 bytes = 448 MiB` for K+V,
versus **224 MiB** at BF16 element width. This excludes weights, scratch,
allocator reservations, temporary conversion buffers and driver state; it is
not measured VRAM occupancy or a multi-request admission limit. Preserve typed
buffer and capacity identity when comparing Linux with ModelOS; changing
precision can change both arithmetic and the memory budget (Q41 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

**What is not a performance result.** The new receipt is an ordinary Linux
**6.12.113** guest with **8 GiB / four vCPUs**, initrd, read-only Workspace/root
mounts and no network (V, `command`). Recording is false, trace size is zero,
QEMU exits zero and the GPU vendor is `0x10de` before/after (V, receipt fields).
Both `eligible_rate` fields are `null`. Per-case elapsed fields lack a
warmup/repetition or service protocol and remain diagnostic. The producer's
older **470.4911774615473 tokens/s** median (V, recomputed median of
[three timing rows](../megakernel/results/qwen-fp32/metrics.json), `B1`) belongs
to its **128/128**, **24-GiB/four-vCPU** warm direct-ID guest
([producer receipt](../megakernel/results/20261102T013149Z/manifest.json)).
It is not a new full-corpus rate, native result, streaming goodput or a floor
for this port. No rate ratio against DPS, the handwritten TCP service or a
production engine is admitted by joining these records.

**Decision supported and reversal evidence.** Keep DPS selected under Q49 (the operator's instruction log (private)),
retain its exact failed variants, and record this explicit FP32 candidate as
stock actual-input-qualified and **native/performance pending**. It is an
available evidence-backed alternative under Q48 (the operator's instruction log (private)), not proof that the
selected DPS witnesses are inherent to all megakernels. Switching the
execution engine is the coordinator's recorded decision under Q40 (the operator's instruction log (private)), Q55 (the operator's instruction log (private)), after its
native numerical/lifecycle gate and matched end-to-end performance establish
which eligible implementation is strongest (Q41 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

The next settling evidence is the same arithmetic loaded through L1 with
explicit body/head dependencies, counter initialization, typed buffers,
position/KV ownership and completion/readback; then the unchanged service
protocol's streaming, cancellation/reuse and resource-release acceptance.
Export fidelity and independent-reference quality must both pass. Follow
with the same exported engine on Linux and ModelOS and the perf matrix's
strongest eligible service control, under the [test plan](../test-plan.md).
Do not add a throughput promise or call the binding **1.3x target** met from
stock numerical correctness. Training, GB10 and concurrent B1 instances need
their own evidence. A source/extension/ABI change reopens this qualification;
a broad-quality failure would narrow the admitted input envelope rather than
silently change its references.

### Late CPU closure: clean synchronized source and full acceptance

While this review awaited the shared checkout's publication, test commit
[`463281f`](https://github.com/yunwei37/modelos/commit/463281f592aaa5434cec34c1db212a166a09a99e)
published run `2026-11-01-053758Z-3115222`, tested at project
`c2a01f56b22e5bb96a6da5b32eed688e48580590`. Its
[CPU summary](https://github.com/yunwei37/modelos/blob/463281f592aaa5434cec34c1db212a166a09a99e/docs/test-results/2026-11-01-cpu-summary.json)
records unit, kernel and integration **PASS**. The earlier source/pin mismatch
is now closed for this tested configuration; old failed runs retain their
verdicts. The [provenance record](https://github.com/yunwei37/modelos/blob/463281f592aaa5434cec34c1db212a166a09a99e/docs/test-results/2026-11-01-053758Z-3115222/source-provenance.json)
records all **four** source comparisons passing at serving pin
`a2eec0eca9ca30319bf8529fca26d5925873c7e3`, and the built serving image passes
its own entry audit. This review reparses those immutable receipts and
[runtime arrays](https://github.com/yunwei37/modelos/blob/463281f592aaa5434cec34c1db212a166a09a99e/docs/test-results/2026-11-01-053758Z-3115222/evidence/integration-results.json):
**320/320** greedy tokens, **four** complete concurrent streams, a **four-token**
cancellation prefix and **115/115** balanced releases, with zero final active/
live/arena counters. It does not rebuild or run a guest. This closes the
current CPU artifact blocker for the recorded image, not C1 performance,
GPU qualification, training, soak or full C2 (Q25 (the operator's instruction log (private)), Q26 (the operator's instruction log (private)), Q36 (the operator's instruction log (private)), Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private))).

## D2: retained data first, reconstructed execution

**Decision.** First deliver retained model data plus reconstructed execution
(K1); report live device-context adoption (K2) independently. Do not call full C2
complete from RAM continuity alone (Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private)), canonical D2).

**Support: RAM and bounded K1 reconstruction work; full C2 is unproved.**
The [trim receiver](../kernel-trim/README.md#kho-receiver-integration-2026-11-01)
now links and boots without restoring user MM/VFS. Its
[warm result](../kernel-trim/kho/warm-result.json) validates **2097152 bytes**
from an ordinary Linux producer, then executes kernel-only workers.
The [separate K-lane receiver run](../gpu-serve/kexec.md#2026-11-01-receiver-link-and-stock-to-modelos-ram-acceptance)
also passes RAM continuity. The probe-free trim receiver and the K lane's
probe-containing image are distinct artifacts; their image costs must remain
separate. Neither RAM run uses a GPU or retained model objects.

The [K1 GPU experiment](../gpu-serve/kexec.md#2026-11-01-k1-gpu-bring-up-and-checked-first-token)
transfers checked weights/cubin and produces the reference first token after
normal release of the old CUDA context. The later
[cache-state control](../gpu-serve/kexec.md#cache-state-attribution-and-corrected-gpu-default)
identifies and repairs the earlier cold-path PAT confound. Its repeated
observations are detailed below; historical cold/warm startup values must not
support a recovery-speedup claim. That earlier experiment has no request
continuation; the current request-state result above now adds bounded KV/cursor
resume. Job-state and production recovery remain unqualified. The [K2 result](../gpu-serve/kexec.md#2026-11-01-k2-precise-negative-result)
remains a measured failure before adoption: fresh RM rejects already-live WPR2
state. The old-handle control query never executes. The cache experiment uses
its own pinned source/cubin and does not rerun K2. Public source recipes and
bounded raw results now accompany the corrected control; no bit-identical
kernel rebuild or independent review is claimed.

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
execution. Actual KV/cursor reconstruction and the later resident DPS path now
have separate bounded evidence; complete request/job and device-lifecycle
recovery remain unqualified. Fresh-boot L1 and RAM
correctness cannot replace the actual K1 evidence or establish a recovery gain;
the unmatched single K1/cold observations do not establish one either.

### Independently checked resident DPS: continuity, cost and admission limits

At snapshot [`d37d84f7`](https://github.com/yunwei37/modelos/tree/d37d84f787854a83fdb13ff8eda249ec67fd4540),
the [paired DPS report](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/experiments/dps/README.md) is now checked against the six retained `*/boot.log` and
`*/result.json` pairs, independent CPU references, compiler receipts and source
timing brackets. This supersedes the initial report-only admission above.
It adds evidence for the selected engine's Model Instance lifetime under
Q35 (the operator's instruction log (private)), Q49 (the operator's instruction log (private)); it does not change the binding performance gate (Q41 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

**Numerical and configuration scope.** Each OS phase in each guest executes
**24 B1 requests**, six cases over four rounds: **1,792 output comparisons**.
Across **six guests**, this is **21,504**, including **10,752 after kexec**;
there are **448 distinct reference output positions**, repeated across rounds,
guests and OS phases. The two source shutdown probes per guest are additional
checks, not part of that request-array count. All arrays match the existing
five short references and the separate long reference; all guests exit normally
with vendor `0x10de`. The [primary summary](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/experiments/dps/summary.json), `rows`, and
[analysis source](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/dps/analyze.py) identify these denominators.
No fresh GPU run, build, binary reproduction or new workload is claimed here.

Both variants retain upstream DPS math and a resident atomic-scheduler wrapper;
the original auto/CLC configuration is not this comparison. The
[compiler receipts](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/experiments/dps/build-tma/compiler.json)
record **170 CTAs × 320 threads**, **81,920 dynamic shared bytes**, B1/context
scope as bounded in the report. The
[TMA relocation record](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/experiments/dps/build-tma/relocations.txt)
contains `__cuda_syscall_cp_async_bulk_unicast`; the
[emulated record](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/experiments/dps/build-emulated/relocations.txt)
does not. Old Linux resolves this helper once through libcuda. The receiver
keeps the loaded code/mappings; this is not a working helper resolver in the
fresh native loader, nor fresh RM bootstrap after handoff.

**Matched warm request result.** The [primary summary](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/experiments/dps/summary.json), `rates` and
`tma_emulated_ratio`, contains the following values rounded to six decimal
places. Each rate is a median of three guest medians; each guest median uses
three warm 128-input/128-output B1 requests after its first round is warmup.

| Resident variant, identical cubin within each OS pair | Linux output tokens/s | ModelOS output tokens/s | ModelOS/Linux |
| --- | ---: | ---: | ---: |
| TMA/mbarrier, atomic scheduling | 447.042282 | 447.035935 | 0.999986x |
| Emulated copy/barriers, atomic scheduling | 351.767276 | 352.050241 | 1.000804x |

TMA/emulated is **1.270847x on Linux** and **1.269807x on ModelOS**
(rounded). Preserve the same-TMA near-parity result as negative evidence for
an OS throughput advantage in this condition. The changed copy **and barrier**
backend explains a compatibility-path contrast, without isolating each
component. Sequential OS phases, unlocked clocks and the small guest sample
do not establish a causal sub-percent OS effect or population confidence
interval. Original CLC DPS, production engines and the earlier fresh-RM
compatible cubin are different configurations, not denominators for this pair.

The [producer timing source](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/dps/producer.c) and
[tested receiver](https://github.com/yunwei37/linux/blob/f8f3a768102d7026a9cea1c0c4983bae60e095b2/init/modelos_dps.c),
`consume`, bracket input/command population, completion wait and CPU output-ID
copy; validation/logging follow the elapsed-time stop. These brackets include
more than the older native pair's submit-through-completion interval. Neither
includes network, tokenization, cold loading or initial boot. Do not pool them
as one timing series or subtract GPU globaltimer from host time to name OS cost.

**Handoff result and endpoint.** The [primary summary](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/experiments/dps/summary.json), `handoff`, gives TMA
quiescence-to-first-completed-new-request median **1.507 s**, range
**1.406–1.808 s**; kexec-marker-to-that-completion median **0.703 s**, range
**0.703–0.704 s**. Emulated values are **1.810 s [1.308–2.009]** and
**0.804 s [0.804–0.906]**, respectively. These are rounded to three decimals;
the [runner](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/dps/run.py) detects host markers by
**100 ms polling**, so fine displayed differences do not imply fine timing
resolution. The endpoint is a complete new **64-output** request. Initial
Linux/driver/model preparation, target-image preload and gateway reconnect are
excluded; publication/file-poll delay and both source probes are in the full
pause. This is neither streaming TTFT nor the next token of an interrupted
Request. A numerically shorter interval cannot pass the earlier recovery SLO
on a different endpoint or be divided by the K1 continuation pause as a speedup.

**Ownership cost and next evidence.** All guests have **16 GiB / 4 vCPU**.
The raw `KEXEC_LIVE_QUARANTINE` line records **16,099,483,648 bytes** unavailable
to allocation, with **1,073,741,824 bytes** of scratch. The tested
[KHO source](https://github.com/yunwei37/linux/blob/f8f3a768102d7026a9cea1c0c4983bae60e095b2/kernel/kexec_handover.c),
`kho_memory_init`, reserves all non-scratch RAM, including inert old metadata,
until VM exit. This is conservative retention, not a measured minimum GPU
DMA footprint, a zero-copy capacity saving or a production reclamation policy.
The accepted KVM/VFIO environment also preserves the host translation boundary;
native bare-metal IOMMU ownership requires separate evidence.

The [handoff schema](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/dps/handoff.h) carries magic,
version/length, queue GPA, serial, copy mode, probe status and checksum. The
receiver checks reservation/alignment, completed source probes and a parked
queue before issuing commands. Image/code/layout identities in
[inputs.json](https://github.com/yunwei37/modelos/blob/d37d84f787854a83fdb13ff8eda249ec67fd4540/serve/gpu-kexec/experiments/dps/inputs.json) are experiment
provenance; they are **not fields checked in that live descriptor**. It lacks
the proposed full Model Image identity, Request KV/cursor, object generation
and device-epoch ownership manifest. This bounds the accepted fixture; it is
not evidence of a miscompute or an isolation requirement being reintroduced.

For C2/F7 closure, keep three results separate: K1 interrupted-request data
reconstruction, resident selected-engine new-request continuity, and fresh-RM
adoption (the earlier WPR2 negative). The next owner evidence should identify
the actual live DMA/mapping dependencies and costs, then demonstrate any claimed
safe reclaim, repeated handoff, generation change, cancellation or resumed
request state with an explicit compatibility descriptor and client endpoint.
Retain failed probes and old/new ownership boundaries. These are proposed
closure conditions for the claims eventually made, not new hardware runs or
fixed implementation instructions. Current C1 goodput, full C2 service, Jobs
and native GB10 remain unqualified (Q9 (the operator's instruction log (private)), Q35 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))–Q43 (the operator's instruction log (private))).

### C2 capacity follow-up: source-free RAM reuse with a surviving GPU instance

At [snapshot f4255c0](https://github.com/yunwei37/modelos/tree/f4255c04590a2fe5977f1a229939f740041dcae6),
the [buddy-reuse experiment](../../results/archive/experiments/gpu-kexec/runs/buddy/README.md)
advances the earlier whole-RAM quarantine result above. This review reran the
frozen CPU-only analyzer and obtained exactly its
[summary](../../results/archive/experiments/gpu-kexec/runs/buddy/summary.json), then independently
decoded all **five 2 MiB snapshots**, checked their checksums/populations and
protected queue bits, and reparsed every committed token array, guest receipt,
arena marker order and host timing subtraction. The **15 archived run files**
(logs, results and compressed snapshots) match the hashes in the retained
[raw ledger](../../results/archive/experiments/gpu-kexec/runs/buddy/raw-sha256.json). No GPU or
new guest was run. Preparation build logs are not part of that hash count.

| Observed boundary | Recomputed evidence | Meaning |
| --- | --- | --- |
| Positive policy, **three independent 16 GiB / 4-vCPU guests** | Returned bytes: **13,678,497,792 / 13,764,337,664 / 13,756,080,128**. Median **12.811 GiB**, remaining non-scratch reservation **2.182 GiB**; GiB values rounded to three decimals using `bytes / 2^30`. | Relative to the policy-off **16,099,483,648-byte** reservation, the median reservation reduction is **85.444%**, rounded to three decimals. This is reusable host RAM, not additional GPU VRAM or demonstrated KV capacity. |
| Real allocation after handoff | Each positive run allocates **4,096 order-9 blocks / 8 GiB**, fills every byte before the first receiver request, holds them across all **24** receiver requests, then scans and frees them with **zero bad/live test blocks**. | A real capacity/overwrite check, beyond reporting free-page counters. It does not overwrite every returned page or prove safety against arbitrary later DMA. |
| Negative controls, **one guest each** | Policy-off and bad-checksum runs return **zero pages** and deny the same arena; both still produce correct GPU outputs. The corrupt bitmap's population differs by **one bit** and its checksum fails. | The release policy and metadata rejection determine capacity in this matrix. Failure to allocate is not fabricated throughput or GPU failure. |
| Numerical work | **17,920 comparisons**, including **8,960 after handoff**: each OS checks **24 requests / 1,792 IDs** per guest. | These repeat the same **448 reference positions** over rounds; they do not qualify new inputs, concurrent requests, training or interrupted Request restoration. |

The source snapshot is taken from actual buddy heads/orders, not zero page
refcounts. The pinned [source callback](https://github.com/yunwei37/linux/blob/9d2e1a00ad851a756422c854b4ddda6708adaf3d/kernel/kexec_free_snapshot.c),
`modelos_kexec_snapshot_free`, checks IRQ-disabled capture and zone trylocks;
allocated pages and per-CPU cached free pages are excluded from the free-list
snapshot. Its header/bitmap is distinct from the retained DPS queue descriptor.
The pinned [receiver](https://github.com/yunwei37/linux/blob/fbdace04e7494d0081c8fb28b841cfa46a401b94/kernel/kexec_handover.c),
`modelos_keep_boot_reservations` and `modelos_reclaim_source_buddy`, captures
new boot reservations before whole-RAM reservations merge, validates the
metadata/queue/named ranges and normal-RAM membership, then removes only
eligible source-free reservations outside those boot ranges and KHO scratch.
The new allocator constructs its own page metadata. The snapshot does not
import old `struct page` state or authorize freeing a GPU pin by inference.
These are source-level checks; the archived bitmap alone does not enumerate
all final released PFNs after the receiver's exclusions.

The positive runs' median source-quiesce-to-first-complete-new-request record
is **2.113 s** (**2.109–2.621**); from the kexec marker it is **1.308 s**
(**1.306–1.312**), rounded to three decimals. Both include arena filling;
median fill is **0.625 s**, while **0.554 s** scan/free occurs after the
requests and outside that pause. Host marker polling is **100 ms**. The
policy-off kexec interval is **0.703 s** without a successful arena fill; no
handoff-speed advantage follows from these unequal work windows. Initial
preparation, image preload and gateway reconnect remain excluded. Warm
receiver throughput is **446.329 tokens/s** median (**445.893–446.991**),
rounded to three decimals, with no observed OS throughput advantage. This is
whole new-request execution, not streamed TTFT or interrupted-request resume.

**Proposed design update.** The demonstrated reclaim path now has a
conservative capacity contract: retain old in-use RAM, reject invalid free-page
metadata, and reuse only positively identified source-free RAM after protecting
new boot state. Thus the older whole-RAM reservation is no longer an inherent
cost of every resident handoff. The remaining reservation still includes old
CPU/page-cache state and new boot protections, not a measured minimum GPU
working set. This is supporting C2 ownership/capacity evidence under Q35 (the operator's instruction log (private)),
not a completed Model Image/Request lifecycle, an offload/GB10 capacity result,
a C3 guarantee or D5's strongest-system performance advantage (Q41 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

Keep the tested source/receiver pins in
[provenance](../../results/archive/experiments/gpu-kexec/runs/buddy/provenance.json):
`9d2e1a00ad851a756422c854b4ddda6708adaf3d` and
`fbdace04e7494d0081c8fb28b841cfa46a401b94`. Their later integrated branch tip
is explicitly untested in this experiment. GPU code, weights, mappings and
atomic/TMA queue remain the previously qualified resident variant; this does
not import the static scheduler's speed or the separate older cubin's broader-
input failure. Trusted source-driver page/DMA lifetime correctness and the
same KVM/VFIO mappings are assumptions. GPU-owned allocations stay quarantined
until VM exit. Safe GPU resource allocation/free, repeated handoff, device-epoch
control, external-service recovery and native GB10 require their own evidence;
these remain correctness/lifecycle boundaries, not renewed tenant-isolation
gates. the coordinator can adopt the bounded capacity result under Q40 (the operator's instruction log (private)), Q42 (the operator's instruction log (private)), Q43 (the operator's instruction log (private)).

### C2 external TCP follow-up: retained Requests, duplicate suppression and a Linux control

Read at [snapshot 6c6f608](https://github.com/yunwei37/modelos/tree/6c6f608ef502aebf7d0534ce579de22ff2de1b6d).
This advances the earlier console/new-request-only evidence: a process-local
external token-ID client reconnects after planned kernel replacement and
finishes the same parked Requests. **V** denotes primary records read and
CPU-only recomputation here; no new GPU run, build or network service was
started. Both ModelOS and the full-Linux same-core control pass. Retained
request continuity is consequently not exclusive to the trimmed substrate
(Q35 (the operator's instruction log (private)), Q40 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private))).

**Exact evidence and workload.** The [summary](https://github.com/yunwei37/modelos/blob/6c6f608ef502aebf7d0534ce579de22ff2de1b6d/serve/gpu-kexec/experiments/tcp/summary.json)
links the full six-cell matrix: **three ModelOS and three Linux successors**,
each with **six** parked Requests, **five 64-output** cases and **one
128-output** case, paused after **32 outputs each** (V). These are **six
pinned input sequences** repeated across guests, not a diverse production
trace or **36** distinct inputs. All guests are **16 GiB / four vCPUs**
(V, per-run `command`). The retained DPS/TMA continuation cubin is
`f5f4e06fe26376d9931ceeac1608d27d0ce523e3fbec993c6716c4c0ca255988`;
it is not the static/TMA optimization extension or native-compatible cubin
from the separate rate experiments.

This review verifies all **27** hashes in
[raw-sha256.json](https://github.com/yunwei37/modelos/blob/6c6f608ef502aebf7d0534ce579de22ff2de1b6d/serve/gpu-kexec/experiments/tcp/raw-sha256.json),
runs the frozen CPU-only [analyzer](../../experiments/gpu-kexec/tcp/analyze.py) to
reproduce the complete summary, and independently reconstructs logical
outputs, duplicate flags, source/receiver phases and timing from each
`matrix/<receiver>-<repeat>/client.json`. Every received ID is compared with
the independent committed [short](../minimal-serve/reference.json) and
[128/128](../gpu-serve/l1-parallel-128-reference.json) reference arrays.

| Recomputed primary observation | Per guest | Whole measured matrix |
| --- | ---: | ---: |
| Exact logical outputs | **448** | **2,688** |
| Newly generated receiver outputs | **256** | **1,536** |
| Received token frames | **450** | **2,700** |
| Identical intentionally repeated sequence/token receipts | **2** | **12** |
| Receiver GPU commands | **256**, serials **51..306** | No extra commands from the retransmissions |

All values above are V; matrix totals are sums here over the six raw clients.
The only duplicate receipts are Request **1**, sequences **31** and **32**
(zero-based). Each final logical sequence and ACK count matches its complete
reference. A generation-**2** resume against retained generation **1** is
rejected with `ESTALE` while the device serial is still **50**, before new
GPU submission (V, each boot log). Every completed Request has
`emitted=acked=total` and `budget=0`. Source probes **49/50** acknowledge the
parked boundary, rather than generating extra output.

**What the protocol guarantees in this test.** The
[client](../../experiments/gpu-kexec/tcp/client.py) deliberately leaves the first
Request's prefix ACK one behind, then drops a receiver connection after
seeing its first new token but before ACK. The pinned
[receiver](https://github.com/yunwei37/linux/blob/bcf6a28cf9e805f116c5532382362c77d43af78a/init/modelos_kexec_tcp.c),
`next_token`, first completes GPU work and caches the token while advancing
cursor/budget; `connection` sends from that cache and advances ACK separately.
On reconnect, an unacknowledged token is resent from the cache without
advancing the GPU cursor again. Client-side suppression accepts only the
identical already-seen sequence/token, never a conflicting value. This is
bounded volatile duplicate suppression, not durable or multi-client
exactly-once execution.

The [versioned request record](https://github.com/yunwei37/linux/blob/bcf6a28cf9e805f116c5532382362c77d43af78a/include/linux/modelos_kexec_tcp_request.h)
retains IDs/generations, slots, cursor/budget, ACK count and cached output.
Its tested `MOSREQ02` layout validates source/receiver state, not arbitrary
Model Image upgrade compatibility. This review compares its bytes and the
wire header against the committed builder copies. The test uses a cooperative
checked token boundary, with no in-flight token command at kexec; it does not
checkpoint a partially executing GPU kernel or recover a crash between GPU
completion and CPU cache/checksum update. TCP sockets and virtio-net state
are recreated; application sequence state is retained. The receiver serially
handles the parked requests, not a concurrent offered-load service.

**Client-visible timing, with every limit retained.** Values below are V,
rounded to **six decimals** from `summary` and independently recomputed raw
client events. Each range has **three guests**. HANDOFF means receipt of the
source discontinuity frame after prefixes are parked and their declared ACK
counts are recorded; the endpoint is the first correct **new** sequence,
excluding the cached duplicate and any kernel READY marker.

| Profile | HANDOFF to first new client token, median [min, max] s | HANDOFF to all remaining Requests complete, median [min, max] s | Median per-guest GPU-command wall median, ms |
| --- | --- | --- | ---: |
| ModelOS | **0.475357 [0.472136, 0.476031]** | **2.560228 [2.547973, 2.563083]** | **7.377211** |
| Full Linux, same core/protocol | **1.355082 [1.354329, 1.358565]** | **2.859812 [2.849746, 2.868729]** | **4.639583** |

The [controller](../../experiments/gpu-kexec/tcp/run.py) and client share a Workspace
monotonic clock. Client timestamps are direct events; console kexec/listener
markers are sampled every **10 ms** (V, controller), not device timestamps.
The primary pause includes source publication/shutdown, receiver boot/free-RAM
handoff, NIC/TCP recreation, retry/HELLO, stale-generation rejection, cached
replay, new GPU work and client delivery. It excludes source/model/firmware
preparation, target-image preloading, prefix generation/admission and a
text HTTP/TLS/tokenization frontend. No actual socket survives the reboot.

The full-Linux control uses the same built-in kernel-thread consumer,
protocol/cubin/request data and modified KHO/DMA retention path, with idle
BusyBox init and normal user-MM facilities retained. It is not unmodified
stock Linux, a CUDA-context reload baseline or the strongest tuned service.
Both targets share a source tree; their configurations and facilities differ.
Verbose earlyprintk and full Linux's duplicate serial-console output are not
equally minimized. Reconnection/IP readiness also amplifies boot differences.
Consequently the shorter pause is a diagnostic-profile observation, not a
causal removal-of-OS-overhead result or the best tuned Linux upgrade method.
Avoiding kernel replacement for a routine application update remains a
different availability option.

The all-remaining-completion ratio is only **1.117015x**, calculated as the
Linux median divided by the ModelOS median (six decimals). The measured
command-wall ratio is **1.590059x in the slower ModelOS direction** (derived,
six decimals). Those brackets include submission/executor/completion polling
and diagnostics; there is no per-command GPU globaltimer, so neither CPU
polling nor GPU arithmetic alone is identified as the cause. These ratios
cannot fill C1's SLO-goodput or D5's **1.3x** strongest-service gate. No P99,
energy, sustained offered-load or long-running availability result follows.

**Preserved corrections and artifact scope.** The earlier ModelOS preflight
passes logical outputs but has **3.045099 s** pause (V, six decimals,
`preflight-slow-hello/client.json`). It retains the same target image and is
not pooled with the final matrix. The common reconnect HELLO deadline was
changed from **3 s to 100 ms** before both profiles' measured runs; steady
receives remain **3 s** (V, source and experiment report). That policy change
is explicit, not an OS improvement. The original Linux checker failures
remain beside corrected receipts. Raw GPU tuples are each printed exactly
twice by Linux, once by ModelOS; this review verifies that multiplicity per
full tuple, plus exact distinct serials and completions, rather than counting
duplicate printk as extra work. Interrupted init markers are observation
failures, not failed client outputs or a reason to rerun until favorable.

[Provenance](https://github.com/yunwei37/modelos/blob/6c6f608ef502aebf7d0534ce579de22ff2de1b6d/serve/gpu-kexec/experiments/tcp/provenance.json)
binds measured receiver source `bcf6a28cf9e805f116c5532382362c77d43af78a`,
source kernel `9d2e1a00ad851a756422c854b4ddda6708adaf3d`, and fixed receiver
images. ModelOS image SHA256 is
`fed3a27736c71f21fa6d096fc299e8c87761473b68d53c40df8693b6bd1b6d78`;
Linux is `04d340cc0008ba30892087816363ea44a29179b07dee34fe4cc53faa65de94c9`.
These are recorded artifact identities; this review validates raw-file hashes
and metadata consistency, without a new binary rebuild or ELF inspection.
Native ModelOS has no successor initramfs/userspace/libcuda; the C prototype
is not the future Rust core. Old GPU allocations remain held until VM exit;
completed Requests do not prove GPU resource reclamation. The earlier RAM
arena stress is a separate capacity experiment, not repeated here.

**Design consequence and settling evidence.** C2 now has bounded live
DPS-Request continuation **and external sequence recovery** through planned
handoff, beyond new-request and console-only demonstrations. Preserve that
positive result and the same-core Linux success. Keep live data-plane
continuity separate from driver/RM allocation/free/reset adoption and the
older fresh-RM WPR2 negative. This is not arbitrary crash/job recovery,
repeated handoff, generalized image generations or native GB10 acceptance.

For stronger recovery-performance claims, the next evidence is the same
external protocol with comparable console/boot/network tuning, CPU/device
command timing that explains the slower successor path, and the selected
production/quality workload with its own lifecycle/resource release. Retain
all client failures/retries, cached replay and full-drain completion in the
window. Existing performance targets are not replaced by the favorable
first-token pause. the coordinator can adopt the bounded extension under Q35 (the operator's instruction log (private)),
Q40 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)), Q55 (the operator's instruction log (private)) without an operator question.

## D3: native GB10, passthrough development on RTX 5090

**Decision.** Develop on the existing g485 passthrough environment; the later
GB10 target runs its own ModelOS kernel natively, with an arm64 configuration
and distinct memory contract (Q21 (the operator's instruction log (private)), Q27 (the operator's instruction log (private))–Q29 (the operator's instruction log (private)), canonical D3).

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
isolation and its overhead are deferred under Q41 (the operator's instruction log (private)); they are not acceptance
gates. Keep D4's validated-image threat model as future scope, not an active
claim. This scope choice follows the direction; it is not an experimental
finding that isolation is unnecessary in other deployments.

**Support and boundary.** The
[current test summary](https://github.com/yunwei37/modelos/blob/7a3c131c5c9774fb0abb80ae7fd72f66e0062789/docs/test-results/2026-11-01-summary.md) reports C3 deferred
and not demonstrated. Ordinary CPU arena balance and correct GPU tokens do not
prove containment of hostile native code. Rust does not itself establish GPU
access safety; the [research record](../research/motivation-numbers.md#cross-request-kv-exposure-primary-incident-and-advisories)
explains the distinct initialized-state and temporal-lifetime risks.

**Evidence that changes the decision.** the coordinator would need to record a changed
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
target (Q40 (the operator's instruction log (private))–Q41 (the operator's instruction log (private))). The draft now accepts that gate; it no longer recommends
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
[machine-readable result](../../results/archive/docs/test-results/2026-11-01-performance.json) is
`not_run`, not a benchmark pass. CPU functional rates and L1's single-CTA timing
have different work/transport/numerical boundaries. Neither supplies the
required ratio. See the [paper matrix mapping](paper-outline.md#evaluation-and-matrix-mapping)
for the separate exploratory protocol. The perf lane now publishes a
[Linux baseline sweep](../perf/baselines.md) and [breakdown](../perf/breakdown.md);
they are not the matched OS acceptance experiment.

**Evidence that changes selection or acceptance.** Real correctness-qualified
measurements may reject a mechanism or falsify the present performance story.
Publish paired runs, uncertainty, raw timing, admission/failure counts, total
host/gateway/device/memory/energy costs and a time breakdown. A negative result
does not automatically lower the gate. the coordinator must record any changed target,
its evidence and reversal condition; this lane cannot waive it. The current
protocol specifies uncertainty reporting but does not separately define whether
the acceptance line applies to a point estimate or an interval bound; the coordinator
should record that statistical policy before claim evaluation, without
inventing another percentage in this proposal.

**Canonical mismatch to fix, not reinterpret.** At the read snapshot, D5 still
lists the earlier background-training/recovery/isolation targets; Section 0
already states the performance gate. This review follows the current task's
binding D5 interpretation and flags that exact paragraph for coordinator. Older
absolute latency/profile values retained in the test plan are protocol choices,
not measured results or independent replacements for the binding gate. Recovery
and source-deletion correctness still need evidence even though they do not
constitute the headline speedup.

## D5 follow-up: whole-path attribution and offload

At [snapshot bc60a93](https://github.com/yunwei37/modelos/tree/bc60a93622b7d09e68d9bcf5d64d4315418386f7), Q46 (the operator's instruction log (private))–Q47 (the operator's instruction log (private)) and canonical Section 0 add
copy, launch, scheduling and TCP costs, kernel-versus-OS attribution,
prefill-heavy requests and CPU offload. This does not lower the binding target,
qualify an offload backend or retroactively change earlier microbenchmark scope.
The [draft contract](design-draft.md#performance-attribution-and-cpu-offload-quotes-4647)
and [paper extension](paper-outline.md#whole-path-attribution-and-offload-extension)
make those directions concrete without editing the test lane's plan.

**Support and missing evidence.** Existing decoder profiles and launch fixtures
motivate separating arithmetic from control costs, but do not measure the
whole-path or offload comparison. Corrected Kexec `memcpy_toio` observations
are startup CPU-copy evidence, not steady-state DMA or offloaded request data.
Concurrent queue and paged-addressing fixtures do not supply a transfer engine,
live KV migration or a mature offload service. Hardware capacity, placement and
bottleneck assertions need actual profile-specific accounting.

**Decision proposal for coordinator.** Retain the existing decode controls; qualify
prefill-heavy/short concurrent/mixed requests and a feasible offload profile
with the same-core Linux control and the strongest supported tuned alternatives.
Publish a dependency-based account of the whole request and memory ownership;
avoid summing overlapping CPU/GPU/copy spans. Report a winning portable kernel
or policy as such. A measured same-kernel/engine comparison that defeats the
OS hypothesis is a negative result, even if ModelOS remains the fastest tested
combination. Shape choice and implementation route stay experimental.

**What changes the conclusion.** Correctness-qualified, repeated service
measurements at fixed quality/work/resource budgets, with explicit SLO, clock/
transport boundaries, copy bytes and CPU/device costs, can support or refute
the placement/ownership claim. Feasibility failure or a tuned-Linux tie does
not justify a weaker baseline or a silently changed primary scene. These are
proposed experiments and accounting rules, not outcomes or extra numeric SLOs.

## Launch and recovery evidence admission

This is a targeted update for Q32 (the operator's instruction log (private))–Q35 (the operator's instruction log (private)), Q41 (the operator's instruction log (private))–Q45 (the operator's instruction log (private)), read at the
snapshot above. **Observed** values below come from committed lane evidence;
this lane checked their internal consistency without running a GPU guest.
Keep the experiments separate: graph acceptance, GPU/TCP service and Kexec
use different builds and do not jointly qualify an untested combined image.

| Mechanism | What is now admitted | What remains to decide the claim |
| --- | --- | --- |
| Recorded host-created graph, D1 | [Graph check](../gpu-serve/l1-launch-graph-checked.json): stock and ModelOS each pass **320 tokens / 441 steps**; normalized graph has **3 nodes**, edges `0->1->2`. [Owner report](../gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed): each node uses one 32-thread CTA; ModelOS rebinds code/cbuf0, QMDs and dependency addresses, submitting only the root. Its own entry audit passes, with no guest libcuda. | Typed straight-line kernel nodes with fixed argument addresses and mutable mapped request state. No malloc/free nodes, node-update API, device-side graph launch, persistent+graph, mature parallel backend or throughput advantage is established. A graph result is not a generic CUDA ABI or application checkpoint. |
| Persistent GPU/TCP service | [Checked TCP record](../gpu-serve/l1-tcp-checked.json) and [report](../gpu-serve/l1.md#tcp-acceptance-and-remaining-work): **320/320** sequential tokens, four complete concurrent streams plus one cancelled prefix, **115** balanced request releases and no live GPU arena owners. | Separate four-CTA service image; not the graph image or an optimized multi-SM model. The resident **512-MiB** pool stays until drain: zero request-owned bytes is not early physical free. Broader numerics, fault/recovery, context length and performance remain open. |
| L2 CPU compute-object replacement | [Owner continuation](../gpu-serve/l2.md#continuation-replacing-the-cpu-compute-object): checked cubin/root-free pass after FECS preparation is restored; runtime CPU resource creations **106->105**, observed classes **26->25**. Missing-FECS negative returns **0x57**. | Passing replacement still has **202 sends / 218 replies** and the GSP compute object; RM bootstrap/context mapping/transport remain. Linked text **6716320->6717824 bytes** grows. Object removal is not static-code saving or RM-free bring-up. Counts/sizes are local to the named native variants. |
| C2 retained data / reconstruction, D2 | Checked weight/cubin/first-token K1 acceptance survives the corrected cache configuration. RAM retention and rebuilt execution are functional facts. | The earlier cache experiment reruns prefill. The later request-state experiment now restores real KV/cursor; the later sequenced-TCP follow-up adds bounded six-Request client recovery, while job/crash continuity, tuned Linux benefit and driver/RM lifecycle adoption remain unqualified. The matched-recovery follow-up supplies a bounded functional-backend compatibility/pause result. The WPR2 negative is tied to its earlier image, not generalized to every future RM. |

### Corrected recovery control

Source: [PAT experiment, measured result and interpretation](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results.md),
[every sample](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results/samples.csv),
and [artifacts](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results/artifacts.json).
The frozen Qwen3-0.6B workload uses RTX 5090 passthrough, four vCPUs/16 GiB,
three alternating blocks per condition, **12 guests total**. All payload/token,
drain/free and post-exit device checks pass. Preflights and a separate rebuilt-
default acceptance are outside those statistics. No host tuning/frequency lock
or population confidence interval is claimed.

| Receiver / entry | Destination mapping | Weight-copy median, ms | First token from target boot, s | Host marker to first token, s |
| --- | --- | ---: | ---: | ---: |
| Original cold | UC-minus | 50566.671 | 80.840 | 84.147 |
| Original K1 | Inherited WC | 65.017 | 29.820 | 30.556 |
| MTRR/PAT-enabled cold | Explicit WC | 64.696 | 29.654 | 32.982 |
| MTRR/PAT-enabled K1 | Explicit WC | 61.534 | 29.720 | 30.497 |

Values reproduce the owner's medians, rounded to three decimal places in the
units shown. Copy surrounds the **1192235008-byte** `memcpy_toio` loop and
write barrier, including rescheduling; it is CPU copy/submission time, not
independent PCIe/DMA peak bandwidth. Host timing starts at QEMU spawn for cold
and immediately before `kexec -e` for K1; polling resolution is **100 ms**.
Those host columns must not form a speedup ratio. Target-boot medians have the
same named boundary but different prior hardware state and separate medians;
they are not paired decompositions or a statistical equivalence result.

With PAT enabled, the CSV-derived weights-ready-to-token medians are
**25.704880 s cold / 25.704450 s K1**, rounded to six decimal places from
the three per-condition samples. The owner's narrative reports both as
25.705 s; that common value does not reproduce K1's three-decimal rounding.
The finer displayed precision is arithmetic from log timestamps, not a claim
of calibrated clock accuracy. Full QEMU-spawn to token, including producer Linux
preparation for K1, is **39.741 s** versus cold **32.982 s**. These observations
do not support whole-startup superiority. The coupled MTRR/PAT configuration
repairs a control without restoring process VM; its **12288-byte** bzImage
increase is a measured image cost, not a universal footprint rule.

**Proposed next decisive evidence.** For D1/Q45 (the operator's instruction log (private)), qualify the actual optimized
model backend and compare ordinary launch, recorded graph, persistent and
hybrid/device-launch candidates at matched arithmetic/layout/work and timing
boundaries. Keep device-side launch distinct from a host-submitted root whose
QMD dependencies execute on the GPU. Measure uninstrumented service goodput
and separate attribution traces; a functional graph pass cannot select a winner.
For D2/Q35 (the operator's instruction log (private)), preserve real KV/cursor and validate the *next* output against an
uninterrupted reference, using the same qualified backend and explicit WC
control. Include quiescence, serialization, shutdown, kernel entry, mapping/
device reconstruction and gateway reconnection in the declared pause boundary.
Compare matched reload/restart and preparation-inclusive costs separately.
Neither experiment is claimed run here. The **>=1.3x** binding performance
target remains unchanged and unachieved; no recovery-time target is invented.

**Verification for this review.** Recomputed the table from all twelve CSV
rows with `statistics.median`, matched copy/target timestamps to each committed
boot excerpt and host markers to each result JSON, and checked the image-size
delta against the artifact manifest. Checked the graph console's 320 distinct
case/index outputs against its logged expectations, graph/token/step manifests
and entry audit; checked TCP ownership counts and L2 variant accounting against
their capsules. These are read-only consistency checks of the frozen evidence,
not fresh hardware execution or independent model-numerics reproduction. Local
Markdown path/heading, quotation-reference, table-width and diff whitespace
checks pass for the four changed proposal documents.

### Fixed-position launch evidence and its decision limit

The [subsequent launch experiment](../gpu-serve/l1.md#matched-launch-measurements-quote-45-step-2)
and [all samples](../gpu-serve/l1-launch-mechanisms.json) now supply a bounded
native comparison for Q45 (the operator's instruction log (private)). It uses Qwen3-0.6B BF16 weights/FP32 arithmetic,
one 32-thread CTA, fixed decode position 32 and the same checked output after
32 prefix steps. One 8192-MiB/four-vCPU guest, unlocked clocks, three rotating
rounds and ten samples per mode/round give 120 samples. Prefix, upload and
persistent start/stop are outside the samples; one CPU busy-polls completion.

| Native mode | Mean step, ms | Median CPU submission, us | Median GPU FE-to-SM, us |
| --- | ---: | ---: | ---: |
| Finite single kernel | 1047.151 | 0.396 | 1.920 |
| Three-node recorded graph | 1000.694 | 0.514 | 1.856 |
| Persistent queue | 987.581 | 0.031 | Not applicable: no per-step hardware launch |
| Graph-aware persistent | 987.553 | 0.018 | Not applicable: no per-step hardware launch |

Values are recomputed from the sample arrays and rounded to three decimals.
They describe a fixed-position decode microbenchmark, not service goodput,
training or a strongest-baseline result. The last mode interprets an operation
list inside the resident kernel; it is **not device-side CUDA Graph launch**.
Its small mean difference from persistent does not establish a winner under
unlocked-clock drift. Finite and graph wrappers also change code/register
schedules despite equal arithmetic, so body-time differences cannot be
assigned to launch elimination alone. Persistent queue-visibility latency is
not separately calibrated; missing hardware launch is not zero queue latency.
CPU/GPU clock-rate skew produces negative raw duration residuals, retained in
the source; they must not be labeled negative transport time. FE-to-SM is
measured within the GPU clock domain.

The [true device-graph status](../gpu-serve/l1-device-graph-status.json)
separates stock-reference success from native loading. Stock execution passes
only after the parent launch is placed inside another graph. Native ModelOS
rejects the cubin before GPU submission: unresolved device text relocations
and the device-graph executable/launch-environment ABI are not implemented.
No native device-graph latency or hardware-impossibility claim follows.

**Decision proposal under Q40 (the operator's instruction log (private))–Q41 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)).** Keep the functional graph path;
do not select graph-aware persistent for speed from these samples or mark the
true hybrid/device-launch requirement complete. Prioritize a qualified mature
parallel model backend and the same-core Linux/ModelOS service comparison:
the current custom arithmetic body dominates this microbenchmark. This is an
evidence-based ordering proposal for the coordinator, not a new restriction on GPU
lanes. A matched, correctness-qualified service win with measured CPU/device
costs would change the launch default. The binding >=1.3x gate is unchanged.

### Standard CUDA operations: fixture coverage, model integration pending

The [ordinary-performance-kernel report](../gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3),
[native result](../gpu-serve/l1-optim-result.json),
[console](../gpu-serve/l1-optim.log), and
[entry audit](../gpu-serve/l1-optim-entry.json) extend D1/Q45 (the operator's instruction log (private)) support.
Ordinary nvcc SM120 code runs through replayed RM bring-up without guest
libcuda or instruction patching; native output, cleanup and entry checks pass.
These are **four optimization fixtures**, not qualification of all four
launch candidates or of a complete optimized model backend.

| Operation | Observed fixture scope | Claim still unsupported |
| --- | --- | --- |
| Tensor cores | BF16 WMMA, FP32 accumulation, 16x16x16; all 256 outputs equal independent integer products for runtime scales 1 and 2. | Tuned model GEMM performance, fused model operators, cuBLAS integration or a mature-backend acceptance. |
| Tiled online attention | One query of dimension 32, 32 keys/values, tiles of 8; all 32 outputs within 3 ULP of Python float64 dense softmax, against the fixture's 128-ULP bound. | FlashAttention library support, variable-length/production attention, large-context numerics or throughput. |
| Paged KV fixture: selection qualification limited by A18 | Blocks of 8 tokens; both kernel-written permutations `2,0,3,1` and `1,3,0,2` produce outputs bitwise equal to contiguous attention. Source uses the table, but this oracle is invariant to joint K/V permutation. | Correct page selection is not independently qualified by those output checks. Integrated KV allocation/lifetime, long-context service and C2 KV resume are separate claims. |
| Concurrent queues | Two GPFIFOs, buffers and work tokens with separate ASYNC context-share allocations; 64 checked isolated words and three GPU-clock overlaps of 6872608, 6870272 and 6871104 ns. | Service-level multi-stream benefit, model batching/scaling or adversarial memory isolation. Shared client/VAS/TSG remain. |

All numbers above retain the owner fixture's dimensions/counts and acceptance
bound; no production SLO is inferred. The initial native test launches the witnessed kernels independently and
does not cover its timed-out chain. The current follow-up above separately
passes the actual dependency chain on the published image. Output/completion-buffer
overlap and serialized shared-context execution were fixture defects corrected
before the final acceptance. Changing ASYNC subcontexts, resources or output
layouts requires its own lifecycle and numerical qualification.

**D1 conclusion.** These results strengthen the feasibility of ordinary
load-time CUDA kernels with shared-memory/compiler ABI and multiple queues.
They supersede blanket "standard operations pending" wording at fixture scope.
They do not select a launch winner or relax the mature-backend/no-libcuda
requirements. Next decisive evidence is actual optimized model integration,
reference numerics and matched service comparisons, with library/shape and
resource envelopes declared. Device-side graph resolution and the true hybrid
remain separate missing launch contracts. C3 remains deferred under Q41 (the operator's instruction log (private)).

### Page-selection oracle: narrow the admitted claim

At [snapshot ecd260a](https://github.com/yunwei37/modelos/tree/ecd260a1c9718eae94ca47a05b0ab8e94ce7f4e5), the
[A18 audit](../audit/2026-11-01-optim-cpu.md#a18--medium-paged-kv-oracle-cannot-distinguish-the-mapping-mechanism)
finds a qualification gap in the earlier paged fixture. Primary inputs are
[`optim.cu`, initialization and attention](../../serve/gpu-l1/launch/optim.cu)
and the [complete counterexample](../../results/archive/docs/audit/evidence/2026-11-01-optim-cpu.json)
under `A18_paged_oracle`. This is ordinary functional qualification under
Q43 (the operator's instruction log (private)), Q45 (the operator's instruction log (private)), not a reason to resume deferred C3 (Q41 (the operator's instruction log (private))).

The fixture scatters all **32 K/V pairs into four 8-token pages**, then reduces
the entire set. Single-query attention is
`sum_i(exp(q dot k_i) * v_i) / sum_i(exp(q dot k_i))`; jointly permuting all
pairs leaves that mathematical result unchanged. In a CPU reconstruction of
the exact source inputs, **bypassing the table and reading physical 0..31**
under either reported permutation gives **zero float64 difference** and
identical rounded float32 output bits. This lane independently reproduced
those published controls and checked that the K/V multisets are identical.
Changing the selected multiset in a separate host sanity check changes output.
These are CPU mathematical checks, not native GPU execution or timing.

The current GPU source **does use the page table**. No wrong-mapping GPU
variant was run here, and reduction-order rounding could affect that variant's
bitwise result. A18 therefore does not establish a product miscompute or say
the exact GPU bypass necessarily passes. It shows that the intended oracle
does not discriminate page semantics; incidental roundoff is insufficient.
The positive native output/chain results remain real, within this narrower
qualification boundary. Tensor/softmax numerics, concurrent queues, full-model
token equality and K1 continuation retain their separate evidence.

**Proposed admission rule for coordinator.** Record paged-fixture execution and
source-visible table use, while keeping independent page-selection qualification
pending. To restore that claim, the owner chooses a workload whose required
output changes under the declared wrong mapping/table bypass, compares against
an independent logical-state reference, and retains correct and deliberately
wrong-control outputs with the exact source/image/layout/input identities.
The correct path must pass its numerical criterion and the wrong control must
fail it for a semantic difference, rather than only a rounding accident.
The chosen invalid behavior and tested envelope stay explicit; one negative
control does not establish all possible mapping/lifetime properties.

This is an evidence requirement for the advertised mechanism, not a prescribed
kernel implementation. A new source fix, compiler success, graph-chain pass or
unchanged `pass=true` is not by itself A18 closure. The test/serve/audit owners
own implementation and reruns. ModelOS's >=1.3x gate still needs correctly
qualified workloads; weakened numerical/address semantics cannot count as a
performance gain. This lane changes proposals only, not another lane's code.

## Current L2 boundary: replacement, code size and packet stability

Read at [snapshot 4896486](https://github.com/yunwei37/modelos/tree/489648660f3eb07c1b1cf19700b0c7695cd04b51), for the pinned RTX 5090 native
workload. Sources: [graphics linkage/pruning](../gpu-serve/l2.md#continuation-removing-the-cpu-graphics-code-dependency),
[control-stream classification](../gpu-serve/l2.md#continuation-classifying-the-complete-control-stream),
and [doorbell/FECS follow-up](../gpu-serve/l2.md#continuation-direct-doorbell-and-explicit-fecs-ownership).
This updates the earlier one-CPU-compute-object checkpoint. The accepted
native image is kernel-only **with RM linked**; absence of a userspace driver
or `nvidia.ko` is not absence of RM. Q26 (the operator's instruction log (private)), Q32 (the operator's instruction log (private))–Q34 (the operator's instruction log (private)) permit this measured
reduction path; they do not make incomplete RM-free bootstrap an achieved claim.

### What is actually replaced

The later native path replaces CPU graphics shadows for compute CEC0,
golden-image CE97 and watchdog 902D, their constructor/RTTI dependency,
typed promotion/allocation dispatch and unused resource-catalog entries.
Corresponding GSP classes and their live buffers remain. Public-pin cold
rebuild/replay also passes with changed guest RAM/vCPU allocation; this is
bounded fresh-resource evidence, not cross-GPU/firmware qualification.

| Separate accepted variant | CPU resource creations / observed classes | Successful / failed GSP class allocations | RM-format sends / replies |
| --- | ---: | ---: | ---: |
| cold-no-gr-rtti | 103 / 23 | 64 / 0 | 201 / 217 |
| direct-bar0 | 102 / 22 | 64 / 0 | 201 / 217 |
| no-log-map | 103 / 23 | 64 / 0 | 201 / 217 |

Source: [graphics capsule](../../results/archive/experiments/gpu-l2/results/graphics-code-removal.json)
and [doorbell/FECS capsule](../../results/archive/experiments/gpu-l2/results/doorbell-and-fecs.json).
Each row passes the checked cubin, explicit watchdog 2D notification, root
free and post-exit device checks. The explicit notification is not acceptance
of the automatic watchdog period or fault recovery. The direct-BAR0 hardware-
specific map removes the C661 CPU allocation; explicit FECS preparation
separately avoids the CPU log-map/reset entry path while retaining FECS
backing/mapping. **The two changes are not combined in these rows.** Do not
sum their counters or infer deletion of every linked logging function.

The [named-code inventory](../../results/archive/experiments/gpu-l2/results/final-rm-code-inventory.json)
compares `native0` with `no-gr-rtti`: linked RM-origin function names decrease
**16049 -> 13554**, and attributed named text **3319550 -> 3072276 bytes**,
an exact **247274-byte** decrease, **7.45%** rounded to two decimals. Overlapping
named function ranges are unioned; unnamed/transformed/inlined code, data,
wrappers and firmware are outside this denominator. This is not a percentage
of the entire driver or proof that the remainder is irreducible. Full image,
linked sections, firmware, runtime objects and protocol traffic are distinct
accounting axes. None of these measurements establishes a latency/throughput
gain or meets the binding performance gate.

### What the stable bytes do not establish

The [control capsule](../../results/archive/experiments/gpu-l2/results/control-classification.json)
compares two **full-stack stock-guest** captures, `joint2` and `mapped8`, with
matching opcode order. Each contains **211 sends / 211 replies across 93
control opcodes**. These are not the native function-76 control census or all
native RM messages in the table above. After excluding the 32-byte RPC header,
both directions compare **240693 bytes**, including the 40-byte control envelope:

| Direction | Equal bytes | Changed/unpaired bytes | Whole equal records | Equal fraction |
| --- | ---: | ---: | ---: | ---: |
| Requests | 239197 | 1496 | 198 | 99.38% |
| Replies | 239280 | 1413 | 200 | 99.41% |

Percentages are recomputed from those exact byte totals and rounded to two
decimals. They describe these deterministic captures, **not RM removal or a
static replay ABI**. Handles, sequence, PA/VA and replies require current
ownership/typed binding even when equal in observed boots. Three opcode names
remain unresolved; the capsule retains their literal IDs rather than dropping
them. A changed byte is not automatically an address relocation either.

The [doorbell context comparison](../../results/archive/experiments/gpu-l2/results/doorbell-context-classification.json)
provides a concrete witness: the workload channel changes from **0xcaf0000c
to 0xcaf0000b** when a CPU allocation is removed, while typed context layout
is unchanged. A trace with the old literal handle cannot substitute for the
new resource owner. Shared template shape and byte stability are leads for
specialization; neither replaces allocation, mapping, completion or teardown.

### Remaining design and paper claim

RM still owns device/GSP/WPR bootstrap, transport/interrupt processing,
GPU memory/page tables, VA mappings, channel/context sharing and teardown.
Earlier missing-FECS/direct-allocation negatives identify required ownership
work, not a theorem that lower services cannot be reimplemented. Independent
RM-free cold boot remains unqualified. A further reduction needs a live
allocator/page-table/context owner and bootstrap/transport path, qualified
against actual firmware and complete lifetime/failure gates; more constant
packet substitution is not that proof. Queued combined/opcode experiments
have no verdict in this snapshot.

For F6, show runtime-object replacement, attributed named text/linked sections
and stock packet stability separately, each with its variant and denominator.
Keep L1's checked model replay distinct from L2's cubin/control experiments.
The strongest-system and same-core comparisons under Q41 (the operator's instruction log (private)), Q46 (the operator's instruction log (private)) remain
necessary for any performance claim. This lane recomputed capsule accounting,
unknown-command retention, native censuses and the changed-handle witness;
it did not reparse private raw tapes/images or run hardware.

## Runnable substrate and artifact provenance

The [current trim checkpoint](../kernel-trim/README.md#current-checkpoint-tcp-integration-and-unused-syscall-unit-removal)
now demonstrates the source-deletion boundary with a real TCP consumer
(Q24 (the operator's instruction log (private))–Q26 (the operator's instruction log (private))), rather than only no-network boot profiles. The
[network consumer map](../kernel-trim/network.md#consumer-evidence-and-source-exclusions)
keeps kernel TCP/socket buffers, wait queues, RCU lifetime, kernel iterators,
checksum-copy, static IP/route and virtio callbacks. Socket files/fds/sockfs,
user-copy/GUP/iterator dispatch and user socket ioctl/poll/splice are excluded.
The later [controller and bus/driver sysfs cuts](../kernel-trim/controls.md),
read at [snapshot ad4409f](https://github.com/yunwei37/modelos/tree/ad4409f9560f35e1b92958b857d6a35ce134d26e),
also exclude controller query/policy tables and manual bind/unbind/probe
attributes in the specialized source branch. They retain automatic probing,
device/driver registration, release, kernel family bookkeeping and outgoing
notifications. This is not complete deletion of every Netlink/sysfs path:
the [remaining-controls record](../kernel-trim/controls/remaining-controls.json)
still identifies receive/command handlers and device/class/kobject dispatch
roots. Their linked presence is a source-boundary gap, not proof that a
particular external request can invoke them. Retained inode-shaped identity
fields and functions
whose names include `ioctl` are not evidence of a live filesystem or user ABI:
the map identifies the actual kernel callers and typed inputs.

**Observed sizes, not performance targets.** The following updates the
earlier network checkpoint to the controller/sysfs checkpoint. Sources:
[six-profile before/after data](../kernel-trim/controls/summary.json),
[CPU client acceptance](../kernel-trim/controls/sysfs/serve-client.json) and
[runner/environment](../kernel-trim/controls/sysfs/serve-run.json).

| Recorded profile | bzImage bytes | Admission boundary |
| --- | ---: | --- |
| CPU C / CPU Rust | 623616 each | Separate build/config/toolchain profiles; CPU cold boot and entry audits, not an implemented Rust model runtime. |
| CPU Qwen TCP | 984064 | Four vCPUs, 4096 MiB, Pod-loopback token protocol, no GPU/initrd/guest disk. After each cut, all 320 reference tokens, four complete concurrent streams plus a cancelled prefix, 115/115 final admission/release and zero active/live/charged arena bytes pass. |
| Built-in NVIDIA RM | 7398400 | No firmware/GPU in this test; build/boot does not qualify device initialization or model execution. |
| CPU KHO / NVIDIA KHO | 627712 / 7398400 | CPU adds 4096 compressed bytes; RM adds zero at this pin, while its ELF still adds 2360 bytes. Both warm CPU tests check 2097152 retained bytes; neither size is a full GPU recovery artifact. |

These exact byte counts are compressed file sizes, not resident memory, firmware
cost or a speedup. The TCP profile uses GCC; C/Rust/RM profiles use Clang/LLD
and the documented Rust toolchain. Different configs and metadata GC also
affect sizes. Do not derive a source-deletion-only benefit from an older
serving image or attribute every compressed-byte change to `kernel/sys.o`.
The source metrics in the report count selected/preprocessed main-source
positions, excluding headers; they are not executed LOC or resident text.
Across the two cuts, the service's full ELF changes **10310152 -> 10308384
bytes**, while compressed size remains **984064 bytes**; these are different
denominators in the linked before/after data. No runtime speed benefit follows.
The [ordinary-Linux controls](../kernel-trim/controls/normal-controls.json)
compile `genetlink.o` and `drivers/base/bus.o`, retain their callbacks and
record an unchanged producer config. They are object-level compatibility
checks, not a rebuilt whole producer or same-core service/performance control.

### Reproduction and pin policy proposed for adoption

Under Q30 (the operator's instruction log (private)), Q42 (the operator's instruction log (private))–Q44 (the operator's instruction log (private)), the artifact contract should cite **tested snapshots
per artifact**, not whichever public branch head exists at publication time.
At the controller/sysfs snapshot, [kernel/sources.env](../../kernel/sources.env)
pins Linux `f152463669f2e3d20b6bdb814b33e6f65784d218` and NVIDIA
`194190ef8111df5b95eee594b8750afa2646b03f` for trim rebuilds. The
[publication record](../kernel-trim/controls/publication.json) separately
observes a newer NVIDIA branch head; that is not the tested driver pin.
Graph, TCP/GPU and Kexec
acceptances keep their own source/config/cubin/firmware/image pins. A pin
change requires the affected profile's build, final-ELF audit and payload
acceptance; a newer branch or successful CPU build cannot qualify it by proxy.

The [source-only exporter](../kernel-trim/serving-rebase.md#clean-series-without-a-second-implementation-copy)
now records **17 core commits / 18 with receive-only KHO**, applied to the
upstream tag in the [application record](../kernel-trim/controls/series-application.json),
including its whitespace warnings. The source-only tree excludes the model
application and remains distinct from the whole public application fork.
The current [publication proof](../kernel-trim/controls/publication.json)
matches the tested/public source patch IDs. Its incremental public CPU rebuild
boots and agrees on config, sizes, sections and symbol counts, but the ELF
hash differs with the recorded version/time metadata. It is not a clean or
byte-identical rebuild. The earlier
[network CPU-ELF equivalence proof](../kernel-trim/net/source-equivalence.json)
remains historical evidence for its own pin, not a property inherited here.

Trim-owned runtime acceptance covers both new cuts. A later
[independent 17-patch CPU run](https://github.com/yunwei37/modelos/blob/d2bc24a98ac973f3510499052077e8c0a74a60e8/docs/test-results/2026-11-01-011621Z-2457003/summary.md)
passes unit, kernel and integration acceptance. Its
[source/cleanup record](https://github.com/yunwei37/modelos/blob/d2bc24a98ac973f3510499052077e8c0a74a60e8/docs/test-results/2026-11-01-011621Z-2457003/source-provenance.json)
matches the **17-patch** exported source tree and excludes foreign edits;
actual token/concurrency/cancel/accounting records also pass. It has its own
build/image identities, not a byte-identity guarantee. The preceding
[15-patch run](../../results/archive/docs/test-results/2026-11-01-010052Z-2404893/summary.md) remains
historical evidence. The dedicated direct-RM hardware fixture still remains
pending in the [publication record](../kernel-trim/controls/publication.json).
L1's separately pinned model pass cannot certify the newer profile's
store/launch/wrap/cleanup path. Keep these owner/artifact boundaries explicit
under Q36 (the operator's instruction log (private)), Q42 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)).

**Target for the next accepted artifact:** preserve clean source-series
application and final-ELF acceptance, then reproduce that artifact's own payload
and lifecycle with pinned inputs. Record source tree/config/toolchain/image
hashes and the actual run environment. These are regression/traceability
targets based on recorded lab facts, not universal image-size ceilings or
substitutes for the binding **>=1.3x** performance target (Q41 (the operator's instruction log (private))).

**Paper consequence.** The implemented substrate now has stronger evidence
for ring-0 TCP service without process/user-VM interfaces. It remains Linux-
derived: scheduler/kthreads/workqueues, kernel page tables, physical allocation/
vmap, IRQs, timers, RCU and actual driver dependencies survive. This supports
the architectural boundary in Q24 (the operator's instruction log (private)), not a claim that Linux has no remaining
execution or scheduling mechanism. C1 still requires the same-core/same-kernel
Linux control plus the strongest eligible serving engines; source/image
reduction alone cannot establish a runtime advantage. Bounded C2 request-state
resume now has separate evidence above; optimized-backend/production recovery,
training and native GB10 remain unqualified.

**Review validation.** Checked the six recorded profile sizes and KHO deltas
against the new measurement JSONs; recomputed both cuts' six-profile deltas,
checked series counts/prefixes and publication patch-ID records, and verified
both clients' reference arrays, concurrency/cancel/accounting and warm-RAM
records. Public rebuild hashes are explicitly unequal; no fresh binary/source
reconstruction was performed here. These are read-only consistency checks of
committed evidence, not another boot/build or hardware measurement.

## Targeted canonical adoption list

| Location | Observed mismatch or unsupported implication | Proposed targeted correction |
| --- | --- | --- |
| Sections 5/13/16, substrate/artifact | Older text retains CPU VFS/MM and no-TCP limitations; public branch heads advance independently of measured pins. | Cite the reusable kernel-only TCP/source-series acceptance and artifact-specific tested pins; distinguish source-only export from the whole application fork and GPU images. |
| Section 0, standard GPU optimizations | “Cubins and RM calls” can read as blanket replay support. | Record tensor-core/attention/concurrent-queue fixtures and paged output consistency with exact scopes; A18 leaves independent page-selection qualification pending. Keep optimized-model/library integration and performance separate. Native device graph and true hybrid remain pending (Q45 (the operator's instruction log (private))). |
| Section 7/D1, backend and launch-rate wording | Section 0 now admits a standard fast-kernel Graph engine under Q48 (the operator's instruction log (private)), while older paragraphs still read as megakernel-only; broad launch-cost removal also exceeds one persistent workload. | Cross-reference Q49's selected DPS engine and its bounded native same-cubin acceptance. Distinguish original TMA/CLC from the port-compatible variant, and submission/completion timing from service delivery; bound launch-cost evidence to the accepted workload. |
| D2 and M3 status | Receiver-link failure and “GPU untested” are superseded. | Link RAM, actual KV/cursor continuation and the matched functional-backend Linux recovery control; preserve full timing and packaging boundaries. Label K2's fresh-RM pre-adoption failure precisely and add the [independent resident DPS review](#independently-checked-resident-dps-continuity-cost-and-admission-limits). Selected-engine new-request continuity now works; interrupted DPS Request, reclamation and full C2 remain unqualified. |
| D4 and older requirements/milestones | Active C3 gates survive in older sections. | Mark isolation deferred consistently; retain the future contract and present resource correctness. |
| D5 and Section 2 | Earlier targets coexist with the binding performance gate. | Record Section 0/current-task precedence explicitly and keep policy targets distinct from measurements. |
| Sections 2/13, test status | The old four-symbol failure was superseded by passing images; the latest full CPU run now stops at serving source consistency. | Link the [late report](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-summary.md), preserving historical PASS and current pre-build FAIL separately. No serving static/runtime verdict exists for the unbuilt image; native GPU artifacts retain their own audits. |
| Section 16 contributions | Planned general RM replacement and recovery benefit can sound already established. | L1 persistent/TCP and recorded kernel-node graph work within separate declared scopes; L2 replaces the CPU compute object while retaining RM/GSP services. K1 reconstruction passes, K2 has a precise negative, and corrected cold control removes the prior startup-advantage interpretation. Full continuation and headline advantage remain unqualified. |

These are proposals for evidence-linked sentence edits by the coordinator, not changes
to the canonical files (Q37 (the operator's instruction log (private)), Q44 (the operator's instruction log (private))). Public forks, a clean boot or generated
protocol are not artifact acceptance. Q42 (the operator's instruction log (private))–Q43 (the operator's instruction log (private)) require reproducibility and
the engineering-audit loop described in the paper outline. The now-published
[audit index](../audit/README.md) supplies the owner/deviation record; its
source-level failure findings must remain distinct from GPU fault experiments
that have not been run.

## Direction references
