# Design review notes: evidence, decisions and numerical targets

Review of [the draft](design-draft.md), including the questions originally
published in `c7d65a9`. Evidence snapshot:
[`70ca1a1`](https://github.com/yunwei37/modelos/tree/70ca1a12bd65b9273b4018932f51c56b6de18737),
read on 2026-11-01 UTC. This review updates only proposal files. Claude owns
adoption into `docs/design.md` and all edits to the operator's words ([Q37]).
The governing [numbered quotations](../user-instruction.md) are requirements;
this review is not a new operator instruction.

During review, [Q40] and canonical [decisions D1–D5](../design.md#15-decisions-taken-2026-11-01)
were published in [`2dbef84`](https://github.com/yunwei37/modelos/commit/2dbef84920d2aad71fc19911a6fc29d07ec5fbd2).
They delegate design judgment to Claude and settle the former operator-facing
choices. Section 2 records those decisions rather than requesting answers.
Canonical D5 still selects unmeasured policy targets; Section 4 proposes a
source-backed replacement for Claude to review, without editing that decision.

The same snapshot also records [Q41]: prioritize best performance with a
significant advantage; isolation is not a current requirement; Codex researches
and Claude decides. Canonical Section 0 accordingly assumes one trusted tenant
and defers C3. All isolation settlement criteria below are **future evidence**,
not current performance gates. Resource lifetime, initialized data and correct
cancellation/DMA handling still matter for correct execution.

[Q42]–[Q43] additionally require an easy-to-use open-source artifact and
OSDI-style claims, reproducible evidence and engineering audits. [Q44] requires
Claude's canonical edits to be targeted, with evidence and reversal conditions.
This follow-up proposes only the sentences affected by the new receiver result;
it does not regenerate or edit either protected canonical file.

**Observed** means read in a committed lane result, not rerun by this lane.
**Target** means the exact future acceptance to reproduce or obtain.
**Pending** means no accepted result at this snapshot. A fixture contract,
functional pass, static audit and production claim are different evidence.

## 1. What the new evidence settles

| Area | Current evidence | Consequence for the design |
| --- | --- | --- |
| L1 mechanism | [L1 acceptance](../gpu-serve/l1.md#qwen-acceptance-results-pass), [independent token check](../gpu-serve/l1-qwen-checked.json): kernel-only guest, no libcuda/ioctl frontend, full Qwen3-0.6B GPU graph, 320/320 reference tokens, 441 steps on one persistent CTA, release/free and healthy teardown. | RM API-level recording, reconstruction and replay is **demonstrated for this workload**, not merely a proposed GPU path. Preserve that positive result. It does not establish a mature parallel backend, generic CUDA replay, TCP-domain integration, GPU cancellation or training. |
| L1 replay coverage | [Normalization and omission experiments](../gpu-serve/l1.md#l1-normalization-and-omission-experiments) and [remaining boundaries](../gpu-serve/l1.md#remaining-boundaries): accepted execution uses a typed workload resource plan with fresh bindings; the complete ioctl audit candidate remains incomplete. | Do not describe acceptance as blindly replaying all captured calls, or as a complete generic checkpoint implementation. Unused opaque schemas do not invalidate the narrower demonstrated mechanism. |
| L2 | [Joint observations](../gpu-serve/l2.md#joint-observations-and-the-replay-admission-blocker) show a successful launch with no intervening recorded kernel RPC/MMIO operation, plus omitted user mappings. [RM removal](../gpu-serve/l2.md#remaining-acceptance-and-rm-removal) is currently zero. | The open result is a working replayer and **how much RM it replaces**. A GSP-only tape is insufficient for the observed launch path. No reduction percentage or replayer size is justified yet. |
| Kexec | The historical [K report](../gpu-serve/kexec.md#results) records stock RAM success and the former receiver failure. Later [trim integration](../kernel-trim/README.md#kho-receiver-integration-2026-11-01), [warm result](../kernel-trim/kho/warm-result.json) and [receiver audit](../kernel-trim/kho/receiver-entry.json) establish ordinary-Linux-to-trimmed-receiver RAM handoff. | The receiver-link prerequisite is now resolved. All 2097152 bytes match; user MM/VFS were not restored. GPU-profile integration, retained model state, K1 GPU reinitialization and K2 adoption remain pending. This RAM-only result does not establish full C2. |
| Trim | [Published direct-RM test](../kernel-trim/README.md#runnable-direct-rm-test-and-serve-lane-handoff): public forks, complete built-in store fixture and hardware entry; no-GPU fixture/boot checks pass. The hardware marker is explicitly expected, not observed. | The 1025-write contract is an available **target**, not an existing hardware pass. The separate L1 test does not retroactively run this fixture. |
| CPU/test | [Fresh summary](../test-results/2026-10-31-summary.md): reference/numerics, kernel profiles and real serving behavior pass functionally; serving ELF retains four forbidden user-mode symbols. | Overall CPU acceptance is **FAIL** until source-deletion acceptance passes. Do not promote `S5_ALL_PASS` or runtime JSON `pass: true` to a common static-audit pass. |

L1's accepted public implementation is
[`f929f7155`](https://github.com/yunwei37/linux/commit/f929f7155e173f59f50f889d69af499f7f4f8683),
using the driver bridge pinned in its report. The trim fixture has its own
published Linux/driver pins. Results are attached to those exact artifacts;
they must not be combined as though all passed on one final image.

## 2. The five previously operator-facing questions

These correspond one-for-one to the original draft Section 15. **None now
requires an operator answer:** [Q40] explicitly delegates evidence-based
decisions to Claude, and the updated `AGENTS.md` says lanes do not ask or wait.
The quote column preserves the governing constraints and identifies the
recorded choice and reversal condition. A delegated policy choice is not a
measurement; implementation and claim acceptance still need the evidence below.

| Original draft question | Current evidence | Evidence that would settle the technical part | Recorded decision, quotation and reversal |
| --- | --- | --- | --- |
| Ancillary prefill/backward/optimizer kernels alongside a mature megakernel? | L1 runs the full inference graph in one CTA, but its custom lowering is functional. No mature-backend training/target-platform qualification is published. | A pinned mature backend executes the actual inference and LoRA operators on the target, with code/resource manifests, numerical checks and explicit kernel boundaries. | **D1, decided by Claude under [Q40]:** several checked load-time kernels are allowed; no runtime JIT/libcuda, and the mature-backend requirement remains ([Q14], [Q21], [Q26]). Reversal: a mature whole-model inference/training backend with acceptable resource pressure. This does not adopt custom L1 as the final mature backend. |
| May retained-data reconstruction be the first C2 delivery, with live context adoption separate? | Stock RAM and the trimmed receiver RAM handoff now pass. GPU K1/K2 remain untested; L1 fresh-boot replay is not context survival. | Integrate the GPU receiver profile, validate retained model/metadata and checked resumed work; report K1/K2 separately. K2 must account for DMA, GSP/channel state and stale-work exclusion. | **D2 under [Q40]:** retained data/reconstructed execution is the first delivery; live context adoption remains separate and full C2 is not complete from RAM alone ([Q32]–[Q35]). Reversal: working K2 with measured resume time. Continue both experiments. |
| What later GB10 execution method is viable if passthrough is unsupported? | g485 passthrough and L1 SM120 work. The [platform evidence](../research/feasibility.md#gb10-passthrough-and-io) does not establish supported Spark passthrough. No GB10 ModelOS result is published. | Native arm64 kernel/driver bring-up, allocation/coherence behavior, checked execution, teardown and model comparison on the actual GB10 platform. Desktop success cannot supply it. | **D3 under [Q40]:** native-host ModelOS for GB10; g485 passthrough remains development first ([Q21], [Q22], [Q27]–[Q29]). Reversal: an accepted Spark passthrough method. This records the architecture and authorizes no host deployment or recovery action by this lane. |
| Does production isolation admit only untrusted data with validated images, or hostile custom/native code? | No accepted adversarial GPU cancellation/DMA suite exists. [Q41] now removes isolation from current requirements. | No current C3 acceptance required. If resumed: generated-code access checks, initialized extents, generation/cancel/delayed-DMA/recovery tests and TCB review; hostile native code needs additional mechanisms. | **D4 relaxed by [Q41]:** current execution assumes one trusted tenant; the validated-image multi-tenant contract is deferred. Its earlier reversal condition was extended native-code verification with its own evidence. No current isolation claim follows from CPU accounting or L1 equality. |
| Which SLO/recovery/overhead numbers become release criteria? | D5 adopts prior gain/recovery policy targets; canonical Section 0 adds a 1.3x primary-metric threshold. None is supported by a matched production measurement. Fresh CPU rates differ from the older sample. | Comparable repeated strongest-baseline and same-backend measurements at declared load/timing boundaries, with failure accounting and recovery. Isolation overhead is deferred under [Q41]. | **D5/Section 0 under [Q40], [Q41], constrained by [Q16], [Q19], [Q36]:** Claude selected policy thresholds, not measured results. **Proposed revision:** use Section 4's lab-backed targets and report measured advantage before adopting replacement performance figures. Claude reviews and records the revision; the draft cannot amend canonical decisions. |

**Questions the operator must decide: none currently.** No earlier quote forces
escalation after [Q40] delegates these choices. A future conflict with an
explicit direction must be recorded for Claude; lanes do not reinterpret the
quote or invent operator approval. GB10 feasibility, L2 reduction, GPU receiver
integration and removal of known serving symbols remain engineering/evidence work.

## 3. The eight open engineering questions

This covers every bullet in draft Section 14, in the same order. These
questions are not erased by a delegated decision or a narrower milestone.

| Draft issue | Current evidence | Evidence that settles it / acceptable result |
| --- | --- | --- |
| Backend feasibility | L1 custom SM120 Qwen works. Mature general backend, GB10 and backward/optimizer execution are not qualified. | Target/backend/model/precision pins and real same-core serving plus training numerics. A negative port result is recorded as such; it does not convert an inference-only demo into the requested mature backend ([Q14], [Q21]). |
| Replay completeness and compatibility | L1 workload-specific symbolic plan succeeds; generic candidate is incomplete. L2 lacks user launch-state coverage and runs with full RM. | Declare each supported workload/driver/firmware/device compatibility envelope; cross-boot fresh bindings, error paths and resource lifetime checks. For L2, first checked standalone replay, then matched linked-image accounting of retained RM versus replacement. Separate executable text/data/bss, full ELF, firmware and selected source inputs; do not call source instrumentation growth runtime removal ([Q26], [Q32]–[Q34]). |
| Kexec safety | Receive-only integration at Linux `ce804470d` links/boots and passes RAM handoff without restoring user MM/VFS. Outgoing loader and CMA/migration branches caused the former dependency failure. No GPU adoption run. | The RAM prerequisite is settled for the pinned receive-only profile. Next: matching GPU firmware/L1 integration, actual retained model-object integrity, K1 shutdown/reset/reinitialize and K2 adoption. Log literal stages/status and measure pause after checked resumed work ([Q24]–[Q26], [Q35]). |
| Isolation and fault containment — deferred by [Q41] | Private CPU arenas and sequential GPU state do not establish adversarial tenant separation. The current contract is one trusted tenant. | Future C3: threat model/compiler contract plus wrong-generation, failed-prefill, delayed-DMA, cancel/reuse and recovery tests with paired overhead. No current isolation gate. Correct cancellation/DMA lifetime remains necessary for one tenant; completion/free success alone is not a cancel-race proof. |
| Allocator forward progress | CPU accounting returns to zero at tested checkpoints. Trim documents possible indefinite waits for no-fail allocations without reclaim. | Exhaustion/fault-injection runs proving admission bounds, emergency/recovery progress and safe release/quarantine without unbounded allocation. Balanced arena counters alone do not prove every kernel allocation or GPU DMA lifetime is safe ([Q9], [Q12], [Q26]). |
| Causal benefit | CPU and one-CTA GPU timings are functional observations. There is no matched optimized same-backend Linux/ModelOS experiment. | Freeze semantics, capacity, protocol/load and timing boundary; record uncertainty and total CPU/device/memory/energy costs at the same SLO. Report a Linux tie/win as a negative result for that condition. Do not promise a gain percentage beforehand ([Q8], [Q16]–[Q18], [Q22]). |
| Production coverage | Fresh CPU functional acceptance passes but serving static deletion fails; GPU TCP/domain concurrency, training, failover and soak remain open. | Remove `do_mmap`, `handle_mm_fault`, `start_thread`, `user_mode_thread` and pass the complete common audit plus functional rerun. Then GPU serving, training/checkpoint, overload, long-context and reliability evidence. Preserve source deletion ([Q25], [Q26]); [Q41] defers isolation, not numerical or lifetime correctness. |
| Platform/recovery coupling | g485 reference and L1 guests complete with healthy post-exit device checks. This is not a reset/recovery qualification for all failures or GB10. | Platform-specific initialization, failure detection, safe teardown and approved recovery evidence; preserve firmware/binding/device identity. K2 adoption and unsupported Spark passthrough remain distinct questions. Device recovery authority belongs to the operator/platform owner, not this documentation lane ([Q27]–[Q29]). |

The new [serving call-site record](../kernel-trim/kho/serving-four-symbol-refs.json)
also narrows the independent static-audit problem: `vm_mmap_pgoff` calls
`do_mmap`; `__get_user_pages` and `exc_page_fault` call `handle_mm_fault`.
That scan finds no direct callers for `start_thread` or `user_mode_thread`,
which does not prove their source or symbols have been removed. The passing
receive-only KHO ELF is a different artifact and does not pass the serving
image's audit. The serving owner must remove the retained paths and rerun its
own common audit and functional acceptance.

### Quantifying L2's actual RM replacement

The useful numerical result is the difference between a working replayer image
and its matched full-RM control, with the same GPU, firmware, compiler/linker,
config, workload and correctness requirement. Identify the functions/objects
replaced and every retained RM dependency, and publish linked bytes by category.
Record firmware and replayer code separately. A claimed reduction must include
a real GPU output/completion and teardown in the reduced image; no `nvidia.ko`
process/module label alone proves that statically linked RM was removed.

**Current result:** the L2 report explicitly says RM removal is zero; no
positive reduction target or replayer-size number exists. Setting one here
would invent the result that the lane is supposed to measure. L1's success
demonstrates a different boundary that intentionally retains RM.

## 4. Evidence-based numeric targets

These are the numbers the design can currently make concrete. **Target** is
future reproducibility/acceptance, while **observed** describes the linked run.
Keep the exact model, image, reference and protocol attached to each target.
Counts and source precision below are not converted into new performance
estimates or synthetic aggregate results.

| Contract | Target for the next accepted artifact | Existing lab evidence / current attainment | What is not promised |
| --- | --- | --- | --- |
| CPU numerical correctness | **Target:** reproduce all 320 greedy tokens, five prompts with 64 outputs each, against the pinned independent reference. Preserve the separate layer/arena checks in the test plan. | [CPU summary](../test-results/2026-10-31-summary.md), unit/numerics links: 320-token equality and 252 layer-numerics checks pass. | Exhaustive model accuracy, training correctness or all future precisions. |
| L1 numerical/mechanism correctness | **Target:** reproduce 320/320 matching outputs on the pinned five cases and 441 complete GPU steps on one persistent launch, followed by acknowledged release, successful RM free and normal guest teardown. | [L1 results](../gpu-serve/l1.md#qwen-acceptance-results-pass); [JSON fields](../gpu-serve/l1-qwen-checked.json): `gpu_steps=441`, `pass=true`. The steps include prefill; generated tokens are a different count. | High throughput, multi-CTA execution, TCP serving, concurrent cancellation, generic CUDA replay or a ring-wrap result for another image. |
| Direct-RM store/ring fixture | **Target, hardware pending:** 1025 real GPU-written outputs and unique completions, one wrap of the 1024-entry ring, checked drain/cleanup and the fixture's exact output marker. | [Trim report, expected marker and per-launch protocol](../kernel-trim/README.md#exactly-what-the-serve-lane-should-run). No-GPU run says fixture PASS then SKIP; no accepted hardware PASS. | This number is **not a measured hardware result**. L1's 441 persistent steps are not interchangeable with 1025 GPFIFO launches. |
| CPU domain lifecycle | **Target:** preserve four complete concurrent streams plus a fifth cancelled reference prefix; after the existing 100 additional requests, 110 admitted equals 110 released with active/live/bytes all zero; final checkpoint 115/115 and zero live state. | [Fresh runtime JSON](../test-results/2026-10-31-0012-runtime/evidence/integration-results.json), [summary](../test-results/2026-10-31-summary.md). Passed for the CPU service. | General kernel leak freedom, GPU arena/DMA reclamation or production tenant isolation. |
| Source-deletion regression | **Target:** common audit reports zero forbidden user-entry/user-MM symbols for the actual serving image, while numerics/runtime still pass. | [Summary](../test-results/2026-10-31-summary.md): trim C/Rust images pass; serving image retains the four named symbols and fails. Runtime task scans showing zero user address spaces do not change that. | An overall pass before the static failure is fixed; a static result borrowed from another ELF. |
| KHO RAM prerequisite | **Target:** reproduce individual validation of 2097152 bytes, actual warm-KHO marker, matching producer/receiver FNV32 `6f9c9dc5`, and kernel-only receiver entry audit. | Historical stock control and later [trim warm result](../kernel-trim/kho/warm-result.json) pass. The ordinary Linux producer and trimmed receiver use the same physical `0x13ba00000` region; four workers then run at CPL 0/mm-none, with normal QEMU exit. | Retained weights/KV, GPU context, GSP adoption, or any recovery-time ceiling. |
| CPU functional rate reporting | **Target:** publish rates with the existing single-stream 64-token and four-stream 256-token timing boundaries and raw durations; use the measured anchors below for investigation, not hard pass floors. | [Historical service table](../minimal-serve/README.md#kernel-specialization-and-evidence-s5): 5.525 tokens/s from 64 tokens / 11.583 s; 13.889 tokens/s from 256 / 18.432 s, at the report's displayed precision. Fresh raw values appear below. | Production TTFT/ITL percentiles, optimized same-backend speedup or guaranteed minimum throughput on a shared host. |

### Receiver image size anchors

The [receiver measurements](../kernel-trim/README.md#kho-receiver-integration-2026-11-01)
also provide size anchors: bzImage 644096 bytes for the same-source CPU control
and 648192 bytes for the receiver, reported difference +4096 bytes. **Target:**
retain the kernel-only audit and RAM correctness while reporting matched image
sizes against these anchors; do not turn one compiler/configuration result into
a universal size ceiling. These are compressed image sizes, not RAM residency.
The measured receiver excludes the verification probe; the warm acceptance
uses the separate test image named in its manifest. No GPU or first-token timing
was measured in this experiment.

The kexec lane's [separate acceptance](../gpu-serve/kexec.md#2026-11-01-receiver-link-and-stock-to-modelos-ram-acceptance)
also supersedes its own historical link failure. Its [measurement JSON](../../serve/gpu-kexec/results/receiver-20261101/result.json)
records bzImage 721920 to 726016 bytes, reported delta +4096 bytes, with the
RAM-check initcall included. It uses its recorded receiver-draft hash and base
configuration, rather than the trim lane's probe-free production receiver.
Keep the two pairs separate: neither size pair is a GPU-image cost or a
first-token result. Both runs validate RAM, not retained model objects.

### CPU rates and why one sample is not a promise of a floor

The fresh [runtime JSON](../test-results/2026-10-31-0012-runtime/evidence/integration-results.json),
`functional_rates`, records:

| Profile | Tokens | Seconds | Reported tokens/s |
| --- | ---: | ---: | ---: |
| Single stream | 64 | 13.951137928059325 | 4.587439413904693 |
| Four-stream aggregate | 256 | 18.43630062090233 | 13.88564903903539 |

These are copied field values, not rounded or newly derived rates. Both this
run and the historical CPU table include prefill and TCP delivery and exclude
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

### Numbers withdrawn from the original draft

`c7d65a9` Sections 2 and 11 proposed unsupported absolute/percentage targets:
P99 TTFT 1 s and ITL 50 ms; C1 improvement 10%; runtime/kexec pauses 1 s/5 s;
C3 overhead 5%; 24-hour soak and 10000 reuse cycles; and LoRA numerical error
thresholds without a repository training/reference study. Those were proposals,
not fabricated observations, but they lack the lab basis required by this
request and have been removed from the maintained draft. Unqualified rank/
batch/accumulation numbers are likewise no longer presented as a measured
training recipe.

No replacement values are invented. Production tail SLO, C1 resource benefit,
C2 recovery pause, C3 overhead, long-duration reliability and LoRA error budgets
remain **unmeasured**. Canonical D5's selected policy numbers are not lab facts;
neither is the 1.3x threshold selected in canonical Section 0 under [Q41].
This proposal recommends leaving replacement production figures unset until
qualified. Correctness/fixture counts above are actionable targets now;
production promises require the evidence in Sections 2–3 and Claude's recorded
decision under [Q40]. This does not relax architectural requirements.

## 5. Adoption checklist for Claude

- Change the L1 feasibility statement to **demonstrated mechanism, functional
  single CTA**; retain mature-backend, parallel-service and training gaps.
- Split L1 acceptance, L2 traces/zero RM removal, the pending direct-RM fixture,
  KHO RAM receiver acceptance and pending GPU handoff into separate rows. Treat
  the old receiver-link failure as superseded by the receive-only integration.
- Preserve the serving-image static **FAIL**, even where a runtime checker
  reports success. Fixes and reruns belong to their owning lanes, not this review.
- Use only Section 4's source-backed targets/anchors; leave production SLO and
  recovery/performance promises unset rather than carrying the earlier figures.
- Preserve D1–D3, D4's relaxation and the performance priority under [Q41];
  record any evidence-based numerical-policy revision through Claude under
  [Q40]. Ask no operator question or wait for an answer to delegated choices.
  Continue performance research, L2/K evidence and source deletion; C3 is
  deferred and does not block performance.
  Neither this note nor a lane brief goes into the operator's quotation log
  ([Q37], [Q44]). Preserve the artifact/reproduction and implementation-audit
  requirements in [Q42]–[Q43].

## Direction references

[Q8]: ../user-instruction.md
[Q9]: ../user-instruction.md
[Q10]: ../user-instruction.md
[Q11]: ../user-instruction.md
[Q12]: ../user-instruction.md
[Q14]: ../user-instruction.md
[Q16]: ../user-instruction.md
[Q17]: ../user-instruction.md
[Q18]: ../user-instruction.md
[Q19]: ../user-instruction.md
[Q21]: ../user-instruction.md
[Q22]: ../user-instruction.md
[Q24]: ../user-instruction.md
[Q25]: ../user-instruction.md
[Q26]: ../user-instruction.md
[Q27]: ../user-instruction.md
[Q28]: ../user-instruction.md
[Q29]: ../user-instruction.md
[Q32]: ../user-instruction.md
[Q33]: ../user-instruction.md
[Q34]: ../user-instruction.md
[Q35]: ../user-instruction.md
[Q36]: ../user-instruction.md
[Q37]: ../user-instruction.md
[Q40]: ../user-instruction.md
[Q41]: ../user-instruction.md
[Q42]: ../user-instruction.md
[Q43]: ../user-instruction.md
[Q44]: ../user-instruction.md
