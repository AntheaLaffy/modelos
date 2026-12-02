# ModelOS test plan

The governing source is the operator's instruction log (private). This plan
tests the architectural requirements in [design.md](../../docs/design.md); a passing
build, PCI enumeration, or ordinary Linux GPU launch does not establish a
working ModelOS GPU service. Historical lane reports are useful baselines,
but only a fresh run's evidence establishes that run's result.

## One command and ownership

In `yunwei356/modelos-dev`, from `/workspaces/repository` on a committed
checkout, run:

```sh
tests/run.sh                 # unit, kernel, integration; no GPU
tests/run.sh unit
tests/run.sh kernel
tests/run.sh integration     # regenerates and checks the unit/reference dependency too
tests/run.sh performance     # protocol only: not_run, exit 2
tests/run.sh isolation       # deferred C3 protocol only: not_run, exit 2
```

The test lane owns this plan, `tests/`, and `docs/test-results/`. The trim
lane owns kernel source/build fixes; the serve lane owns CPU engine/domain
fixes; the GPU lanes own their device and replay acceptance. The test lane
records product failures and sends the evidence to the owner through the
repository; it fixes only its own harness.

The default Workspace root user needs mount/unshare, Git, make, GCC/binutils,
Clang/LLVM 19, Rust/bindgen and the kernel prerequisites listed in the trim
report, QEMU/KVM, and `/workspaces/venvs/serve`. The pinned CPU environment
uses Torch 2.8.0+cpu, Transformers 4.51.3, safetensors 0.5.3, numpy 2.2.6 and
huggingface-hub 0.30.2. The checkpoint cache under
`/workspaces/models/qwen3-0.6b/hf` and the Linux Git object store under
`/workspaces/src/linux` must exist. To provision an empty Workspace, follow
the existing [serve reproduction](../../docs/minimal-serve/README.md#reproduce-and-lifecycle)
and [fork instructions](../../docs/kernel-trim/README.md#public-fork-publication) first.
The runner fails visibly on missing prerequisites; it does not install host
drivers or invent a replacement model/source version.

Every invocation creates a clean detached snapshot of the recorded project
commit and fresh source/build/model-output directories under
`/workspaces/build/tests/<run>/`. A private mount namespace maps that snapshot
to the existing scripts' fixed `/workspaces` paths. Existing `kernel/` and
`serve/` scripts run unchanged: their reports/config writes go to the
snapshot, preserving other lanes' working trees and VMs. The checkpoint
cache is copied, and the installed Python environment is mounted read-only.
The original model flat file, compiled kernels and prior inference results
are not reused. The trim Linux fork pin comes from `kernel/sources.env`; the
independent serving source pin comes from `serve/sources.env` when present,
and both are retained in `run.json`. The
kernel suite checks out pristine v6.18.57, applies the canonical deletion
series in order, verifies the resulting source tree, then calls the trim
builder. Pins predating the canonical exporter use the complete fork series.
The serve builder's independent committed public-fork recipe is recorded
separately; a run never substitutes dirty lane work for its recorded pin.
Source downloads may be cached; compilation and model export/reference
inference are fresh. A successful run stops its serving VM through QMP.

Builds default to `JOBS=4`, allow 1 through 8, and run sequentially. CPU
kernel guests use 1 GiB and four vCPUs; the serving guest uses 4 GiB and four
vCPUs. Tests never start a GPU guest as part of `all`. Retained sandboxes
are evidence/debug artifacts, not additional Coder Workspaces or services.
Under PVC pressure, completed test sandboxes may lose reproducible source
checkouts or duplicate flat weights; exact removals and retained hashes are
recorded in per-run `source-retention.json` / `artifact-retention.json`.
Per-run result directories, raw evidence and compiled images remain. Existing retained sandboxes now require
file-level pruning: preserve any bare filename or SHA256 cited anywhere in
tracked repository content/pathnames, plus files read by analysis scripts and
all final images/ELFs/configs/logs/JSON/hash records. Historical removal receipts
are not permission to delete a currently cited file. The
[2026-11-02 intermediate report](../../results/archive/docs/test-results/2026-11-02-intermediate-prune/summary.md)
records the dry run, preserved archive/object-command readers and exact removals.
Cross-filesystem snapshot clones copy Git objects; same-device clones retain
hardlink behavior. A fresh unit check exercised the copy path with all older
test intermediates hidden in a private mount namespace.

During `all`, after both kernel profiles pass, the harness records and checks
the reconstructed tree and eight final-artifact hashes, then removes only its
disposable `linux-series` source directory before building serving. Canonical
patch/hash/tree evidence and compiled outputs remain; this reduces peak PVC
use by about 2 GiB without reusing a previous compilation.

## Levels and exact acceptance

| Level / suite | What runs | Required result and what it proves |
| --- | --- | --- |
| Unit / `unit` | `serve/prepare_model.py`, the unchanged C engine via `tests/engine_probe.c`, then `serve/check_host.py` | Regenerate independent HF FP32/eager reference from checkpoint revision `c1899de289a04d12100db370d81485cdf75e47ca`; checkpoint and exported flat hashes, prompts and expected tokens must match the recorded reference. All 320 greedy tokens and the one-token BOS smoke agree. |
| Engine numerics / `unit` | `tests/numerics.py` links `serve/qwen_fp.c` and includes the actual `qwen.h`; HF hooks capture each transformer layer | For the first three prompt positions, compare all 1024 hidden values after all 28 layers, at arena capacities 3, 64 and 256: 252 comparisons. Require finite/allclose outputs with absolute and relative tolerance 0.0005, exact argmax IDs, and maximum-logit absolute error at most 0.005. Record actual errors. This covers nonzero-position RoPE and KV history; it is not exhaustive numerical verification of every input or every logit. |
| Arena primitive / `unit` | Same actual header/layout and engine calls | Arena bytes equal real scratch size plus `2 * 28 * capacity * 1024 * sizeof(float)`; a 64-byte trailing canary remains intact across all layer calls at each tested capacity. No copied inference or allocator implementation. |
| Request lifecycle / `integration` | Existing real kernel domain scheduler through `serve/client.py --test` | Admission, READY/BUSY/DONE, cancellation, invalid-budget rejection, descriptor release and arena counters are observed on the real kernel. There is currently no standalone host domain-unit API: these checks are integration coverage, not a claim of isolated lifecycle unit coverage or exhaustive race/fault coverage. |
| Kernel image / `kernel` | `tests/kernel_series.py` applies the canonical trim exporter series from `yunwei37/linux` `modelos/v6.18.57` to pristine upstream commit `2ff600d29ee478d0a8d46ef8a58afb5e038fe692`, with historical whole-fork fallback for older pins; existing `kernel/build.sh`, `kernel/audit-entry.py`, `kernel/boot.sh` | Every patch applies in order; source-only tree matches matching trim application evidence when available (historical whole-fork mode equals the pin tree). Both C/Rust profiles build and boot without initrd/rootfs/user init. Four workers reach CPL 0/mm=none and 20-second busy reports, stop/return is 37, QMP quits at 30 seconds. Existing ELF/GDT/opcode audit passes. Patch hashes, producer pin and actual compiled tree are retained separately. Shallow history is deepened only in the disposable source clone. |
| Image regression / `kernel`, `integration` | Measure actual bzImage/ELF and config/image SHA256 | CPU C/Rust bzImage at most 708608 bytes (recorded 644096 + 10%, rounded up to 512 bytes); serve at most 1510503 bytes (recorded 1373184 + 10%, rounded up). Report exact bytes and hashes. A threshold violation fails the suite for owner review; thresholds are size budgets, not proof of semantic minimality or resident-memory use. |
| Serve correctness / `integration` | Fresh `serve/build.sh`, the same `kernel/audit-entry.py` used for the trim images, `serve/boot.py`, `serve/client.py --test`, QMP stop | Five prompts × 64 greedy tokens exactly equal the newly regenerated FP32 reference. All four worker contexts are CPL 0 / `mm=none`; task scans report zero user address spaces. Serve config disables initramfs and executable formats; the common entry audit requires absent user-entry/exec/user-MM symbols, zero user GDT entries and zero syscall return instructions. A static failure does not skip the independent runtime checks, but still fails integration overall. |
| Concurrency/cancellation / `integration` | Same existing acceptance client | Four simultaneous 64-token streams match exactly; a fifth cancels after at least four matching prefix tokens and before 64. Peak active domains is at least five. All arenas/descriptors/bytes return to zero and admitted equals released. Cancellation may race with already transmitted tokens. |
| Reclamation / `integration` | Same existing client's 100 additional one-token requests | After those requests, 110 admitted / 110 released cumulatively, with zero active arenas, live descriptors and requested arena bytes. After all checks, the same zero-live/balanced invariants hold and every worker has executed steps. This is domain accounting, not a general kernel-allocation leak detector. |

Static absence checks are bounded by their symbol/opcode patterns and linked
image. Together with source deletion history and runtime evidence they
support the no-user-execution claim. They do not prove that Linux task structs,
kernel page tables, internal allocators or housekeeping scheduling disappeared.
The C CPU prototype also does not establish the planned Rust/GPU architecture.

The kernel suite compares each built ELF SHA256 with the trim lane's
current `notifications/summary.json` thermal-stage after entries when present,
then `genl/summary.json` framework-stage after entries,
then `dispatch/summary.json` route-stage after entries,
then `controls/summary.json` sysfs-stage after entries,
then `events/summary.json` control-stage after entries,
then `format/vma/measurements.json` after-stage entries and
`net/final-cpu-measure.json` / `net/final-rust-measure.json`, falling
back to the older `trim/current-*-measure.json` records when absent. This is
**provenance only**: a differing hash is recorded, never a failure by itself. Source path,
build timestamp and toolchain can affect it. Source reconstruction, static
checks, size budget and real boot are the acceptance criteria.

When the pin provides `tools/modelos/export-trim-series.sh`, the test invokes
that canonical helper and applies its core mail patches, excluding unrelated
L1 application payloads and documentation. Patch hashes and the source-only
tree are recorded and checked against matching trim application evidence.
The current event-removal record uses an ordered `core.patches` list;
earlier records use a count plus a hash map. The harness distinguishes those
field types, and compares the complete ordered hash list before accepting
a reference tree. When present, `notifications/series-application.json` (26 core patches) takes precedence
over `genl/series-application.json` (23 core patches), which takes precedence
over `dispatch/series-application.json` (20 core patches), then
`controls/series-application.json`, which takes precedence over the event and
older matching records. The 23/20-patch ordered lists and the prior 17-patch record use the same
schema as the event checkpoint. A reference tree is selected only if every patch hash
matches; an older tree must never be compared against a newer series.
The existing builder requires HEAD at the producer pin but permits tracked
source changes: the test updates only its disposable detached HEAD reference,
preserving the applied source/index tree and recording that it differs from
the full fork tree. This is an intentional source-only build, not a claim of
a clean checkout of the whole fork. No product build helper is changed.

## GPU suites: GPU owners only

These scripts are delivered for `yunwei356/modelos-vfio` on g485. The test
lane runs no GPU suite in modelos-dev. CPU lab guests remain at most 4 GiB
and four vCPUs; GPU owners retain their documented reference/L1 memory layout
(the current L1 model starts at physical 4 GiB and its accepted guest is
8 GiB). The wrapper does not silently shrink or relocate that image. Builds
remain at four jobs. Each executing suite holds `/workspaces/gpu.lock` through
teardown and post-exit checks, checks the existing stop marker and all four
VFIO/IOMMU identities, and records changes. It never binds/resets/recovers a
host device. Vendor `0xffff` writes the existing stop marker and stops work.
Owner commands must finish their own guest and must not nest another GPU lock.

```sh
tests/run.sh gpu-vfio
tests/run.sh gpu-reference
tests/run.sh gpu-l1
tests/run.sh gpu-l2 -- <L2-owner-replay-command>
tests/run.sh gpu-k1                 # published K-lane build/pack/run recipe
tests/run.sh gpu-k1 -- <owner-command>  # optional manifest-producing alternate
```

| Suite / owner | Executable and pass criterion |
| --- | --- |
| `gpu-vfio` / GPU infrastructure owners | Build a minimal stock-Linux initramfs from static BusyBox and `tests/gpu-vfio-init.sh`, boot the exact Debian 6.12.113+deb13-amd64 stock kernel under Q35/KVM with the four assigned functions, 4 GiB/four vCPUs. Read PCI vendor/device/class **inside the guest**. Every assigned host identity must appear with the required multiplicity; enumeration completion marker, QEMU exit 0 and unchanged post-exit bindings are required. Host `vfio-pci` binding alone cannot pass. No GPU driver or compute is claimed. |
| `gpu-reference` / reference lane | Wrap existing `serve/gpu/prepare-reference.sh` and `run-reference.py`, without nesting its shell lock. Require 32 checked sm_120 cubin words `3*i+7`, first 7/last 100, compute_pass, QEMU exit 0 and healthy unchanged assignment. This ordinary guest has user space/libcuda and does not pass ModelOS replay. |
| `gpu-l1` / L1 lane | Wrap existing `prepare-qwen.sh`, `build-modelos.sh`, `probe-modelos.py` with Qwen gate/UEFI, then `analyze-qwen.py`. Preserve the actual profile/compiler manifest. Force the Qwen replay build (`L1_TCP=0`) and a unique run tag; pass the matching result/console paths explicitly to the analyzer so an old default alias cannot pass. Require a fresh kernel-only persistent GPU launch, CPL 0/mm=none, checked release/RM free, QMP exit 0, and **all five actual 64-token output arrays equal the CPU reference**. Independently check the five arrays after the lane analyzer. No generic command exit or old checked JSON can substitute. This is sequential L1 decode acceptance, not GPU service concurrency/cancel or C1/C2/C3. |
| `gpu-l2` / L2 lane | Run the owner's real replay command. Require a fresh guest with no RM, real GPU-written output exactly equal to the nonempty expected array, QEMU exit 0 and hash-bound raw console. Current recording/capture scripts alone are insufficient. First qualify standalone RM-free replay as in [l2.md](../../docs/gpu-serve/l2.md), then qualify any kernel-only integration separately. |
| `gpu-k1` / K lane | Wrap the published K lane's `build-gpu.sh`, `build-producer.sh`, `pack-gpu.sh` and `run-gpu.py k1`, plus the common entry audit; an optional owner command may use the manifest contract below. Require actual kexec, no user space after transition, CPL 0/mm=none, and a **checked first generated token** equal to the named CPU reference case. Measure host monotonic time from immediately before initiating kexec to receiving/validating that token; require positive ordered timestamps and QEMU exit 0. A cubin, GPU_READY, RAM KHO or device probe cannot pass. K2 live-context adoption remains separate. |

For L2, no command means **pending**, exit 2, with no device access. Default
K1 checks the newly created owner run directory, raw GPU submit/token/free
markers, target-image hash, payload integrity and the named CPU token. Its
default recipe clears ambient `KEXEC_*` experiment overrides so request-mode,
corruption, image, output and config-fragment settings cannot silently change
this first-token suite. Custom experiments use the explicit owner-command
manifest contract below. The newer KV/cursor evidence is a separate K-owner
request-state experiment, not a fresh execution of this default wrapper. It
preserves the owner's relative host-monotonic marker observations at 100-ms
polling resolution; it does not invent absolute nanosecond timestamps. The
wrapper is delivered but has not been run by this CPU test lane. For an
alternate L2/K1 command, the owner writes `$MODELOS_TEST_RESULT` in the new run directory. Common fields:
`suite` (`gpu-l2` or `gpu-k1`), `run_id` equal to `$MODELOS_TEST_RUN_ID`,
`pass`, `fresh_guest`, `qemu_exit`, `console` path and `console_sha256`.
L2 additionally supplies `rm_present=false`, `gpu_written=true`, `gpu_output`
and `expected_output`. K1 supplies `kexec_performed`, `kernel_only_after`,
`no_userspace_after`, `clock="host_monotonic_ns"`, `host_kexec_begin_ns`,
`host_first_checked_token_ns`, `reference_case` (0..4), and `first_token_id`.
It also supplies `gpu_written=true`, a positive `gpu_completion`, and the
`gpu_image` path plus `gpu_image_sha256`; a CPU fallback token cannot pass
this GPU suite.
Raw logs and checked arrays are retained, not just owner assertions. A failed
command or missing evidence is a failure, not acceptance. Optional K1
`retained_state` must identify weights/code/KV regions, before/after hashes,
ownership and restored output; without it K1 first-token success still does
not establish C2 object-state survival. `gpu-k` is an alias for `gpu-k1`.

Latest L2 owner records add typed context/golden-object reconstruction and
fixed-workload catalog pruning (222 to 28 registrations), with checked cubin
and root free. RM mappings, FECS state, transport and firmware bootstrap remain;
these do not meet `gpu-l2` standalone RM-free acceptance. Preserve the automatic
watchdog observation timeout as a failed admission even though its historical
raw runner says pass; missing final census stays unknown. A separate explicit
2D watchdog notification passes, without proving the automatic policy or
recovery. See [owner records](../../results/archive/experiments/gpu-l2/results/context-and-catalog.json).

A18 is an ordinary functional qualification gap in the current paged-KV
fixture, not an observed native wrong result or a resumed C3 requirement.
The source uses its block table, but full-set attention is invariant to joint
K/V permutation. Existing permutation/output equality therefore establishes
execution and consistency, not independently correct page selection. Before
admitting that feature, the GPU owner must supply an independent logical-state
reference and a declared wrong-mapping/table-bypass control whose semantically
changed required output fails the numerical criterion; retain correct and
wrong-control outputs with exact source/image/layout/input identities.
Roundoff alone is insufficient. The test lane records this open acceptance
condition and runs no GPU variant. [Audit and CPU counterexample](../../docs/audit/2026-11-01-optim-cpu.md#a18--medium-paged-kv-oracle-cannot-distinguish-the-mapping-mechanism).

The later L2 doorbell and FECS variants are two independent owner-reported
passes, not a combined acceptance: direct BAR0 mapping removes the C661 CPU
resource (102 CPU creations), while explicit FECS backing/mapping skips CPU
log preparation in another guest (103). Each still has 64 GSP allocations and
201/217 messages, retaining RM memory/VA/context/transport/firmware bootstrap.
They do not meet standalone `gpu-l2` acceptance. Stable control-packet bytes,
smaller code and fewer CPU objects are not the fraction of RM replaced or a
C1 performance result. [Owner capsule](../../results/archive/experiments/gpu-l2/results/doorbell-and-fecs.json).

A newer [composed L2 checkpoint](../../results/archive/experiments/gpu-l2/results/replay-checkpoint.json)
now combines direct BAR0/VA/flush ownership with a UUID-bound SM-order reply
and bounded transport. The owner checks the fixed 32-word cubin, three exact
VA returns, 2D notification and root free; counters are 101 CPU creations,
63 GSP allocations and 197/213 messages. Named RM text is only 7.55% smaller
than baseline, with 92.45% retained. This fixed fixture is recorded alongside the earlier independent-
variant observations, while standalone
RM-free initialization, Qwen execution, cross-GPU/power-cycle coverage and
performance acceptance remain pending. This lane only reads committed reports.

Latest owner publication: [DPS native replay](../../docs/megakernel/native.md) now
qualifies a port-compatible same-cubin B1 path on Linux and ModelOS, each
24 requests / 1792 token comparisons, native context 256. That direct native L1 TMA build
has an unresolved device builtin; the accepted emulated-copy port selects upstream
compatibility copy/scheduling paths and typed constant-bank resources.
357.607 versus 360.061 output tokens/s is a bounded unlocked-clock observation,
not a causal OS win. TCP, B16, training and the full matched matrix remain
unqualified. This records the native-DPS outcome for
that exact port/configuration alongside earlier pending statements. FP16 checkpoint conversion is not lossless;
the owner retains its correction and numerical evidence.

L2 later replaces the watchdog range proxy with an explicit VAS owner and
checks channel-group free, exact 4096-byte VA return, watchdog/workload root
free. The accepted no-range variant has 101 CPU creations / 21 classes,
62 GSP allocations and 200/216 messages. Earlier default-VAS and wrong-group
failures remain negatives. Independent RM-free bootstrap is still pending;
lookup census coverage is an observation, not removal acceptance.

The latest [publication audit](../../docs/audit/2026-11-01-native-publication.md)
retains A19 for mega/trim: the accepted native DPS receiver still needs an
exact tested public-fork revision/tree binding. Its accepted base-plus-patch
recipe remains bounded evidence. The fresh stock DPS optimization reference
is 511.898 output tokens/s at 4 vCPU / 24 GiB; it is separate from the
historical native pair and does not qualify a new OS win. The selected
public TCP candidate at `a2eec0ec` uses tensor prefill plus SIMT decode;
its owner checks 302 requests / 13784 outputs on the private parent plus
that exact publication patch. This is not DPS TCP qualification or a test-lane
GPU rerun. Cold copies, GPU front-end startup and request timing stay separate
in the [owner accounting](../../docs/gpu-serve/l1.md#selected-public-image-and-complete-launchcopy-counters).

Corrected operator quote 54 asks about extracting the kernels SGLang actually
executes and reusing them unmodified as far as possible, with license notices
and attribution. Freeze upstream revision, actual source paths, necessary port
patches and compiled binary identities; wider engine lists are derived choices,
not words from that quote. `performance` records this contract
and the governing operator-file SHA256; it adds no matrix axis and executes
no imported kernel. Actual native numerics, replay and drain/free must qualify
each selected kernel before paired sampling. Code reuse alone does not prove C1. The subsequent
[production-kernel source inventory](../../docs/kernels/README.md) preserves SGLang
revision/license identities; the subsequent capture is source-bound separately below, while native model
acceptance remains pending. This publication adds no fresh GPU or C1 acceptance.

The K owner now [qualifies resident DPS/TMA instance continuity](../../results/archive/experiments/gpu-kexec/runs/dps/README.md):
six guests check 21504 output tokens, including 10752 after kexec. Old Linux
libcuda resolves the real TMA helper before handoff; the driver-free kernel-only
receiver reuses live GPU code/mappings and submits new whole requests. TMA
Linux/ModelOS rates are 447.042/447.036 tokens/s; the approximately 27% gain
over emulated copies appears on both OSes. This is not an OS speedup. The
1.507-s median quiescence-to-first-completed-new-request time excludes initial
preparation/loading and is neither streaming TTFT nor interrupted-request
resume. About 14.994 GiB remains quarantined; full ownership/reclaim/control
plane and gateway recovery remain unqualified. Earlier direct native L1 helper
resolution failures and fresh-RM WPR2 negatives remain separate.

The latest [L2 firmware-profile receipt](../../results/archive/experiments/gpu-l2/results/firmware-profile.json)
checks the GA10x-only signed firmware pair and regenerated builtin objects
from recovered, hash-verified inputs. The fixed cubin/2D notification/VA/root
cleanup passes in the owner guest. Its 78541824-byte image and 17.51% firmware
profile saving are separate from 2960469 bytes of named RM text (10.82%
removed, 89.18% retained). ResourceServer creations remain 101 over 21 classes,
with 62 function-103 class allocations and 200/216 messages; implicit/internal
objects and three function-4 allocations are outside that class count.
RM bootstrap, backing/page tables, channels/context and transport remain;
this still does not pass standalone `gpu-l2` RM-free acceptance. Recovery from
previously tested builtin bytes is not independent upstream firmware provenance.
The test lane reads these receipts and does not run the GPU profile.

[Audit A20](../../docs/audit/2026-11-01-dps-continuity.md) leaves exact optimization
runner/generator/helper source publication with mega; valid stored numerical
results remain separate from clean regeneration. A19's direct native-L1
receiver binding is distinct from the public K receiver. Four K logs lack the
preload end marker: those durations stay unknown, while their valid
quiescence/kexec intervals and token checks remain unchanged. These bounds
apply to C1/C2 status and do not resume the deferred C3 gate.

The subsequent [original-flags BF16 SGLang baseline](../../docs/kernels/BASELINE.md)
fails the strict short CPU/FP32 gate before native import: all 320 IDs were
checked, but only 2/5 full streams match (prefix lengths sum to 198/320).
Cases 0/1/3 first differ at positions 9/46/18. Four long 128-output cases
match 512/512 IDs; that does not cancel the short-stream failure. Owner Linux
closed-loop throughput remains an observation, not same-backend OS/SLO or
native serving acceptance. Kernels/coordinator own numerical-contract resolution;
any precision/accumulation change requires new binary provenance and its own
baseline. Preserve failed arrays and the reference; do not infer a native-loader
fault from this ordinary-Linux mismatch. No GPU was run by this test lane.

The later [broader-input DPS control](../../docs/gpu-serve/l1.md#mature-backend-substitution-new-input-rejection)
rejects direct substitution of the pinned `ceb6c01e` atomic/emulated-copy
cubin on a new 128/128 input: case 6 / seed 4700128, zero-based output 10
is 1 instead of FP32 reference 198. Two owner stock-driver guests reproduce
the witness with unchanged image bytes. The first 11 complete cases pass;
remaining planned cases including 64/1 are not reached, and 1024/16 exceeds
this wrapper's context. Earlier original-case qualification remains valid,
and this witness does not reject all newer/static DPS variants. Precision
versus engine cause is unresolved. Serve/L1 and mega must qualify actual
inputs and the extended context before broader serving eligibility; failed
arrays/reference and absence of a qualified failed-run rate remain explicit.

A [final public-source GPU TCP run](../../docs/gpu-serve/l1.md#final-clean-public-source-verification)
passes 302 releases / 13784 outputs on its tensor-prefill/SIMT decoder,
separately from DPS. Four-stream 128/128 tail misses leave owner SLO-cohort
rates below raw drain-inclusive throughput; no open-loop capacity or C1 win
is established. That scheduling candidate was not GPU-accepted at that checkpoint; the later
d6 persistent-session receipt is qualified separately below. The
accepted bzImage/config remain hash-bound, but the old full ELF is unavailable
following outside cache cleanup: historical static-audit PASS does not imply
a fresh audit of a missing binary. Audit A13 also remains open for exact ELF
section versus section-family labels; A10's root README/protected-design
status corrections stay with repo/coordinator. These are owner receipts, not fresh
test-lane GPU execution. The default CPU source fix is independently accepted
by the fresh CPU result below.

A later [production capture](../../docs/kernels/EXTRACTION.md) records 51 actual loaded
ELF modules / 191708784 bytes, 142 Triton launch classes and 153 replayed-template
phase/geometry classes. Eight direct-call identities remain ambiguous. Driver
ELF bytes and compiler-cache artifacts are distinct; graph instantiate arguments
do not include DAG edges, device buffers or later exec updates. This is actual
capture, separately from timing, not a complete portable native Qwen replay.
[Attribution limits](../../docs/kernels/BREAKDOWN.md) retain overlapping CPU/GPU intervals
and unknown placement/allocation costs; no six-layer causal OS saving is measured.

The newer [public persistent-session GPU TCP receipt](../../docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance)
at d6deb569 checks 304 releases / 13852 output IDs and same-connection cancel/
reuse. All observed warm closed-loop samples meet the declared TTFT/ITL limits;
this updates the earlier a2 tail-miss status only for the tested policy and
configuration. Startup connections/cold upload remain separate; sustainable
open-loop capacity, energy and C1 are not established. Its ordinary SIMT/tensor
engine is separate from the failed broader-input old DPS cubin. A newer
[L2 client-min receipt](../../results/archive/experiments/gpu-l2/results/client-controls.json) reduces
named RM text to 2800670 bytes (15.63% below native0), retaining 178/194 messages,
58 control opcodes and the same 101/21 and 62 object/class counters. RM lifecycle/
bootstrap remains live; independent RM-free and fault recovery stay unqualified.
All GPU results here are owner records; this test lane runs no GPU suite.

Numerical contracts remain distinct: the unchanged BF16/FP16 candidates' FP32
witnesses characterize conformance to the existing FP32 service gate. They do
not by themselves diagnose a native-port fidelity bug or establish general
model quality. A same-backend native-versus-Linux fidelity comparison keeps
that backend's pinned precision/math/outputs fixed and reports FP32-quality
controls separately. Freeze the intended acceptance contract before sampling;
the coordinator owns any governing contract decision. Existing CPU 5x64 FP32 acceptance
and all historical failed arrays remain unchanged.

## Claim-to-suite map and current status

The latest read-only GPU-owner snapshot is in
[test-results/2026-11-02-gpu-status.json](../../results/archive/docs/test-results/2026-11-02-gpu-status.json).
The optimized DPS native gate checks 1792 tokens on each compatible-binary
Linux/ModelOS path; observed B1 rates 546.170/550.292 tok/s are an unlocked-clock
component comparison. The newer 53-input serving-corpus check rejects both
unchanged static and parallel-prefill extensions (51/53 full cases each);
removing final-logit rounding also fails (50/53). The test lane independently
recomputed the committed actual/expected arrays and checked the original five
against the CPU reference; broader reference generation/GPU execution remain
owner evidence. These failures do not invalidate the narrower six-case gate,
but no qualified serving rate or C1 follows. Serve/mega owns the failures.
The copied production small-copy operator passes, but production attention
fails natively with Xid 13/timeout despite a passing stock-CUDA control;
kernels/L1 owns that failure. Latest L2 `bar2-typed` builds the BAR2 update from current live PDE/format,
retaining82.07% of named RM text and177/193 RPC messages plus live
bootstrap/context/memory services. It still
does not pass standalone RM-free replay. These owner publications do not mark
the delivered GPU wrappers as executed by this lane.

A newer [external TCP handoff](../../results/archive/experiments/gpu-kexec/runs/tcp/README.md)
now delivers 2688 logical tokens/1536 new receiver tokens across three ModelOS
and three same-core full-Linux successors. ACK/dedup and stale-generation
rejection pass for a trusted six-request/single-client planned switch. Observed
client pause medians are 0.475s/1.355s, with diagnostic boot/retry differences;
this is supporting C2 data-plane/transport evidence, not C1 or production C2.
RM ownership, request cancel/resource retirement, repeated handoff and durable
multi-client delivery remain open. The explicit Alpin FP32 stock candidate
also now passes 53/53 service inputs (2640 tokens); native execution and an
eligible timing rate remain absent. This does not qualify original BF16.

| Claim in governing design | Suite/evidence that would demonstrate it | Current status |
| --- | --- | --- |
| C1: model-aware ownership improves machine resource use at a fixed serving SLO | `performance`: same Core/backend ModelOS versus strongest tuned Linux, fixed serving SLO/load, background LoRA progress, P99/goodput and total machine costs; also test design section 0's 1.3x best-system goodput/step-time objective against the strongest supported engines | **Not demonstrated.** Protocol only, not run, including the added prefill/mixed/offload scenes and quote-48 engine qualification. CPU request scheduling and lane-recorded L1 token equality are prerequisites, not C1 benefit. |
| C2: model state lifetime independent of runtime/kernel | `gpu-k1` checked retained-state reconstruction plus cold/reload and matched Linux controls; resident queue continuation needs its separate owner protocol and lifecycle/ownership evidence. Distinguish data survival, live data plane and complete context/control-plane adoption. | **Partial owner evidence, full C2 unqualified.** K1 request KV/cursor resumes; matched Linux/ModelOS kernel-replacement controls retain actual KV (120 checked tokens) but boot/driver differences block OS attribution. Later resident continuation passes 24/24 new tokens across three guests, pause median 3.715 s, preserving a live GPU queue/VRAM without new RM. About 14.994 GiB of a 16 GiB guest remains quarantined until exit; The earlier DPS/TMA whole-request matrix is now supplemented by the [K-owner token-boundary experiment](../../results/archive/experiments/gpu-kexec/runs/continuation/README.md): six positive guests at output splits 8/32 and one malformed-cursor rejection, 1968 actual resumed-token comparisons, kexec-to-first-valid-token medians about 0.403 s at 100-ms polling. This one-way data-plane result returns 12.746–12.829 GiB of source-free RAM while retaining 2.165–2.248 GiB outside scratch. That serial experiment does not demonstrate external delivery; the newer TCP owner protocol below separately qualifies bounded reconnect/ACK/dedup. Restartable cancel/resource retirement and full context adoption remain open. Epoch/cancel/reclaim, RM control-plane import and complete gateway/IOMMU lifecycle remain unqualified; the bounded TCP path above is separately positive. Earlier fresh-RM WPR2 failure remains separate. No GPU run by test lane. |
| C3: load-time protection in one privileged address space | Future `isolation` adversarial spatial/temporal ownership suite, then paired checks-on/off overhead; reject cross-request/stale-generation/late-DMA accesses and preserve victim golden outputs | **Deferred, not demonstrated.** Operator quote 41/design section 0 removes isolation from current requirements. The stub launches nothing and is not a CPU/performance acceptance gate. Normal token equality, arena balance and Rust compilation do not establish C3. |

The November 1 lane reports record L1 5x64 equality, four overlapping GPU
streams and a separate TCP/GPU acceptance with concurrent cancellation and
115 balanced releases. This CPU test lane has not rerun a GPU. Its recorded 8-GiB run and raw artifacts remain lane evidence,
not a fresh result of these new wrappers. Latest CPU statuses and any migration
failure are in the dated summary under `docs/test-results/`; historical
October 31 static failures remain immutable.

The [latest consolidated CPU rerun](../../results/archive/docs/test-results/2026-11-02-summary.md),
`2026-11-02-092049Z-3668193` at `833e181c`, is **PASS**. Unit and 26-patch
C/Rust source/build/static/KVM checks pass at trim `93cac564`; source
tree `479c6e1a1294fcbd1d15973f4711e3e384d11bf9` matches `docs/kernel-trim/notifications/series-application.json`.
The independently pinned serving `d6deb569` passes
all four source comparisons, common static audit, 5x64 reference equality,
4 concurrent + 1 cancel and 100 extra requests: 115 balanced releases and zero
live domain resources. Earlier 082450Z 23-patch PASS and older source/static/
storage failures retain their exact verdicts and artifacts. No GPU or matched
performance experiment ran in this test lane. Later pins need their own receipts.

The separate [canonical source-only component run](../../results/archive/docs/test-results/2026-11-01-192422Z-canonical-kernel/summary.md)
selected public fork pin `d2d392a2` only inside a disposable test snapshot and
applied its 9 exported core patches to pristine v6.18.57. Both CPU profiles
passed build/static/KVM acceptance; the actual compiled tree is
`c804a0db94feeb4261eccdf07d8fdd079fc6136d`. This pre-release component result
does not change the canonical project pin and is not serving-rebase acceptance.

The current design status table (M3) calls warm data retention/reconstructed
execution demonstrated, while D2 still requires preserved request state and
K2 or an equivalent mechanism before full C2 completion. This plan records
both boundaries: named weight/cubin retention and a single-request real
KV/cursor restore now pass in the K lane's evidence; multi-request/Job state,
live-context adoption and the recovery target remain unqualified. The
[request-state experiment](../../results/archive/experiments/gpu-kexec/runs/request-state/results.md)
checks the next eight tokens rather than claiming the earlier first-token
warm test had resumed request state. The coordinator owns reconciliation of the protected
design wording; CPU acceptance does not resolve that inconsistency.

## Milestones and runners

| Design milestone | Required evidence | Runner / current boundary |
| --- | --- | --- |
| M0: credible kernel and GPU path | Both CPU image profiles pass clean build/static/KVM checks; literature/path decisions remain in their owning reports | Trim lane runs kernel after source changes; test lane runs the full CPU suite and records results. CPU bootstrap acceptance is distinct from the research decision. |
| CPU serving checkpoint (functional prerequisite to M1/M2) | Unit + kernel + integration all pass, including fresh reference, ring 0, 5×64, concurrent cancel and 100-request balance | Serve lane runs integration after engine/domain changes; test lane reruns all for an acceptance snapshot. This C/CPU checkpoint is not the design's Rust + mature GPU megakernel M1 or M2. |
| M1: Linux Core/backend service and baseline | Same model/backend, real batching/cancel/streaming, validated correctness and reproducible Linux configuration | Runtime/GPU owner plus test lane; pending until that implementation exists. |
| M2: same Core/backend under ModelOS | GPU reference plus the chosen L1/L2/K path's real kernel-only compute and serving acceptance; CPU/domain checks still pass; same-backend comparison protocol below | GPU owners execute device suites in modelos-vfio. A built-in driver or stock guest smoke alone cannot pass M2. |
| M3: KHO preservation; future protection | Byte/object integrity across real kexec and checked recovery time; C3 fault/isolation work is deferred under quote 41 | K/runtime owners implement and run; no present CPU success implies C2/C3. C3 does not block current performance work. |
| M4: training, failover, soak | Real training-domain workloads, four-Spark failover and prolonged load with bounded admission, cancellation, error recovery and no resource growth | Training/fleet owners run on the declared hardware; pending. |

## Performance protocol: exact matrix, NOT RUN

`tests/run.sh performance` writes this protocol as machine-readable JSON and
returns 2 with `status=not_run`, `pass=null`; it launches no benchmark.
`tests/run.sh isolation` similarly records the C3 fault/overhead protocol as
not run. Definitions live in `tests/protocol.py`. The platform/model and
baseline choices come from adopted design sections 0, 2 and 12. Sampling and load choices
below are the test lane's proposed experiment protocol, not a change to the
governing design or evidence that its targets were achieved.

| Axis | Exact values |
| --- | --- |
| Platform/model rows | RTX 5090 × {Qwen3-0.6B, Llama-3.2-1B, Qwen3-8B}; GB10 × {Qwen3-30B-A3B} |
| Systems | Linux + same Core/backend; tuned Linux + same Core/backend; ModelOS + same Core/backend; best-tuned vLLM; best-tuned SGLang; best-tuned TensorRT-LLM; Linux qualified mature megakernel or standard fast-kernel Graph set (quote 48) |
| Arrivals | Five fixed prompt texts from the CPU reference, 64 new tokens, evenly spaced; first 10000 arrivals from the pinned BurstGPT test split with relative timing rescaled to offered rate |
| Background | None; one continuous same-model LoRA job |
| Offered rates | 25%, 50%, 75%, 90% of tuned-Linux isolated capacity for that platform/model/arrival contract |
| Replication | Five independent repetitions; RNG seed 0 shuffles system order within each matched block |
| Window | 1000 warmup arrivals excluded; then 10000 offered arrivals, with draining and all failures/rejections reported |

Quote 48/design section 0 gates the reference engine: prefer a qualified
mature megakernel framework on the target architecture; otherwise use a
qualified standard fast-kernel set under CUDA Graph, including
flash-attention-style attention and cuBLASLt/Triton GEMMs. Freeze exact
framework/version/compiler/cubin/layout and math/resource identities, and
use the same engine on Linux and ModelOS. Independent model/shape numerics
and actual kernel-only execution must qualify it before primary performance
sampling. Missing support stays blocked/not_run. Handwritten paths remain
functional and smallest-size experiments; their diagnostic controls cannot
supply an eligible primary-performance win. This is an engine eligibility
rule within the seven system slots, not a new matrix axis or a new result.

The [mature-backend lane](../../docs/megakernel/README.md) now records actual stock-GPU
Qwen DPS qualification: all five 64-token streams match the CPU/FP32 and
independent HF/FP16 references; three 128/128 repeats also match. The test
lane independently read the committed arrays against this fresh CPU
reference without running a GPU. B16 remains unsupported; the full same-engine Linux/ModelOS/SLO matrix
remains pending despite the later bounded native qualification below, so C1 is still
not demonstrated. Stock direct-ID delivery is not the HTTP/TCP serving path.
AlpinDale's original BF16 and corrected-head BF16 variants still fail full
five-stream qualification; its padded timing guest stalled, leaving timing
unknown. A later explicitly patched FP32 activation/KV mode checks all
320 short-reference tokens and three 128/128 timed outputs against FP32,
with bounded liveness. It does not retroactively qualify BF16 or prove the
barrier universally race-free. AlpinDale still lacks native execution; the later bounded DPS port is
reported below and remains the selected reference.
Mirage's first guest failed before graph compilation on a Transformers
compatibility issue, with an isolated-dependency retry pending. These
failures belong to the backend owner. AutoMegaKernel's import still omits
all 56 trained Q/K norm weights. No build, partial fix or diagnostic rate
substitutes for target-model and actual kernel-only qualification.

This is 4 × 7 × 2 × 2 × 4 × 5 = **2240 logical cells**, not 2240 executed
experiments. Before admission, freeze exact model/tokenizer/precision/backend/
cubin/compiler and Core hashes, native context/admission/capacity contract,
dataset revision/split/file hash, LoRA rank/optimizer/data/seed/token contract,
and hardware/firmware/power state. Linux tuning records CPU/IRQ affinity,
`isolcpus`, `nohz_full`, worker `SCHED_FIFO` priority and background cgroups.
These unresolved manifests and missing qualified same-backend implementations
are explicit blockers; the stub invents no hashes or measurements. Unsupported
platform/model/backend cells are recorded as unsupported/not_run with evidence,
never silently dropped. Strong service engines do not substitute for the
paired same-backend OS control, and eager Python is not a competitive baseline.

Quote 45/design section 0 adds a separate launch-mechanism ablation. For the
three same-Core/backend systems, compare **persistent kernel**, **host-created
CUDA Graph replayed through RM**, **device-side graph launch**, and
**persistent kernel plus graph**. Cross the same four platform/model rows,
two arrival profiles, two backgrounds, four offered rates and five repetitions:
4 × 3 × 4 × 2 × 2 × 4 × 5 = **3840 logical launch cells, all not run**.
Do not add these to the primary matrix as distinct executed runs: a shared
cell requires identical frozen manifests. Qualify flash-attention-style kernels,
fused GEMMs, tensor cores, paged KV and multi-stream with real ModelOS execution,
reference outputs and GPU-written completion/trace/reclamation evidence.
The L1 lane now reports a typed three-kernel-node host-created CUDA Graph
subset, replayed under ModelOS with 320/320 Qwen tokens. This is functional
lane evidence, not the 3840-cell timing comparison or a generic Graph ABI.
The L1 lane also times finite, three-node Graph, persistent queue and
software graph-aware persistent variants in a fixed-position microbenchmark.
That software graph segment is not true device-side CUDA Graph launch.
The corrected stock device-graph reference passes; native loading rejects
unresolved `cudaGraphLaunch` relocations before GPU submission. True native
device-side Graph and a CUDA-Graph/persistent hybrid remain unqualified.
Later L1 small fixtures pass WMMA BF16 GEMM, one-query tiled online-softmax
attention, paged-KV permutations and independent ASYNC queues. These record
those functional subsets, with independent page-selection qualification still
limited by A18; they do not qualify production FlashAttention/GEMM libraries,
whole-model optimized throughput or the full performance matrix. Required mechanisms/features cannot be silently
omitted as unsupported. This stub does not implement or execute
them. Keep useful work, math and resource contracts equal and attribute CPU
enqueue, GPU execution and synchronization separately.

The later L1 published-source multi-CTA decoder checks **896/896 tokens**
across finite one-node Graph and cooperative persistent modes: each has the
original 5x64 plus a 128-input/128-output request. Finite Graph wins for this
decoder in that single ordered acceptance pass; it is not a universal
persistent-versus-Graph result. Its 128/128 output rate is 7.980 tokens/s versus
the recorded normal SGLang target of 757.306, with different arithmetic,
prefill, prompts and request boundaries. This is a performance gap, not an
OS comparison or C1 acceptance. The decoder is not yet integrated into the
TCP/cancellation consumer. The published five-node optimization-fixture chain
also now passes; retain the earlier timeout as a separate historical failure.
See [owner measurements](../../docs/gpu-serve/l1-parallel-measurements.json) and
[published chain receipt](../../docs/gpu-serve/l1-optim-published-chain-result.json).
No GPU execution was performed by this test lane.

A later stock CUDA same-arithmetic control checks 448 tokens and reports
128/128 decode GPU intervals of 91.963 ms versus the earlier ModelOS record's
91.516 ms. These similarly slow body times support kernel-implementation
attribution; they do not establish an OS benefit. The stock quiet-launch
measurement and prior native sample have different request-path boundaries;
HTTP/SSE/TCP/gateway and the full same-Core/SLO protocol remain unqualified.
[Owner control](../../docs/gpu-serve/l1-throughput-baseline.json).

The [performance lane report](../../docs/perf/README.md) now contains ordinary-Linux
SM120 serving/eager sweeps and profiling. Those fixed-batch measurements do
not execute this 2240-cell matched same-Core/backend protocol or the separate
3840-cell ModelOS launch matrix. They are related baseline evidence, not a
C1 result. The specialized SM120 megakernel's five-stream BF16 correctness
failure is excluded from eligible wins and belongs to the performance/backend
owners; the test lane does not rerun or repair it on the CPU lab.

Quote 46 adds required scenes beyond that earlier decode subset. The
`required_scene_extension` in the protocol crosses the same seven systems,
two arrival timing profiles, two backgrounds, four loads and five repetitions
with three proposed shapes on each original model/platform row: 64 input / 1
output (prefill-heavy); 16 input / 8 output (small requests, eight paired
admission slots, open-loop arrivals); and alternating 64/1 with 16/64 (mixed
prefill/decode). One additional row uses a 70B-class checkpoint that exceeds
one 32-GiB RTX 5090's usable VRAM, at 64/1, with CPU offload. This is
(4 × 3 + 1) × 7 × 2 × 2 × 4 × 5 = **7280 additional primary logical cells**;
using three same-backend systems and four launch mechanisms gives **12480
extension launch cells**. All are **not_run**. The shapes/admission choice
are test-lane proposals; model identity, exact shaped input IDs, precision,
host capacity and supported placement/backend manifests must be frozen before
execution. Missing inputs remain blocked, not invented measurements. Arrival
profiles here define timing; the old prompt texts alone do not define exact
64/16-token inputs. Keep overlapping cells distinct only when manifests differ.

The offload control must tune pinned staging, asynchronous copies, prefetch
and supported CPU compute, retaining the candidates and selected placement.
Count physical weights/KV/staging copies and moved bytes. Decompose the whole
path into arithmetic, copies, launch/submission, scheduling/batching,
TCP/protocol (with tokenization boundary), and allocation/page faults. Only an
effect that tuned Linux with the same engine and kernels cannot match is an
OS benefit; a transplantable kernel/fusion gain is reported separately.

Metric definitions use identical external gateway `monotonic_ns` timestamps:

- **TTFT**: first received token minus tokenized request submission; includes
  service queueing, prefill and transport, excludes tokenization. Submission
  is the actual send-begin timestamp. Retain planned-arrival-to-first-token
  latency and dispatch delay (send-begin minus planned arrival) separately.
- **ITL**: adjacent token receipt gaps, i >= 1; report pooled gaps and the
  distribution of each request's maximum gap separately. **E2E** is final
  requested token minus submission; report DONE latency separately.
- **P50/P95/P99**: nearest rank `ceil(p*N)` with N reported. Rejects, failures
  and cancellations have separate counts and remain in the offered-work
  accounting; never silently discard them from success denominators.
- **Frozen SLO**: the design's initial warm Qwen3-0.6B/5090 proposed profile
  is P99 TTFT <= 1 s and P99 ITL <= 50 ms (up to 128 prompt/128 generated
  tokens; fixed 64-token runs lie inside this envelope). Other profiles use
  thresholds 1.1 times their tuned-Linux isolated calibration P99, frozen
  before comparisons. Per-request maximum ITL is reported separately.
  Calibration/profile details must be retained; thresholds are not chosen
  after seeing ModelOS results. Calibration uses tuned Linux with no
  background and one request in flight, 1000 warmup then 10000 arrivals.
  Capacity search doubles from 1 request/s until failure, then performs 20
  bisections with 10000 arrivals per point; capacity requires at least 99%
  of offered requests completing within both frozen SLOs.
- **Arrival window**: freeze the half-open interval `[a0, a0 + N/rate)`,
  N = 10000 offered arrivals, so its duration is exactly `N/rate`. Uniform
  arrivals use `a0 + i/rate`. Scale the BurstGPT relative timestamps to first
  `a0` and last `a0 + (N-1)/rate`; a zero-span trace is a prerequisite failure.
  Drain time and generator dispatch delay remain separate observations.
- **Goodput**: successful, noncancelled requests from those N offered arrivals
  meeting both SLOs, divided by `N/rate`. Drain the cohort to classify it;
  do not extend the denominator through drain. Report generator backlog and
  actual-send coverage; a generator that fails to sustain the requested offered rate cannot establish capacity.
  Event-window output/s counts only tokens received inside the same interval,
  with successful-request tokens and cancelled prefixes separate. Cohort/
  drain-inclusive throughput has its own explicit name and denominator.
- **C1 effect**: background LoRA tokens contributing to completed optimizer
  updates per second, ModelOS/tuned-Linux ratio at equal offered inference
  work, same SLO and comparable goodput. Report steps/s and checked training
  correctness. Design section 2 proposes at least 10% more completed background
  LoRA tokens/s versus the strongest tuned-Linux same-backend control at equal
  inference work/SLO and comparable goodput; report uncertainty and total costs.
  No gain or a winning Linux control is a valid negative result.
- **Current primary performance goal** (design section 0): at least 1.3x
  SLO-constrained serving goodput versus the strongest supported baseline,
  or baseline/ModelOS training step time at least 1.3x, with timing attribution,
  P50/P99, tokens/J and uncertainty. Training step time includes queued work
  through validated optimizer-update completion at the same batch/accumulation
  contract. Report the same-backend OS effect separately from backend gains.
  Tokens/J counts useful tokens received/completed inside the energy window
  and divides by machine joules in that identical interval, with gateway
  energy treated consistently. Cohort tokens received after the window need
  a separate drain-inclusive energy interval; never mix the two boundaries.
- **Machine cost**: total host plus gateway CPU seconds, physical bytes/KV
  capacity (shared GB10 pages counted once), GPU utilization, joules and
  thermal/power state. Lower application CPU alone is not an OS benefit.
- **Trace intervals**: for `[a,b)`, include every intersecting CPU/API/GPU
  event (`start < b` and `end > a`), clip both ends, then compute unions per
  resource. Selecting events only by their start drops boundary work.
- **Uncertainty**: all five paired results, paired effect distribution and
  95% bootstrap CI (seed 0, 10000 resamples); no single functional-run speedup.
- **C2 timing**: K1 uses host time immediately before initiating kexec through
  receipt/validation of the first resumed token. Record image load,
  quiescence, shutdown, reconstruction and reconnect within that total, and
  compare identical boundaries against cold/reload controls. Data retention
  and live GPU-context retention are separately checked.
- **C3 overhead**: `100 * (1 - goodput_checks_on / goodput_checks_off)` on
  paired identical trusted workloads, with TTFT/ITL and CPU/memory costs.

The following optional future `isolation` protocol is deferred by quote 41;
it does not block current CPU or performance acceptance. It requires rejected/confined KV under/overflow and cross-request
access, cancel/free/reuse races with stale generations, delayed completion/
DMA, epoch changes and failed admission/prefill. Victim byte hashes, canaries
and token reference must stay intact; every live reference, quarantine and
arena must be accounted after drain. Preserve injection descriptors/seeds,
verifier decisions and DMA/completion traces. Ordinary correct generation
is not this test. No current performance or isolation acceptance is claimed.

The performance audit's A07/A08/A09 handoff preserves these definitions:
actual-submission TTFT versus scheduled-arrival latency, the explicit half-open
arrival window versus response drain, and clipped intersecting trace intervals.
The performance lane owns correction/recalculation of its measured outputs;
the test lane changes no benchmark implementation or historical result.

## Updated engine and requested scenes (quotes 49-53), NOT RUN

The governing source now selects **Qwen DPS sm_120a** as the reference engine.
Freeze upstream/fork/patch identity; qualify each optimization numerically
before counting speed, then hold the same engine binaries/math/resource
contract across Linux and ModelOS. Stock 320-token qualification and the
511 token/s B1 observation do not qualify native execution or an OS win.

The protocol adds seven proposed rows: 512-input/1-output on each of the four
original platform/model rows; NVFP4 128/128 for requested Qwen3.8 27B and
Qwen3-0.6B on 5090; and low-precision requested Qwen3.8-Flash-Next 512/1 within
32 GB host RAM plus 32 GB GPU. Exact requested-model identities, quantizers,
references and capacities remain unresolved. Cross the same seven systems,
two arrivals, two backgrounds, four loads and five repetitions: **3920 primary
logical cells**. The corresponding three-system/four-mechanism launch matrix
has **6720 cells**. All remain not_run; no overlapping cells count twice.

Disk holds rare weights such as N-gram embeddings or cold vocabulary; experts
stay in RAM/VRAM. Freeze placement, disk/cache state, moved bytes, staging and
prefetch; demonstrate fit including every buffer in both 32 GB budgets, or
mark unsupported. Supported 2-3 bit alternatives require a frozen manifest,
not an assumed capacity. Quantized modes need an independent declared-precision
reference, frozen numerical/quality tolerances and paired identical math;
FP32 token identity is not presumed for a changed precision.

Report prompt tokens/s with full admission-to-first-token time, TTFT and
separately bracketed GPU prefill timing; account for copies and TCP. One-output
profiles have no ITL sample: null/not_applicable, not zero; their goodput gate
uses TTFT plus success. The CPU fixture's 256-token context does not run 512/1.
The machine-readable `operator_49_53_extension` lists every row and blocker.
C1 remains unproved; C2 remains bounded owner evidence, C3 deferred.

## Result format and failure handling

`docs/test-results/<LA-date>-<suite>.json` is the latest dated result;
`<date>-<suite>.md` is its short summary. Each timestamped run directory
retains immutable per-run JSON, command/build/client/serial logs, fresh
reference, numerics, hashes, counters and summary. Large logs use `.log.gz`.
`run.json` records the exact project/source pins, Workspace identity,
resource limits and elapsed results; each executed suite is pass/fail, never
inferred from old reports. GPU suites additionally support pending (exit 2);
performance/isolation stubs record not_run with pass=null and exit 2. Every
CPU all run refreshes the dated summary and owner-handoff report automatically.

The CPU runner reserves 4 MiB for result collection and releases it before
copying evidence. Collection errors fail the run; truncated JSON bytes retain
the `.partial` suffix and a structured infrastructure failure replaces the
unreadable suite receipt. Shared-PVC exhaustion is not a product-regression
verdict. The reserved file is removed at completion; it is not a committed
artifact or a capacity guarantee against concurrent writers.

If compilation or a product assertion fails, preserve the full log and
literal failure, name the owning lane and leave its code alone. If a wrapper
misreads a marker/path or handles its own lifecycle incorrectly, fix the
harness and rerun the affected suite, retaining the failed attempt. Missing
tools, access or pinned inputs are prerequisite failures, not product
acceptance. Do not silently skip failures. Review actual JSON and raw logs
before declaring a milestone accepted.

The trim pin advanced after the earlier 082450Z 23-patch PASS. This later
26-patch full rerun now independently qualifies the new 93cac564 recorded recipe.
Complete ordered patch hashes/tree match the notification record; thermal-stage
ELF hash comparisons remain provenance only. The historical 23-patch run is
retained separately, and serving's independent d6deb569 pin is not silently advanced.

The latest read-only audit adds A22 for the copied production-kernel fixture's
whole-tree source label and clean-build prerequisites/config. Kernels owns that
failure; it does not reopen the separately tested default CPU/static recipe.
Coordinator commit cde4638 corrects A10's protected design numerical/baseline wording; its old finding remains historical.
The paged-KV wrong-map negative and unavailable historical raw tapes remain
explicit open owner boundaries, not new wrapper/CPU failures.

The preceding attempt `2026-11-02-090904Z-3621739` passed unit/kernel but exhausted the shared PVC during serving compilation/result writing. This is test/infrastructure failure, not a new serving static verdict. The fresh 092049Z all-run passes and verifies the source-retention harness fix; the failed attempt keeps its original verdict.

The corrected performance acceptance is at least 1.3x the strongest eligible
same-hardware baseline, with engine, TCP boundary, batch, precision and token
gate stated. 664.56 tok/s (1.3x 511.2) was a coordinator brief stop condition,
not the operator target; 740.88 tok/s is not acceptance. C1 remains unproved.
The [artifact continuity report](../../results/archive/docs/test-results/2026-11-02-artifact-continuity.json)
records original raw paths removed by the coordinator on 2026-11-02. Their
committed summaries and hashes remain historical evidence; this lane has not
regenerated those GPU bytes. The latest CPU run uses separately retained originals.
The [storage review](../../results/archive/docs/test-results/2026-11-02-storage-review.json) retains all
48 cited trees and one small probe of unknown origin; no post-resume deletion.
