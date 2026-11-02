# Matched Linux kernel-handoff comparison

Selected claim, design section 12 C2: validated instance/request/job data
survive controlled reinitialization and planned kernel handoff; measure total
pause and resumed correctness. Largest credible story here: determine whether
the specialized receiver lowers planned-kernel-upgrade pause after equal
state retention. This is supporting C2 evidence, not C1 serving goodput.

The previous restore/replay comparison proved actual GPU KV continuity but
used a serial prefix ablation. It cannot answer the strongest objection:
Linux can preserve the same data and reconstruct execution too. No published
result supplies this artifact's matched GPU/KHO comparison. Further serial
replay repetitions are redundant. Optimized-backend integration is valuable,
but its compiler/layout recipe is still live in the L1 lane. The strongest
immediately runnable missing comparison is Linux-to-Linux versus
Linux-to-ModelOS, both replacing the kernel, not restarting a user process.
CPU-offload serving policy belongs to the perf lane; this does not duplicate it.

Hypothesis: the kernel-only direct-RM receiver reduces complete pause relative
to a minimal Linux/libcuda receiver when both retain GPU-created request data,
normally shut down NVIDIA and reboot GSP after kexec. Matching/faster Linux
bounds the OS contribution and changes the performance interpretation. Either
result leaves state continuity intact, rather than falsifying the whole thesis.

Reuse the exact measured one-CTA Qwen cubin, weights, request ABI and frozen
ModelOS image from request-state. A Linux adapter exposes named KHO RAM
read-only and resumes the cubin through CUDA; no numerical algorithm changes.
Both full Linux sides use 6.18.57 and source-built NVIDIA 615.78.08. No libcuda
or user program enters ModelOS. Linux reads retained model/code/state from
named RAM, not model files; validates full model/cubin/header/state identity;
creates a fresh context, zeroes a new arena and checks eight new tokens.
CUDA may reuse a VA; zeroing/new context distinguish this from retained VRAM.
Both paths close the old context and use normal NVIDIA shutdown.

Matrix: Linux/ModelOS targets, emitted 8/32, three alternating independent
guests per cell (12). Reuse no old timing rows: shared-host conditions and
producer initramfs changed. The successful real preflight counts as block 1
only if source/oracle remain unchanged. A negative control corrupts one state
byte and must reject before receiver CUDA context/inference. All positives
must match eight continuation tokens, full state identity and clean release.

Primary: host-monotonic QUIESCE_BEGIN to first correct successor token,
including drain/snapshot, context release, publication, shutdown, kexec, new
kernel/driver/GSP/context, validation/copies and one new step. Console polling
is 100 ms; report all samples, median/min/max and ratio. Secondary: pre-kexec
to token, receiver-relative token and CUDA-stage durations. Immutable image,
model and kexec load precede the old request. No gateway delivery, P99 or
production claim. Evaluate the existing 5 s target without changing it.

Linux is the main compatible checkpoint alternative: same kernel version,
retained inputs, normal teardown, cubin/precision, continuation and kernel
replacement scope. Stock config boots directly to minimal BusyBox initramfs,
without distro services. It is not a fully tuned best Linux or optimized
Qwen; any win remains scoped until optimized backend/boot tuning are compared.

Run: bash serve/gpu-kexec/linux-handoff.sh build; then run. Raw files under
/workspaces/kexec/linux-handoff. Reuse the frozen model disk; add only a small
receiver-initramfs/kernel disk. Guests 16 GiB/4 vCPU; every GPU guest holds
flock /workspaces/gpu.lock. Release between runs, stop on 0xffff, no host or
cluster changes. Builds at most four jobs; preserve failures.

Plan self-review: both replace the kernel and reconstruct driver/GSP, so Linux
can win. Main risks: full-kernel KHO access and CUDA visibility of restored
state. Real preflight exercises both. No independent review is claimed: the
brief forbids agents. No design/evaluation ownership changes.


Scheduling deviation, 2026-11-01: after the first four successful guests,
an integrated perf-lane experiment held the GPU for over ten minutes and
several independent guests queued ahead. The original fifth guest remains
queued unchanged. The lane's loop alone was stopped, and the remaining seven
planned guests were individually queued in their intended order, one second
apart. Each has its own flock and releases it on exit. No existing experiment
is bypassed/interrupted and no simultaneous GPU guests are introduced.
Actual guest start order is retained in raw timestamps. Code, inputs, oracle,
timing and sample count are unchanged. Reproduction now queues all planned
guests upfront. This is a resource-scheduling change, not a revised hypothesis.
L1 published optimized-backend commit907c062 during the matrix; the admitted
comparison keeps the frozen backend instead of changing arithmetic mid-run.

Baseline-strength revision1, after completing the12 positive comparisons:
the first full-Linux boot spends0.791s unpacking its162MiB compressed initrd.
That is a large avoidable packaging contribution to an apparent1.3x pause
ratio. Add the standard alternative of a tiny BusyBox bootstrap mounting a
read-only ext4 root, with the exact same receiver/driver/libraries/firmware.
This is the stronger Linux comparison at emitted8, three fresh guests;
the original RAM-root profile becomes a packaging control. Do not infer the
optimized-baseline result at emitted32, which is not rerun in this addition.
All15 positive rows remain visible. The original one-bit negative control
tests the unchanged client validator on RAM-root; do not relabel its profile.
The first disk-root guest is real preflight; queue repetitions2/3 only after
it passes without a changed oracle. Metric, model/cubin, KHO record and
correct continuation remain fixed. Both Linux profiles use the same original
producer initramfs; only the successor bootstrap/root packaging changes.

Resource check: existing staged root371MiB,3.8GiB free. Reuse that root and
write one sparse1GiB disk (about450MiB actual), no model copy or kernel build.
The expected answer may weaken the apparent1.3x receiver ratio; that changes
the performance interpretation and is the reason to run this stronger control.


Instrumentation clarification: the early shell SWITCH echo appears in the
no-GPU bootstrap but is absent in the real GPU preflight; cause is unknown.
Kernel logs confirm the tiny initrd byte extent and the expected ext4 UUID
mounted read-only on vdb. Use those native boot observations for profile
engagement instead of the unreliable shell echo. Model/token/state/release
checks and the timing boundary are unchanged; no GPU row is excluded.
The block-root image also reports an inherited mkdir attempt for unused
/handoff on a read-only root. The receiver never uses that mountpoint.
Setup-only: a case/in whitespace syntax error was fixed before any disk-root
GPU guest launched. The no-GPU CPU bootstrap reached switch_root and expected
NVIDIA ENODEV; it is not a scientific timing sample.
