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
