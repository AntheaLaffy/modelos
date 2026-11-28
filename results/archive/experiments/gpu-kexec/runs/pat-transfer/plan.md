# C2 supporting experiment: remove inherited-cache-state confounding

Question (design section 12, C2): validated model data survive kernel handoff;
measure total pause and resumed correctness, comparing like boundaries.
Hypothesis: disabling MTRR/PAT in the receiver makes cold VRAM writes UC-minus,
whereas kexec inherits the producer's WC-capable PAT table. Enabling Linux's
normal MTRR/PAT setup removes that cold/warm copy disparity.

Role: supporting evidence, not a headline C1/C2 result. The old 85.32/30.43-s
samples cannot show a kexec performance advantage. The strongest runnable next
comparison repairs this known baseline defect before extending request-state
handoff; further cold timings without attribution would be redundant.
No published number answers this artifact-specific inherited-state question.
No mature backend or new service is introduced.

Prediction: original cold has no WC PAT slot/effective WC PTE and slow copying;
original K1 inherits a WC slot and copies quickly. Fixed cold and fixed K1
both establish WC and copy quickly. If attributes do not differ or fixed
cold remains slow, the hypothesis is contradicted or incomplete. A positive
result removes the apparent startup advantage and makes optimized cold the
control for future C2 recovery. A negative leaves the attribution open and
rules out claiming a kexec win. Neither outcome proves OS-level goodput gains.

Matrix: original MTRR=n/PAT=n versus fixed MTRR=y/PAT=y (sanitizer off), each
cold and K1, three independent guests per cell, ordered in three alternating
blocks. Same instrumented source, compiler, model/cubin, prompt, GPU resource
plan, copy loop and token oracle; only resolved cache configuration differs.
The first original-cold and fixed-cold pair is the real preflight and counts
as repetition1 if valid. Existing one-off samples are historical only.
No K2 rerun is needed for this hypothesis.

Primary metric: guest monotonic nanoseconds around the complete real weight
copy plus final write barrier, reported as seconds and GiB/s; all samples,
median and min/max. Secondary: target and host first-token times, payload
validation, PAT MSR, source/destination PTE cache bits, current WC encoding,
resolved config and image-size delta. Elapsed time/throughput are ordinary
system metrics, not a custom score. This is a component ablation and inherited
state control; no external system superiority comparison is claimed.

Correctness is fixed: the existing real Qwen first-token run must return59039
against committed CPU reference; full KHO/cold payload checks and kernel-only
CPL 0/mm=none remain mandatory. Producer reference must check smoke before K1.
Each run uses the existing run-gpu.py (420-s lifetime, 100-ms host polling),
16 GiB / 4 vCPU and flock /workspaces/gpu.lock for the full lifecycle. Release
between runs, inspect vendor, stop all GPU work on0xffff. No host changes.
Raw outputs: /workspaces/kexec/pat-transfer/. Bounded results and analysis:
this directory. Commands and build pins are recorded before final analysis.
Copy timing includes cond_resched and posted-write barrier; it is not a DMA
engine benchmark. Shared-host noise and different cold/K1 start boundaries
preclude broad startup speedup claims. Report all failures and do not infer
statistical population confidence from only three boots.

Review before execution: configuration-only repair is executable with the
existing own trees. PTE/PAT observations make the expected mechanism falsifiable;
fixed cold need not lose to K1. The strongest alternative (preserving request
KV across K1) becomes interpretable only after removing this avoidable slow
cold control. Self-review only: the lane brief forbids additional agents, so
no independent review is claimed. Global docs/evaluation.md and design remain
outside lane ownership; the owner report carries the result for coordinator.

Source-native definitions: Linux 6.18's
[ktime/CLOCK_MONOTONIC](https://github.com/torvalds/linux/blob/v6.18/Documentation/core-api/timekeeping.rst)
defines elapsed intervals; [PAT interfaces](https://github.com/torvalds/linux/blob/v6.18/Documentation/arch/x86/pat.rst)
distinguish ioremap_wc and uncached mappings. Both documents were read from
the exact local6.18.57 source before execution. The versioned implementation
of pat_bp_init reads the existing MSR and calls init_cache_modes even when
CONFIG_X86_PAT=n; this is the specific suspected inheritance mechanism.

Preflight deviation before the final matrix: original cold passed at50.525s
copy time with destination PAT type 7(UC-minus). Fixed cold rejected its
payload before copying (status0x25); the exact overwritten bytes were not
captured. A diagnostic fixed boot validated all bytes and copied in 66.185 ms
with PAT type 1(WC), establishing executability. Do not count these preflights
as repetitions. The setup had physical KASLR enabled while a generic QEMU
loader prefilled a fixed RAM range. The compressed-kernel mem_avoid parser
handles memmap, not this named reserve_mem allocation; collisions/placement
changes were therefore uncontrolled. This is an identified fixture risk,
not a proven attribution of the first failed boot. All final producer and
receiver command lines use the native nokaslr option to remove it. The
oracle is unchanged and all four cells are rerun in a separate matrix/
directory. The temporary payload-region printf is removed; both final images
use exactly the same published diagnostic source tree. The no-initramfs
receiver contract and normal K1 shutdown remain unchanged.
