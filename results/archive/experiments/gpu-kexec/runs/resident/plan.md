# Admission: resident GPU work across kexec

Question (C2 mechanism, not C1 performance): can an already running Qwen
persistent kernel produce correct continuation tokens after Linux is replaced by
ModelOS, without constructing a new RM or relaunching the cubin? The earlier K2
fresh-RM test stopped at the live WPR2 guard; it did not answer this question.

Intervention: receiver keeps every non-KHO-scratch RAM region out of the buddy
allocator, consumes a checksummed named descriptor, verifies 4096 old ordinary
kernel allocations (16 MiB, deliberately not registered with kho_preserve_pages),
checks the parked host queue and its sequence, enables guest PCI bus mastering,
then sends eight commands with higher sequence numbers. The old CUDA process
holds its context and allocations; NVIDIA's existing keep-shutdown instrumentation
skips its teardown. Guest MSI/MSI-X delivery is masked before transfer. No emulated
IOMMU is configured. All old RAM/context resources remain quarantined until QEMU
exits; this is not complete RM adoption or a reclaimable service.

Preflight: CPU-only positive plus a single-bit-corruption rejection. GPU cells:
three independent keep-shutdown guests if the first works, one normal-shutdown
control with identical retained RAM. Preserve failures and stop on host vendor
0xffff. Each GPU guest automatically execs flock /workspaces/gpu.lock. Boundaries:
16 GiB and four CPUs, no host driver/reset/rebind operations, no concurrent own
GPU guests. Host marker polling is 100 ms; report pause to first correct new token,
not source setup or a steady-state performance improvement. A timeout locates a
failure after RAM validation / PCI enable rather than claiming adoption.

Numerical control: the previously tested immutable one-CTA FP32 functional cubin,
Qwen3-0.6B case 0, 26 input tokens and eight emitted outputs before handoff; compare
the next eight IDs against the existing HF FP32 reference. This isolates hardware
continuity without introducing new math. It is not the optimized serving backend;
the mature DPS native adapter is another lane's currently uncommitted work.

Self-review only: no subagent or other agent CLI is authorized for this lane.

## Adaptive localization after the first negative

The first keep-shutdown guest retained all sampled RAM but timed out at command
34/ack33. A second guest restores PCI bus mastering in a source syscore shutdown
callback, *after* device_shutdown and *before* machine_shutdown. It repeats the
last step at the same KV position and a fresh sequence; this also times out before
the kernel jump. That is not evidence against receiver math. Next intervention:
an explicitly selected PCI source-kernel option and command-line flag skip only
generic NVIDIA display pci_clear_master during kexec. NVIDIA keep-shutdown and
the pre-jump idempotent probe remain identical. This separates a transient DMA
disable from later machine-shutdown/receiver-boot effects. Preserve all cells;
only run positive repetition / normal-shutdown controls if continuity works.

The final source also probes the same idempotent step *after IRQ masking but before
kexec*, to avoid confusing the mask with a shutdown failure. This changes no KV
position or emitted token. Each successful probe advances only the command serial.
Audit found that kho_scratch=1G / 512M is malformed in 6.18.57: it requires
lowmem,global,pernode sizes. Initial runs used the kernel's measured default scratch,
not the requested amount. Final commands use 512M,512M,0 (GPU) or 512M,0,0 (CPU).
Report actual quarantine/scratch bytes from logs and retain earlier raw commands.
