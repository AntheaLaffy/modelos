# 32-GiB capacity audit (in progress)

Boundary: 32768 MiB QEMU guests, RTX 5090, before the first model allocation;
no generated tokens, no throughput run. Linux is 6.12.113 with packaged Strata
0.1.45.3 / libcuda 615.78.08. Core retains its original initramfs and Python
frontend imports. Lean uses the same kernel/modules/C++ engine, externally
loaded modules, switch_root to reclaim initramfs, and no guest frontend.
ModelOS is the existing Strata build with a measurement-only early return after
RM initialization, before replay/model allocation; it retains the RM client.
Production source/build is untouched. This measures the allocation boundary,
not a loaded UD model or a complete native Strata service.

| Item | Core Linux | Lean stock Linux | ModelOS |
|---|---:|---:|---:|
| RAM available to allocations, GiB | 29.4566 | 29.9091 | 30.9934 |
| RAM gained over lean, GiB | — | 0 | 1.0843 |
| VRAM free before model allocation, MiB | 31579.88 | 31579.88 | 32202.06 |
| VRAM free before CUDA initialization, MiB | 32202.06 | 32202.06 | 32202.06 (no CUDA) |
| RM/firmware reserve outside the allocatable heap, MiB | 404.94 | 404.94 | 404.94 |
| Guest user processes / threads at allocation boundary | 4 / 8 | 1 / 5 | 0 / 0 |

Linux snapshots follow CUDA runtime initialization and precede its first
256 MiB cudaMalloc; that allocation is not executed. CUDA's 622.19 MiB GPU
increment includes context and registered program resources, not just
removable driver overhead. Detailed GSP/RM/page-table classification is pending.
ModelOS uses `si_mem_available()`, the same estimator behind Linux MemAvailable.
Its current build supports four CPUs, versus 24 in the core/lean guests; this
is disclosed, not attributed to removing user mode. There are no swap or host
policy changes. Model payload/checkpoint residency is outside this boundary.

The lean boot already recovers 463.4 MiB without an OS change. The ModelOS-minus-
lean capacity difference is not evidence that UD-Q3_K_XL now fits: the old
1.71 GiB deficit was measured later, when sizing the expert complement after
other model resources, and that UD disk image has since been removed. Native
resident admission has not been demonstrated. Serving footprint/syscalls and
remaining component accounting are pending.
