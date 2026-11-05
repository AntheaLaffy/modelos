# 32-GiB capacity audit (historical diagnostic)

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
removable driver overhead. The RM/firmware breakdown below is now measured; the CUDA increment is not
separable into program/context/page-table bytes with this counter.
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


## VRAM reservation split

Read-only `NV2080_CTRL_CMD_FB_STATS_GET` on the same RTX5090 and RM615.78.08,
pre-model allocation; no inference. Values are MiB. Core/lean have identical
NVML totals and free space; the detailed RM query was repeated on lean Linux
and the private native RM-only early-return build. These are pre-plan diagnostic
boots, not final frozen-launcher measurements.

| Reserved VRAM component, MiB | Core Linux | Lean stock Linux | ModelOS |
|---|---:|---:|---:|
| RM-reported physical total | 32607 | 32607 | 32607 |
| GSP carveout | — | 194.875 | 194.875 |
| CPU-RM heap (free within it) | — | 161.125 (102.953) | 161.125 (102.957) |
| GSP-RM heap (free within it) | — | 48.125 (31.203) | 48.125 (31.203) |
| CPU-RM / GSP-RM other reserved | — | 0.1875 / 0.375 | 0.1875 / 0.375 |
| Miscellaneous fixed region | — | 0.250 | 0.250 |
| Sum outside allocatable heap | 404.9375 | 404.9375 | 404.9375 |
| Additional CUDA/program/context allocation | 622.1875 | 622.1875 | 0 (CUDA not initialized) |

The sum exactly matches NVML's reservation. The PAGE_PTE internal owner has
1.8828125 MiB reserved in GSP-RM on both sides; it is **inside** the above heap,
not another additive charge or a measurement of all CUDA page tables. CUDA
mappings/registered programs are outside the internal-owner ledger. The matched
native-minus-Linux change in that ledger is only4KiB, tagged UNNAMED_TAG_132;
it cannot explain or classify the622.19MiB user allocation.

Deleting user mode/libcuda recovered none of the404.94MiB under this RM stack.
GSP firmware remains required. Its carveout is not all immutable silicon cost:
`gsp_fw_heap.h` budgets a96MiB client heap for2048 channels, and
`kgspGetFwHeapSize_IMPL` supports a bounded firmware-heap registry override.
Those are source-level tuning candidates, available to Linux as well; no
registry/driver change or reclaim experiment was made. The two RM heaps include
134.16MiB internally free but still reserved; calling that model-allocatable
would be wrong. A native replay also needs channels, page tables and programs,
so the no-CUDA622.19MiB difference is an upper bound at this boundary, not a
proven serving-capacity gain. The161MiB difference from the nominal32GiB SKU
lies outside RM's reported physical total and is not attributed here.
