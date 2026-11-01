# Removing residual file and user-VMA format support

This continuation starts after the kernel-only syscall/exec/user-MM removal,
TCP port and KHO receiver acceptance. It does not repeat the old link failures
as current failures. The four originally reported symbols remain absent:
`do_mmap`, `handle_mm_fault`, `start_thread`, `user_mode_thread`.

The new public Linux snapshot is `eb321a69567c2e157e9da13af4b0cf80de6221fe`.
NVIDIA is built at the unchanged `194190ef8111df5b95eee594b8750afa2646b03f`
pin. Neither a live branch advance nor a shared L1 execution result is treated
as acceptance of a different snapshot or of the standalone NVTEST entry.

## Actual consumers, rather than name matching

| Retained item before this pass | Incoming reference | Kernel-only decision |
| --- | --- | --- |
| `dentry_name` | `pointer()` case `%pd`; also `file_dentry_name` tailcall | No dentries/VFS; exclude body and dispatch |
| `file_dentry_name` | `pointer()` case `%pD` | No files/fds; exclude body and dispatch |
| `vmaflag_names`, 528 bytes | `flags_string()` case `%pGv` | No CPU user VMAs; exclude table and dispatch |
| `dump_vma` | DEBUG_VM-only user-VMA diagnostics | Exclude source body/export even if that debug option is requested; it was not emitted in the measured profiles |
| `pageflag_names`, `gfpflag_names`, `format_page_flags`, `format_flags` | Actual kernel allocation/page diagnostics | Retain; do not confuse physical/kernel memory with a user VMA |

[ELF call references](format/vfs-incoming-references.json),
[resolved instruction/data-array references](format/vma-array-references.json),
[retained physical-page/GFP controls](format/retained-page-gfp-flags.json).
The array reference resolver handles x86 sign-extended immediates; a final
executable need not retain source relocations.

A printable, NUL-terminated `.rodata` scan finds no `%pd`/`%pD` consumer in the
six images. This scan is supporting evidence, not proof against dynamically
constructed formats. Scanning arbitrary bytes had apparent matches in machine
code or embedded NVIDIA binary data; those are not evidence of a printf call.
The decisive domain evidence is that the image has no VFS file/dentry or CPU
user-VMA implementation, and the generic printf dispatch kept these helpers
and metadata alive. [Baseline scan and symbol sizes](format/baseline-format-scan.json).

Do not ban every name containing `user`, `file` or `vm`. Kernel FPU state,
thread affinity/scheduling, kernel virtual mappings, GPU virtual address spaces
and firmware/device identity can have actual consumers despite such names.
The source/classification maps in the main report remain applicable.

## Two source steps

1. [`0f92600c8`](https://github.com/yunwei37/linux/commit/0f92600c8f802ed10daf259566f1f6ac0c274137)
   excludes the two VFS pointer-format bodies and their selectors under the
   existing MODELOS_KERNEL_ONLY specialization. No new config or panic fence
   is introduced. Ordinary Linux retains the original code.
2. [`05ce6d169`](https://github.com/yunwei37/linux/commit/05ce6d169ec6cbbd124c3795912f008e6cdbe7dd)
   excludes the `%pGv` selector, VMA descriptor definition and user-VMA debug
   dump. Page/GFP formatting remains. The shared compatibility types and
   declarations are not claimed to be completely minimized.

The two measured local commits were unpublished before the routine rebase.
Concurrent changes touched only disabled L1 source/Kconfig; all six profiles
have L1 off. [Base mapping](format/source-base.json),
[publication mapping](format/publication.json), and
[equal stable patch IDs](format/source-patch-identity.json).
No published history was rewritten. The final metadata commit updates the
single canonical series to **13 core / 14 with incoming KHO**. Both exports
apply to the upstream v6.18.57 tag in isolated indexes.
[Patch hashes and resulting trees](format/series-application.json).

## Measurements and limits

[Full before/after summary](format/summary.json),
[VFS-stage measurements](format/vfs/measurements.json),
[VMA-stage measurements](format/vma/measurements.json).

For C, bloat-o-meter reports -454 bytes for VFS formatting (two removed
functions and a smaller dispatcher), then -808 sized-symbol bytes for VMA
formatting/data. C's full ELF changes 10989016 -> 10987176 bytes; sized symbols
8882 -> 8849. Active main-source positions change 180189 -> 180124, without
preprocessing errors. These are separate definitions: a symbol's bytes,
allocated section bytes, ELF metadata and compressed file size are not the
same measurement. The C/Rust bzImages stay 623616 bytes and the service stays
988160 bytes. No steady-state speed or goodput benefit is inferred.

The current CPU KHO increment is 4096 compressed bytes. The RM increment is
zero compressed bytes at this rounding point, but still +2280 full-ELF bytes
and +45 sized symbols. The old +4096 RM observation was for an older image and
is retained as historical evidence. No KHO mechanism is declared free, and no
restore feature is dropped to obtain this number. Migration/rmap/LRU/CMA and
the userspace loader remain absent.

The public pin's C rebuild has the same config, sections, sizes and symbol
counts, and passes a fresh KVM boot. Its build banner changes from version #14
at 22:31:16 to #15 at 22:48:22 UTC; its independent ELF hash is recorded.
Byte identity is not claimed. [Public-pin measurement](format/public-cpu.json),
[public-pin boot](format/public-cpu-boot.log).

Full preprocessing logs and before ELFs are retained outside Git at
`/workspaces/logs/trim-format/` and `/workspaces/logs/trim-vma-format/`; generated
mail patches and Linux sources are also outside ModelOS. Bloat measurements use
`python3 "$LINUX/scripts/bloat-o-meter" BEFORE_ELF AFTER_ELF`; selected-input
accounting uses `python3 kernel/measure.py PROFILE --preprocess`. The checked-in
measurement aggregates retain the changed-main-source rows and errors rather
than duplicating every unchanged compilation-unit row.

## Validation after each step

Each step independently rebuilds C, system-Rust 1.85.1, built-in RM, CPU KHO,
RM KHO and the real CPU TCP service. Builds use at most four jobs. Every cold
profile boots with four vCPUs/1 GiB, stop/return 37, four 20-second busy reports
at CPL 0/mm=none and QMP exit. The service uses four vCPUs/4 GiB, the existing
Qwen3-0.6B weights/reference and only a Pod-loopback forward. The canonical
client checks 320 tokens, concurrent requests plus cancellation, 100 further
requests, zero-budget rejection and final 115/115 admission/release with zero
live arenas. Both runs pass and exit cleanly. These are temporary evaluations,
not deployed services or controlled performance comparisons.

Both post-removal warm handovers also pass: exact 2 MiB, physical 0x13ba00000,
FNV32 6f9c9dc5, kho_boot 0 -> 1, four busy workers and QEMU exit zero. The real
RM and RM+KHO configurations still build; NVTEST parses its cubin and reports
SKIP because these guests have no GPU. This is not its hardware PASS.

[VFS-stage entry audits and consoles](format/vfs/),
[VMA-stage entry audits and consoles](format/vma/).
Ordinary Linux control objects retain
[both file formatters](format/normal-file-formatter-control.txt) and the
[VMA descriptor](format/normal-vma-control.txt); the Linux-first producer still
runs the warm test. No GPU, VFIO Workspace, host or cluster operation is used.

The only outstanding hardware item from the brief is still the separate
`modelos.nv_test=1` store-test entry. The serve lane owns that execution. Use
the main report's exact bounded runner/pins and require the 1025-launch PASS
line, four workers, image/firmware hashes and teardown. L1/GPU TCP token
correctness is evidence for the shared bridge, not a substitute for that entry.
