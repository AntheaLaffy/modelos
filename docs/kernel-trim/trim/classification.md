# Retained-code classification after operator quote 26

Linux base: v6.18.57, `2ff600d29ee478d0a8d46ef8a58afb5e038fe692`.
NVIDIA base: 615.78.08, `1a82fbfda8f321b056eb3568850f9316c5e465c5`.
The original K5 relocation inventory is the before state; the numbered Linux
patches and the NVIDIA patch describe the source exclusions and replacements.
Category **b is modifiable**, not a constraint to reuse an unchanged driver.
There is no libcuda path and no tripwire.

- **a — delete:** CPU user execution/ABI, user process memory, user file and
  driver interfaces, and their otherwise unneeded initialization roots.
- **b — keep only with a kernel consumer:** worker/driver execution, explicit
  memory ownership and RM operations. Replace the driver OS boundary where
  its old consumer was a user program.
- **c — hardware mechanism:** CPU/IRQ/time/SMP initialization, page tables,
  cache/TLB maintenance, PCI/DMA and the console transport actually used.

## Every original K5 inventory group

| Group | Split and current reason |
| --- | --- |
| arch/x86 | **a removed:** syscall dispatch/table/entry, SYSRET, user IRET trampoline and NMI/IST user-stack branches, vDSO mapping, ptrace/regsets, user faults and mmap policy. **b/c retained:** kernel context switching, FPU context, instruction decode and safe kernel fault fixup, long-mode page tables, GS/per-CPU state, IDT/APIC, SMP trampoline, CPU identification, alternatives, clock sources and TLB invalidation. |
| init | **a removed:** rootfs/initramfs, console file descriptors, exec and user-mode PID 1. **b/c retained:** kernel bootstrap and initcalls followed by C/Rust ModelOS entry; PID 1 is an internal kernel thread, not a user init program. |
| kernel | **a removed:** native syscall bodies, process wait/pidfd, user signal delivery and ptrace notifications, user-mm/file/namespace cloning and exit work. **b retained:** kernel task allocation/IDs, kernel-thread lifecycle, scheduler, workqueues, RCU, locks, task stacks, static credential/namespace containers and boot parameters. Kernel diagnostic output uses printk rather than seq_file. **c retained:** IRQs, time and CPU bring-up. Internal task_struct/signal_struct layout is not claimed erased. |
| mm | **a removed from Kbuild:** mmap/VMA/COW/rmap/GUP, swap, file/page-cache, writeback and reclaim implementation. **b retained:** physical page/slab/per-CPU allocation and kernel vmalloc/vmap/ioremap for driver buffers. The allocator no longer reclaims user/file pages. **c retained:** direct-map/physical-page metadata and kernel page-table population. `mm/modelos.c` extracts these shared mechanisms without user VMA handling. |
| fs | **a removed:** the entire fs built-in archive is empty in the kernel-only profile, including exec, mounts, file descriptors, char devices, procfs, pidfs and NLS registration. Unicode conversion and a byte-buffer helper used outside VFS are extracted as ordinary kernel utilities. |
| drivers | **a removed:** TTY/file operations, /dev/mem/misc, unused MEI/VGA user interfaces, filesystem firmware fallback. **b/c retained:** device core, ACPI, PCI, virtio, IRQ/DMA and boot serial transport. The modified NVIDIA layer has no char-device registration, ioctl/open/poll/mmap table or procfs caps implementation; unsupported user-buffer/FD operations return an error without Linux user-memory code. |
| security | **a removed:** VFS/capability/user policy units. **b retained elsewhere:** trusted kernel task credential references used by Linux task allocation and driver identity/locking. There is no per-user permission boundary in the image. |
| lib and lib.a | Follow the caller, not the archive name. **a removed:** user iterators, executable build-ID file reading, user mapping/path helpers. **b/c retained:** strings, bitmaps, integer operations, lists, logging, encoding and instruction/probe helpers needed by kernel workers, hardware setup or the driver. |

A kernel `vmap_area` is not a user `vm_area_struct`. `memmap`/`vmemmap` describes
physical struct-page metadata, not a user mmap. These cannot be deleted merely
by a name match. Conversely, the old `mm_alloc()` had a real hardware caller:
`arch/x86/mm/init.c:poking_init` allocates the temporary page-table root used by
kernel text patching. It is replaced with `modelos_kernel_mm_alloc()`, which
initializes only the kernel page-table context. This root never belongs to a
task and has no VMA tree, user faults, COW, executable file or rmap. Service
workers retain `task->mm == NULL` and use `init_mm` as their active mapping.

## Symbol-reference evidence and action

[before-reference-edges.tsv](before-reference-edges.tsv) contains 519 selected
relocation edges from the original K5 image. The resulting cuts are:

| Before chain | Source action / retained consumer |
| --- | --- |
| entry_SYSCALL_64 → do_syscall_64 → x64_sys_call → __x64_sys_* | Omit dispatch/table, delete the assembly entry and source-exclude syscall bodies. No replacement syscall stub. EFER.SCE is clear and LSTAR/CSTAR/STAR targets are zero; user GDT descriptors are omitted. |
| ret_from_fork → syscall_exit_to_user_mode | Kernel-thread function returns to do_exit. Delete the user return and user frame-creation branch. |
| irqentry_exit_to_user_mode → signal/ptrace/resume work | Source-exclude the whole user enter/exit work; retain kernel IRQ/NMI return through IRET. |
| handle_page_fault → do_user_addr_fault → handle_mm_fault | No user-fault dispatch; low-address kernel faults follow the normal kernel-fault path. No user MM implementation in the final link. |
| copy_process → copy_mm/dup_mmap; exit_mm → mmput/exit_mmap | Keep kernel task creation/exit, replace mm/files/fs/namespace cloning with the kernel-only case, remove user teardown and process-parent notification/wait. |
| start_kernel → vfs_caches_init/proc_root_init/nsfs_init/pidfs_init | Remove those roots and their caches. Omit mount and noinitramfs objects. |
| poking_init → mm_alloc → user-mm initialization | Replace with a small kernel page-table allocator, preserve get_locked_pte and kernel PTE/PMD/PUD allocation. |
| page allocation slow path → vmscan/page-cache/OOM | Remove the user/file reclaim policy; physical allocation and explicit freeing remain. Allocation policy changes are described in the main report. |
| nv_get_firmware → request_firmware | Preserve built-in firmware lookup/API. Delete filesystem/user-helper fallback. Matching GSP blobs are still a hardware-test input. |
| nv-caps → procfs/cdev; nvidia_fops → ioctl/mmap/open | Delete those implementations; keep only unsupported compatibility callbacks needed by RM's compiled OS-boundary ABI. |
| NVIDIA nvidia-uvm user VA/fault service | Not built. Direct submission uses a kernel RM client and RM-owned GPU page tables, with no Linux user VMA or page-pinning service. |
| raw RM bridge → RM_API.Alloc/Control/MapToCpu/Map/Free | New trusted-kernel transport, wrapped in NV_ENTER_RM_RUNTIME/NV_EXIT_RM_RUNTIME. No ioctl or fd. |

[driver-core-source-calls.tsv](driver-core-source-calls.tsv) gives literal
source locations for the remaining OS-boundary calls. They include
`nv-kthread-q.c → kthread_create/kthread_stop`, work submission and wait queues,
`nv-vm.c/nv.c → page allocation/vmap/kernel mapping`, `nv-dma.c → dma_map_*`,
`nv-pci.c → PCI/IRQ registration`, and `nv.c → request_firmware`. Some source
sites are conditional; the final built-in link and symbol inventory, rather
than this text scan alone, establish the compiled configuration.

RM clients, GPU address spaces, channels and USERD/USERMODE hardware objects
are GPU resources owned by the kernel. Those NVIDIA class names do not imply
a CPU ring-3 program, a Linux process mm or a /dev interface. The Linux UVM
module and its CPU-user page-fault/migration API are separate and have no
consumer in the direct-RM path.

## Residual-source audit after removal 4

Patch 0006 deletes user-copy objects and string/FIFO/bitmap wrappers, user
thread/register-frame builders, user TID writes, siginfo/syslog/time copying,
nanosleep restart and process-group signal helpers. Final C/Rust/NVIDIA ELF
family checks include these paths and are empty. Static entry audits find
zero user default GDT descriptors and zero SYSCALL/SYSENTER/SYSRET/SYSEXIT
instructions. Kernel IRET remains a hardware IRQ/NMI mechanism. IA32, x32,
FRED, Xen, LDT and vsyscall emulation are disabled in the tested profiles.

An actual mixed lifetime dependency was `kthread_stop -> kthread.exited`,
with `task.vfork_done` storing that completion. Upstream completed it inside
`mm_release`. The kernel-only exit path now completes it under task_lock
without any user MM, TID, futex or vfork program. A returning/stopped kernel
thread produced result 37 in all three corrected VM runs. The field's legacy
name does not make this consumer a user-process operation.

## Identity and queue removal (patch 0007)

`copy_process -> copy_creds -> prepare_creds` formerly allocated credentials
and per-user quotas for each kernel thread. It now shares only init_cred;
exit drops those references without a dynamic-credential destructor.
`uid_cache_init`, `user_namespace_sysctl_init`, user signal queues/quotas and
`init_user_buckets` are absent. PGID/SID links are not initialized, attached or
detached. Internal PID/TGID identifiers still name kernel tasks for scheduler,
thread lifetime and driver diagnostics; no process-group/session API remains.

`start_kernel -> signals_init` and generic POSIX signal delivery are removed.
Kernel pending-state cleanup has no queue allocator, and TIF_NOTIFY_SIGNAL /
ordinary wakeups remain for kernel task_work and kthread_stop. CPU exceptions
retain fixup/die and lose their user signal tail. The user opt-in L1D/Spectre
mm-return callbacks have no caller; kernel hardware/TLB mechanisms remain.

`_request_firmware -> prepare_kernel_cred` was a filesystem fallback consumer,
not a GPU hardware requirement. It is removed, leaving built-in firmware
lookup and an ENOENT miss. Usermode-helper objects and shutdown helper commands
are omitted; kernel power/restart APIs call their kernel implementation.
Fixed root identity/namespace structures remain where generic kernel API/data
layouts refer to them; no dynamic identity or user namespace service remains.

## Final bus and hardware boundary

CPU C/Rust profiles disable PCI and Virtio because no device consumes them;
ACPI/APIC still discovers and brings up all four CPUs. The NVIDIA profile
keeps PCI/MSI/DMA and removes Virtio. The literal selected-source call list
contains 275 noncomment call sites (some sites are conditional), and the final interface/core import list
contains 209 input undefined targets, 170 of which survive in the final ELF.
Input references alone are not proof that every call remains live after GC.

The kernel consumer now explicitly calls `nvidia_dev_get -> nv_open_device ->
rm_init_adapter` before creating RM objects and balances it with
nvidia_dev_put. GPU IDs are mapped to device/subdevice instances using the
typed root control. This supplies the initialization/reference side effect
formerly provided by a file open, without restoring the file interface.

The still-linked RM object/class/HAL dispatch machinery may initialize other
RM classes dynamically on real hardware. No no-GPU VM trace can establish a
safe per-GPU class/HAL whitelist. Specialize that set after the dedicated
initialization/submission test; do not treat compile/link as that evidence.
