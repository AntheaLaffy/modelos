# Retained-code classification for the continuation

Base: Linux v6.18.57, `2ff600d29ee478d0a8d46ef8a58afb5e038fe692`, with the
first two ModelOS patches. Evidence comes from the measured K5 C image's
relocations and the final NVIDIA compute-module imports. This is a consumer
classification, not permission to delete a whole mixed translation unit.

- **a**: no model payload/hardware consumer; an accidental Linux boot, syscall
  or user-return root must be cut, then dead code eliminated.
- **b**: kernel thread/memory/driver machinery or an actual NVIDIA interface
  reference. Preserve the API while the GPU path remains undecided. The CPU
  image may omit an unreferenced implementation; the driver compatibility
  image must still compile/link the modules.
- **c**: hardware execution, CPU bring-up and interrupt/timekeeping mechanism.

## Every K5 inventory group

| K5 group | Classes and precise split |
| --- | --- |
| arch/x86 | **a:** syscall/SYSRET paths, user-return work, user page-fault dispatch, ptrace/user-regset and vDSO mapping. **b:** context switch, kernel vmalloc/ioremap/cache/DMA helpers used by drivers. **c:** long-mode/page-table setup, fault entry for kernel addresses, IDT/APIC, timers, SMP trampoline, CPU initialization and alternatives. |
| drivers | **a:** terminal file/ioctl/session interface and userspace device helpers, absent a service consumer. **b:** driver core, PCI/DMA/virtio and firmware API; firmware filesystem fallback has no consumer once the kernel-only profile is builtin-only. **c:** console transport and hardware discovery used for this VM's CPU/IRQ setup. |
| fs | **a:** exec/binfmt, mounts/namespaces, pidfds, ordinary file/syscall/path/page-cache interfaces with no remaining caller. **b:** file/proc capability operations actually imported by NVIDIA must be separated from unused POSIX entry points; the small nv-caps proc dependency will be patched out. |
| init | **a:** user-mode PID 1 creation, user filesystem/console-FD preparation, init execution and usermode-helper enabling. **b/c:** kthread/workqueue/RCU initialization and the ModelOS entry; hardware initcalls remain roots. |
| kernel | **a:** syscall wrappers, Unix sessions/groups, user signal delivery, ptrace/user-return work, user process exit notifications. **b:** task allocation/IDs, scheduler, kernel clone/exit, kthreads, workqueues, RCU, locks and credentials/parameter helpers actually used by drivers. **c:** IRQ, time and CPU hotplug/bring-up infrastructure. |
| mm | **a:** syscall-side mmap/brk, user faults, user VMA duplication/COW/rmap and swap-file interfaces without a remaining consumer. **b:** page/slab/per-CPU allocators, vmalloc/vmap, kernel mapping/pinning and required allocator reclaim. Some VMA/GUP APIs remain NVIDIA references; do not equate deleting user syscall wrappers with deleting those driver interfaces. **c:** initial/direct page tables and TLB synchronization. |
| lib and the two lib.a archives | Class follows actual caller: **a** for dead user/POSIX-only helpers; **b/c** for arithmetic, strings, bitmaps, lists, encoding, instruction decode and synchronization support used by retained code. Library archive membership alone does not prove final-image reachability. |
| security | **a:** checks reachable only through removed user interfaces. **b:** the small credentials/capability helpers referenced by kernel task/driver code. |

`mm/swap.c` also implements generic LRU/page-reference machinery, and
`kernel/fork.c` implements kthread creation. Their filenames do not establish
that the whole files are user-only. Likewise a kernel `vmap_area` is not a
user `vm_area_struct`. Retained sub-functions must be justified by references.

## Concrete reference evidence

[before-reference-edges.tsv](before-reference-edges.tsv) records 519 selected
caller-to-symbol relocation edges from the original built objects. Relevant
chains include:

| Reference chain | Class / action |
| --- | --- |
| entry_SYSCALL_64 -> do_syscall_64 -> x64_sys_call -> __x64_sys_mmap/brk/execve/read/... | **a:** replace the assembly entry with a fail-closed tripwire, omit dispatch and its table, discard unreferenced wrappers. |
| ret_from_fork -> syscall_exit_to_user_mode; irqentry_exit_to_user_mode -> exit_to_user_mode_prepare -> user-return/signal work | **a:** fail immediately on the attempted user return, preserving the kernel-thread branch. |
| x86 handle_page_fault -> do_user_addr_fault -> handle_mm_fault | **a** for architectural user faults: reject instead. Kernel-address fault fixup and driver GUP APIs are separate. |
| start_kernel -> vfs_caches_init_early/vfs_caches_init/proc_root_init/nsfs_init | **a:** these are boot roots for unused user namespace/filesystem services, not evidence that an idle/busy kernel worker needs a rootfs. |
| kernel_clone/copy_process -> copy_mm/dup_mmap; exit_mm/mmput -> exit_mmap -> VMA/rmap teardown | Mixed: preserve kernel task lifecycle **b**, eliminate the user-mm branch **a** where no driver reference remains. |
| allocator slow path -> reclaim/shrinkers, and vmalloc -> kernel page-table population | **b/c**, not a user demand-paging interface. |
| NVIDIA imports kthread_create_on_node/kthread_stop/queue_work_on/schedule | **b:** concrete thread/scheduler consumers. |
| NVIDIA imports vmalloc/vmap/page-pinning and dma_map_*/PCI helpers | **b:** keep these APIs pending the GPU decision. |
| nv_get_firmware -> request_firmware/release_firmware | **b** API; filesystem/user-helper fallback is **a** in a builtin-firmware-only image. No matching GPU firmware has yet been supplied or exercised. |
| nv-caps.c -> proc capability directory/file helpers | **b** only due to the unchanged wrapper; isolate/remove that small proc dependency rather than retain all procfs. |

The NVIDIA evidence is in [nvidia-imports.txt](../inventory/nvidia-imports.txt)
and its proc/DMA-BUF failures in [nvidia-dependencies.log](../logs/nvidia-dependencies.log).
The categories will be refined by actual linker-discard evidence, boot tests
and module-link results after each successful removal.

## Execution separation

The trim lane owns `/workspaces/src/linux` and only its numbered Linux
patches. `serve/`, `kernel/patches/serve-*`, `docs/minimal-serve/` and
`/workspaces/src/linux-serve` belong to the serve lane. Shared Git operations
wait on index.lock, never remove another writer's lock, and stage only owned
paths. The trim builder must exclude serve-* patches.
