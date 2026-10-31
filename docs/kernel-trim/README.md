# Linux kernel trimming for ModelOS

This lane tests a Linux-derived, single privileged address space in an x86-64
VM. It does not yet execute a model or exercise a GPU. Sources and measurements
are kept separate: prior work motivates the method; only VM logs establish a
working configuration. Linux and driver sources live outside this repository.


## Verified result (2026-10-31)

The C and Rust kernel-only images boot under KVM without user space, init or
initramfs. They confirm guest ring 0, the kernel address space and four bound
workers. NVIDIA compute modules compile against a separate extended profile;
GPU hardware operation and model execution are unverified.

| Profile | bzImage bytes | Median wall to ready (3 runs) |
| --- | ---: | ---: |
| baseline | 14,369,792 | 1.001292 s |
| tiny | 1,360,896 | 0.624561 s |
| modelos | 1,115,136 | 0.587396 s |
| modelos-rust | 1,254,400 | 0.376736 s |

All four final profiles bring four CPUs online. Raw samples and image hashes
are in [measurements.tsv](measurements.tsv). These are warm-cache startup
measurements on a shared host, not evidence of inference acceleration or a
causal speedup from Rust. The C bzImage is about **1.06 MiB**, **92.24% smaller**
than this defconfig bzImage; compression and compiler settings also differ.
The body retains failed/superseded trials so their boundaries remain auditable.

## K1: approach and primary sources

Start with `make tinyconfig`, add a small explicit fragment, run
`make olddefconfig`, and retain the resolved configuration. `tinyconfig` starts
from allnoconfig and applies size-oriented defaults; it is not a bootable VM
configuration by itself. `KCONFIG_ALLCONFIG=fragment make allnoconfig` is an
alternative that resolves dependencies around a miniconfig. Always inspect the
resolved values: requesting a symbol does not satisfy its dependencies.
See the [Kconfig documentation](https://docs.kernel.org/kbuild/kconfig.html)
and [upstream tiny fragment](https://github.com/torvalds/linux/blob/master/kernel/configs/tiny.config).

[Lupine Linux](https://github.com/hckuo2/Lupine-Linux) combines per-application
Kconfig specialization with Kernel Mode Linux (KML). Its example build merges
a common configuration with an application configuration. KML lets the
application execute privileged and replaces privilege transitions with direct
calls through a modified libc. It still loads an application from a rootfs;
it does not remove the scheduler or paging merely by using ring 0. Its
published tree targets Linux 4.0, so its old patch is not a drop-in patch for a
current stable kernel. See also the authors' [EuroSys 2020 paper](https://people.cs.vt.edu/djwillia/papers/eurosys20-lupine.pdf).

[UKL](https://github.com/unikernelLinux/ukl) modifies Linux and glibc and links
the application into the kernel image. The published build requires a partial
application link (`UKL.a`), kernel code model and no red zone; its README
targets the Linux 6.3 build prerequisites. It is an integration reference for
hosting existing libraries, not evidence that arbitrary proprietary CUDA
binaries can be linked into the kernel unchanged.

[virtme-ng](https://github.com/arighi/virtme-ng) automates kernel building and
QEMU boots using a virtualized view of the development system. It is useful
for baseline driver debugging, but its normal init and shared rootfs are user
space. Direct QEMU with a serial console and no disk/initrd provides a clearer
test of the ModelOS no-user-space path.

Upstream [`kernel_init()`](https://github.com/torvalds/linux/blob/master/init/main.c)
finishes initcalls, releases init memory, marks the system running and then
executes init. A built-in payload can instead start bound kthreads and keep
PID 1 asleep before the exec path. A late initcall alone is insufficient:
returning from it still reaches root mounting/init execution, and never
returning blocks normal init completion. The experiment will therefore use a
small guarded change to `kernel_init()` and skip root preparation in that
mode. PID 1 remains a kernel task: no user process does not mean no tasks.

For Rust, first run `make LLVM=1 rustavailable`, then enable `CONFIG_RUST`,
`CONFIG_SAMPLES`, `CONFIG_SAMPLES_RUST`, and a built-in
`CONFIG_SAMPLE_RUST_MINIMAL`. The [Rust quick start](https://docs.kernel.org/rust/quick-start.html)
documents the compiler, core sources and bindgen prerequisites. A C entry is
the first boot target; a Rust sample is an independent toolchain/initialization
check and does not itself implement request scheduling or inference.

## Scope and acceptance

The kernel lane changes only `kernel/` and `docs/kernel-trim/`. It preserves
the governing instructions, design and research lane. All compilation and VM
execution take place inside the existing Workspace. Guests use at most four
vCPUs and 4 GiB RAM; no GPU, device passthrough, host changes or module loading
on the development machine are involved. Each successful stage records the
exact source revision, resolved config, boot command, serial log and sizes.



## K2: baseline and measurement protocol

Linux `v6.18.57`, shallow clone commit
`2ff600d29ee478d0a8d46ef8a58afb5e038fe692`, passed
`git fsck --connectivity-only`. GCC 14.2.0 builds the C profiles. Sources stay
at `/workspaces/src/linux`; separate output directories are under
`/workspaces/build`. Debian 13 build prerequisites are `make gcc flex bison bc
libelf-dev libssl-dev`; QEMU, Python 3, cpio, gzip and static BusyBox support
the VM harness. No kernel or module is installed on the development machine.

```sh
kernel/build.sh baseline
kernel/make-initramfs.sh
kernel/boot.sh baseline
```

The guest is QEMU 10.0.13's `pc` machine, KVM with `-cpu host`, four vCPUs,
1 GiB RAM, serial output, and no disk/network/GPU. The baseline initramfs
contains only static BusyBox, an init script and a console device. PID 1
mounts proc, prints the ready marker and reboots. The boot script serializes
VM runs using a lock and provides QMP quit for kernel-only guests that idle.

Wall time is Python's monotonic clock from QEMU process creation to receipt of
the ready line. It includes firmware, decompression and console delivery, but
excludes compilation, helper transport and shutdown. Guest uptime is a
different clock. These three consecutive warm-cache functional boots on a
shared host are not a statistical performance study or model-serving result.

| Profile | bzImage bytes | vmlinux file bytes | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| x86_64_defconfig | 14,369,792 | 52,577,008 | 30,444,711 | 8,329,982 | 3,206,400 |

KVM wall times: **1.126755, 0.994878, 1.001292 seconds**; median **1.001292 s**.
Guest ready uptimes: 0.60, 0.57 and 0.62 s. The serial log is
[baseline-kvm.log](logs/baseline-kvm.log).

```text
[    0.000000] Hypervisor detected: KVM
MODELOS_BASELINE_READY uptime=0.60 1.14
VM_BOOT_WALL_SECONDS=1.126755
```

The first Workspace container could not run KVM:
`qemu:cpus_kick_thread: Permission denied`. TCG established functional boots
there; those times are excluded from KVM comparisons. The operator rebuilt
the same Workspace as privileged on lab with AppArmor unconfined. All results
above were remeasured there, with the preserved source and outputs. This lane
made no host, node, cluster or device policy changes.

## K3: tinyconfig reference with user space

`kernel/configs/tiny.config` is the resolved configuration, built with
`kernel/build.sh tiny` and booted using the same initramfs and harness as K2.
The construction starts from `make tinyconfig`, enables the following symbols
using `scripts/config`, then runs `make olddefconfig`:

| Added option | Purpose |
| --- | --- |
| `64BIT` | x86-64 target; tinyconfig initially selected 32-bit |
| `SMP`, `NR_CPUS=4`, `X86_MPPARSE` | CPU bring-up and legacy MP-table discovery without ACPI |
| `PRINTK`, `TTY`, `SERIAL_8250`, `SERIAL_8250_CONSOLE` | serial boot evidence |
| `PCI`, `VIRTIO_MENU`, `VIRTIO_PCI` | retained guest/device path; no virtio device is needed for this diskless boot |
| `HYPERVISOR_GUEST`, `PARAVIRT`, `KVM_GUEST` | KVM guest integration, rather than the host KVM hypervisor |
| `BINFMT_ELF`, `BINFMT_SCRIPT` | static BusyBox and the `/init` script; removed in K4 |
| `BLK_DEV_INITRD`, `RD_GZIP`, `PROC_FS` | gzip initramfs and ready uptime; removed in K4 |

`TTY` initially brought back `VT` by default, which selected input, keyboard
and mouse support. Resolving again with `VT`, `INPUT`, `SERIO`, `UNIX98_PTYS`,
`LEGACY_PTYS`, `SERIAL_8250_PCI`, `SERIAL_8250_LPSS`, `SERIAL_8250_MID` and
`X86_5LEVEL` disabled preserved the serial boot. PCI/virtio are deliberately
retained for the requested device-oriented profile, not claimed to be
necessary to print from a kernel-only payload.

| Profile | bzImage bytes | vmlinux file bytes | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPS-only trial (1 CPU online) | 1,131,520 | 10,766,984 | 4,252,004 | 1,621,304 | 700,416 |

KVM wall times: **0.479159, 0.467821, 0.479702 seconds**; median **0.479159 s**.
Guest ready uptimes: 0.10, 0.09 and 0.10 s. This initial MPS-only trial
only brought one CPU online, despite four configured vCPUs; see
[tiny-one-cpu-kvm.log](logs/tiny-one-cpu-kvm.log). The baseline uses gzip/performance
optimization, while tinyconfig uses XZ/size optimization; size differences
therefore include compression and compiler policy as well as removed features.

```text
[    0.000000] Hypervisor detected: KVM
MODELOS_BASELINE_READY uptime=0.10 0.00
VM_BOOT_WALL_SECONDS=0.479159
```

This is still a user-space reference, not the kernel-only payload.

### Four-CPU discovery correction

Checking `smp: Brought up` exposed that the initial MP-table-only kernel brought
up one CPU. Explicit QEMU socket/core topology and `-machine pc,acpi=off` both
still exposed only one CPU through that path. Enabling kernel `ACPI` allowed
MADT discovery and **four CPUs online**. ACPI AC/battery/button/video/fan/dock,
processor, thermal and sleep features were disabled; the final resolved config
is committed. `X86_MPPARSE` alone was insufficient in this environment.

| Final tiny reference (4 CPUs) | bzImage | vmlinux file | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| bytes | 1,360,896 | 13,114,168 | 4,703,121 | 1,801,472 | 622,592 |

Four-CPU KVM wall times: **0.672618, 0.624561, 0.600801 s**; median
**0.624561 s**. Guest ready uptimes: 0.21, 0.19 and 0.19 s. This supersedes the
single-CPU trial for comparison with the baseline. See the final
[tiny-kvm.log](logs/tiny-kvm.log). Boot attempts also now wait for the VM lock,
so concurrent build completions queue their boots instead of creating competing
guests or failing at a busy lock.

## K4: kernel-only C entry

```sh
kernel/build.sh modelos
kernel/boot.sh modelos
```

The guarded patch completes initcalls, async init and init-memory release,
marks the system running, and enters `modelos_enter()` instead of executing
init. It bypasses root preparation and initial console file descriptors.
There is **no user-space init, executable, root disk or initramfs**. PID 1
remains an internal kernel task and sleeps; exiting it would hit Linux's init
task invariant. One bound kthread per online CPU acknowledges startup and
then sleeps. This is a boot/runtime skeleton, not inference or a Request/Job
scheduler.

The final configuration disables `MULTIUSER`, `BINFMT_ELF`, `BINFMT_SCRIPT`,
`BLK_DEV_INITRD`, `PROC_FS`, `SYSFS`, `SHMEM`, `TMPFS`, `BLOCK`, `NET`,
`MODULES`, `POSIX_TIMERS`, `ADVISE_SYSCALLS`, `MEMBARRIER`, `FUTEX`, `EPOLL`,
`EVENTFD`, `SIGNALFD`, `TIMERFD`, `AIO`, `IO_URING`, `COREDUMP`,
`FILE_LOCKING`, `INOTIFY_USER` and `DNOTIFY`. Many were already off in the
tiny reference. The resolved config, rather than the requested list, is the
record of what was actually removed.

Further reduction disables `SCHED_MC_PRIO`, `CPU_FREQ`, `CPU_IDLE`, ACPI
processor policy and `PERF_EVENTS`. Disabling perf required source changes:
x86 otherwise selects it unconditionally. Hardware-breakpoint capability
and objects are gated together, ptrace debug-register operations become
unsupported without that capability, instruction decoding remains enabled
for exception/text-patching paths, and zero debug-register bookkeeping stays
for low-level context/exception handling. Direct includes and the LBR stub
type fix dependencies previously hidden by perf headers. The perf-only Intel
debug-store mapping is omitted. Normal non-ModelOS x86 configurations retain
their original perf selection.

The attempts established concrete dependencies: removing only the perf select
failed on hardware-breakpoint fields; removing that facility exposed ptrace
and header dependencies; linking then required the instruction decoder,
`cpu_dr7` and its restore plumbing. The final build has no unmet Kconfig
dependencies and boots with perf and CPU frequency/idle policies genuinely off.
`checkpatch.pl --no-signoff --no-tree` reports zero errors and one generic
MAINTAINERS warning for the new internal payload file.

| C kernel-only, 4 CPUs | bzImage | vmlinux file | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| bytes | 1,115,136 | 10,548,600 | 4,193,976 | 1,521,628 | 868,352 |

KVM wall times: **0.699060, 0.587396, 0.576968 s**; median **0.587396 s**.
All three passed the four-worker and CPL checks and ended with QMP quit.
See [modelos-kvm.log](logs/modelos-kvm.log). The kernel-only boot command
contains no `-initrd` and the payload does not execute an init program.

```text
modelos: MODELOS_PRIVILEGE cpl=0 cs=0x10 active_mm_init=1
modelos: worker cpu=0 actual_cpu=0 pid=38 mm=none online
modelos: worker cpu=1 actual_cpu=1 pid=39 mm=none online
modelos: worker cpu=2 actual_cpu=2 pid=40 mm=none online
modelos: worker cpu=3 actual_cpu=3 pid=41 mm=none online
modelos: MODELOS_READY workers=4 pid=1 pid1_mm=none
VM_QMP_QUIT
```

### What this removes, and what remains

The payload runs in ring 0 with `current->mm == NULL` and the kernel's
`init_mm` active. No service process or per-process user address space is
created. Following operator quote 24, this is an architectural property;
zero Linux instructions on a serving core is not an acceptance requirement.

Linux's internal task structures, kernel clone, scheduler, kthreads,
workqueues, RCU, timers, IRQ/APIC, allocators and x86 page tables remain.
The workers themselves use those facilities, as do retained drivers. x86-64
requires paging; no user-space address space does not imply no MMU.

Optional syscall facilities are off, but **core syscall implementations and
VFS/process-MM code have not been deleted**. `nm` still finds `do_mmap`,
`kernel_clone`, `__x64_sys_read`, `vfs_read`, `schedule` and `vmalloc`.
The core objects and x86 syscall dispatch reference them, and boot/task/driver
initialization uses common fs/mm structures. There is no single Kconfig switch
to remove them. This lane does not claim that VMAs, rmap, page-cache code or
all POSIX implementations vanished from the linked binary. Eliminating these
requires a further source-level reachability and driver-interface redesign.
The current service-facing skeleton exposes none of those user abstractions;
model arenas, Request/Job ownership and GPU submission are still future work.

### Rust entry and built-in sample

`kernel/build.sh modelos-rust` chooses distro Clang/LLVM 19.1.7 and rustc
1.85.1, rust-src and bindgen 0.71.1. `make LLVM=1 rustavailable` passed.
The `/usr/bin` toolchain is selected explicitly because the container also has
a newer rustup toolchain. Enable `RUST`, `MODELOS_RUST`, `SAMPLES`,
`SAMPLES_RUST` and built-in `SAMPLE_RUST_MINIMAL` on the C configuration.

The new Rust module registers during initcalls. After initcalls and init-memory
release, `kernel_init()` calls its exported Rust entry, which prints a marker
and calls the existing C worker bridge. The standard built-in minimal sample
also initializes and allocates a small KVec. This proves a Rust-for-Linux
module and a post-initcall Rust entry work without user space; the worker
plumbing is still C, not a complete Rust model runtime.

| Rust kernel-only, 4 CPUs | bzImage | vmlinux file | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| bytes | 1,254,400 | 13,986,232 | 4,576,197 | 1,568,388 | 835,584 |

KVM wall times: **0.376736, 0.310160, 0.528566 s**; median **0.376736 s**. All three reached the Rust marker, ring 0 and four workers, then exited by QMP. See [modelos-rust-kvm.log](logs/modelos-rust-kvm.log). The compiler changes from GCC to Clang, so the size delta does not isolate Rust overhead.

```text
modelos_rust: ModelOS Rust module registered
rust_minimal: Rust minimal sample (init)
rust_minimal: Am I built-in? true
modelos_rust: MODELOS_RUST_ENTRY after_initcalls=1
modelos: MODELOS_PRIVILEGE cpl=0 cs=0x10 active_mm_init=1
modelos: MODELOS_READY workers=4 pid=1 pid1_mm=none
```

## K5: retained-subsystem inventory

`python3 kernel/inventory.py modelos` reads thin-archive members, deduplicates
objects, runs GNU `size` on each, and finds the selected translation units from
their Kbuild `.cmd` files. The figures below are pre-link text/data/bss bytes.
Full source-file line counts include comments, blank lines and inactive
preprocessor branches; headers and generated sources are excluded. They are
an input-size proxy, not a count of live instructions or semantic mechanisms.

| Directory/archive | Objects | text | data | bss | Source files | Source lines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arch/x86 | 141 | 349,648 | 489,388 | 92,263 | 137 | 79,578 |
| arch/x86/lib/lib.a | 26 | 50,721 | 136 | 4 | 26 | 5,659 |
| drivers | 322 | 940,924 | 56,866 | 9,010 | 322 | 215,398 |
| fs | 48 | 238,862 | 7,371 | 10,436 | 48 | 56,029 |
| init | 7 | 11,335 | 11,005 | 73 | 7 | 2,826 |
| kernel | 105 | 438,355 | 517,813 | 145,806 | 105 | 127,567 |
| lib | 65 | 107,604 | 11,376 | 24 | 65 | 22,023 |
| lib/lib.a | 35 | 90,961 | 2,142 | 192 | 35 | 23,954 |
| mm | 56 | 297,210 | 27,792 | 8,143 | 56 | 103,564 |
| security | 2 | 3,002 | 16 | 8 | 2 | 1,575 |

The built-in rows select 742 C/assembly source files totaling 608,560 lines in
the current patched tree. The two `lib.a` rows separately count compiled
library members; the linker may only take a subset. Object sums and final ELF
sections differ due to library selection, linker layout and alignment. See
[raw object inventory](inventory/modelos-objects.tsv) and
[ELF sections](inventory/modelos-sections.txt). These are not runtime RAM
measurements; stacks, allocators, firmware and device allocations add memory.

`scripts/bloat-o-meter baseline/vmlinux modelos/vmlinux` reports aggregated
symbol bytes **23,598,525 -> 3,743,954 (-84.13%)**. This metric excludes some
symbol classes and alignment and differs from both image file size and ELF
section totals. A concise excerpt is in
[bloat-baseline-modelos.txt](inventory/bloat-baseline-modelos.txt).

| Retained subsystem | Reason in this prototype |
| --- | --- |
| x86 entry, page tables, exception handling and instruction decoder | long mode, faults and runtime text patching; no user `mm` does not remove these mechanisms |
| scheduler, task structures and kernel clone | start, bind and sleep workers and driver threads |
| kthreads, workqueues, RCU, locks, IRQ/APIC and timers | asynchronous kernel/driver execution and synchronization |
| page/slab/per-CPU/vmalloc allocators and core mm | task stacks, driver allocations and mappings; process-MM implementation still compiled |
| core VFS, ramfs, inode/dentry and file structures | Linux boot/task/driver plumbing and unconditional fs objects; external rootfs and executable loaders are absent |
| ACPI, PCI and driver core | four-CPU discovery in this VM and retained device enumeration |
| 8250 serial and virtio/PCI support | console evidence and the explicitly requested guest/device path |
| small capability/security and support libraries | credentials and common kernel helpers, even with `MULTIUSER=n` |

The experiment therefore proves kernel-only execution and substantial
specialization, not deletion of every implementation related to processes,
VMAs or POSIX. Further pruning should follow the chosen GPU API rather than
discarding interfaces the driver immediately needs back.

### NVIDIA compute-module build, without hardware

NVIDIA open modules are pinned to tag `615.78.08`, commit
`1a82fbfda8f321b056eb3568850f9316c5e465c5`, outside this repository at
`/workspaces/src/open-gpu-kernel-modules`. The driver source is unmodified.
Only the compute-relevant `nvidia` and `nvidia-uvm` modules are built;
modeset, DRM, peermem and vGPU/VFIO are not part of this test.

```sh
kernel/build.sh modelos-gpu
JOBS=2 kernel/nvidia-build.sh modelos-gpu
```

The wrapper builds kernel module exports, uses NVIDIA's source build for its
OS-agnostic RM object, and builds `kernel-open/` against the exact source and
output directories. It cleans the configuration-specific interface objects
and conftests before rebuilding. This matters: incremental reuse from the
earlier no-firmware configuration left `nv_get_firmware()` as a return-NULL
stub even after enabling the loader. The clean final build instead imports
**`request_firmware` and `release_firmware`**, verified with `nm -u`.

No module was installed or loaded, no firmware was loaded, and no GPU was
opened, passed through or probed. Both modules passed compilation and final
modpost/link; their vermagic matches the patched kernel release
`6.18.57-dirty SMP`. The GPU configuration itself also boots the same C entry
with four workers, CPL 0, no initramfs and no user-space init. Its one control
boot reached ready in 1.268350 s wall time and exited by QMP; that single run
is not a performance comparison. See [GPU-profile boot](logs/modelos-gpu-kvm.log)
and [clean module-build result](logs/nvidia-build.log).

| Artifact | File bytes | text | data | bss |
| --- | ---: | ---: | ---: | ---: |
| GPU-profile bzImage | 1,217,536 | - | - | - |
| GPU-profile vmlinux | 11,192,472 | 4,444,546 | 1,574,148 | 864,256 |
| nvidia.ko | 21,144,000 | 14,906,020 | 211,502 | 61,424 |
| nvidia-uvm.ko | 1,540,584 | 794,379 | 14,520 | 247,464 |
| Linux-facing nv-interface.o | - | 372,533 | 143,200 | 28,304 |

The modules are separate ELF artifacts, not included in the bzImage. These
sizes exclude GSP firmware, CUDA user libraries, runtime allocations and GPU
memory, and are not measurements of loaded driver RAM.

#### Additional configuration and retained dependencies

The exact resolved delta is [gpu-config-diff.txt](inventory/gpu-config-diff.txt).
Four requested switches and one selected framework establish this build:

| Option / subsystem | Evidence and role |
| --- | --- |
| `MODULES=y` | the minimal profile fails immediately: external modules cannot be built when MODULES is off; ELF module loading is separate from the disabled user executable loader |
| `PROC_FS=y` | unmodified `nv-caps.c` fails to compile without its proc capability-directory helpers, even though other NVIDIA proc code is guarded |
| `SYNC_FILE=y` -> `DMA_SHARED_BUFFER=y` | provides the hidden DMA-BUF framework without enabling DRM; UVM modpost otherwise reports missing `dma_buf_export`, `dma_buf_dynamic_attach`, `dma_buf_get`, etc. |
| `FW_LOADER=y` | supplies the real firmware request/release mechanism; build-only success with a stub would not support GSP startup |
| scheduler/kthreads/workqueues/RCU | already retained; actual imports include `kthread_create_on_node`, `kthread_stop`, `queue_work_on`, `schedule` and synchronization helpers |
| core mm and mapping APIs | already retained; vmalloc/vmap, page allocation/pinning and mapping interfaces are used by the modules |
| PCI and DMA | already retained; imports include PCI registration/configuration/BAR helpers and `dma_map_page_attrs`, `dma_map_sg_attrs`, `dma_alloc_attrs` |
| IOMMU, MMU notifiers/HMM, sysfs and MSI | not enabled in this compile profile; this result does not qualify those hardware/memory-management paths or prove full CUDA/UVM functionality without them |

Procfs also brings its normal sysctl/page-monitor defaults, and module support
selects executable-memory machinery. These are listed in the complete delta;
the GPU profile is a measured compatibility configuration, not a claim of the
smallest possible GPU runtime. BINFMT_ELF, MULTIUSER, networking and block
storage remain disabled. Failure excerpts are in
[nvidia-dependencies.log](logs/nvidia-dependencies.log); final imports are in
[nvidia-imports.txt](inventory/nvidia-imports.txt).

The [NVIDIA release README](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/615.78.08/README.md)
requires matching GSP firmware and user driver components. The module metadata
lists versioned firmware names including `nvidia/615.78.08/gsp_tu10x.bin` and
`gsp_ga10x.bin`. No firmware assets were included: `EXTRA_FIRMWARE` is empty,
and the user-helper fallback remains off. A real no-rootfs GPU image must
provide its target's matching firmware through built-in firmware or another
explicit in-kernel storage path. Module loading, PCI/device initialization,
interrupts, DMA coherence, IOMMU/SVA and actual command execution remain
unverified because this lane deliberately has no GPU.

## K6: GPU integration choices and next steps

### A. Host libcuda in ring 0, following UKL

This is a compatibility experiment, not a demonstrated link target.
[NVIDIA documents the Driver API as a dynamic library](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html),
while [UKL's build](https://github.com/unikernelLinux/ukl) recompiles/partially
links an application and libc using kernel-compatible flags. Neither source
establishes that a supplied libcuda binary can run unchanged in this image.

The next concrete step is an **offline ABI audit of the exact matching
libcuda**: ELF dependencies/relocations, TLS, stack/red-zone assumptions,
thread creation, memory allocation, syscall/driver-file operations and CUDA
context ownership. Then test a small libc/direct-call compatibility shim in
the VM without GPU access. If it requires a conventional application `mm`,
VMA/mmap machinery or user-like process lifetime, that fails the architectural
goal in quote 24 even if the code executes in ring 0. Record the required
semantics before choosing this path; static cudart is not a replacement for
the user CUDA driver.

### B. Submit through an in-kernel RM/channel shim

Use the pinned driver's existing interfaces rather than assuming nvidia.ko
offers a general in-kernel CUDA API. Its
[`nv_uvm_interface.h`](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/615.78.08/kernel-open/common/inc/nv_uvm_interface.h)
and exports include `nvUvmInterfaceAddressSpaceCreate`,
`nvUvmInterfaceChannelAllocate` and `nvUvmInterfaceBindChannelResources`.
They are version-specific internal interfaces, not a stable submission ABI or
proof that a model kernel can already launch.

Start with one Model-owned memory arena, one device address space/channel,
fixed buffers, a precompiled trivial cubin and explicit completion/error
handling. Trace RM/GSP channel setup, memory descriptors, GPU VA mappings,
GPFIFO entries and doorbells in the pinned source. Wrap the smallest needed
interfaces for the Rust Core. Do not call user ioctls with kernel pointers:
their file, credentials and user-copy semantics need an explicit adaptation.
Avoid making traditional UVM/process-VM semantics the service abstraction;
whether the full UVM module can be omitted is a question for that spike.

Before a later hardware phase, provide matched GSP firmware without a rootfs,
choose target-appropriate interrupt, DMA/cache and IOMMU/ATS/SVA settings, and
adapt driver objects for built-in initialization or an explicit kernel-side
module-loading path. `/sbin/modprobe` does not exist here. Perform hardware
qualification only in an operator-provided test environment; this lane did
not change a host driver or use a GPU.

**Recommendation:** keep the working C/Rust kernel-only profiles as the M0
baseline. First audit A's ABI requirements; use the result to decide whether
it preserves the required abstraction. B is the more direct fit for Model-owned
resources, but needs the concrete channel/memory/submission spike above before
it can be called feasible. Only then integrate a mature megakernel backend
and the same Rust model runtime used by the user-space ablation baseline.

### Proposed design clarifications (no governing files edited)

- Mark kernel-only C/Rust four-CPU boot and compute-module compilation as
  demonstrated M0 results, while keeping GPU execution and inference pending.
- Distinguish no user service process/address space from removal of all linked
  task/VFS/VMA implementations. The inventory shows substantial internal Linux
  plumbing, as permitted by quote 24; a completely static model arena is not
  implemented by this idle-worker payload.
- Treat path A and path B as unverified integration alternatives. A successful
  module link is not driver probe, firmware startup, DMA acceptance or launch.

## Reproduction and artifact boundaries

Configs and ordered Linux patches are committed under `kernel/`; the build
script checks the pinned base and patch contents using a temporary index,
preserving the source checkout's real index. Linux, NVIDIA sources, outputs
and full transient build logs stay outside the repository. `JOBS=2` was used
for sustained builds on lab, and guests were serialized at 1 GiB/four vCPUs.
No other Pod, host or cluster configuration was modified.

```sh
# Debian 13 prerequisites in the development container
apt-get install make gcc git flex bison bc libelf-dev libssl-dev \
    clang lld llvm rustc rust-src bindgen python3 qemu-system-x86 \
    cpio gzip busybox-static

kernel/build.sh baseline
kernel/make-initramfs.sh
kernel/boot.sh baseline
kernel/build.sh tiny
kernel/boot.sh tiny
kernel/build.sh modelos
kernel/boot.sh modelos
kernel/build.sh modelos-rust
kernel/boot.sh modelos-rust
python3 kernel/inventory.py modelos
kernel/build.sh modelos-gpu
JOBS=2 kernel/nvidia-build.sh modelos-gpu
```

Use `ACCEL=tcg kernel/boot.sh <profile>` for functional fallback if KVM is
unavailable, retaining its exact error; do not compare those times with KVM.
Record any future config/compiler/firmware changes as new measurements rather
than reusing the results above.

## Continuation under operator quote 25

The earlier measurements are the baseline, not the end of trimming. The new
goal is source-level elimination of unused user interfaces and a fail-closed
proof that no user program runs after kernel entry. The trim lane preserves
the separate CPU-serving lane's paths and Linux tree.

T1's complete inventory-group classification, mixed-object caveats and actual
symbol-reference evidence are in [trim/classification.md](trim/classification.md)
and [trim/before-reference-edges.tsv](trim/before-reference-edges.tsv).
Scheduler/driver dependencies do not justify retaining unconsumed syscall,
exec or user-address-space entry points. Each removal must pass a four-worker
KVM boot and NVIDIA compatibility build; final C and Rust images additionally
need at least ten minutes of busy-worker execution with the CPL3 tripwire.

### Quote 26: deletion replaces the tripwire plan

The operator superseded T3: no tripwire, no panic fence, no libcuda, and the
NVIDIA driver may be modified. The uncommitted tripwire patch was reversed
and removed. No ten-minute transition-count test is claimed. The tests below
exercise actual kernel workers, while the source/link audit establishes which
user entry paths are absent. The original K5 compatibility profile above is
historical evidence, not a requirement to preserve unmodified drivers.

Removal 1 (`modelos-cut-entry`): source-exclude native syscall dispatch/table,
SYSCALL/SYSRET assembly, the IRET user-return trampoline, user NMI and IST-debug
stack-switch branches, generic enter/exit-to-user work, and ptrace request
handlers. Omit user code/data descriptors from the GDT, clear EFER.SCE and
SYSCALL target MSRs, disable IA32/x32/FRED/Xen and legacy vsyscall. Kernel IRET
for IRQ/NMI and the GS-load exception fixup remain hardware plumbing. PID 1 is
created by `kernel_thread`, and a returning worker calls `do_exit`, with no
exec-to-user escape. `SYSCALL_DEFINE` bodies are source-excluded in the generic
kernel/mm/fs/ipc and x86 code; this is preprocessing deletion, not replacement
panic routines. Remaining user-mm/VFS consumers are the next removal.

KVM, 1 GiB, four CPUs, no initrd/disk/network: all four bound workers did busy
arithmetic for 20 seconds, reporting CPL 0 and `mm=none`; QMP quit cleanly.
`bzImage` = 1,000,448 bytes, `vmlinux` = 10,411,976 bytes, text/data/bss =
3,935,281 / 1,484,804 / 851,968 bytes. One residual syscall wrapper
(`__x64_sys_getrandom`, outside those directories), `kernel_execve`, and user-mm
helpers remain at this step; this is **not** yet complete user-support removal.
The separate `modelos-cut-entry-nvidia` ABI profile still enables MODULES and
PROC_FS to compile the unchanged driver as a diagnostic: nvidia and UVM both
passed final modpost/link. Its exports intentionally differ from the CPU image.
The next driver revision removes that compatibility constraint.

Evidence: [boot](trim/entry-boot.log), [ELF and source metrics](trim/entry-measure.json),
[object inventory](trim/entry-inventory.tsv), [driver build](trim/entry-nvidia-build.log).
`kernel/measure.py --preprocess` counts active main-source line positions, not
headers or live semantic LOC; full selected input lines and final symbol lists
are also retained. Discarded functions can still occur in the input count.

### Removal 2: CPU user memory and VFS are absent

`0004-remove-exec-and-user-mm-roots.patch` source-excludes the remaining user
helpers and removes the complete VFS, user VMA/mmap/brk/COW/rmap/GUP, swap,
file/page-cache/writeback and user reclaim units from Kbuild. No process
address space is cloned or destroyed, no filesystem/file table is inherited,
and no signal is delivered to user space. Internal kernel task allocation,
IDs, stack switching, driver workqueues and physical allocation remain.
The modified-driver built-in qualification is recorded in the following work;
this checkpoint establishes the CPU image and does not claim GPU execution.

Four workers passed a 30-second KVM run (all four reached their 20-second busy
report), CPL 0, `mm=none`, no initrd, no disk/network export. QMP quit cleanly.
Boot wall time was 0.585247 s for this run, not a performance guarantee.
The final ELF audit found zero symbols in all measured syscall/exec/user-mm,
user-signal/ptrace, user-return, VFS and module-loader families. It is a
specified-family audit; unused user-copy helpers are investigated separately.

| Measurement | Removal 2 |
| --- | ---: |
| bzImage bytes | 873472 |
| Complete vmlinux ELF bytes | 11236168 |
| ELF text / data / bss bytes | 3765277 / 1443928 / 798720 |
| Defined sized symbols / text symbols | 14024 / 10133 |
| Selected compilation input files / full input lines | 662 / 479247 |
| Active main-source line positions | 214344 |

The compiler is now Clang 19 ThinLTO with section GC; the earlier C baseline
used GCC. Byte changes therefore include compiler/linker effects. Complete ELF
size can grow while bzImage/loadable sections shrink; symbols, relocations and
alignment are not resident executable work. Input-line counts include inactive
source text; active counts exclude headers and C files included by other C
files, and include functions later discarded by the linker. Neither is claimed
as live semantic LOC. The metric file retains its exact definition and hashes.

A real mixed consumer was `poking_init -> mm_alloc`: x86 text patching needs a
separate kernel-only page-table root. The patch replaces the general allocator
with `modelos_kernel_mm_alloc`, initializing only the kernel page-table context.
It has no user VMA tree, executable file, COW, rmap or per-process owner, and is
never assigned to task->mm. The obsolete mm_struct user-copy slab is omitted.
This is a proposed clarification to design.md's 'one static mapping' wording:
there is one service mapping plus this kernel text-patching root; kernel
vmap/ioremap can also populate mappings. No design/instruction file was edited.

Two failed attempts were useful checks: overriding `LDFLAGS_vmlinux` for extra
link diagnostics removed x86's 2 MiB LOAD alignment (fixed by the normal build
script), and an overbroad pidfd exclusion also removed task allocation (fixed
by narrowing it to pidfd setup). The final boot log is from the corrected image.
No tripwire or transition-count result is used.

Evidence: [boot](trim/mm-boot.log), [ELF/source metrics](trim/mm-measure.json),
[current classification](trim/classification.md),
[selected function exclusions](trim/source-exclusions.tsv).

## Quote 26: modified built-in driver, direct RM transport

This section supersedes the earlier unchanged-module and libcuda/UKL GPU
options. The selected direction has **no libcuda or CUDA user space**; the
driver may be changed. No tripwire is included. CPU user execution paths are
removed from the kernel-only build rather than replaced with panic stubs.

After removal 2, the Rust entry also boots without init/initramfs: bzImage
930,816 bytes, vmlinux 11,725,584 bytes; one wall-to-ready sample 0.580786 s.
Four workers remain busy through the 20-second messages, all CPL 0/mm=none.
See [Rust log](trim/mm-rust-boot.log).

Removal 3 builds modified NVIDIA 615.78.08 **into vmlinux**, with MODULES,
PROC_FS, SYSFS and TTY disabled and the fs archive empty. Its character-device,
file operation, ioctl, user mmap/pinning and procfs caps implementations are
removed. NVLink/NVSwitch kernel memory/DMA/time support remains where the
portable core calls it; their user frontends do not. UVM is omitted because
this path uses an RM-owned GPU VA space. It does not preserve a working user
UVM API. The CPU microcode firmware loader is omitted in this profile: it was
a newly exposed consumer of the removed user iterator code. Guest CPU
microcode is supplied by the hypervisor; dedicated bare-metal testing must
provide CPU microcode before entering this kernel if necessary.

The driver and a direct-RM submission component both compile and link:
bzImage 7,857,152 bytes, vmlinux 27,282,728 bytes, one KVM wall-to-ready sample
0.762565 s. The log says `MODELOS_NVIDIA: built-in RM, no GPU in this VM` and
`MODELOS_SUBMISSION_SKETCH ... hardware validation pending`, followed by four
busy CPL-0/mm-none workers. See [build](trim/builtin-gpu-build.log),
[boot](trim/builtin-gpu-boot.log) and [direct RM design/acceptance](trim/direct-rm.md).
The final link retains all five `modelos_rm_*` bridge methods; these are
actual references to the kernel RM API, not ioctl forwarding.

This is compile/link and no-GPU boot acceptance. It does **not** establish
working GPU initialization or execution. The submission sketch requires an
architecture-validated QMD and load-time code/resource manifest. An actual
load-time compiler and model GPU serving remain future work. No GPU, device
passthrough or host changes were used.

## Removal 4: remove residual user-copy/frame/group paths

Patch 0006 removes `start_thread`, `user_mode_thread`, user-memory copy/get/put
objects and string/FIFO/bitmap helpers, siginfo/syslog/time-value copying and
nanosleep restart/copyout. It removes user TID writes from both cloning and
`schedule_tail`, plus process-group signal and parent-notification helpers.
Kernel nofault probing remains through inline exception-table accesses;
`copy_from_kernel_nofault` is not a user address-space operation.

IBT was disabled in these profiles: its KEEP'd sealing metadata rooted unused
functions. Other x86 metadata (alternatives, exception tables and SMP lock
sites) also constrains ordinary section GC, so explicit source exclusions were
still necessary. This is an experimental size profile with changed mitigation
settings, not a claim of equivalent hardening to defconfig.

The added kernel-thread lifecycle check found a real regression in removal 2:
`mm_release` had also completed the wait used by `kthread_stop`. The failed
[log](trim/lifecycle-before-fix.log) stops at that wait. The corrected path
extracts completion under task_lock without user MM, futex or TID writes.
C, Rust and built-in NVIDIA boots now return 37 from a real stopped kernel
thread, then run four busy workers. The no-reclaim allocator preserves the
`__GFP_NOFAIL` wait/retry contract; ordinary exhausted allocations fail. With
no reclaim/OOM policy, no-fail callers can wait indefinitely under pressure;
these bounded boots are not a memory-pressure qualification.

Static final-ELF audits find default user GDT entries 4/5/6 zero, no selected
user-entry/frame/exec/MM symbols, and no SYSCALL/SYSENTER/SYSRET/SYSEXIT
instructions. Kernel IRET remains for IRQ/NMI return. This is source/ELF
structural evidence, not a transition counter. No tripwire or panic stub was
added. The kernel-only entry paths removed are listed in the classification.

| Profile | bzImage bytes | vmlinux bytes | Sized symbols | Active main-source lines |
| --- | ---: | ---: | ---: | ---: |
| modelos-trim-final | 742400 | 11108088 | 11152 | 208605 |
| modelos-trim-final-gpu | 7431168 | 24957800 | 33445 | 225699 |
| modelos-trim-final-rust | 746496 | 11119376 | 11332 | 211424 |

[Per-directory input accounting](trim/final-gpu-groups.json) separates Linux
ThinLTO input object bytes from native NVIDIA core inputs. These are pre-link
file sizes, not resident code sizes. The core's full selected/generated source
lines are counted separately; Linux active-line counts exclude headers and
included C files. [bloat-o-meter](trim/mm-to-final-bloat.txt) compares the prior
Clang C image to this C image. All raw metrics contain image/config hashes and
state the counting method. The explicit symbol families, including newly added
user-copy and frame/group checks, are empty in all three images.

The [driver import list](trim/driver-linux-imports.tsv) records undefined
references from NVIDIA core/interface inputs and whether each target survives
in the final ELF. Not every pre-link reference remains after GC. Literal
source call sites accompany it; neither is treated as proof of GPU operation.
