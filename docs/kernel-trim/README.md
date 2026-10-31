# Linux kernel trimming for ModelOS

This lane tests a Linux-derived, single privileged address space in an x86-64
VM. It does not yet execute a model or exercise a GPU. Sources and measurements
are kept separate: prior work motivates the method; only VM logs establish a
working configuration. Linux and driver sources live outside this repository.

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
