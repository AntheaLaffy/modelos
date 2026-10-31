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

K2--K6 measurements are pending; survey claims above are not boot results.
