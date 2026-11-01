# Built-in NVIDIA RM and direct submission (quote 26)

## Current runnable entry

The former sketch is now the self-contained SM120 test in the public driver
fork at `194190ef8111df5b95eee594b8750afa2646b03f`. Use
[the canonical instructions](https://github.com/yunwei37/open-gpu-kernel-modules/blob/194190ef8111df5b95eee594b8750afa2646b03f/kernel-open/nvidia/README.modelos.md)
and the [serve-lane handoff](../README.md#exactly-what-the-serve-lane-should-run).
The explicit entry is `modelos.nv_test=1` or `modelos_nv_test_run(index)`;
it allocates/maps its own resources, derives cubin resources and fills QMD v5.
Expected hardware success requires 1,025 GPU writes/completions, one ring wrap
and checked cleanup. Only compilation, fixture parsing and no-GPU SKIP boots
have run here. GPU execution and kexec/replay are unverified.

## Historical initial sketch (3751c47901dc)

The remaining text describes the initial publication checkpoint, including
its caller-supplied template limitations. It is retained as history; use the
current public test above for hardware bring-up.

This is a compile/link experiment without GPU access. No NVIDIA device was
passed through, opened, initialized or exercised. A successful VM boot proves
only that the kernel and built-in driver coexist on a machine without a GPU.
It does not qualify GPU initialization, firmware, DMA, execution or teardown.

## Source and transport

The driver base is NVIDIA 615.78.08, commit
`1a82fbfda8f321b056eb3568850f9316c5e465c5`. The patch is
[`0001-kernel-owner-no-user-interfaces.patch`](https://github.com/yunwei37/open-gpu-kernel-modules/compare/1a82fbfda8f321b056eb3568850f9316c5e465c5...3751c47901dccc668830e38f8970c06788a4e314).
Linux patch 0005 links its `nvidia.o` as `obj-y`, with `CONFIG_MODULES=n`.
The ordinary upstream module recipe remains historical evidence, not the
current driver integration recipe. Use `kernel/build.sh modelos-trim-nvidia-gpu`.

The compiled-in submission component is
[`modelos-submit.c`](https://github.com/yunwei37/open-gpu-kernel-modules/blob/3751c47901dccc668830e38f8970c06788a4e314/kernel-open/nvidia/modelos-submit.c). Its operation
table is retained and printed by an initcall; the initcall does **not** invoke
RM or fabricate completion. Five shims inside NVIDIA's core call
`rmapiGetInterface(RMAPI_EXTERNAL_KERNEL)` and `RM_API.Alloc`, `Control`,
`MapToCpu`, `Map`, and `Free`, enclosed by `NV_ENTER_RM_RUNTIME` and
`NV_EXIT_RM_RUNTIME`. SDK allocation/control structures are compiled against
this pinned driver, rather than copied opaque ioctl payloads.
See NVIDIA's [existing kernel RM client](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/1a82fbfda8f321b056eb3568850f9316c5e465c5/src/nvidia/arch/nvalloc/unix/src/rm-gpu-ops.c)
and [RM kernel API implementation](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/1a82fbfda8f321b056eb3568850f9316c5e465c5/src/nvidia/src/kernel/rmapi/nv_gpu_ops.c).

The reference sequence is tinygrad's NV backend at commit
`6b7b018dae9ec20264f2a4b6a1322da1bb49b141`:
[device/channel/memory operations and launch](https://github.com/tinygrad/tinygrad/blob/6b7b018dae9ec20264f2a4b6a1322da1bb49b141/tinygrad/runtime/ops_nv.py),
[generated NVIDIA definitions](https://github.com/tinygrad/tinygrad/blob/6b7b018dae9ec20264f2a4b6a1322da1bb49b141/tinygrad/runtime/autogen/nv_615.py).
That reference drives the driver without libcuda through an ioctl transport.
ModelOS replaces that transport with direct RM calls. There is no libcuda,
CUDA user runtime, file descriptor, ioctl dispatcher or CPU user address space
in this integration. It is a sketch of a kernel consumer, not a tested port of
tinygrad's entire backend.

## Compiled sequence

1. Enumerate GPU IDs with `nvidia_get_gpuid_list`, then hold the kernel
   adapter reference with `nvidia_dev_get(gpu_id, stack, NV_FALSE)`. This calls
   `nv_open_device` and performs adapter/GSP/IRQ/worker initialization that a
   traditional `/dev/nvidia0` open would otherwise trigger. No character
   device or file is used. Allocate the root kernel RM client and query
   `NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2` to translate the GPU ID into actual
   device/subdevice instances before allocating them. Query supported classes
   instead of assuming one channel class works on every GPU.
2. Allocate an RM-owned GPU VA space, virtual allocation, channel group and
   async context share. Do not use ATS, an external UVM VA space or CPU user
   page faulting.
3. Allocate code/data and command memory, map physical memory into that GPU
   VA space, and request kernel-client CPU mappings. USERD is an actual RM
   memory object supplied in `hUserdMemory`, not a Linux user mapping.
4. Allocate the hardware USERMODE doorbell and GPFIFO channel, bind compute
   class, schedule the group and obtain the work-submission token. USERD and
   USERMODE are GPU class names; neither changes the CPU privilege level.
5. Extract one prelinked executable section from an ELF64 EM_CUDA cubin.
   Reject relocations, invalid bounds and unsupported formats. The caller
   must provide a load-time resource/constant-buffer manifest. This parser
   does not compile CUDA, relocate arbitrary cubins or implement an ELF GPU
   linker. Integration with a load-time GPU compiler remains future work.
6. Fill an architecture-specific QMD v5 template with code address, grid and
   block dimensions and a release semaphore. The caller must supply validated
   cache/resource/constant-buffer fields for the selected architecture.
7. Write SET_OBJECT, SEND_PCAS_A and SEND_SIGNALING_PCAS2_B push methods;
   publish a GPFIFO entry with a write barrier, advance USERD GPPut and ring
   the hardware doorbell. Poll a GPU-written release semaphore with a DMA
   read barrier and an explicit timeout. No CPU fake completion is used.
8. Drain work and release the kernel RM client recursively, then balance
   `nvidia_dev_get` with `nvidia_dev_put` before freeing the stack. If RM free
   fails, retain ownership and return that failure for caller recovery.
   Reset, hot-unplug and lifetime races need hardware qualification.

The initial QMD implementation is Blackwell v5-specific. An exported operation
table and successful final link prove type/symbol compatibility only. They
cannot prove class choices, GPU VA conventions, QMD layout, memory coherency,
USERD offsets or the launch sequence valid on a particular GPU.

## Driver changes and remaining requirements

Removed from the interface sources: NVIDIA/NVLink/NVSwitch character-device
registration, open/release/poll/ioctl/mmap implementations, procfs and nv-caps
frontends, user-page locking/mapping and user buffer copies. Unsupported
user/FD callbacks required by the RM ABI explicitly return NOT_SUPPORTED.
Kernel cache-attribute helpers and mapping-state locks were separated from
`nv-mmap.c`; no VMA implementation was brought back. NVSwitch OS memory,
DMA, timer, lock/logging helpers are retained for the portable NVLink core;
its PCI/user frontend is not registered, and user event/capability operations
are unsupported. Multi-GPU fabric operation is not qualified.

The UVM Linux module is omitted. Its user-process VA, pinning, migration,
fault and ioctl services have no consumer in the RM-owned VA design. This is
not a claim that UVM works after removing those services. `nvidia-drm` and
`nvidia-modeset` are also omitted. RM and its hardware/HAL code remain.

Kernel task scheduling, kthreads/workqueues, mutexes/waits, RCU, physical
pages, slab, vmalloc/vmap/ioremap, DMA APIs, PCI/MSI/IRQ and firmware lookup
remain actual consumers. [Call sites](driver-core-source-calls.tsv) are source
evidence; the final ELF and link establish the compiled profile. Unused
user-page GUP is absent. The module loader, VFS, procfs, sysfs, TTY and
filesystem firmware fallback remain absent. Matching GSP firmware must be
embedded as built-in firmware before testing hardware. No firmware blobs are
included in this experiment.

Conftest's built-in compatibility branch uses a short allowlist against the
pinned Linux ABI, not the absent module export table. The final static link
validates those allowed symbols. Its include path puts the output conftest
headers ahead of stale source-tree headers. The NVIDIA core partial linker
preserves function/data sections for the kernel's garbage collector and
retains the five new RM bridge roots.

## Dedicated bare-metal acceptance, not performed here

Use a dedicated supported GPU machine after explicit authorization. Build
matching GSP firmware and a known prelinked test cubin plus resource manifest
into this kernel; retain serial logging and bounded allocation/timeouts.
No user process or initramfs is needed after the kernel switch.

1. Verify PCI BAR/DMA mask/MSI and GSP/RM initialization, class enumeration and
   kernel-client creation; log every RM status and chosen GPU class.
2. Allocate owned host/VRAM buffers, map them into the RM VA space and kernel,
   check alignment/address attributes, and synchronize DMA appropriately.
   Begin with coherent host command/completion buffers. Distinguish ordinary
   RAM mappings from VRAM/BAR I/O mappings and use the appropriate CPU copy
   and MMIO accessors; a successful RM map alone does not establish coherency.
3. Create USERD/GPFIFO/doorbell/context-share/compute objects and validate
   empty-queue GET/PUT state and work token before launch.
4. Compile at load time a minimal vector-add/store kernel (compiler integration
   must first be supplied), or initially use the built-in prelinked cubin.
   Construct an architecture-validated QMD and constant buffers. Initialize
   output with sentinels and completion to a value unequal to the target.
5. Launch once with a fixed timeout. Require both the GPU-written semaphore
   and exact output values; log GET/PUT and RM errors on timeout. A doorbell
   write or a changed software counter is not success.
6. Repeat enough submissions to wrap the GPFIFO, vary sizes and verify memory
   visibility, then drain and free all objects. Test allocation failures and
   timeout recovery before adding concurrency or model-serving work.
7. Only after those checks, integrate the serve lane's real inference path
   and validate generated tokens and sustained operation.

Keep runtime GPU power-state changes disabled/unexercised until kernel-owned
mapping lifetime and resume are implemented and tested. The old revocation
callbacks describe absent file-backed mappings; they do not revoke owned
kernel mappings. A no-GPU VM cannot validate this distinction.
