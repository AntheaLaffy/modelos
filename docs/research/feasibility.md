# Implementation feasibility from primary sources

Audit date: 2026-10-31 UTC. `V` = read in a primary paper, official documentation,
or original source; `S` = secondary evidence only. A verified author report is
not a local qualification. No code was built, loaded, or executed on a GPU.

## Megakernel backends and the target GPUs

NVIDIA lists RTX 5090 at compute capability 12.0 and GB10 at 12.1; B200 is 10.0.
“Blackwell support” therefore does not establish support for both target GPUs.
**[V: NVIDIA CUDA GPU table, compute-capability rows](https://developer.nvidia.com/cuda/gpus).**

| Backend | Models and maturity evidence | Hardware evidence | RTX 5090 / sm_120 | GB10 / sm_121 |
| --- | --- | --- | --- | --- |
| Mirage MPK | Public compiler/runtime, dynamic batching and paged KV; paper covers Qwen3 dense/MoE and Llama. Strongest general compiler candidate in this survey; not a drop-in kernel-space service. | V: paper §6.2–6.3 evaluates A100, H100, B200. [Paper](https://arxiv.org/html/2512.22219v2#S6.SS2); [artifact tag](https://github.com/mirage-project/mirage/releases/tag/osdi26-ae-v1). | **Unknown/unqualified.** | **Unknown/unqualified.** |
| Hazy low-latency Llama | Public hand-built Llama-3.2-1B demo. No evidence of a complete production scheduler, tenant isolation, or general model compiler. | V: [README](https://github.com/HazyResearch/Megakernels/tree/7309cec801537b61fea3b50d7dfe454a6cde578e), “Low-Latency Llama Demo,” advertises H100/B200. [Makefile](https://github.com/HazyResearch/Megakernels/blob/7309cec801537b61fea3b50d7dfe454a6cde578e/demos/low-latency-llama/Makefile#L19) has older GPU branches too. | No documented qualification; no explicit target in that Makefile. | Same; B200 code is not proof of a GB10 port. |
| Mixture-of-Kittens (MoK) | Production MoE **layer** training megakernel, forward/backward, BF16/MXFP8; not a complete inference compiler. | V: [official README, Requirements and Performance](https://github.com/cursor/mixture-of-kittens), supports SM100/SM103 NVL72 systems; [author blog](https://cursor.com/blog/mixture-of-kittens) states production deployment. | Not in documented architecture requirements. | Not in documented architecture requirements; shared-memory GPU differs from NVL72. |
| GPUOS (prior art, excluded backend) | Operator-injection runtime rather than a full-model compiler; operator examples do not qualify production serving. | V: [paper Section 6.1/Table 2](https://arxiv.org/html/2604.17861v1) explicitly evaluates H100, RTX 5090 and GB10. Numerical inconsistencies are recorded in [competitors](competitors.md). | Author-reported execution. | Author-reported execution. |
| Luce megakernel | Handwritten Qwen3.5-0.8B hybrid DeltaNet/attention; explicitly a batch-one research proof of concept. Model family differs from Qwen3-0.6B. | V: [pinned README](https://github.com/Luce-Org/lucebox/blob/4414d1c813a965ccbbe87cf67c93d915be0a3fa0/optimizations/megakernel/README.md), “Requirements,” “Files,” “Scope and limitations.” NVFP4-specific implementation exists. | Authors claim support. Not independently qualified here. | Authors claim support and link results. Not independently qualified here. |
| Qwen3-0.6B-megakernel-on-Blackwell | A narrower public reproduction project; its headline comparison uses vLLM `enforce-eager`. This is weaker evidence than an optimized graph-enabled serving baseline. | V: [author README](https://github.com/emmanuelalo52/Qwen3-0.6B-megakernel-on-Blackwell), “Benchmark Results” and B200 section. | Authors report execution. Production features unqualified. | Missing qualification. |
| Cohere North Mini Code megakernel | Open implementation with serving integration; useful adjacent design. | V: [author article](https://cohere.com/blog/megakernels), “Next steps”: RTX Blackwell is being built; datacenter Blackwell and multi-GPU are further work. | Do not convert a roadmap into current support. | Missing qualification. |
| CUDA Graph plus library kernels / ggml-cuda | Established alternative execution path; not evidence that a whole-model megakernel port already exists. | Consult per-operator/model support, not only CUDA compatibility. | Candidate fallback; exact model/precision still needs qualification. | Candidate fallback; exact model/precision still needs qualification. |

### What MPK's current source actually establishes

Source snapshot: `mirage-project/mirage`, branch `mpk`, commit
`2edbcf4035d61b66fc16a1d36ffab41c4c401549`.
Its [build-command generator](https://github.com/mirage-project/mirage/blob/2edbcf4035d61b66fc16a1d36ffab41c4c401549/python/mirage/mpk/persistent_kernel.py#L301)
links CUDA driver/runtime and emits architecture-specific paths for Hopper and
datacenter Blackwell. Other targets fall through to `-arch=native`; that is not
a correctness or performance guarantee. Some attention variants explicitly
reject other target capabilities. **[V: same file, `_generate_compile_cmd`,
`paged_attention_split_kv_layer`, and adjacent attention methods](https://github.com/mirage-project/mirage/blob/2edbcf4035d61b66fc16a1d36ffab41c4c401549/python/mirage/mpk/persistent_kernel.py#L1523).**

The current [maintainer roadmap, “Chip support”](https://github.com/mirage-project/mirage/issues/773)
names B200/B300, Hopper, AMD, and Apple; it does not supply target-platform
acceptance for RTX 5090 or GB10. The roadmap also explores static per-slice
kernels, whereas the published artifact has an in-kernel parallel scheduler.
These are distinct versions/designs. **[V].**

The Luce README contains both a new NVFP4 path and an older “no quantization”
limitation. Treat the specific path as a lead with inconsistent documentation,
not as proof of a mature general-purpose backend. **[V: pinned README above].**

## Linux dependencies of NVIDIA's open driver

The inspected NVIDIA source is release **615.78.08**, commit
`ca2d03e6fafd4d4b56b383497d931c25b283bfcf`. The
[README, “How to Build” and source layout](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/README.md)
requires corresponding GSP firmware and userspace components and supports
x86_64/aarch64 builds. **[V].** The open kernel module is not the complete CUDA
userspace stack or firmware source.

| Subsystem | Concrete API or dependency read in `kernel-open/` | Implication for trimming | Evidence |
| --- | --- | --- | --- |
| Scheduler and kernel threads | `kthread_create`, `kthread_create_on_node`, `kthread_stop`, `schedule` | Driver workers require task/scheduling infrastructure even if serving cores use another policy. | V: [nv-kthread-q.c](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/nv-kthread-q.c#L102), worker loop and creation |
| Work and waiting | `os_queue_work_item`, `schedule_timeout`; Linux workqueue headers | Boot-only Linux execution is not established by merely removing application processes. | V: [os-interface.c](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/os-interface.c#L1244), scheduling/work methods; [nv-linux.h](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/common/inc/nv-linux.h#L172) |
| Memory allocation and CPU mappings | `alloc_pages_node`, `nv_vmalloc`, `ioremap`, `remap_pfn_range`, `vm_insert_page` | Stock paths retain the Linux allocator, page structures, and VMA-facing entry points. Deleting all process-mm support is a port, not a Kconfig choice. | V: [os-interface.c](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/os-interface.c#L1799), allocation; [nv-mmap.c](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/nv-mmap.c#L474), mappings |
| DMA/IOMMU | `dma_map_page_attrs`, scatter-gather mappings; `iommu_sva_bind_device(..., current->mm)` and PASID | Static physical arenas alone do not recreate the stock shared-virtual-addressing contract. ATS paths can depend on a process `mm`. | V: [nv-dma.c](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/nv-dma.c#L78); [os-interface.c, ATS binding](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/os-interface.c#L796) |
| PCI and device model | `pci_enable_device`, `pci_register_driver`, MMIO mappings, deferred probe thread | Retain bus enumeration, BAR mapping, probe/remove, and reset/lifetime handling. | V: [nv-pci.c](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/nv-pci.c#L2232), probe and registration |
| IRQ and synchronization | IRQ setup, mutex/semaphore/wait infrastructure | Device interrupts and driver synchronization survive application-loop removal. | V: [nv.c, IRQ setup](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/nv.c#L1637) |
| Firmware loader | `request_firmware`, `release_firmware` | Built-in firmware may supply bytes, but does not eliminate the loader interface or the signed GSP requirement. | V: [nv.c, firmware functions](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/nv.c#L4291) |
| Files/process-facing RM interface | Character devices, `fget/fput`, file private state | A kernel-native RM client must replace these assumptions explicitly. | V: [nv.c, character devices and file handling](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia/nv.c#L4315) |
| Optional UVM/HMM path | MMU notifier invalidations, VMAs, `mmap` locking, `hmm_range_fault` | Demand-paged system-memory access adds dependencies beyond the core RM. Its removability depends on the chosen allocation path. | V: [uvm_hmm.c](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/kernel-open/nvidia-uvm/uvm_hmm.c#L2477) |

This is a source-level dependency inventory, **not** a complete minimal kernel
configuration or a finding that every optional path executes in steady state.

## Compute submission without libcuda

**Possible in existing software; not equivalent to driver-free execution.**

- **tinygrad NV:** the official [runtime guide, “NV Interfaces”](https://docs.tinygrad.org/runtime/)
  distinguishes its NV backend from the CUDA backend. Its `NVK` interface uses
  NVIDIA's kernel driver; this name is unrelated to Mesa's Vulkan NVK driver.
  The [pinned `ops_nv.py`](https://github.com/tinygrad/tinygrad/blob/488c14857965616327b8a947e89ab39a6d8725bc/tinygrad/runtime/ops_nv.py#L333)
  opens `/dev/nvidiactl` and `/dev/nvidia-uvm`, performs RM/UVM ioctls, constructs
  QMDs/GPFIFO entries, and submits queues. Blackwell compute/channel classes
  are handled in this source. This is concrete evidence of bypassing libcuda
  for submission, while retaining Linux/RM and usually NVIDIA compilation tools.
  **[V: `NVKIface`, `NVComputeQueue`, `NVProgramData`, `nv_submit`].**
- **tinygrad PCI:** a separate interface includes its own
  [memory-manager/GSP bring-up code](https://github.com/tinygrad/tinygrad/blob/488c14857965616327b8a947e89ab39a6d8725bc/tinygrad/runtime/support/nv/nvdev.py).
  This is a substantially different porting path, not an in-kernel CUDA API.
  **[V: `NVDev`, `NVMemoryManager`].**
- **Nouveau/Mesa NVK:** [official Mesa hardware-support documentation](https://docs.mesa3d.org/drivers/nvk.html#hardware-support)
  includes consumer Blackwell. Vulkan compute can submit without libcuda, but
  this does not make CUDA cubins, cuBLAS, or MPK automatically usable through
  Vulkan. GB10-specific acceptance is **missing**. **[V; compatibility conclusion
  is an inference].**
- **Open RM and hardware interfaces:** NVIDIA publishes
  [class/hardware documents](https://github.com/NVIDIA/open-gpu-doc) and RM
  [SDK/interface headers](https://github.com/NVIDIA/open-gpu-kernel-modules/tree/ca2d03e6fafd4d4b56b383497d931c25b283bfcf/src/common/sdk/nvidia/inc).
  These are useful implementation evidence, not a supported kernel-space CUDA
  runtime. **[V].**

**Path A remains unproven:** UKL demonstrates relinking applications with a
modified Linux/glibc environment; it does not demonstrate linking proprietary
libcuda into a no-userspace kernel. MPK's loader and allocation dependencies
must be separated from its generated device code. Treating a userspace shared
library as ring-zero-compatible is an engineering hypothesis.
**[V: UKL §3–4](https://arxiv.org/abs/2206.00789);
[V: MPK source build generator above; inference about ModelOS].**

## Rust for Linux

Rust is upstream infrastructure, not merely an out-of-tree proposal. In the
inspected **Linux v7.3** tag, [`CONFIG_RUST`](https://github.com/torvalds/linux/blob/v7.3/init/Kconfig#L2257)
enables built-in Rust components and external modules. The
[`kernel` crate](https://github.com/torvalds/linux/blob/v7.3/rust/kernel/lib.rs)
includes allocation, task, synchronization, workqueue, DMA, PCI, IOMMU, IRQ,
memory, networking, and driver abstractions, with configuration gates. **[V].**

The official [architecture table](https://docs.kernel.org/rust/arch-support.html)
lists maintained x86_64 and little-endian arm64 support. The
[general-information guide, “no_std” and “Abstractions vs. bindings”](https://docs.kernel.org/rust/general-information.html)
requires `no_std` and explicitly says abstraction coverage is incomplete.
This supports implementing a Rust core; it supplies neither NVIDIA RM bindings
nor a GPU memory-safety proof. Wrappers and any `unsafe` boundary remain work.
**[V; applicability is an inference].**

## Kexec Handover and Live Update Orchestrator

| Question | Verified status and limit |
| --- | --- |
| Are KHO and LUO upstream? | **V:** both are present in [Linux v7.3 `kernel/liveupdate/Kconfig`](https://github.com/torvalds/linux/blob/v7.3/kernel/liveupdate/Kconfig), including `KEXEC_HANDOVER`, `LIVEUPDATE`, and `LIVEUPDATE_MEMFD`. They are not only mailing-list proposals. |
| Relevant architectures? | **V:** [x86 Kconfig](https://github.com/torvalds/linux/blob/v7.3/arch/x86/Kconfig#L1981) enables the KHO architecture capability for x86_64; [arm64 Kconfig](https://github.com/torvalds/linux/blob/v7.3/arch/arm64/Kconfig#L1741) enables it for arm64. This does not qualify a particular Spark firmware/kernel combination. |
| What survives? | **V:** [KHO overview](https://docs.kernel.org/core-api/kho/index.html#overview) preserves registered memory and serialization metadata via FDT and scratch regions. It does not promise that arbitrary driver objects survive. |
| What does LUO add? | **V:** [LUO introduction and file lifecycle](https://docs.kernel.org/core-api/liveupdate.html) provide participation callbacks and resource reconstruction; preserving operational devices requires corresponding driver/subsystem support. |
| Is the ABI universally stable? | **V:** [Live Update uAPI introduction](https://docs.kernel.org/userspace-api/liveupdate.html) says the feature is under development and compatibility across kernel versions is not guaranteed. |
| Does a CUDA context survive kexec today? | **Missing:** no primary demonstration found for NVIDIA GSP/RM, CUDA context, captured graphs, and active mappings surviving together on either target. Keeping weight bytes alone does not keep GPU control state valid. |

NVIDIA's [`cuda-checkpoint` README](https://github.com/NVIDIA/cuda-checkpoint)
documents GPU migration in driver 580, ARM support in 595, and CUDA IPC features
in 610. Its checkpoint procedure drains submitted work, copies device memory to
host allocations, and releases GPU resources; restore recreates them. UVM memory
remains explicitly unsupported. **[V: release-feature sections, “The Utility,”
“Functionality”].** A permanently running megakernel therefore needs a quiescence
protocol for this path; checkpoint/restore is not proof of no-copy KHO handoff
on shared memory. That last sentence is an inference.

## RTX 5090 VFIO reset defect

- **V, original operator report:** [CloudRift/RiftStack, “General Information”](https://riftstack.ai/research/bug-bounty-nvidia-reset-bug)
  describes RTX 5090 and RTX PRO 6000 failures on EPYC Rome/Milan systems,
  including `not ready 65535ms after FLR; giving up`, unusable configuration
  space, and recovery requiring a node reboot. This is an observed failure
  report, not an incidence-rate estimate.
- **V, NVIDIA response:** [Jason Gunthorpe's 2026-04-16 Linux mailing-list reply](https://lists.openwall.net/linux-kernel/2026/04/16/1488)
  confirms a known device-firmware defect, rejects blanket FLR disabling without
  distinguishing firmware versions, and directs the reporter to NVIDIA support.
- **V, workaround proposal rather than universal fix:** the
  [original `quirk_no_flr` patch](https://lists.openwall.net/linux-kernel/2026/04/16/318)
  disables FLR for several device IDs and reports success on its author's setup.
  Those IDs are absent from the inspected
  [Linux v7.3 PCI quirks source](https://github.com/torvalds/linux/blob/v7.3/drivers/pci/quirks.c).
- **Missing:** a public NVIDIA matrix of affected/fixed VBIOS versions or a
  universally applicable repaired-driver version. A recent
  [original RTX PRO 6000 Max-Q report](https://forums.developer.nvidia.com/t/rtx-pro-6000-blackwell-max-q-10de-2bb4-flr-fails-on-vfio-pci-release-after-kvm-guest-shutdown-gpu-inaccessible-until-cold-power-cycle/386790)
  shows the concern is not resolved simply by the passage of time. Do not merge
  unrelated display/GSP crash reports into this specific VFIO/FLR defect.

Firmware-specific support, avoiding reassignment/reset where operationally
possible, and dedicated hardware are options to assess elsewhere. No workaround
or power operation was applied by this lane.

## GB10 passthrough and I/O

**GPU passthrough is officially unsupported on DGX Spark.** This is explicit in
the [current NVIDIA support guide, “Passthrough Virtualization Support”](https://docs.nvidia.com/dgx/dgx-spark/support.html#passthrough-virtualization-support).
The [NVIDIA OpenShell issue and maintainer response](https://github.com/NVIDIA/OpenShell/issues/1780)
describe the ARM QEMU/identity-mapping problem and repeat the restriction.
**[V].**

An [original user report](https://forums.developer.nvidia.com/t/gpu-device-assignment-to-kvm-guest-vfio-on-host-ok-qemu-fails-error-getting-device-from-group-invalid-argument/366376)
has exactly the tempting preconditions: GPU bound to `vfio-pci`, a standalone
IOMMU group, and the VFIO node present, yet QEMU device assignment fails.
**[V: “What works”/“What fails”; verified report, not local reproduction].** The
operator's premise that KVM is available is accepted as supplied context; this
lane did not inspect or change any Spark. CPU virtualization and working GPU
assignment are separate facts.

The [official Spark CUDA porting guide, “GPUDirect RDMA”](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/porting/cuda.html#gpudirect-rdma)
also says GPUDirect RDMA, the relevant dma-buf path, nvidia-peermem, and GDRCopy
are unsupported for those device allocations. It recommends host communication
buffers allocated with `cudaHostAlloc` and registered with `ib_reg_mr`. **[V].**
Consequently Blink's H100/SmartNIC GPU-memory path is not directly portable to
Spark merely because a ConnectX NIC is present. This is a design implication.

## Remaining feasibility gaps

Missing acceptance evidence: a mature general megakernel compiler on both target
architectures; kernel-native RM submission and allocation; safe cancellation of
resident GPU work; preservation of GPU control state across kexec; request
isolation against asynchronous DMA and native-code faults; and production
training support. These are implementation-specific gaps, not reasons to rerun
the published microbenchmarks listed in [motivation-numbers.md](motivation-numbers.md).
