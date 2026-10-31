# ModelOS design (draft, 2026-10-31)

Derived from [user-instruction.md](user-instruction.md); a quote there wins over
any sentence here. Status words: **claim** = what the paper must show,
**unverified** = not yet checked against a primary source or a measurement.

## 0. Thesis

A machine dedicated to running models should not be "a general-purpose OS plus a
model runtime that re-implements an OS on top of it". Collapse the two layers:
model execution is the OS. Scheduling, memory ownership, isolation and lifecycle
are organized around model instances, inference requests and training jobs, not
processes.

## 1. Story

**Observation 1 — serving engines have become operating systems.** vLLM has a
scheduler (continuous batching), virtual memory (PagedAttention block tables),
preemption (swap/recompute) and process-like sequences. Training frameworks have
memory planners, checkpointing and communication schedulers.

**Observation 2 — they run on a general OS that manages different objects, and
the two layers cannot see each other.**

- Scheduling: Linux sees one big process; it does not know which thread serves
  which request's deadline. Under CPU interference tail latency collapses
  (Blink reports up to two orders of magnitude degradation for existing
  systems); static isolation (isolcpus) wastes cores.
- Hardware control: the runtime cannot control interrupts, core allocation,
  memory bandwidth, page tables or NIC queues.
- Unified memory (DGX Spark/GB10, GH200, GB200): three layers of translation and
  management are stacked on one DRAM (runtime KV block table → OS virtual memory
  and page cache → GPU page tables/SMMU); weights may exist twice in 128 GB (page
  cache and device buffer); CPU work steals GPU bandwidth with no
  request-priority arbitration.
- Lifecycle: state is tied to a process; a crash or upgrade reloads weights,
  recompiles and recaptures graphs (minutes; to be quantified from literature).
- Isolation: there is no request-level protection; cross-request KV leaks are
  logic bugs inside one process.

**Thesis:** the mismatch is in the abstraction level, not in one subsystem's
policy (quote 8).

**Why model-specialized (the line against Exokernel/EbbRT/Unikraft):** model
execution is almost fully known at load time — graph, per-token memory, kernels.
Therefore:

1. the execution can be compiled into megakernels at load time; no dynamic code
   generation at run time;
2. the OS generates all GPU code itself, so it can enforce isolation at
   generation time (language-based-OS / verifier style); this is what makes a
   single privileged address space safe;
3. per-request resource needs are predictable (tokens × bytes), so the OS can
   admit and reserve exactly.

A general OS has none of this knowledge.

## 2. Abstractions

| Object | Meaning | Replaces |
| --- | --- | --- |
| Model Image | Built offline: trimmed kernel + compiled megakernels/cubins + memory layout + resource contract | distro / container image |
| Model Instance | Resident weights and code in OS-owned physical memory; survives runtime restart and kexec | process address space |
| Request (inference domain) | Unit of scheduling, KV ownership, accounting, cancellation, isolation | process/thread, cgroup |
| Job (training domain) | Step/microbatch, optimizer state, checkpoint | training process |
| Task | Actual hardware work: one GPU step, one CPU tokenization, one NIC send | thread |

Removed: user processes, fork/exec, the user/kernel boundary, POSIX, the Linux
scheduler as policy maker (kthreads stay on housekeeping cores for drivers),
demand paging/swap/page cache for model state.

Kept: Linux drivers and hardware mechanisms (page tables, IRQ, PCIe, IOMMU,
DMA, NVMe, NIC, a modified nvidia.ko + GSP firmware).

User-mode support code (syscall entry and table, exec, user address spaces,
signal delivery to user space) is deleted from the source, not fenced off
(quote 26).

### Page tables (quote 21)

Page tables cannot go: x86-64 long mode requires paging, arm64 without the MMU
treats memory as device memory (no caches), DMA needs IOMMU/SMMU mappings, and
the GPU has its own MMU managed by nvidia.ko/GSP. What goes is Linux's
*process* memory management: VMAs, demand paging, swap, page cache for model
state, COW, rmap/LRU, THP compaction, NUMA balancing. ModelOS keeps one static
kernel mapping built at boot (1 GiB/2 MiB pages for weights and KV regions) and
never changes it in the steady state.

### Defining property and naming (quotes 21, 24)

The defining property is architectural, not an instruction count: **the
service runs in ring 0, and the system has no traditional process abstraction
and no virtual-memory abstraction.** Whether some Linux instruction executes on
a serving core is an implementation detail, not the claim.

Two precise statements keep this defensible:

- "No virtual-memory abstraction" means one static address space: no
  per-process address spaces, VMAs, `mmap`, demand paging, swap or COW. It
  does not mean no page tables; those are a hardware mechanism (see above).
- "No process abstraction" means no user processes, and the model service is
  not a process: its execution units are Request/Job/Task. Reused drivers
  (nvidia.ko in particular) still create kthreads and workqueues, so Linux's
  internal `task_struct` and scheduler survive as driver plumbing on
  housekeeping cores. The kernel lane's inventory (K5) states exactly what
  remains. The driver may be modified (quote 26), so these dependencies
  are removable work, not fixed constraints.

Against UKL this is the dividing line: UKL keeps Linux's process and
address-space machinery so unmodified applications run in ring 0 (to be
confirmed against the UKL paper); ModelOS removes those abstractions and
replaces them with model objects.

Naming: the property above is what reviewers know as a unikernel or library OS
(Unikraft, OSv, MirageOS also run in ring 0 in one address space without
processes), while "bare metal" usually reads as "no OS underneath" (AEG,
IREE bare-metal) or "no hypervisor" (cloud). If "bare metal" stays in the
name, the paper must define it in the first paragraph as exactly this
property. Working name: ModelOS.

## 3. Claims (each needs OS-level ownership)

| | Claim | Measured by | Confidence |
| --- | --- | --- | --- |
| C1 | Request is the scheduling and resource unit; one scheduler for the whole machine (cores, IRQs, memory bandwidth, GPU queues, NIC queues) | P99 and machine utilization under mixed inference + training/background load, vs tuned Linux | medium |
| C2 | Model state is an OS object whose lifetime is independent of processes and kernels (weights, compiled code, prefix/KV in reserved physical memory, mapped directly to CPU and GPU, kept across runtime crash and kexec upgrade) | upgrade/recovery time; extra KV capacity on unified memory → goodput | higher |
| C3 | Load-time compilation is the protection boundary: request isolation inside one privileged address space by generating and checking the megakernel's KV accesses | isolation under fault injection; check overhead | medium |

Steady-state throughput gains mostly come from megakernels; report them, but
separate them from the OS contribution through ablation.

## 4. Implementation

```text
Offline Image Builder (ordinary Linux)
  model → megakernel + prefill kernels (mature megakernel compiler)
        → memory layout + resource contract → Model Image
                  │
                  ▼
ModelOS node (Linux source fork, booted directly, no user space)
  Rust ModelOS Core (Rust for Linux): Instance/Request/Job, scheduler,
     KV arena, admission/cancel/accounting, isolation checks
  GPU execution: persistent megakernel + request queue
     submission: ModelOS submits the load-time-compiled kernels itself
     through a modified NVIDIA driver (no libcuda, no CUDA user space)
  Kept Linux: mm/page tables, IRQ, PCIe/IOMMU, NVMe, NIC,
     modified nvidia.ko built in + GSP firmware (CONFIG_EXTRA_FIRMWARE)
                  ▲  token protocol (in-kernel TCP; RDMA later)
External Linux gateway: TLS, auth, tokenization, load balancing, monitoring
```

### Megakernel backend (quote 21: a mature project, not GPUOS)

GPUOS is an operator-fusion persistent kernel for small PyTorch ops, not an LLM
megakernel compiler. Candidates, to be checked by the research lane:

- **Mirage MPK** (OSDI '26): compiles LLM inference into a megakernel; the most
  complete open LLM megakernel compiler found so far. Support for sm_120
  (RTX 5090) and sm_121 (GB10) is **unverified**.
- Hazy Research ThunderKittens low-latency megakernels (Llama-1B class);
  research code, H100/B200 focused (**unverified** for sm_120).
- Fallback that certainly runs on both platforms: FlashInfer/cuBLAS kernels
  under CUDA Graph (the vLLM/SGLang path), or ggml-cuda.

### Steps

| | Deliverable | Pass criterion |
| --- | --- | --- |
| M0 | Literature numbers (research lane) + trimmed kernel booting in a VM (kernel lane) | decide the lead claim and the GPU path |
| M1 | Rust Core + mature megakernel backend on ordinary Linux user space, no vLLM; serves Qwen3-0.6B/8B with batching, cancel, streaming | real service; this is also the key ablation baseline |
| M2 | Trimmed Linux, no user space, same Core, GPU work submitted by ModelOS through the modified driver | net OS-layer effect vs M1 |
| M3 | KHO state preservation + C3 checks | C2/C3 data |
| M4 | Training domain + 4-Spark failover + soak | production capability |

## 5. Evaluation

- Platforms: RTX 5090 for C1 and C3 overhead (short step times make jitter
  visible); DGX Spark (GB10) for C2 and unified memory; 4 Sparks for failover.
- Workloads: Qwen3-0.6B, Llama-3.2-1B, Qwen3-8B on 5090; Qwen3-30B-A3B MoE on
  Spark; BurstGPT trace replay; background LoRA fine-tuning.
- Baselines: vLLM V1, SGLang, TRT-LLM; Linux + MPK; **Linux + the same Core +
  the same megakernel** (most important); tuned Linux (isolcpus, nohz_full,
  SCHED_FIFO, cgroups); Caladan-style core reallocation for C1;
  ServerlessLLM/BlitzScale for C2; LithOS for colocation if code is available.
- Headlines: H1 (C1) X% more machine for background work at the same P99 SLO
  than tuned Linux; H2 (C2) upgrade/recovery from minutes to seconds plus Y%
  more KV capacity on Spark.

### Motivation numbers (quote 22: look up first, measure only the gaps)

| Motivation point | Literature source to extract | Own measurement only if |
| --- | --- | --- |
| Small-model decode is dominated by launch/framework gaps | MPK, Hazy megakernel blog, CUDA Graph studies | no published per-token breakdown on sm_120 |
| OS share after tuning is small; interference is the real cost | UKL base model (+1.6% Redis), Lupine, Blink interference, IX/Shinjuku/Caladan | no LLM-specific OS-share number exists |
| Unified memory states differ; capacity is lost | arXiv 2610.20354 (GB200/GH200/GB10 microbenchmarks), vendor docs | page-cache duplication on GB10 is not documented |
| Restart costs minutes | vLLM/SGLang startup reports, ServerlessLLM, BlitzScale | no number for the exact model/platform |

## 6. Related work boundaries

See [related-work.md](related-work.md).

## 7. Risks

- After tuning, Linux may already flatten P99, removing C1 (then lead with C2).
- Submitting work through a modified NVIDIA driver on sm_120/sm_121 is
  unproven: tinygrad shows submission without libcuda is possible, not that
  the port is small.
- RTX 5090 VFIO passthrough has a reported FLR reset bug (GPU unresponsive after
  VM shutdown until host reboot), so GPU-in-VM iteration on a shared host is
  risky; GPU bring-up is planned on a dedicated bare-metal host instead.
- Engineering scope; venue timing (OSDI '27 is likely too early).

## 8. GPU bring-up by record and replay (quotes 32-34)

ModelOS needs four things from the GPU stack: (1) GSP boot and GPU
initialization, done by RM, which is already built into the kernel; (2) a
context: a sequence of RM alloc/control calls (client, device, address space,
channel, GPFIFO, compute object); (3) cubin loading; (4) launches (QMD,
pushbuffer methods, doorbell). libcuda only does (2)-(4).

With a persistent megakernel, (2)-(4) happen once: after the single launch the
runtime only writes request descriptors to a GPU-visible queue. That one-time
bring-up is recorded on the full stack and replayed by ModelOS, extending
load-time specialization from the model to the driver: the Model Image holds
compiled cubins, the recorded and symbolized bring-up, and the weight layout.

Two recording levels are tried in parallel:

| Level | Recorded | ModelOS keeps | Expected trade-off |
| --- | --- | --- | --- |
| L1, RM API | libcuda's ioctls on `/dev/nvidia*` (alloc/control/map) plus the pushbuffer, GPFIFO and QMD bytes it writes through its mappings | RM inside the kernel; no libcuda | Fastest to work; tied to driver 615.78.08 and this GPU/VBIOS |
| L2, GSP RPC + MMIO | RM-to-GSP RPC messages, register accesses and the memory RM sets up during bring-up | a replayer plus the GSP firmware; most of RM removed | Smallest stack and strongest claim; GSP replies carry dynamic data, so the replay is the most fragile |

Replay is symbolic, not a byte-for-byte tape: handles, GPU virtual addresses,
channel IDs and values returned by RM or GSP become symbols that later calls
reference. Recording happens in a stock Linux guest on g485 (driver 615.78.08
built from source); every ModelOS run is a fresh guest boot, so the GPU starts
from reset and no live context has to cross kexec.

Closest prior work: GPUReplay (ASPLOS '22) records GPU executions on a full
stack and replays them with a ~50 KB replayer on integrated mobile GPUs and
fixed inference graphs. ModelOS differs in the device (discrete NVIDIA GPU with
GSP firmware), the workload (dynamic serving; only bring-up is replayed and a
persistent megakernel serves requests) and the role of the recorded state (an
OS object that can be kept across kexec, claim C2). Checkpoint/restore
(`cuda-checkpoint`) and VFIO device-state migration need the vendor driver at
restore time and are comparison points, not the mechanism.

A third path is tried as well (quote 35):

| Path | How | Open question |
| --- | --- | --- |
| K, Linux boot then kexec | A guest boots stock Linux with the full NVIDIA stack, prepares weights and cubins (and optionally the GPU context) in memory preserved with KHO, then kexecs into the ModelOS kernel-only image. K1: normal kexec with device shutdown; ModelOS's built-in RM re-initializes the GPU. K2: kexec without tearing the GPU down; ModelOS tries to adopt the running GSP and context. | Whether GSP can be re-booted without a bus reset (K1) and whether RM can attach to a running GSP at all (K2); no prior source shows NVIDIA state surviving kexec |
