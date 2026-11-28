# ModelOS research evidence

Primary-source audit: **2026-10-31 UTC**. This lane reads literature, official
documentation, source code and original incident reports. It does not run
benchmarks, build kernels, operate GPUs, or change hosts. The operator's
the operator's instruction log (private) govern; the design suggestions below do
not change [the design](../design.md).

Later implementation evidence is tracked in the [project status](../../README.md),
[CPU acceptance](../../results/archive/docs/test-results/2026-11-01-summary.md), [GPU reports](../gpu-serve/README.md)
and [measured performance lane](../perf/README.md). This literature audit retains
its stated source-review date; later prototype progress does not retroactively
qualify a mature backend or establish the OS performance claim. The later
[design evaluation scope](../history/design-2026-11-01.md#where-a-win-can-come-from-and-what-counts-as-an-os-win-quote-46)
requires whole-path copy/launch/scheduling/TCP attribution and same-kernel/engine
OS controls, including prefill-heavy and CPU-offload workloads (quotes 46–47).
These are current evaluation directions, not new literature measurements or
accepted performance results.

## Index and evidence convention

| Document | Purpose |
| --- | --- |
| [Original references](../references/README.md) | Source exports, sizes, hashes and provenance; separate from audited research findings. |
| [Seed taxonomy](related-work.md) | Original related-work categories and verification labels; the detailed audit below supplies later qualifications. |
| [Competitors](competitors.md) | Every seed work: mechanism, hardware, actual author baselines, scoped numbers, code, target-GPU qualification; additional close precedents. |
| [Motivation numbers](motivation-numbers.md) | Decode/launch costs, CPU interference, memory paths, startup boundaries, KV incidents and advisories. |
| [Feasibility](feasibility.md) | Backend maturity, NVIDIA/Linux dependencies, submission without libcuda, Rust, KHO/LUO, reset and passthrough status. |
| [Own prior work](prior-work-bpf-gpu-server.md) | What BPFusion/bpf-gpu-server implemented, its bounded negative result and implications. |

**V** = read in a primary source, including an original author's report. It
means source verification, not local reproduction, correctness endorsement, or
target acceptance. **S** = secondary-only. **Missing/unknown/unqualified** is
intentional: no number or portability conclusion is invented. Numeric claims
carry source URLs and section/table/figure or source-file locations in the
linked records. Author approximations and arithmetic derived here are labeled.
Hardware and software versions are part of each result, not incidental metadata.

## The ten most decision-relevant findings

1. **The remaining OS fraction is unknown.** Small-model literature establishes
   host/framework and launch costs, but not the fraction attributable to Linux
   syscalls, scheduling and IRQs after graph/native-backend tuning on the target
   machines. [Hazy, launch discussion (V)](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
   and [TaxBreak, methodology and decode analysis (V)](https://arxiv.org/html/2603.12465v1)
   answer different questions. This is the main unresolved motivation number.
2. **Megakernel gains are not automatically OS gains.** MPK reports batch-one
   **1.0–1.7×** over the best SGLang/vLLM, with specified offline workloads;
   native PyTorch comparisons are separate. Its evaluated datacenter GPUs do
   not qualify either target architecture.
   [MPK §6.2–6.3/Fig. 9 (V)](https://arxiv.org/html/2512.22219v2).
3. **Ring-zero placement alone can have a small benefit.** UKL's Redis base
   improvement is **1.6%**; **26%** requires an application TCP shortcut. This is
   the clearest precedent for distinguishing architecture from co-optimization.
   [UKL §5.5/Table 6 (V)](https://dspace.mit.edu/server/api/core/bitstreams/c9e545ed-1486-42f4-be95-adf9ab11a3a3/content).
4. **CPU isolation is a real serving problem, with attribution limits.** Blink
   tests warmed, graph-enabled serving and core pinning; shared-cache and memory
   interference remain. Its large headline combines CPU avoidance, GPU control
   and DPU/frontend changes. It is not a measurement of “the Linux tax.”
   [Blink §2–3 and §6 (V)](https://arxiv.org/html/2604.07609v1).
5. **Unified physical memory is not a uniform allocation interface.** Spark's
   device allocations cannot be coherently accessed by CPU/peripherals; host
   buffers have different rules. GB200 HBM/path measurements cannot be reused
   as Spark LPDDR measurements. A universal permanent duplicated-weight size and
   extra-KV capacity are missing.
   [NVIDIA Spark CUDA guide, GPUDirect RDMA (V)](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/porting/cuda.html#gpudirect-rdma);
   [UM study §IV–VII (V)](https://arxiv.org/html/2610.20354v1).
6. **Cold-start literature already supplies useful numbers, but boundaries
   differ.** Historical full initialization for the same Llama model ranges
   widely by engine; ServerlessLLM's subsecond model starts and BlitzScale's
   live scale-out do not establish a full process/OS upgrade time. Consult the
   exact engine versions, hardware, cache and timing boundaries in the
   [startup table](motivation-numbers.md#cold-start-restart-and-upgrade-are-different-events).
   [SwapServeLLM §5/Fig. 2 (V)](https://radostin.io/files/stoyanov-canopie-hpc-2025.pdf).
7. **KHO and LUO are upstream infrastructure; GPU handoff remains unproven.**
   They preserve registered state through explicit participants. They do not
   by themselves preserve NVIDIA contexts, GSP state or graph executables.
   CUDA checkpoint instead copies memory and reconstructs resources.
   [Linux LUO, introduction/lifecycle (V)](https://docs.kernel.org/core-api/liveupdate.html);
   [NVIDIA cuda-checkpoint, functionality/limitations (V)](https://github.com/NVIDIA/cuda-checkpoint).
8. **The Cloudflare KV exposure is confirmed, and temporal ownership matters.**
   The original report records **155 affected responses**. Both incorrect
   admission bounds and stale asynchronous transfer/lifetime behavior are
   relevant; a valid address or Rust-safe CPU core is insufficient.
   [Cloudflare, impact and remediation (V)](https://blog.cloudflare.com/kv-cache-exposure-remediation/);
   [SGLang, slot lifetime (V)](https://www.lmsys.org/blog/2026-10-26-cf-security).
9. **The proposed VM path has concrete hardware blockers.** NVIDIA explicitly
   does not support GPU passthrough on Spark; a separate original report fails
   despite an isolated IOMMU group. The desktop Blackwell FLR defect has an
   NVIDIA-confirmed firmware cause, without a public universal fixed-version
   matrix found here.
   [Spark support, passthrough section (V)](https://docs.nvidia.com/dgx/dgx-spark/support.html#passthrough-virtualization-support);
   [NVIDIA mailing-list response (V)](https://lists.openwall.net/linux-kernel/2026/04/16/1488).
10. **The project's own closest experiment is negative for its stated claim.**
    bpf-gpu-server's same-executor comparison did not establish an ingress
    advantage. Capacity changes improved tail latency while worsening CPU/energy
    versus the official service in another comparison. This narrows the
    rationale for a fresh OS claim; it does not rule out a different ModelOS
    mechanism. [Original findings 78, 80, 81, tables/conclusions (V)](https://github.com/yunwei37/bpf-gpu-server/tree/58e4617122490a9ddbe509cf486a76ff254a6f8f/docs/findings);
    [detailed analysis](prior-work-bpf-gpu-server.md).

## Proposed design changes

These are evidence-based proposals for the implementation/design owner to
consider, not edits to the governing instructions or a prescribed task schedule.

- **Keep the architectural objective, refine the performance claim.** Treat
  request/instance ownership as the new abstraction; describe faster execution
  from a megakernel separately from the incremental OS benefit. The comparison
  against tuned Linux should use the same backend, model, precision, protocol,
  admission/capacity and request load. Existing literature supplies precedent
  numbers, not the missing causal residual.
- **Make backend portability a declared dependency.** MPK remains a credible
  mature-compiler candidate, but its published target list and current source do
  not establish the required ports. Hazy is narrower; Luce and other target
  demos are leads. GPUOS claims target execution but is expressly excluded as
  the project's backend by the operator. Preserve that choice while recording
  its relevant prior art. A few compiled kernels/graphs may be preferable to
  mandatory whole-model fusion; this is a design option, not a new constraint.
- **Replace a universal unified-memory diagram with per-platform contracts.**
  Distinguish GB10 shared LPDDR from GH/GB systems with HBM and CPU DRAM, and
  distinguish device/managed/system allocation and coherence. State which
  CPU/GPU mappings actually coexist. Avoid a fixed “three translations,”
  “weights always stored twice,” or fixed extra-KV headline without evidence.
- **Separate persistent bytes from live device state in C2.** Describe retained
  physical model state, engine restart, device-context restore and cross-kernel
  handoff as separate capabilities. LUO/KHO require explicit resource handlers;
  no source establishes NVIDIA GPU continuity merely by reserving RAM. Upgrade
  compatibility needs model/graph/driver metadata and ownership reconstruction.
- **Expand C3 from spatial checking to temporal ownership.** Model/KV access
  checking should account for slot generations, initialized regions, cancellation,
  outstanding GPU/RDMA users and acknowledgement before reassignment. State
  what trusted compiler, driver, firmware and native kernels can do. Rust and
  static compilation help but do not alone isolate arbitrary device code.
- **Treat Linux/RM reuse as an explicit retained interface.** Driver workers,
  DMA/PCI/IRQ, firmware loading and some process-mm assumptions are concrete
  source dependencies. tinygrad proves submission can avoid libcuda, not that
  the port is small or driver-free. LAKE uses a userspace proxy and does not
  validate loading libcuda into ring zero. Coordinate with the existing kernel
  lane's inventory; this survey does not prescribe a replacement kernel config.
- **Avoid making unsupported passthrough a prerequisite for the scientific
  design.** A standalone PCI function, IOMMU group and available KVM are
  insufficient GPU-assignment evidence on Spark. Desktop reset safety likewise
  depends on platform/firmware. Record these as platform dependencies, while
  leaving the implementation owner to choose a viable development path.

## Evidence still missing

The missing results are specifically: tuned small-model **OS-only** latency
attribution; GB10 copy/handoff and causal ATS/SMMU effects beyond the published
streaming-allocation comparison; measured
steady-state weight-cache duplication and resulting KV capacity; a mature
backend's accepted target ports; kernel-native GPU allocation/submission;
NVIDIA device-state continuity across kexec; and production training/isolation
acceptance. No experiment was performed to fill these gaps.

Some historical works' exact maximizing benchmark cells or current artifact
contents could not be established; their matrix entries say so. The Aegaeon
artifact index is S-only because its primary Zenodo record was inaccessible.
Open-source availability, a proposal, an author performance report and working
target hardware are deliberately separate evidence categories.
