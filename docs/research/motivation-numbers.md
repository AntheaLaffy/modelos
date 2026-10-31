# Motivation numbers and their limits

Audit: 2026-10-31 UTC. **V** means read in the primary paper, original incident
report, official documentation, or source. It does not mean reproduced locally.
**S** means secondary-only; no S-only number is used as a design premise here.
Values retain the authors' units and precision. A missing result is recorded as
missing, rather than inferred from a related benchmark.

## Small-model decode: what is already measured

| Evidence | Exact conditions and result | What the result establishes |
| --- | --- | --- |
| V: [Hazy Research, “No Bubbles,” setup and launch-overhead discussion](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) | Llama-3.2-1B, actually 1.24B parameters, BF16, batch one, 32 prompt and 128 generated tokens, no speculative decoding. H100: vLLM/SGLang achieve at most 50% of memory bandwidth; the megakernel achieves 78%. Authors report over 1.5× speedup over the best baseline. | A real optimized-serving comparison, but bandwidth utilization is not GPU busy time or Linux overhead. |
| V: same article, dummy-kernel experiment | Approximately 2.1 µs per ordinary CUDA stream launch versus approximately 1.3 µs under CUDA Graph replay. These are author-reported approximate values. | Graph replay reduces launch gaps but does not eliminate them. Neither value is a syscall-time measurement. |
| V: [TaxBreak, §IV setup, §V-C/Fig. 8](https://arxiv.org/html/2603.12465v1) | H200, Llama-3.2-1B, BF16, batch one, sequence length 512, **eager** PyTorch 2.10 / Python 3.13 / CUDA 12.6: host orchestration totals 102.13 ms for ten decode steps. Exact arithmetic gives **10.213 ms/step (derived here)**. | A useful eager-framework measurement, not the residual after graph/compiled/megakernel tuning. The paper's HDBI index is not an OS percentage. |
| V: TaxBreak, Table III | Median null-kernel launch floor: H100 4.578 µs; H200 4.452 µs. | A different launch protocol from Hazy's experiment. Do not average the two or attribute either entirely to Linux. |
| V: [Mirage MPK, §6.2–6.3/Fig. 9](https://arxiv.org/html/2512.22219v2#S6.SS2) | A100/H100/B200, BF16, offline generation, 64 input and 1024 output tokens, maximum batch sizes 1–16. At batch one, 1.0–1.7× over the best of SGLang/vLLM across evaluated model/GPU combinations. | Host avoidance remains useful in some cases, with near-parity in others. The headline over native PyTorch is a different comparison. |

**Missing:** a published, matched measurement for a complete 0.6B–1B service
that separates GPU execution, graph replay gaps, framework/host work, and Linux
syscalls/scheduler/IRQs, both before and after tuning, on RTX 5090 or GB10.
No defensible “OS contributes X% per token” number was found. GPU-idle time can
include dependencies, communication and queue starvation; CPU time can overlap
GPU work. Their sum is not automatically a latency decomposition.

## CPU interference after tuning

[Blink](https://arxiv.org/html/2604.07609v1), §2.2/Table 1, uses warmed vLLM,
Llama-3-8B on H100, ShareGPT v3, offered load **7 requests/s**, and enabled CUDA
Graphs. With the stronger `pbzip2` interferer, throughput changes from **7475 to
1961 tokens/s**, and the authors report **up to 139× P99 TTFT inflation**. **V.**
This is an 8B interference result, not a small-model Linux-cost percentage.

Blink §3.2/Table 3 dedicates **six physical cores** to vLLM and keeps `pbzip2`
off those cores. With Poisson arrivals at **12 requests/s** over **60 s**:

| Metric | Isolated | Interference | Evidence |
| --- | ---: | ---: | --- |
| P99 TTFT | 22409.94 ms | 23968.67 ms | V: Table 3 |
| P99 TPOT | 162.57 ms | 192.45 ms | V: Table 3 |
| P99.9 ITL | 16.45 ms | 21.44 ms | V: Table 3 |
| Mean decode throughput | 2780.60 tokens/s | 2274.77 tokens/s | V: Table 3 |

The pinned experiment is already heavily queued; its absolute TTFT must not be
compared directly with a low-load decode microbenchmark. Pinning mitigates
scheduler contention but leaves shared caches and memory bandwidth. The source
contains inconsistent CPU core counts between its hardware table and pinning
discussion, so these are author results requiring artifact clarification.
It does not isolate the incremental benefit of a new OS from dedicated CPUs,
NUMA placement, cache partitioning, huge pages and a native serving frontend.

## Unified memory: allocation and access path matter

All empirical values in this table are **V**, from
[“Dissecting Unified Memory…”](https://arxiv.org/html/2610.20354v1), the named
section/figure. GB200 and GH200 have GPU HBM plus CPU memory; GB10 shares LPDDR.
These measurements must not be copied onto GB10.

| Operation and location | GB200 | GH200 | Conditions |
| --- | ---: | ---: | --- |
| STREAM triad, GPU-local memory, §V-A/Fig. 2 | 3963 GB/s | 3165 GB/s | 1 GiB working set; median useful bandwidth |
| Same triad, GPU accessing host-mapped memory | 304 GB/s | 345 GB/s | Same test, different placement/path |
| Explicit H2D / D2H copy, §V-B | 211 / 193 GB/s | 130 / 67 GB/s | 1 GiB |
| Managed prefetch CPU→GPU / return, §V-B | 115 / 75 GB/s | 42 / 18 GB/s | 1 GiB; not a streaming-load bandwidth |
| GPU streaming read, §V-C/Fig. 3 | Device 4582; cold CPU-initialized managed 14.1; prefetched 4606; reused 4504 GB/s | Device 3128; cold 9.9; prefetched 3121; reused 3105 GB/s | 256 MiB; state of the same allocation changes the path |
| Managed read at 125% of CUDA-visible capacity, §VII-A | Prefetched 968; reused 1214 GB/s | Missing | Oversubscription; compare only within this experiment |

The body specifies binary working-set units; the abstract uses looser “GB/MB”
labels. Values above follow the body. **GB10 does have a limited published
placement experiment:** §V-C/Fig. 4, **256 MiB** streaming, explicit allocation
**187 GB/s**, managed cold/prefetched/reused **154 / 150 / 155 GB/s**. **V.** The
authors label it validation, rather than their main architectural comparison.
It does not show GB200's dramatic cold-migration penalty. A complete GB10
copy/handoff/ATS decomposition remains **missing**.

NVIDIA specifies **128 GB** unified LPDDR5x and **273 GB/s** memory bandwidth
for the original DGX Spark. This is a **V vendor specification**, not measured
application bandwidth or usable KV capacity.
[Hardware guide, component descriptions](https://docs.nvidia.com/dgx/dgx-spark/hardware.html#component-descriptions).

NVIDIA's [Spark CUDA porting guide, GPUDirect RDMA](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/porting/cuda.html#gpudirect-rdma)
states that device allocations from `cudaMalloc` cannot be coherently accessed
by CPU/peripheral devices on Spark. Host allocations have different semantics;
GPUDirect RDMA, `nvidia-peermem`, dma-buf and GDRCopy are unsupported. **V.**
“One physical memory” therefore does not establish interchangeable allocation
types or a working Blink-style NIC-to-device path.

For systems with hardware-coherent full unified-memory support, ATS can use
host page tables for system allocations. Device allocation and managed-memory
placement remain separate cases. **V:**
[CUDA Programming Guide, Unified Memory / hardware coherency and ATS](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html).
A measured, causal ATS-versus-SMMU latency/bandwidth decomposition on GB10 is
**missing**. Do not present removal of an assumed stack of translation tables
as an established speedup.

### Weight duplication and KV capacity

File-backed/mapped weight pages and a separately allocated model tensor can
coexist during loading. Whether the file cache is retained, reclaimable, or
avoided depends on the loader and allocation path. This survey found no primary
source establishing a universal permanent **2× weight footprint** on Spark,
or a fixed number of extra KV tokens obtained by deleting Linux. Both are
**missing**. The cold-start study below explicitly distinguishes warm OS buffer
cache from storage reads.

An original [GB10 allocation-accounting report, “Reproduction” and results](https://forums.developer.nvidia.com/t/gb10-cudamalloc-memory-is-not-charged-to-the-process-or-its-cgroup-so-the-oom-killer-and-container-limits-cant-stop-a-unified-memory-freeze-580-17/387182)
reports that an **8 GiB** `cudaMalloc` allocation under a **4 GiB** cgroup limit
increased cgroup charge by **0.10 GiB**, while available memory fell **8.74 GiB**.
The reporter names driver **580.173.02** and kernel **6.17**. **V: original issue
report, not NVIDIA confirmation or a reproduced finding.** It motivates correct
accounting, not a universal kernel version or capacity claim.

For ModelOS, usable KV memory is physical capacity minus weights, activations,
scratch, graphs, driver/firmware reservations, networking, kernel and safety
reserve. On shared physical memory, adding `cudaMemGetInfo` free space to Linux
`MemAvailable` would double count capacity. A target-model capacity figure
remains **missing**, and should not be inferred from marketing memory size.

## Cold start, restart and upgrade are different events

| Boundary | Published result, conditions | Primary location / evidence |
| --- | --- | --- |
| Complete engine/container initialization | Llama-3.1-8B on **H100 80 GB HBM3**: Ollama **4.38 s**, SGLang **21.68 s**, vLLM **87.28 s**, TensorRT-LLM **124.48 s**. Engine versions respectively 0.9.6, 0.4.9, 0.9.2 and 1.0.0rc0. | V: [SwapServeLLM, §5.1–5.2/Fig. 2](https://radostin.io/files/stoyanov-canopie-hpc-2025.pdf). These historical configurations are not current-engine universal startup times. A100 is used elsewhere in the paper. |
| Model-start latency inside an autoscaling service | OPT-6.7B/GSM8K: ServerlessLLM **0.8 s average**, Ray Serve **12.1 s**, Ray Serve with cache **8.2 s**. OPT-30B: **7.5 / 213 / 199.2 s**, respectively. Cluster: four servers, four A40 GPUs each, Ethernet and local SSD caches. | V: [ServerlessLLM v2, §7.1 and §7.4/Fig. 13](https://arxiv.org/html/2401.14351v2). Cache placement and queue/resource pressure affect this metric; not a fresh OS/process boot. |
| Live scale-out with already serving replicas | A 24B model scaled to six prefill instances on cluster A: **1200 ms** versus **about 2000 ms** for AllCache (author approximation). Cluster A: four servers with eight A800 80 GB each, NVLink and RDMA. | V: [BlitzScale v2, Table 1, §6.3/Fig. 21](https://arxiv.org/html/2412.17246v2). Not a cold standalone startup; execution overlaps layer distribution. |
| CUDA Graph construction only | Qwen3-235B-A22B: `torch.compile` piecewise **106.6 s**, breakable graph **27.7 s**; GLM-5.2 **183.1 / 35.2 s**. Tensor parallelism across four GB300 GPUs, 42 batch shapes; excludes weight loading and kernel JIT. | V: [SGLang, Breakable CUDA Graph, graph-build benchmark](https://www.sglang.io/blog/breakable-cuda-graph). Do not label these total cold-start times. |
| Weight-load stage, warm page cache | Small models **0.5–1 s**, 16B model nearly **5 s** (author approximate range). | V: [Breaking the Ice, weight-loading analysis](https://arxiv.org/html/2606.07362v1). Warm Linux buffer-cache loading is explicitly not a cold-storage load. |
| Engine upgrade with persistent GPU/KV state across kernel replacement | **Missing** for vLLM, SGLang and TensorRT-LLM in the inspected primary sources. | KHO/LUO and CUDA checkpoint semantics are covered in [feasibility](feasibility.md); none supplies this end-to-end result. |

The [TensorRT-LLM startup-metrics documentation](https://nvidia.github.io/TensorRT-LLM/llm-api/index.html#startup-metrics)
provides illustrative log fields; those example values are not a comparable
benchmark. “Restart time” must specify whether weights, CUDA context, graph
executables, KV, network sessions and in-flight requests survive.

## Cross-request KV exposure: primary incident and advisories

**The claimed Cloudflare report exists and is dated 2026-10-26.**
[Cloudflare's remediation report](https://blog.cloudflare.com/kv-cache-exposure-remediation/),
“What happened” and impact sections, describes **155 affected GLM-5.3 responses**
between **August 27 and September 9**. All affected prompts exceeded **681280
tokens**, the prefill allocation limit, while the configured maximum context
was **1048576 tokens**. A rejected prefill could reach decode with unpopulated
KV slots containing stale data. The report does not say all SGLang services or
all Cloudflare models were affected. **V.**

The [SGLang team's same-day technical account](https://www.lmsys.org/blog/2026-10-26-cf-security),
“When is a slot actually free?” and remediation discussion, additionally
describes in-flight RDMA writes after cancellation/reuse. Checking addresses
alone cannot establish lifetime safety: an old transfer can target a newly
assigned slot at a valid address. **V.**

| Advisory | Actual scope | Evidence |
| --- | --- | --- |
| CVE-2025-25183 | Predictable prefix-cache hashes can corrupt subsequent responses; Python 3.12 is relevant to the reported collision. Affects vLLM before **0.7.2**, fixed in **0.7.2**. This is an integrity advisory, not proof of a recorded prompt-disclosure incident. | V: [vLLM original advisory, affected/patched versions and details](https://github.com/vllm-project/vllm/security/advisories/GHSA-rm76-4mrf-v9r8). |
| CVE-2026-116176 / GHSA-vfp2-c8pq-v6h6 | Request-controlled routing in **P2pNcclConnector**, when explicitly enabled, can disclose KV tensors / cause SSRF. Affects **≥0.9.2, <0.24.0**; **0.24.0** removes the connector. This is a different mechanism from reading uninitialized KV. | V: [original vLLM advisory](https://github.com/vllm-project/vllm/security/advisories/GHSA-vfp2-c8pq-v6h6), details/version range; [CVE-linked GitHub advisory](https://github.com/advisories/GHSA-3r8v-vh9c-f8hq). The original advisory initially has no CVE field; the linked CVE record supplies the association. |

**Design implication (inference):** C3 needs explicit request/tenant ownership,
slot generations, bounds and initialization checks, and quiescence before reuse
or handoff. Rust CPU memory safety and a load-time CUDA verifier do not by
themselves prove asynchronous GPU/DMA lifetime safety.
