# Plan self-review

The hypothesis is a causal component question, independently contradicted if
lower polling cardinality fails to improve command/client latency. Existing
GPU time plus all-thread polling is not itself proof. Both OS profiles receive
the identical cubin per condition, so a common win remains an engine/adapter win.
The Linux baseline engages the exact same service and retained GPU resources.

Block-leader broadcast needs a CTA barrier before shared serial consumption
and a barrier after the step before shared serial reuse. Every thread must join
both barriers, including probe commands. All 170 CTAs remain concurrently
resident as in the frozen launch; no new cross-CTA scheduling assumption is
introduced. Host/system acquire/release and existing grid barriers are retained.

The fixed token/serial/checkpoint oracle is independent of the optimization.
The candidate must pass source-side full/continuation controls before kexec as
well as external receiver tests. N3 is mechanism evidence, not tail qualification.
Measurements have the same diagnostics, client, capacities and receiver images.
Source-cubin compilation/header availability is setup, not a result. Preflight
failures remain raw. No scope or baseline blocker found; fresh independent
review is unavailable under the explicit no-agent rule.

CUDA's warp coalescing means 54400 participating threads is not 54400 independent
PCIe transactions; no transaction-count reduction is asserted. The proposed
change reduces polling warps and blocks peer lanes until broadcast. We retain
system-scope acquire/release and use documented block synchronization; no cache
operator is weakened. References: [NVIDIA PTX acquire/release model](https://docs.nvidia.com/cuda/parallel-thread-execution/),
[CUDA writing SIMT kernels, memory coalescing](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html).
