# Mechanism proposals for Claude

Machine/date underlying measured arithmetic: **g485 RTX 5090 VFIO,
2026-11-01 UTC, driver 615.78.08**, detailed versions in the linked runs.
This ranking is a proposal, not an adoption decision or measured ModelOS gain.

The strongest observed B1 serving control is now SGLang/Triton (757.31 token/s
on 128/128). Its dedicated profile is 84.46% GPU activity and 15.54% gaps across
prefill plus decode. GPU step annotations further isolate **31 decode steps**:
94.73% GPU activity and 5.27% gaps. Thus decode gap deletion caps at **1.0556x**,
and measured decode-copy execution deletion at **1.00195x**. These measured
decode ceilings take precedence over the mixed request's 1.184x gap ceiling
and the earlier vLLM-only 1.389x diagnostic discussed below.

For a fraction `f` of baseline critical-path time improved by factor `r`,
`speedup <= 1 / (1 - f + f/r)`. Reaching 1.3x by eliminating one component
requires `f >= 1 - 1/1.3 = 23.077%`. Fractions must come from the strongest
matched Linux baseline, not from eager or the functional L1 implementation.
Additive CPU profiler durations are not critical-path fractions.
The profile-local bounds cover first through last GPU activity, including an
initial request forward. They exclude outer HTTP work and delivery, and mix
prefill/decode. They motivate kernel work but do not mathematically rule out
a 1.3x change at a different end-to-end boundary. That requires matched,
uninstrumented serving measurements and correlated request/profile timestamps.

## Ranking and falsifiable arithmetic

| Priority / candidate | Ceiling and current evidence | What must be built and measured | Expected gain per effort / 1.3x alone |
| --- | --- | --- | --- |
| 1. Efficient parallel kernels, fused/merged per shape class | SGLang's measured decode GPU fraction is 94.73%. With gaps fixed, 1.3x requires 24.36% less GPU time; a 20% GPU-time reduction gives only `1/(0.05268+0.94732*0.8)=1.234x`. L1 spends 79.75% in layers and 20.05% in head, but is a different functional core. | Numerically qualify efficient SM120 kernels; the tested custom candidate currently fails. Distribute work across SMs, preserve numerics, compile B1/B4/B16/B64 shape classes; compare same kernels under Linux and ModelOS. Measure layer/head time, DRAM transactions, register/shared-memory pressure and end-to-end SLO. | Highest immediate engineering value because present L1 parallelism is insufficient; medium/high effort, uncertain payoff versus tuned kernels. **Potentially >1.3x versus L1; unknown versus tuned servers.** Do not claim an OS contribution for this gain. |
| 2. Persistent decode + device sampling / request queue | The strongest B1 decode profile's ideal gap-deletion ceiling is **1.0556x**. Reaching 1.3x with zero gaps still requires 18.80% less GPU time. Removing all L1 sampling buys only 1.002x; its launch already persists. | Parallel persistent workers, device token feedback and argmax, request/cancel handling, device/host timestamp correlation; graph-replay and graph-plus-persistent controls with identical kernels and sampling. Measure productive GPU work versus polling, queue latency, first token and CPU/token. | Low/medium incremental effort after good kernels exist; useful for CPU/token and latency, but **cannot plausibly reach 1.3x alone at the observed strongest B1 decode point**. Treat combined gains as overlapping, not multiplicative. |
| 3. Batching/token scheduling on model objects | Eager 128/128 moves from 96.74 token/s at B1 to 5605.03 at B64, but tuned servers already batch. For a memory-bound model, weight bytes per output token ideally decrease from `W` to `W/B`; the attention/KV work does not. | Request queue sharing the same shape-specialized core; prefill/decode budget and admission chosen against real arrival traces. Compare vLLM/SGLang defaults and each engine's tuned budget, then same-core Linux. | Strong practical serving impact, medium effort. **1.3x possible at overload or poor batching, not established versus the tuned baseline.** Require same P99/SLO, no hidden rejects or waiting outside the boundary. |
| 4. OS KV placement and prefix sharing | BF16 KV is `2*28*8*128*2 = 114688 B/token` (112 KiB); 256 tokens/request use 28 MiB. B64 uses 1.75 GiB, so this short suite does not approach 32-GiB capacity. Sharing a 128-token prefix across 64 requests saves `63*14 MiB = 882 MiB`. FP32 L1 KV costs twice as much. | Model-owned arenas and prefix identities/refcounts, correct invalidation and cancellation, hot-tier placement; compare existing radix/APC with identical prefix distribution and memory budget. Sweep context and batch into actual eviction/spill. Measure capacity, reuse hit rate, TTFT, DRAM and PCIe bytes. | Medium/high effort. Capacity gains need pressure; physical sharing alone does not remove each query's attention over the prefix. **Cannot plausibly give 1.3x by capacity on this short, resident profile.** Long-context/prefix-heavy goodput remains a separate hypothesis. |
| 5. Mixed inference + background LoRA | At fixed inference SLO, let measured feasible baseline training rate be `R` and genuinely reusable idle fraction be `u`; the ideal extra training work is bounded by `u * standalone_training_rate`, not by NVML utilization. A 1.3x training improvement requires at least `0.3R` extra completed, correct updates without losing inference goodput. | Real backward/optimizer steps, low-priority tiles or preemption points, mutable-weight/version ownership, SLO admission; compare strongest Linux overlap/stream control using identical math. Count completed training tokens/updates and check reference gradients/weights. | Potential OS-level C1 contribution, highest effort and currently unmeasured. **No independent 1.3x claim supported.** A resident spinning kernel can eliminate the supposed spare capacity. |
| 6. Remove GPU-path copies | Weights (1,192,235,008-byte flat image) load once outside warm timing. L1 already retains weights/KV/scratch on GPU. Deleting a 4-byte output ID transfer saves its measured API/synchronization cost, not a recurring 1.19-GB weight copy. If measured critical copy fraction is 0.02, the ideal ceiling is 1.0204x. | Keep token feedback on device; map only required queue descriptors; trace actual H2D/D2H/D2D sizes and DMA time, including driver bounce buffers. Compare shared pinned queues with identical kernels and output transport. | Low effort where copies exist, low short-model ceiling. **Cannot plausibly reach 1.3x alone unless measured critical copy/sync time exceeds 23.08%.** Unified-memory copy elimination needs a GB10 experiment; no 5090 result proves it. |

The KV numbers above are layout arithmetic from the checkpoint dimensions,
not measured DRAM traffic. Likewise 10x kernel improvement and hypothetical
time fractions are sensitivity inputs, not forecasts. Recompute rankings from
the normal-server and optimized-kernel trace summaries before allocating major
implementation effort.

The measured vLLM graph profile now puts a number on the persistent-queue
hypothesis: 71.99% GPU activity and 28.01% gaps yields a profile-local absolute
ceiling of 1.389x. To achieve 1.3x by gap removal alone requires eliminating
82.4% of those gaps. This is already close to the ceiling, and profiling
increases host/gap time; the uninstrumented ceiling may be lower. Copy execution
is only 1.951 microseconds per 2098-microsecond profiled forward, giving a
1.00093x deletion ceiling. This moves copy removal behind persistent execution
and fusion for this machine/profile. The optimized Linux research kernel's
~933 decode token/s is not an eligible win: its golden-token check failed.

Conversely, holding that profile's gaps fixed, fusion alone must remove at
least `0.23077 / 0.71993 = 32.05%` of GPU activity time to reach 1.3x overall;
that requires approximately 1.472x faster GPU work. A 20% reduction of GPU time
would yield only `1 / (0.28007 + 0.71993*0.8) = 1.168x`. This is the
shape-class kernel target to measure, rather than assuming fewer launches are
automatically sufficient.

For a LoRA policy allowed to use only the measured vLLM gaps, the optimistic
total background budget is 28.01% of the profiled wall time, or at most
`0.2801 * standalone_training_rate` before switching/interference costs.
This is a ceiling for that gap-only policy, not extra progress over Linux:
Linux may already exploit those intervals. Overlap within active inference
kernels needs SM/bandwidth measurements and a fresh tail-latency check. The
profile's gap inflation makes even the 28.01% budget optimistic.

For the stronger SGLang mixed-prefill/decode point, fusion alone must remove
27.32% of GPU activity time (1.376x faster GPU work) if gaps stay fixed; with
zero gaps it still needs 8.93% less GPU work. The annotation-separated decode
point is the more direct persistent-decode control: 24.36% less GPU time
(1.322x faster GPU work) with gaps fixed, or 18.80% less GPU time after all
gaps vanish. Thus persistent decode belongs with kernel improvements. The
gap-only background LoRA budget tightens to at most **5.27%** of standalone
training progress in the decode window (15.54% across the mixed request),
before switching costs, existing Linux overlap and fragment size constraints.

The measured B1 eager DRAM range reads 1,192,013,312 bytes and writes 1,164,800
bytes per forward. This independently identifies weight traffic as the dominant
DRAM volume in that control. It does not give the vLLM kernel's exact traffic or
prove an OS-managed KV placement benefit. The copy-removal proposal must target
actual transport/synchronization, not misclassify these VRAM reads as host copies.

The strongest server's decode trace attributes 0.997211 ms/step, or 74.277% of
the decode window, to 113 cuBLAS GEMV executions. Only speeding that class
requires about **1.451x** faster GEMV to reach 1.3x overall. Deleting all listed
RMSNorm, activation, QK norm, RoPE and KV-store kernels has an optimistic
**1.134x** ceiling, so fusing only those operations cannot supply 1.3x alone.
Measured symbols/totals are in the [breakdown](breakdown.md). This sharpens
priority 1 toward efficient weight-streaming matrix-vector work and its
surrounding fusion, with shape-class batching already represented in the
external controls. Kernel-class sums overlap in general; ceilings remain
optimistic and must be checked by uninstrumented end-to-end execution.

## Decisive comparison

First establish numerically qualified efficient SM120 kernels. The
[graph/persistent report](graph-controls.md) proposes the matched graph off/on
by persistence off/on comparison under both Linux and ModelOS. This separates
kernel quality, reduced host entry, their interaction, and OS ownership. Keep prompt IDs, precision,
sampling, output length, KV policy, workload arrivals and measurement boundary
fixed; include the network/gateway boundary for the serving claim.

For the primary goal, select the highest sustained goodput meeting the declared
tail SLO from the separately tuned vLLM/SGLang/TRT controls. A 1.3x win over eager,
a single-CTA functional decoder, an unsupported engine, or a Linux server with
CUDA graphs deliberately disabled does not satisfy the goal. With current
evidence, the 1.3x OS claim remains **unproven**.
