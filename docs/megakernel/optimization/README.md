# DPS optimization (operator quote 49)

Optimize the pinned qualified DPS engine in place. Upstream stays at
`5bb05f54c1339a8d1ccc8968ca2278772f38b120`; no source or precision switch
replaces the reference. The operator target is 1.3 times 511.2, or
**664.56 output token/s** at 128 input / 128 output, B1.

Each experiment changes one named parameter relative to its recorded parent.
Every eligible result must independently pass all 320 short-reference tokens,
a warm 128/128 output, and all three timed 128-token outputs. Rates include
prefill and generated-ID delivery. All stock guests use **4 vCPU, 24 GiB,
Linux 6.12.113 and NVIDIA 615.78.08**, and hold the GPU flock for exactly
one experiment. Compilation is outside the GPU lock. No cross-batch
extrapolation is allowed.

The first fresh reference is **511.898 tok/s**, all numerical gates pass.
Configuration: 170 physical SMs, CLC enabled, 320 threads/CTA (8 compute,
1 load, 1 scheduler warp), 81,664 shared bytes, 32,768-byte stages,
2 weight stages, 1 scheduler stage, cluster size 1, FP16.
The three timing repeats, all IDs, extension/source hashes and actual launch
mode/grid are retained in [the result](reference/result.json); the
[guest manifest](reference/manifest.json) retains the actual machine shape,
PCI ownership and script hashes. The 0.14% difference from the previous
511.2 baseline is not an accepted optimization.

Launch/configuration experiments precede kernel work; kernel work precedes
batching unless the cumulative target is met. The full outcome table, winning
patches, phase attribution and a new identical-cubin native OS pair will be
added as their gates finish. The historical port's 8-GiB OS pair remains
separate and is not reused as a new optimized-engine measurement.

Only `serve/megakernel/`, `docs/megakernel/` and this lane's external PVC
directory are changed. Protected design/operator documents and other lanes'
dirty work remain untouched. No subagents are used.

## Accepted launch configuration and rejected controls

The running best is now **585.071 tok/s (1.1445x over 511.2)** with the
upstream `static` cooperative scheduler and all 170 resident CTAs. All
320 short tokens and every 128-token warm/timed output match exactly.
The extension binary hash is identical to the reference: this gain changes
the device work scheduling, not arithmetic, weights, precision or OS.

| One-variable experiment / parent | Eligible median output tok/s | Outcome |
|---|---:|---|
| CLC reference | 511.898 | reference |
| atomic / CLC reference | 508.962 | slower |
| atomic, 120 CTA slots / atomic 170 | 524.499 | first accepted configuration |
| atomic, 144 CTA slots / atomic 170 | 520.158 | slower than current best |
| static cooperative / CLC reference | **585.071** | supersedes atomic 120 |
| static, 120 CTA slots / static 170 | 489.446 | slower |
| static, 144 CTA slots / static 170 | 578.339 | slower |
| static, 128 CTA slots / static 170 | 584.225 | approximately tied, slightly slower |
| 1 weight stage / 2 | 453.129 | slower |
| 3 weight stages / 2 | unavailable | driver rejects 114,432-byte shared-memory request |
| 2 scheduler stages / 1 | 433.394 | slower |
| generic warp-coverage control, 320 threads | 504.930 | control for safely varying CTA width |
| 256 threads / generic 320 | 453.526 | passes, slower |
| 384 threads / generic 320 | 496.364 | passes, slower |
| 512 threads / generic 320 | 498.680 | passes, slower |
| 576 threads / generic 320 | unavailable | only 246/320 short tokens; rate excluded |
| 1 weight stage, launch bounds 2 CTAs/SM / same stage with bounds 1 | 428.852 | 96 registers, no spills, two resident CTAs, but slower |
| attention splits 1 / 8, CLC | 514.363 | exact tokens; only a small gain, not selected |

The SM-count experiments cap **resident CTA slots**; they do not configure
CUDA SM affinity. This GPU has 170 physical SMs, so "170" and "all" are the
same point. CLC's unmodified launch is one grid CTA per work ticket and has
no SM-count knob. Its scalar cancellation protocol assumes cluster size 1;
larger clusters require a different permission-accounting protocol, rather
than a launch-only number change. No unsupported cluster speed is invented.

The warp controls adapt the hardcoded 256-element RMSNorm coverage,
attention merges, O/GU row ownership and two-warps-per-down-row indexing.
Merely changing the block dimension would omit the load/scheduler roles or
access rows outside a tile. The original 320-thread engine is preserved.
The 576-thread result is rejected on exact tokens; a plausible floating-point
explanation is not a waiver.

The first accepted candidate is reproducible with
[the 120-slot patch](../../../serve/megakernel/dps-atomic-sm120.patch) and
`DpsDecoder(weights, tokenizer, sched="atomic")`. It is retained as an
earlier result and **is superseded** by static 170; these settings are
alternatives, not gains to multiply or patches to stack.

The selected configuration is simply
`DpsDecoder(weights, tokenizer, sched="static")`.
[The default patch](../../../serve/megakernel/dps-static-default.patch)
changes that Python constructor's default from auto to static and nothing
else. It does not change a CUDA instruction or precision mode. Explicit
caller scheduler arguments still override it; CLI callers must explicitly
select static if their own defaults choose auto. This patch is qualified
for this cooperative-launch-capable 5090, not an automatic fallback policy
for other GPUs. The upstream checkout remains unchanged.

Every row's full configuration, complete IDs, source/extension hashes,
guest manifest, console and generated source patch are retained in
[the independently validated ledger](summary.json) and its per-name
directories. The three-stage failure is an actual driver gate, not a
fabricated zero throughput. The shared-memory request is above the
device's per-SM capacity even before occupancy is considered.

## Phase measurement

A separate timestamp build records GPU entry, first generated token, last
generated token and final CTA completion in unused synchronization padding.
It passes the same token gates, but its rate is excluded from optimization
selection. Normal rates above use the uninstrumented binaries. Times to
first token include all prompt processing and the first head; continuation
covers the remaining 127 generated tokens. This is a warm GPU request,
not TCP, tokenization or cold loading.

The CLC reference's three-repeat medians are 108.746 ms to first output,
141.066 ms for the remaining 127 outputs, 0.000416 ms of kernel tail, and
0.049406 ms of CPU/copy/allocation/launch residual. Thus approximately
43.5% is time to first output and 56.5% continuation. Removing host gaps
cannot explain the scheduling gain; this residual is not a pure OS cost.

Kernel tuning and its new native pair are still in progress. The 1.3x target
has not yet been reached at this checkpoint.
