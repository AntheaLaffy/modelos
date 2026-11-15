# DPS optimization (operator quote 49)

Optimize the pinned qualified DPS engine in place. Upstream stays at
`5bb05f54c1339a8d1ccc8968ca2278772f38b120`; no source or precision switch
replaces the reference. The lane's stop condition was 1.3 times 511.2, or
**664.56 output token/s** at 128 input / 128 output, B1. Claude wrote that number
into the brief and wrongly labelled it the operator's target; the operator did
not set it. The design's acceptance line is at least 1.3x the strongest
same-hardware baseline, which this result does not meet.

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

The best launch-only setting is **585.071 tok/s (1.1445x over 511.2)** with the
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
[the 120-slot patch](../../../experiments/megakernel/dps-atomic-sm120.patch) and
`DpsDecoder(weights, tokenizer, sched="atomic")`. It is retained as an
earlier result and **is superseded** by static 170; these settings are
alternatives, not gains to multiply or patches to stack.

The selected configuration is simply
`DpsDecoder(weights, tokenizer, sched="static")`.
[The default patch](../../../experiments/megakernel/dps-static-default.patch)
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
not TCP, tokenization or cold loading. The API delivers the generated-ID array
only at request completion; these device timestamps are not streaming TTFT.

The CLC reference's three-repeat medians are 108.746 ms to first output,
141.066 ms for the remaining 127 outputs, 0.000416 ms of kernel tail, and
0.049406 ms of CPU/copy/allocation/launch residual. Thus approximately
43.5% is time to first output and 56.5% continuation. Removing host gaps
cannot explain the scheduling gain; this residual is not a pure OS cost.

The final kernel result below reaches the target. Its new native OS pair is
reported separately when that gate completes.

The static scheduler's separate timestamp control passes the same numerical
checks: 92.971 ms to the first generated ID, 125.688 ms for the remaining
127 IDs, and 0.052262 ms host/copy/allocation/launch residual. Compared with
the CLC control, both device phases improve; no OS change is involved.

Further one-variable kernel controls: reducing attention splits from eight
to one with static scheduling gives 564.533 tok/s; halving the weight-copy
chunks while retaining two stages gives 448.674 tok/s; allowing two CTAs/SM
for that smaller-chunk candidate gives 427.836 tok/s. All pass exact tokens
and are rejected as slower. The first layer-major prefill draft hung and has no eligible rate. Mapped
progress instrumentation localized the hang to reusing shared mbarriers
when switching to continuation. The accepted patch invalidates these
objects after all CTA roles join, before reinitialization. Instrumented
diagnostic runs are never performance results.

## Target reached: layer-major parallel prefill

**740.884 tok/s, 1.4493x over 511.2.** Three warm measured rates are
740.621, 741.550 and 740.884 tok/s (request times 172.828, 172.612 and
172.767 ms). All five short streams match 320/320 CPU/FP32 tokens; the
128-token warm output and all three timed outputs match exactly. Selection
uses this uninstrumented build, not the timestamp control's faster number.
[Complete outputs and timing](parallel-prefill-v3/result.json),
[fixed-shape guest manifest](parallel-prefill-v3/manifest.json).

The only new experiment axis relative to static 170 is `prefill_parallel`.
The existing DPS QKV, norm, RoPE, attention, projections, MLP and head math
is retained. Prompt positions have private activation/synchronization
workspaces and share the model KV cache. Tickets traverse a layer across
positions, so successive positions reuse the layer's weights in cache.
Per-head readiness waits until every prompt position has published normalized
K/V for that layer; causal attention still reads only its own prefix. The
last prompt position alone executes the head. Then the same cooperative
launch switches to the original sequential decode worker. All shared
mbarriers are invalidated after every CTA role joins, before reuse.

This path handles 2..128 prompt positions under static scheduling and retains
the upstream sequential path otherwise. It adds position workspaces, not
multi-request B4/B16 or a block-table KV implementation. Final configuration:
170 physical SMs / 170 resident CTA slots, 320 threads (8 compute + 1 load +
1 scheduler warp), 81,664 dynamic shared bytes, two 32,768-byte weight
stages, one scheduler stage, CLC **off**, static cooperative scheduler,
cluster 1, FP16 weights/activation. Stock compilation uses 124 registers,
no stack frame and no spills. The native-compatible wrapper uses 126
registers and allocates 81,920 shared bytes; it is a different binary and
its copy/barrier compatibility cost must be separated from the OS delta.

The numerical-qualified timestamp control reports 41.604 ms to first output,
130.339 ms for the remaining 127 IDs, 0.000928 ms tail and 0.052683 ms host
residual. Versus the static timestamp control, prefill-to-first-output drops
55.3%; continuation is 3.7% slower. The overall gain comes predominantly
from prompt scheduling/cache reuse, not launch elimination or an OS change.
These are device phase measurements, not externally streamed response times.

The cumulative B1 result exceeds 664.56, so this pass **stopped there under
that brief condition**, not at the operator's request; Claude's next brief
asks for batching. No further cluster/register/tile or B4/B16 experiments
are claimed. The requested native gate also passes; see the matched comparison below. The established
SGLang comparison is 757.3 tok/s; this 740.884 result remains about 2.2%
below it and does not replace its measurement with a new benchmark.

Apply [the static default patch](../../../experiments/megakernel/dps-static-default.patch)
and [the parallel-prefill patch](../../../experiments/megakernel/dps-parallel-prefill.patch)
to a separate checkout of the pinned upstream. Neither is applied to the
retained reference checkout. [Patch/build details](../../../experiments/megakernel/README.md).

## Matched native OS gate

The optimized cubin passes recorded L1 bring-up and all **1792/1792 tokens**
in the kernel-only guest, with runtime markers `cpl=0 mm=none no_libcuda=1`.
All stock/recorded/native runs use 4 vCPU and 24 GiB. The final ELF audit
finds no user entry symbols, no CPU syscall/return instructions and zeroed
default user GDT entries. Kernel IRET instructions remain for IRQ/NMI return;
this static audit is not a hardware transition counter.

| Identical native-compatible cubin, 128/128 B1 | Three-repeat median tok/s | Token checks |
|---|---:|---:|
| Linux 6.12.113, NVIDIA 615.78.08, recorder disabled | 546.170 | 1792/1792 |
| ModelOS kernel-only, recorded L1 resource replay | 550.292 | 1792/1792 |

The cubin SHA256 is
`ad2d7c716c0ba0996066528a4cd6df8fdc47948a69ef5527375d828f0360a321`.
Linux and ModelOS request medians are 234.359 and 232.604 ms; GPU spans
are 234.357 and 232.594 ms. The observed ModelOS/Linux ratio is **1.00755**
(+0.755%). Sequential boots, unlocked clocks and three samples do not
establish a causal OS gain. This is the matched OS number, separate from
the 1.4493x engine optimization on unchanged stock Linux.

The 740.884-to-546.170 gap is **26.3%**. Both OSes execute the native adapter's
same FP16 static engine and upstream emulated copy/barrier path; TMA's
bank-4 device builtin remains unsupported by the native loader. That gap
includes copy/barrier/ABI and context-layout differences, not an OS cost.
The native compatible engine keeps the parallel-prefill math and scheduling
change. It uses 126 registers, zero stack/spills, 81,920 allocated dynamic
shared bytes, two 32-KiB weight stages, one scheduler stage, cluster 1,
170x320 launch, CLC off, context capacity 256. Torch's TMA engine uses
124 registers and 81,664 dynamic shared bytes (plus 1,024 compiler static
shared bytes recorded in its resource dump); its binary is not substituted
into the paired OS comparison.

[Machine-checked pair and all request timings](native-paired-results.json),
[compiler and graph evidence](native/), [reproduction](native.md).
No networking, cold loading or multi-sequence batching is measured. All
GPU locks were released; no `0xffff` event occurred in these experiments.
