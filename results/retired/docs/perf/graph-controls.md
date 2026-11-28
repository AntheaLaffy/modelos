# Persistent kernels, CUDA Graph and their combination

The governing record gained the operator's instruction log (private) during
this lane's run: CUDA Graph and common GPU optimizations must run under ModelOS,
and persistent-kernel plus graph execution must be compared. This report does
not edit that record or decide the implementation route for coordinator.

## What actually ran

Machine/date: **g485 RTX 5090 VFIO, 2026-11-01 UTC**. vLLM 0.32.0 and SGLang
0.5.23 ordinary-Linux baselines successfully capture and replay CUDA graphs;
their startup logs and GPU profiles show execution, not only a command flag.
SGLang/Triton's measured B1 request GPU span is 84.46% activity and 15.54%
gaps; annotation-separated decode is 94.73% activity and 5.27% gaps.
The L1 arithmetic control uses a resident one-warp kernel and matches its
32-token timed reference prefix. These are different kernels and precision
paths, so their ratio is not a graph-versus-persistent experiment.

L1 owner commit `11ca7c2` subsequently published **functional ModelOS Qwen
graph execution** on this same GPU/driver: a three-kernel dependency chain,
441 steps, 320/320 golden tokens, CPL 0/mm-none, QEMU exit 0 and healthy GPU
release. Its [acceptance report](../gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed)
and [independent owner check](../gpu-serve/l1-launch-graph-checked.json) bind the
image and source trace hashes. It is a typed straight-line kernel-node subset,
not a generic CUDA Graph ABI or a timed optimized-model comparison.

Owner commit `3f13fe7` then published four native fixed-position launch
microbenchmarks. The perf lane independently recomputed its 120 retained
samples; see below. **Paired Linux/ModelOS optimized-model serving, a true CUDA
Graph plus persistent combination, and native device-side graph launch remain
unqualified.** The fourth measured mode is a software graph interpreter inside
a persistent kernel, rather than device-side `cudaGraphLaunch`.

## Native functional-core launch evidence

Machine/date/version: **g485 RTX 5090, 2026-11-01 UTC, SM120 / NVIDIA
615.78.08**, public native source `1b59a988b`; measured image is bound by the
owner's receipt at project `3f13fe7`. Qwen3-0.6B uses BF16 weights/FP32
arithmetic, one 32-thread CTA, fixed decode position 32. Three rotating rounds
provide 30 samples per mode, with unlocked clocks and one busy-polling CPU.
Upload, prefix warmup and resident-kernel start/stop are excluded.

| Native mode | Mean CPU-clock step ms | Mean GPU-clock body ms | Median CPU submit us | Median GPU FE-to-SM us |
| --- | ---: | ---: | ---: | --- |
| Finite single kernel | 1047.151 | 1047.173 | 0.396 | 1.920 |
| Three-node CUDA Graph | 1000.694 | 1000.711 | 0.514 | 1.856 |
| Persistent queue | 987.581 | 987.607 | 0.031 | no per-step hardware launch |
| Software graph inside persistent queue | 987.553 | 987.577 | 0.018 | no per-step hardware launch |

The [perf recomputation receipt](results/native-launch-recheck.json) binds
the published raw sample hash and verifies the means/medians and retained
expected output word 16566. This is analysis of owner observations, not a new
perf-lane GPU run or an independent model-correctness rerun. The
[owner report](../gpu-serve/l1.md#matched-launch-measurements-quote-45-step-2)
retains all samples, commands, image, clock-domain limits and release evidence.

Finite/persistent is **1.0603x**, below 1.3x. Persistent/software-graph-persistent
is **1.000028x**, which does not establish a gain over drift. GPU body time
changes with partitioning/register/code scheduling and unlocked clocks, so the
finite-versus-resident difference is not pure launch elimination or an OS
effect. Hardware FE-to-SM is about 2 us against roughly 1 s of GPU body work.
The approximately 20-ppm CPU/GPU clock-rate skew produces negative duration
residuals; those are not negative transport latency. Queue visibility latency
is uncalibrated, not zero.

True device-side CUDA Graph passes the owner's stock-driver reference when
its parent is also launched from a graph. The current native loader rejects
the linked cubin's unresolved device `cudaGraphLaunch` relocation; it lacks
the builtin resolver and uploaded device-graph launch-environment ABI. This
is a native loader/runtime boundary, not evidence that SM120 cannot perform
device graph launch. No native device-graph timing is inferred from that
rejection. the coordinator chooses the implementation route from this evidence.

## Common-kernel functional coverage

On **g485 / RTX 5090 / driver 615.78.08, 2026-11-01 UTC**, owner project
commit `9f997bc38192063a7885ac0b7ea8251eda941f52` publishes ordinary nvcc
BF16 WMMA, tiled online attention, kernel-owned paged KV and concurrent
channels under ModelOS. The [owner report](../gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3)
and [native result](../gpu-serve/l1-optim-result.json) identify public source
`c165dd7b0`, image SHA256
`754cd05caf3bcf037664f48288532c90e1f0c6aee558863567bf5c5c515d5414`,
kernel-only execution and healthy release. The retained console reports
256 checked tensor outputs at two runtime scales, 32 attention outputs within
3 ULP of the dense oracle, and equal contiguous/paged outputs for two block
permutations. Perf independently recalculated the three stream intersections
as `min(end0,end1)-max(start0,start1)` from the committed
[raw console](../gpu-serve/l1-optim.log): **6,872,608 / 6,870,272 / 6,871,104 ns**.
This checks timestamp arithmetic, not a new GPU execution or independent
rerun of the numerical gates.

These are bounded launch/ABI and arithmetic fixtures, not tuned Qwen GEMM,
production FlashAttention, or full-model serving benchmarks. Their five-node
captured graph was not the accepted execution path; the accepted run submits
the kernels separately. Concurrent channels required distinct asynchronous
context-share allocations. They establish feasibility for further kernel work,
without changing the measured serving baseline or the speedup ceilings above.
The earlier graph runs also have an exact-artifact availability finding
[A17](../audit/2026-11-01-graph-pat.md): recorded output and image hashes do not
replace unavailable accepted ELF/config bytes with a later mutable build.

## Required matched comparison

Use the same qualified SM120 model kernels, checkpoint, precision, sampling,
KV policy, requests and GPU resource budget for each row, under both Linux and
ModelOS. The ModelOS rows must retain the kernel-only runtime boundary; Linux
CUDA preparation is outside it.

| Graph replay | Persistent execution | What the measurement separates | Current matched status |
| --- | --- | --- | --- |
| Off | Off | Direct finite per-step GPU submissions | not_run |
| On | Off | Graph submission and dependency replay benefit | not_run |
| Off | On | Device-side scheduling/token feedback benefit | not_run |
| On | On | Remaining benefit and interaction, after both optimizations | not_run |

The Linux server matrix is an optimized external control, not a substitute for
these same-core rows. Record actual kernel/graph launch counts, queue timestamps,
GPU productive intervals, TTFT/ITL/goodput, CPU/token and board energy with the
same harness definitions. Keep the uninstrumented measurements separate from
profiles and identify each compiled graph/kernel artifact by hash.

## Implementation implications to test

A persistent kernel that never returns can prevent its graph from completing.
Putting it in a CUDA graph does not automatically remove more work than an
already resident request queue. A useful combination could instead graph
bounded persistent work or shape-specialized prefill/auxiliary work alongside a
resident decoder. That needs explicit SM/memory ownership and measurements of
starvation, interference and completion, not an assumption that streams overlap.

ModelOS need not reintroduce libcuda to execute a prepared graph. A candidate
route is load-time graph preparation and symbolic replay of its GPU submissions
and dependencies through the direct driver path, with addresses/queues rebound
to current allocations. Bounded kernel-graph replay and the common-kernel
fixtures now have execution evidence. Generic graph coverage and efficient
full-model integration remain implementation questions for the GPU owner and
the coordinator; their performance requires the matched comparison above.

Graph replay and persistence often remove the same CPU launch gaps, so their
individual speedups must not be multiplied. At the measured SGLang B1 point,
all mixed prefill/decode gaps together allow only 1.184x under ideal removal;
decode-only gaps allow 1.056x. Reaching 1.3x
therefore also needs faster GPU execution. The four-way experiment must identify
which savings overlap and what GPU or synchronization cost the combination adds.
