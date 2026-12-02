# Where each token step goes

Machine/date: **g485, RTX 5090 VFIO, 2026-11-01 UTC**. Each observation below is
measured locally. External throughput claims are not used as measurements.

## L1 arithmetic: device timestamps

Run [`20261101T185548Z-l1`](results/20261101T185548Z-l1/l1-steps.json) uses the
L1 generator's arithmetic in an owned, instrumented cubin in ordinary Linux.
Five `%globaltimer` timestamps surround embedding, transformer layers,
normalization/head and sampling. The compiler still reports 55 registers,
no stack or spills, SM120. Cubin SHA256 is
`d27a8cfb5afcf53f4683ac735375a30a3a1fc415bea882eac6dabb99066bbc00`.
It runs one CTA of 32 threads. Parameters, KV, scratch and output head stay on
the GPU; the host only sends token/position descriptors and reads IDs/timestamps.

Machine/date/version: **g485 RTX 5090, 2026-11-01 UTC, driver 615.78.08,
Torch 2.13.0 CUDA setup, generated FP32-activation L1 arithmetic**. Means are
over the 31 decode steps after the first emitted token; prefill is excluded.

| Device phase | Mean seconds/step | Share of device step |
| --- | ---: | ---: |
| 28 transformer layers | 0.85692694 | 79.752% |
| Final normalization + tied output head | 0.21539518 | 20.046% |
| Greedy sampling | 0.00215702 | 0.201% |
| Embedding / phase boundaries | 0.00001078 | 0.001% |
| Total device computation window | 1.07448991 | 100% |

Host-observed decode-step P50/P99 is 1.07334 / 1.13483 s. All 32 actual output
IDs equal the corresponding CPU reference prefix. Total timed work including
26 prompt steps is 58.5226 s and 3.3191 CPU seconds. The energy interval is
58.4970 s, consuming 4953.67 board J. NVML's reported GPU-utilization mean is
99.18%; this reports that a kernel executes, not that 99% of SM resources do
productive work. A spinning persistent kernel also appears resident.

This instrumented Linux point isolates arithmetic from the kernel-only replay
mechanism. It complements, rather than replaces, the original
[kernel-only 320-token acceptance](../gpu-serve/l1.md#qwen-acceptance-results-pass).
The measurement does not resolve per-instruction stalls or measured DRAM
traffic inside that one warp. Those remain unknown for this L1 point.

The arithmetic itself rules out several shortcuts: even deleting the entire
head would give only `1 / (1 - 0.20046) = 1.251x`; deleting sampling gives
`1.002x`. Keeping exactly this one-warp arithmetic and merely removing another
CPU boundary cannot explain a competitive 1.3x result. Parallel model execution
and efficient memory access are prerequisites.

## Normal execution and trace accounting

The completed vLLM run
[`20261101T191732Z-vllm`](results/20261101T191732Z-vllm/trace-summary-v2.json)
used vLLM 0.32.0, Torch 2.13.0+cu130, CUDA graphs and an 8192-token budget.
Its post-matrix profile covers 32 forward steps (the initial request forward
plus 31 decode), 128 prompt IDs and 32 output IDs. This early profile reused
the warmup prompt set with native prefix caching; the initial forward may
reuse cached prefix work and is not guaranteed to be a fresh full prefill.
The engine trace, rather than the frontend
trace, gives the following measured breakdown. Eager uses Torch 2.13.0+cu130
and 128 forwards (one prefill plus 127 decode). These are instrumented spans.

Machine/date: **g485 RTX 5090 VFIO, 2026-11-01 UTC**, versions above.

| Observation per forward | Eager profile | vLLM V1 graph profile |
| --- | ---: | ---: |
| GPU first-to-last span / forwards | 18.484 ms | 2.098 ms |
| GPU activity interval union / forward | 3.123 ms | 1.511 ms |
| Complementary GPU gaps / forward | 15.361 ms | 0.588 ms |
| GPU activity fraction | 16.89% | 71.99% |
| Kernel calls / forward | 1823.66 | 353.44 |
| CPU CUDA launch API sum / forward | 4.347 ms | 0.259 ms |
| CUDA API interval union / forward | 4.517 ms | 0.327 ms |
| Framework CPU interval union / forward | 13.742 ms | 0.441 ms |
| GPU memcpy sum / forward | 0.000605 ms | 0.001951 ms |

These columns are not additive. The eager trace slows normal ~10.5-ms ITL to an
18.5-ms instrumented span; vLLM's profile span is also above its uninstrumented
~1.50-ms B1 median ITL. Thus the gap fractions are measured diagnostic ceilings
**within the profile**, not unbiased estimates of the uninstrumented critical
path. In that vLLM profile, perfect removal of all gaps caps at `1/0.71993 =
1.389x`; reaching 1.3x requires removing 82.4% of those gaps without slowing GPU
work. Removing measured memcpy execution alone caps at about 1.00093x. This
does not exclude synchronization costs overlapping the larger CPU/gap spans.

The eager trace SHA256 is
`b290ac8ea669e8efb3ff7cd6337389d8c8b08f09148408fe17efe4e371c403a6`, and the
vLLM engine trace SHA256 is
`2bd2d4e65496527b7f1d41f90742e83168a5d99c596c6d37d381f8b5e59d9bb4`.
Their summaries retain API counts and per-kernel totals. The optimized research
megakernel completed its direct timings but deadlocked on the first Kineto
profiled `Decoder.step`; no busy/gap number is invented for that kernel.

`serve/perf/trace.py` reads actual CUDA kernel, memcpy/memset and API intervals
from Kineto. GPU busy fraction is the union of measured GPU intervals divided
by first-to-last GPU activity span. Gaps are the complement. API launch time,
framework CPU time and GPU time overlap and must never be added together.
A CUDA graph launch is one CPU API call even when it executes many GPU kernels.
CPU/API accounting now selects every intersecting interval and clips both
ends to the GPU span. The [A09 correction](metric-corrections.md#a09-all-intersecting-cpuapi-trace-intervals)
retains old summaries and reports the small CPU/API differences; all GPU
unions/gaps and their ceiling arithmetic remain unchanged.

Profiles run after the uninstrumented matrix. They cannot be used as the
matrix's latency samples. Whole-generation profiles explicitly include prefill;
the attempted `megakernel-step.json` has no qualified completed profile. The
NCU workload measures a single warmed forward at position 129. A GPU interval
spanning a polling loop is not productive busy time.

Kineto cannot measure DRAM transactions. The NCU entrypoint collects
`dram__bytes_op_read.sum`, `dram__bytes_op_write.sum` and `gpu__time_duration.sum`
over an explicitly delimited warmed eager decode range at position 129, with clock/cache
control disabled. Counter permission failure, replay failure or an empty
range stays a recorded failure; no weight-size estimate is relabeled as
measured traffic. Raw traces remain under `/workspaces/traces/perf/` and
their bounded summaries and hashes are retained with the run.

## Strongest observed B1 server: SGLang/Triton

Machine/date/version: **g485 RTX 5090 VFIO, 2026-11-01 UTC, SGLang 0.5.23,
Torch 2.14.1+cu130, Triton 3.8.0, BF16, attention=triton, chunked-prefill=8192**.
The original uninstrumented 128/128 B1 matrix delivers 757.31 output token/s, with
median ITL 1.2753 ms. The ceiling calculations use this SGLang B1 result; the vLLM result
retains its own configuration. The dedicated
[`20261101T200049Z-sglang`](results/20261101T200049Z-sglang/trace-summary-v2.json)
profile uses a fresh 128-token prompt and 32 outputs (one prefill plus 31 decode
forwards), with native CUDA graphs and prefix cache retained. It is a diagnostic
profile after warmup, not a throughput matrix.

| Measured quantity per forward | SGLang/Triton profile |
| --- | ---: |
| GPU first-to-last span / forwards | 1.527817 ms |
| GPU activity interval union | 1.290420 ms |
| GPU gaps | 0.237397 ms |
| GPU activity fraction | 84.4617% |
| GPU kernel calls | 359.156 |
| CPU launch API sum | 0.200152 ms |
| CUDA API interval union | 0.449932 ms |
| Framework CPU interval union | 0.305063 ms |
| GPU memcpy sum | 0.002824 ms |

Trace SHA256:
`28d955eb4ad8bb8b9816c2c2d344edea939f42343c99898c2dd4c001a96c840f`.
These intervals overlap; the GPU span includes prefill and profiling overhead.
Perfectly removing its gaps gives at most **1.184x**, below 1.3x even in this
instrumented GPU-span boundary. This excludes HTTP work before the first GPU
activity and output delivery after the last activity; it is not a rigorous
ceiling for the entire serving request. Keeping gaps fixed requires reducing GPU work by 27.32%
(about 1.376x faster GPU work) to reach 1.3x overall. Even eliminating all gaps
still needs approximately 8.93% less GPU time. Memcpy execution removal alone
caps at about 1.00185x. The stronger baseline therefore makes fusion/kernel
quality essential in the observed span. A full-service ceiling still needs
correlated host/request timestamps across that larger boundary.

The same trace contains actual `gpu_user_annotation` ranges named
`step[EXTEND bs=1 toks=128]` and `step[DECODE bs=1]`. The analysis now separates
them without another GPU run. The decode window starts at the first GPU-side
decode annotation and ends at the last one's completion, retaining gaps
**between** decode steps. It excludes prefill and the external request boundary.
All GPU kernel/copy/memset intervals are clipped to that window before union;
CPU dispatch annotations are reported separately and overlap GPU work.

Machine/date/versions remain **g485 RTX 5090, 2026-11-01 UTC, SGLang 0.5.23 /
Torch 2.14.1+cu130 / BF16 Triton attention**, same trace SHA256 above.

| Annotation-defined observation | Prefill (one step) | Decode (31 steps, mean per step) |
| --- | ---: | ---: |
| GPU annotation window / steps | 4.855942 ms | 1.342561 ms |
| Actual GPU activity union | 1.826013 ms | 1.271837 ms |
| Complementary gaps | 3.029929 ms | 0.070724 ms |
| GPU activity fraction | 37.6037% | **94.7322%** |
| Kernel calls / step | 443 | 355.774 |
| GPU memcpy sum / step | 0.002528 ms | 0.002611 ms |
| CPU step dispatch annotation / step (overlapping) | 4.937058 ms | 0.421301 ms |

The decode-specific ideal gap-removal ceiling tightens to **1.0556x**. With
decode gaps unchanged, 1.3x requires 24.36% less GPU activity time (about
1.322x faster GPU execution). With all decode gaps removed, 18.80% less GPU
time is still needed. Deleting only measured decode memcpy execution caps at
about 1.00195x. These decode ceilings are recorded alongside the mixed-prefill/decode
ceilings. The actual 1.275-ms uninstrumented B1 median ITL remains separate.
Large prefill gaps may be valuable for TTFT, but deleting them does not remove
the weight-streaming decode work. No unprofiled end-to-end speedup is inferred.

The clipped decode kernel totals make the GPU portion concrete. Names below
abbreviate the actual symbols retained in `annotated_phases.decode.kernels`;
durations are sums of measured kernel execution, not CPU launch costs. Kernel
sums can overlap across streams, so they are not a replacement for the union.
Same machine/date/versions and 31-step window as the preceding table.

| Kernel symbol / group | Calls per decode step | Mean execution ms/step | Sum / decode window |
| --- | ---: | ---: | ---: |
| cuBLAS `internal::gemvx::kernel` | 113 | **0.997211** | **74.277%** |
| FlashInfer fused add RMSNorm | 56 | 0.055509 | 4.135% |
| Triton `_fwd_grouped_kernel_stage1` | 28 | 0.055442 | 4.130% |
| Triton `_fwd_kernel_stage2` | 28 | 0.044587 | 3.321% |
| SGLang `act_and_mul_kernel` | 28 | 0.029027 | 2.162% |
| SGLang `fused_qknorm_half_warp` | 28 | 0.025682 | 1.913% |
| SGLang `fused_rope_kernel` | 28 | 0.025220 | 1.879% |
| SGLang `store_kvcache_kernel` | 28 | 0.022905 | 1.706% |

Thus “355 kernels per token” does not imply 355 host launches: CUDA graphs
already replay the decode core. The dominant measured class is cuBLAS GEMV.
Deleting the listed normalization, activation, QK normalization, RoPE and KV
store executions entirely removes at most about 11.79% of this window
(1.134x ideal ceiling), before overlap/dependency effects. A 1.3x change through
the GEMV class alone would need approximately 1.451x faster GEMV execution,
holding other work fixed. These are useful targets for a shape-specialized
core; fewer CPU launches by themselves do not establish either improvement.

## Actual DRAM transactions

Machine/date/version: **g485 RTX 5090 (GB202, CC12.0), 2026-11-01 UTC,
Nsight Compute 2026.3.1.2, driver 615.78.08, Torch 2.13.0+cu130, BF16 eager**.
Run [`20261101T193707Z-ncu`](results/20261101T193707Z-ncu/ncu-summary.json)
measures one warmed B1 forward at position 129 after a 128-token prefill and
one decode warmup. Range replay keeps clocks and caches uncontrolled, matching
the declared policy; the tool explicitly warns about measurement variability.

| Hardware counter / range | Measured value |
| --- | ---: |
| DRAM bytes read | 1,192,013,312 B |
| DRAM bytes written | 1,164,800 B |
| Range-replay duration | 6,009,632 ns |

These are physical DRAM transactions during the profiled range, not logical
tensors read/written, and not PCIe traffic. Cache hits and writes retained in
cache are excluded from DRAM transactions. The read volume is close to the
1.192-GB model image; it supports a weight-streaming diagnosis for B1 without
pretending every forward copies those weights over PCIe. The 6.01-ms replay
duration is not the uninstrumented service latency or a peak-bandwidth test.

The earlier `20261101T192803Z-ncu` completed its tool process but returned `n/a`
for the old metric names. Querying the local profiler's GB202 metric catalogue
revealed the `bytes_op_read/write` names; only the corrected run above qualifies
as DRAM evidence. The final parser fails on absent or `n/a` counters.
