# GPU excess-time diagnostics

Paused after the completed fusion pair under plan version 3 and the design's
Target OS section. No GPU jobs are queued; work resumes only after M5. All
measurements here are pre-M5 diagnostics, including the complete-request pair.
The setup and production baselines remain frozen. Plan 3 removes the proposed
Rust/Linux attribution column; older attribution notes below are historical.
No serving default or Image is promoted by these experiments. Final tables
require the target system and shared `serve/eval/guest.py` launcher. Jobs use the
shared frozen launcher
(8 pinned P-core vCPUs, 32 GiB, tap/vhost, common local timing disk). This lane's
`guest.py` now supplies only the stock boot payload and job plumbing. The
historical measurements below used inherited 4-vCPU/24-GiB Linux
6.12.113/615.78.08 guests, RTX 5090 VFIO, default clocks.

`python3 serve/gpu/enqueue.py NAME` queues one bounded guest, freezes source,
reuses the unchanged `serve/perf/2x-stream.py` read/reduce and writes the lane
wait marker. All job data stays under `/workspaces/gpu`. The input is FP32;
checksum passes; there is no model, token gate or TCP. CUDA events cover 30
CUDA Graph replays/sample; median of seven shuffled-order samples, warm buffers.
The same total **logical** bytes are split into disjoint sequential nodes.
Independent NCU bytes are described below; throughput is not a model token rate.

Fixed-read historical ramp, 1 GiB as 1/10/100/400 dispatches:
0.63209/0.64548/0.74675/1.18535 ms (1698.7/1663.5/1437.9/905.8 logical GB/s).
For 2 GiB, 1 versus400 dispatches:1.26076 versus1.76030 ms, extra0.49954 ms.

NCU application replay confirms 1.074 GB DRAM reads in every 1-GiB case.
Separate normal CUPTI kernel sums at 1/10/100/400 nodes are
0.63136/0.64539/0.74627/1.18012 ms; at 400 nodes graph gaps are 0.03689 ms
and L2 read hit rate is 0.157%. The extra 0.54876 ms is inside the kernel
intervals, not predominantly graph gaps or extra DRAM bytes. TLB counters
are not exposed by this NCU metric list. This does not separate ramp, cache
maintenance and completion serialization.

Splitting recreates excess time of the same order as the model's unexplained
0.65 ms; it does not attribute that model time or separate dispatch, TLB, cache
maintenance, CTA tails and synchronization. No ModelOS speedup is claimed.
`enqueue.py NAME --counters-from PRIOR_JOB/measure` profiles four 1-GiB graphs
separately with ordinary CUPTI timing and NCU application replay, cache-control
none. NCU durations must never substitute for normal execution time.

`census.py IMAGE --headers DIR --out /workspaces/gpu/census.json` reads the
existing stream and follows both QMD dependency pointers from inline/PCAS
roots. It emits descriptor types, edges, cache/membar/latch field histograms,
publications, inline uploads and semaphore-method counts. It neither changes
bytes nor assumes reachable descriptors equal executed kernels. For the retained
B16 tuned Qwen BF16 decode+sampler image: 3 publications/3452 command bytes,
477 reachable descriptors including 16 null grids; 461 set the four texture/
shader-data invalidation flags, 311 set L1 membar, 169 set latch acquire data
invalidations. Hardware re-fetch counts, auto-invalidations and their time
remain unknown. The descriptor byte count is not measured DRAM traffic.

Header schema: NVIDIA's public
[compute methods](https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clcec0.h)
and [QMD v5](https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clcec0qmd.h).
Store downloaded headers outside Git in `/workspaces/gpu/vendor`.


`patch-image.py ORIGINAL /workspaces/gpu/PRIVATE --census CENSUS --mode MODE`
creates a private payload copy and edits only QMD v5 bits472–475 in proven
reachable B1/B16 descriptor sites and their retained payload versions. Modes
`metadata`, `data`, `all` clear respectively texture-header/sampler, texture/
shader-data, or all four invalidation requests. `original` restores their exact
captured values. Dependencies, latch invalidation, membars, semaphores and
kernel bytes remain unchanged. Earlier reset versions without a v5 descriptor
are excluded. This keeps the old frozen CPU executable and its Image ID solely
for diagnostics; a winner must be rebuilt through the normal compiler before
any deployment or promotion. The original source image is never changed.

`ablate.py NAME --original ORIGINAL --image PRIVATE --census CENSUS` freezes
source, queues one job and checks original/metadata/data/all with the existing
scoped B1/B16 token/text gate and complete-request harness. Each guest gets a
separate GPU reservation. A numerical rejection continues to the next candidate
after the stock CUDA health guest. No same-Image Linux control is repeated per
trial; plan v2 reserves attribution for the final milestone.


The first QMD-flag diagnostic is negative. Legacy 4-vCPU/24-GiB ModelOS,
tuned Qwen3-0.6B BF16, 128/128 complete warm text HTTP/SSE requests including
the external tokenizer/detokenizer, three-run medians: original B1/B16
1.33378 ms / 749.75 tok/s and 1.73210 ms / 9237.35 tok/s; clearing all four
invalidation flags gives 1.33750 ms / 747.66 tok/s and 1.73289 ms / 9233.16 tok/s.
Metadata-only gives 1.33883 / 746.92 and 1.73288 / 9233.21; data-only gives
1.33887 / 746.90 and 1.74573 / 9165.23 (ms/step / tok/s, B1 then B16).
Each variant passes 4352 scoped worker-reference tokens plus timed IDs/text.
No candidate is kept. This is not the plan-v2 final setup or a CPU/Image identity
promotion. These QMD fields have no stock CUDA-API control; Linux attribution
is reserved for the final milestone, not added as a per-trial baseline.

`model-profile.py NAME` queues one job with separate B1/B4/B16 guest holds,
using the shared launcher. It copies the accepted production startup hook and
QK/RoPE header, profiles SGLang's official one-batch decode harness for 127
normal steps and one independent context193 NCU step. It adds no kernel or
serving baseline. All raw data and the frozen reference prompt stay outside Git.


Shared-launcher decode diagnostics: tuned SGLang0.5.23 Qwen3-0.6B BF16,
128/128,8 pinned P-core vCPUs/32GiB. Normal CUPTI averages127 decode steps;
independent NCU counters at context193, application replay/cache-control none.
No TCP or new token gate. B1/B4/B16 graph nodes312/340/312, plus12 outside.
This is an arithmetic partition of the excess above a1704.9GB/s DRAM-only
floor, **not** causal stall attribution. L2 traffic still costs time. Class
cells below are normal ms / DRAM read GB; gap and total-budget rows are milliseconds.

| Class / budget | B1 | B4 | B16 |
|---|---:|---:|---:|
| Body GEMMs | 0.82106 / 0.880811 | 0.74756 / 0.880889 | 0.76747 / 0.881085 |
| Attention | 0.15931 / 0.000000 | 0.20848 / 0.088105 | 0.31567 / 0.352370 |
| Norm/RoPE | 0.08784 / 0.000001 | 0.12231 / 0.000157 | 0.12601 / 0.000157 |
| Activation | 0.02930 / 0.000000 | 0.03204 / 0.000006 | 0.03277 / 0.000006 |
| KV store | 0.02173 / 0.000014 | 0.02299 / 0.000018 | 0.02308 / 0.000018 |
| GEMM reduction | 0.00000 / 0.000000 | 0.03191 / 0.000018 | 0.00000 / 0.000000 |
| Head | 0.19343 / 0.311209 | 0.18792 / 0.311170 | 0.18843 / 0.311183 |
| Other GPU | 0.02167 / 0.000005 | 0.02243 / 0.000986 | 0.02898 / 0.002883 |
| Graph gaps less overlap | 0.02899 | 0.03053 | 0.03918 |
| GPU + graph gaps | 1.36332 | 1.40618 | 1.52159 |
| DRAM-only floor | 0.69918 | 0.75157 | 0.90780 |
| Excess above floor | 0.66414 | 0.65461 | 0.61379 |

At B1, body/head attain1072.8/1608.9DRAM GB/s; attention attains151.2L2 GB/s.
Attention's nearly all-L2 traffic must not be interpreted as zero memory work.
TLB misses, CTA ramp, compute and completion/cache-maintenance serialization
remain inseparable by these counters. The earlier QMD flag ablation recovered
none of the modeled excess. `model-report.py DIRECTORY --batch N` writes the
joined per-class and per-class/grid/block rows outside Git, retaining mean,
minimum and maximum read bytes per dispatch for the geometry groups. It never
uses NCU's perturbed durations as normal time.

A transient B4 startup failed with VFIO busy while another guest owned the
device; real vendor stayed0x10de. Queued profiles now check actual VFIO ownership
under the shared lock, release it while another owner remains, and never
interrupt that guest. `model-profile.py NAME --batches 4 16 --engine-source OLD/engine` reuses the frozen production startup
source and measures only the missing batches.


`model-profile.py NAME --experiment boundary --batches 16 --engine-source OLD/engine` measures a clone of the actual tuned
production graph with1/10/100/400 added dispatches. `graph-boundaries.py` copies
the existing ATen async-assert(true) kernel node and its CUDA-returned parameters;
its true scalar stays alive. It reads one cached bool and changes no model
memory. No GPU kernel is written. CUDA's own empty graph nodes are a separate
control, not described as hardware kernel launches. Both kinds are appended as
serial tail chains or interposed on ordinary kernel-to-kernel completion edges;
PDL/port-specific edges stay unchanged. The clone-only control has the same one
launch per forward. CUDA events time the model graph, mean127 feedback steps,
median5 shuffled repetitions; original128-token vectors gate every request.
A separate CUPTI pass verifies which kernel dispatches survived instantiation.
These are cause diagnostics, not complete-request rates or a ModelOS speedup.

The arithmetic324 × approximately1.3us estimate is a hypothesis, not recovered
model time. Compare the measured marginal slopes with that ramp before selecting
which existing production rows to fuse. The graph empty-node semantics follow
[NVIDIA's graph API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html).


B16 marginal-cost diagnostic (same shared small guest, tuned BF16,128/128,
no HTTP): clone-only model graph1.48860ms. Adding400 existing ATen assert(true)
dispatches adds0.53109ms at the tail or0.53046ms on ordinary edges, respectively
1.3277/1.3262us each. At100 nodes the costs are1.3338/1.3225us each, consistent
with the fixed-read ramp. Adding400 CUDA empty graph nodes changes time by
0.00015/0.00009ms; there is no similar marginal hardware-dispatch slope.
Separate CUPTI counts are312 original kernels,712 with400 asserts,312 with400
empty edge nodes. Every full2048-token B16 feedback request passed its unchanged
worker oracle. These timings completed, but the wrapper subsequently failed
writing its default `result.jsonl` in the read-only root. Output is now explicitly
under the owned job directory; the subsequent full boundary/fusion job completes
successfully, including both guest end markers.
No existing model time has yet been recovered or credited to ModelOS.

`--experiment fusion` runs that fixed boundary diagnostic first, then a separate
shared-launcher guest with one opt-in production-source fusion. The generated
header starts from the accepted SGLang `diffusion/qknorm_rope.cuh` with its exact
RoPE arithmetic. `fuse-qk-kv.py` retains the existing PackKV kernel's reductions,
RoPE and vector-copy loop; it changes contiguous destinations to existing NHD
paged-cache token indices for decode-only suffixes. It uses the model's existing
fused-KV branch to skip the now-redundant store. No kernel is written from
scratch; the package source and source image remain untouched. Other decode
buckets fall back to the accepted prepare and original KV-store path. The
candidate must match the baseline's complete feedback vectors before timing,
and CUPTI must show the separate KV-store kernels gone. A passing diagnostic
still needs complete-request measurement and normal capture/restore qualification.


First accepted *component diagnostic*, B16: existing-production QK/RoPE+
paged KV-store fusion removes28 launches (312→284). The corrected paired job
passes6×2048 exact feedback tokens. Unfused/fused model-graph time is
1.48979/1.46911ms, saving0.02068ms (1.39%), with five warm samples. This is
less than28×1.326us=0.03713ms, so the dispatch slope is not a promise of linear
recovery when useful kernels are merged. Timing excludes HTTP, prefill,
metadata and sampling; it is not a serving or OS speedup. The source fusion is
also available on Linux and stays opt-in.

`fusion-http.py NAME --engine-source ORIGINAL/engine` implements the completed
complete-request diagnostic. It reuses `serve/eval/baselines.py`'s best-flag
SGLang command, the shared small-guest launcher and the existing upstream
text HTTP/SSE boundary. Baseline/fused guests alternate for5 repetitions;
each uses16 fresh unique128-token ShareGPT prompts, flushes prefix state,
checks all128 output tokens and final text against the original best-flag
worker, and includes server tokenization/detokenization in complete latency.
The same prompt group is paired across variants. All source, generated headers,
references and results stay under `/workspaces/gpu`. Quiet-host final tables
and normal ModelOS image capture/qualification remain separate milestones.


The first HTTP wrapper attempt produced no request measurements: its host Python
lacked `requests`, so the readiness import failed immediately, before service
startup. The readiness probe now uses stdlib urllib directly on the guest tap,
and cleanup retains the original error instead of replacing it with teardown
status. The production client still runs in the established SGLang venv. No
GPU recovery marker was written; the corrected complete-request pair subsequently
completed as reported below.


Completed fusion pair, final pre-M5 handoff: Linux shared 8-P-core/32-GiB guest,
Qwen3-0.6B BF16, 128/128 B16, complete warm text HTTP/SSE over tap/vhost,
server tokenization/detokenization included, cold start excluded. Five
interleaved best-flag/fused runs use 80 fresh unique ShareGPT prompts paired
across variants; prefix cache is flushed. The ms column is complete-request
latency divided by 128 output steps, not isolated decode-kernel time.

| Diagnostic Linux variant | Median ms/output step | Median tok/s | Min–max tok/s |
|---|---:|---:|---:|
| Best-flag SGLang | 1.65644 | 9659.25 | 9629.52–9688.00 |
| Same + QK/RoPE/KV source fusion | 1.63258 | 9800.44 | 9755.15–9818.52 |

Observed throughput rises **1.46%**, saving 0.02386 ms/output step. Each variant
checks **10240/10240 timed token IDs and all final texts** against the original
best-flag worker. The job completes successfully. Host quietness was not enforced,
so this is a diagnostic, not a final result or a target-ModelOS measurement.

What this establishes for M5:

- Short dispatches impose a real marginal cost: the production-graph no-op
  slope is about 1.326 us, consistent with the fixed-byte ramp. Empty CUDA graph
  nodes do not reproduce that cost; 400 empty nodes leave 312 kernel dispatches.
- The DRAM-only excess is not all wasted time: B1 attention reads 24.09 MB from
  L2 despite near-zero DRAM traffic. TLB, CTA ramp, execution and serialization
  were not individually separated.
- Clearing four QMD invalidation bits recovered no time. Counts of invalidations,
  membars or reachable QMDs alone must not be converted into a causal time cost.
- Source fusion can remove real work boundaries without changing the token
  stream. The first 28 removed dispatches save 20.68 us in the graph and 23.86 us
  at complete requests, below the 37.13 us linear slope estimate. The saved time
  supports continuing source fusion later; it does not establish the 2x target.
- The fusion remains opt-in, qualified only for the measured B16 diagnostics.
  No fused ModelOS Image was captured or replay-qualified. That work and further
  performance trials stop here until M5, on the target OS and unchanged setup.
