# Prefill-only and NVFP4 extension

Quote 53 changes the Flash-Next placement target. Its
[resident-expert follow-up](resident-experts.md) separates a cold N-gram table
from the resident bank and tests lower precision. Earlier disk-expert NVFP4
runs are controls, not evidence for that corrected placement.

The [prefill matrix](prefill-matrix.md) adds **512/1, 1024/1, 2048/4 and
4096/1 at B1/B4** for the three Linux engines and the frozen current ModelOS
service. Every result identifies g485 / modelos-vfio / RTX 5090, date,
precision, versions and command. Warm-engine throughput and TTFT are separate
from profiled observations. The existing [audit corrections](metric-corrections.md)
remain in force: submission-start TTFT, a declared goodput denominator, and
intersection/clipping of profiler intervals at both client boundaries.

For Qwen3-0.6B BF16 on **2026-11-02 UTC**, 4096/1 B1 TTFT is about **42 ms
for vLLM V1 0.32.0** and **45 ms for SGLang 0.5.23**. B4 increases these to
about **111 and 119 ms** in the first uninstrumented runs. Exact pooled
P50/P99 values and prompt-token/s, including TensorRT-LLM 1.2.1, are in the
generated matrix. There are 48 requests per Linux cell, so the P99 is close
to the sample maximum and does not establish a production tail SLO.

Input IDs are supplied directly; loopback HTTP/SSE, server detokenization and
response drain remain inside the Linux measurement. ModelOS uses its existing
raw TCP protocol. This is a pipeline account, not a matched protocol or kernel
comparison. An output limit of one samples the first token after prefill and
does not run a decode forward. The 2048/4 case includes three decode steps;
calling that case purely prefill would be inaccurate. Throughput is actual
prompt tokens divided by complete synchronized batch cycles, not output
tokens divided by prefill time.

TRT is the explicit exception to output detokenization: its retained request
body sets `detokenize=false` and receives token IDs. vLLM/SGLang retain their
normal server detokenization. This output boundary difference is recorded;
TRT's token-ID TTFT is not described as an identical user-text endpoint cost.
The original generic TRT boundary label was too broad; per-run
`boundary-correction.json` preserves the original receipt hash and the correction.

The current ModelOS graph image remains limited to **1024 input IDs**. Its
512/1 B1 cohort takes approximately **406 ms**, 1024/1 approximately **1091
ms**; B4 serial GPU work increases these cohort durations to approximately
1.594 and 4.359 seconds. The 2048/4096 requests are rejected. They are not
zero-throughput measurements and no 4096 TTFT is invented. Native
`L1_TCP_ACCOUNT` separates GPU graph body, submission, mutex/scheduler waiting,
send calls, descriptor allocation and an explicit residual. Boot model copies
are outside warm request timing.

In those B1 cohorts the GPU body is **398.298 ms at 512/1** (98.04% of cohort
wall) and **1087.422 ms at 1024/1** (99.71%). Even deleting all non-GPU cohort
time gives only about **1.020x / 1.003x**. The present service needs better
GPU work to compete; removing its measured host path alone cannot produce
1.3x in either case. This is a statement about this frozen kernel image,
not a limit on every possible ModelOS implementation.

## Which layers change with shape

The whole-path table shows CUDA kernel union, explicit copies, launch API
duration, scheduling/request annotation coverage, allocation and page-fault
counts. Kernel duration includes memory stalls. The annotation columns overlap
GPU work and each other: an asynchronous request or scheduler function can
span almost the whole request while waiting. They do **not** prove that TCP or
the scheduler consumed all that CPU time. The per-request client transport
timestamps and engine histogram deltas are retained where exposed. Exclusive
tokenizer/TCP/scheduler CPU time remains unknown where the engine did not
instrument it. Tokenization is excluded in this pretokenized matrix.

Kineto with stacks/shapes/memory changes short-request timing materially. For
example SGLang 512/1 B1 has an instrumented 16.259-ms client window versus
about 7.3-ms uninstrumented TTFT. Its observed kernel union is 4.472 ms and
explicit copy union 0.009 ms. At 4096/1 B4 the instrumented window is 165.271
ms, kernel union 151.276 ms and explicit copies 0.054 ms. GPU kernel work
grows strongly with prompt/batch; small shape request/launch/framework costs
are much more material. An exact uninstrumented six-way partition is not
inferred by subtracting the instrumented kernel time from a different run's
TTFT. Nsight provides a second profile with its own completeness diagnostics.

Native engine histograms add narrower layer-4 observations independent of
CUDA completeness: in the instrumented BF16 512/1 B1 cohort, vLLM reports
**0.017975 ms mean queue wait** and SGLang **0.188946 ms**. At 4096/1 B4,
these grow to **6.733344 ms / 9.293515 ms per request**, against native mean
TTFT **96.909881 ms / 108.762766 ms**. Histogram count deltas equal the exact
cohort request count. This measures queue waiting, not all scheduler CPU
execution. The generated tables separately report measured client JSON encode
and SSE-parse CPU time; server protocol/tokenizer work is not silently included
in that client-only number.

The named norm/activation/rotary/store-KV group has a **complete-deletion**
ceiling of approximately **1.006–1.056x** across these BF16 Kineto prefill cohorts.
Deleting those kernels is more optimistic than fusing them, since required
work and memory traffic remain. This group alone cannot plausibly deliver
1.3x. The decode result's **18.80%** requirement concerned a different,
31-step decode window after ideal gap removal; it must not be copied into a
prefill or disk-offload claim. For any qualified same-window kernel fraction
`f`, reducing that work by fraction `r` gives at best `1/(1-f*r)` at fixed
other time; 1.3x requires `f*r >= 0.230769`. Measurements identify `f`; they do
not establish that this reduction is implementable.

For SGLang's NVFP4/FP8-KV prefill cohorts, the same named group's deletion
ceiling is **1.020–1.078x**. This name-based group is not a measurement of
every possible quantize/GEMM fusion or its saved DRAM traffic. In particular,
NVFP4-specific quantization stages outside the selected names need their own
kernel/traffic account before proposing a larger ceiling.

## Qwen3-0.6B NVFP4 candidate

The candidate is the existing public
[NVFP4/Qwen3-0.6B-FP4](https://huggingface.co/NVFP4/Qwen3-0.6B-FP4), pinned to
`c035dfb93aaac621bc73a473d10d773526a031e8`. Its safetensors file is
**559,126,528 B**. The ModelOpt 0.33 configuration describes NVFP4 W4A4,
group size 16, with BF16 unquantized head/embedding and an FP8 KV scheme.
This is checkpoint storage, not a device-memory measurement; the latter
includes KV allocation, graphs and runtime overhead in the matrix.

At 4096/1 B4, NVFP4/FP8-KV prompt throughput was **178.59k token/s for
vLLM, 157.59k for SGLang and 253.72k for TRT-LLM**, with pooled TTFT P50
**73.04 / 78.35 / 51.43 ms**. Their sampled device-memory maxima were about
**30.263 / 30.129 / 31.225 decimal GB**, including preallocated KV. The
~0.54-GiB weight-load report is not the whole service footprint.

The benefit is shape-dependent: vLLM NVFP4 512/1 B1 gives **29.39k prompt
token/s, 16.56-ms TTFT**, slower than its BF16 point (**65.98k**, ~7.6 ms).
At 4096/1 B1 it reaches **137.25k**, 29.70 ms. Its instrumented 512/1 B1
window is 62.303 ms with only 2.601 ms observed kernel time; profiling expands
that short case substantially, so the uninstrumented regression is retained
without assigning the entire difference to host/framework work. Choosing the
stronger Linux engine for each scene matters before making an OS comparison.

The public configuration omits `quant_method`. On vLLM 0.32.0, loading it as
BF16 first failed with a missing `input_scale`; forcing the quantization flag
alone then failed the config/CLI consistency check. The harness now passes a
visible **HF config override** adding `quant_method=modelopt`, with
`--quantization modelopt_fp4`. Weight bytes and source config remain unchanged.
SGLang detected NVFP4 automatically but its first parallel kernel build was
killed (exit 137); subsequent NVFP4 guests use `MAX_JOBS=1`. TRT startup also
needed the benchmark wrapper to remove its evidence directory from `sys.path`
so the capsule's `trace.py` did not shadow Python's standard library module.
Failed attempts remain evidence; they are not performance rows.

Token equality uses twelve fixed public prompts, greedy sampling, 32 outputs
each, and exact generated IDs against the BF16 vLLM reference checkpoint
`c1899de289a04d12100db370d81485cdf75e47ca`. The harness requires identical
input IDs and records complete-sequence equality plus matching token positions.
After divergence, later contexts differ: this is a free-generation equality
test, not teacher-forced quantization error or task accuracy. The machine-readable
[quality result](results/nvfp4-quality.json) reports only completed comparisons;
an empty list means no qualified candidate, not perfect agreement.

The first completed vLLM NVFP4/auto-FP8-KV run returned **1/12 identical
sequences and 68/384 identical token positions**, at **753.162 output token/s**
over its twelve request windows. It is not a quality-equivalent speedup.
The runtime warned that KV scales were 1.0. An explicit BF16-KV control is
reported separately when completed; it does not silently replace the first
configuration. Startup/JIT/autotuning time is outside warm request throughput
and remains visible in the retained logs.

The BF16-KV control also returned **1/12 identical sequences**, with **54/384
matching positions**, at **643.830 token/s**. It does not establish identity
or an accuracy ranking between KV modes; autoregressive trajectories differ.
An independent repeated auto-FP8-KV run again returned 1/12 and 68/384, at
746.307 token/s. The reference and all engine/version boundaries stay in the
generated quality table.

TRT-LLM's same-engine BF16 reference likewise yields **1/12 identical
sequences, 42/384 matching positions** for its NVFP4/FP8-KV candidate,
at **508.192 output token/s** across the twelve request windows. This is
labelled separately from the vLLM comparison. SGLang's NVFP4 throughput does
not inherit either engine's quality result.

A separate vLLM NVFP4/**BF16-KV** point at **128/32** measured **602.61
output token/s at B1** and **5934.84 at B16**, medians of three cohorts. B1
has only three latency samples. These are different shapes/measurement
windows from the fixed-prompt equality rate and are not mixed into it.

One AOT-cache restart still spent **550.53 seconds** in initial profiling/
warmup while rebuilding kernels. This is this image's observed deployment
cost, not request TTFT or an intrinsic lower bound. FlashInfer's
[pinned installation guide](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/README.md#installation)
recommends prebuilt cubin/JIT-cache providers for faster initialization/offline
use; those providers were not substituted into the measured image. No OS
claim counts a precompiled kernel against a Linux cold JIT build.

The normal matrix warms two 128/8 requests before the sweep; it does not
guarantee that every later shape has completed all lazy first-use work.
SGLang NVFP4 512/1 B4 includes a **496.956-ms pooled P99** despite a
13.123-ms P50. The outlier is retained, and its cause is not assigned to JIT,
the scheduler or the OS without a matching trace. Throughput uses the median
of three repeats. Separately profiled cohorts do receive one full same-shape
warmup before measurement. Do not interchange those two boundaries.

The candidate publisher does not pin the exact BF16 source revision in its
configuration. This compares the published candidate against our frozen BF16
reference; it does not isolate quantization as the sole cause of every token
change. The BF16-KV control isolates that runtime choice within the candidate.

For Flash-Next, see the [disk-offload account](flash-offload.md) and
[actual matrix](flash-matrix.md). A same-model full BF16 quality run is unavailable
within this memory budget; neither output plausibility nor a public model-card
score is substituted for that comparison.

## Reproduce

```sh
/workspaces/venvs/perf-vllm/bin/python serve/perf/prepare-nvfp4.py
PERF_SUITE=prefill bash serve/perf/run.sh vllm sglang trtllm
PERF_SUITE=prefill bash serve/perf/run.sh native-current
PERF_SUITE=prefill PERF_PRECISION=nvfp4 bash serve/perf/run.sh vllm sglang trtllm
PERF_SUITE=prefill PERF_TOOL=nsys bash serve/perf/run.sh sglang vllm trtllm
PERF_SUITE=quality bash serve/perf/run.sh vllm
PERF_SUITE=quality PERF_PRECISION=nvfp4 bash serve/perf/run.sh vllm
PERF_SUITE=quality PERF_PRECISION=nvfp4 PERF_KV_BF16=1 bash serve/perf/run.sh vllm
python3 serve/perf/path-analyze.py docs/perf/results/<kineto-run>
python3 serve/perf/nsys-analyze.py docs/perf/results/<nsys-run>
python3 serve/perf/extended-report.py
```

The ModelOS adapter accepts individual shapes through
`PERF_NATIVE_CURRENT=1 PERF_NATIVE_SHAPE=512,1 PERF_NATIVE_BATCH=4`; execute
`native-path.py` under `flock /workspaces/gpu.lock`, as the existing runner
does. Do not change the service image merely to make a missing shape pass.
