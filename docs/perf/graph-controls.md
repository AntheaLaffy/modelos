# Persistent kernels, CUDA Graph and their combination

The governing record gained [operator quote 45](../user-instruction.md) during
this lane's run: CUDA Graph and common GPU optimizations must run under ModelOS,
and persistent-kernel plus graph execution must be compared. This report does
not edit that record or decide the implementation route for Claude.

## What actually ran

Machine/date: **g485 RTX 5090 VFIO, 2026-11-01 UTC**. vLLM 0.32.0 and SGLang
0.5.23 ordinary-Linux baselines successfully capture and replay CUDA graphs;
their startup logs and GPU profiles show execution, not only a command flag.
SGLang/Triton's measured B1 request GPU span is 84.46% activity and 15.54%
gaps; annotation-separated decode is 94.73% activity and 5.27% gaps.
The L1 arithmetic control uses a resident one-warp kernel and matches its
32-token timed reference prefix. These are different kernels and precision
paths, so their ratio is not a graph-versus-persistent experiment.

**ModelOS CUDA Graph, ModelOS graph plus persistent execution, and the matched
four-way ablation remain not_run.** A passing persistent queue or successful
Linux graph replay cannot close those requirements.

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
to current allocations. Its feasibility and common-kernel coverage are still
implementation questions for the GPU owner and Claude. A hand-written one-CTA
decoder alone does not establish support for the common optimized kernel path.

Graph replay and persistence often remove the same CPU launch gaps, so their
individual speedups must not be multiplied. At the measured SGLang B1 point,
all mixed prefill/decode gaps together allow only 1.184x under ideal removal;
decode-only gaps allow 1.056x. Reaching 1.3x
therefore also needs faster GPU execution. The four-way experiment must identify
which savings overlap and what GPU or synchronization cost the combination adds.
