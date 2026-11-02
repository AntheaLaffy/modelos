# Six-layer attribution boundary

The [new exact-flags baseline](BASELINE.md) measures the complete pretokenized
HTTP/SSE path. It reproduces the original 128/128 SGLang rates. A complete
copied-kernel ModelOS engine has not passed the numerical gate, so a Linux
versus ModelOS OS-layer difference is **unknown**. No subtraction between
different engines or precisions is reported as an OS benefit.

The historical instrumented SGLang profile is retained at
`docs/perf/results/20261101T200049Z-sglang/trace-summary-v2.json`.
It covers 32 profiled steps and includes prefill; it is not a decomposition
of the new 128-output-token throughput measurement. Its first-to-last GPU
activity span is 48,890.141 us. CPU API and GPU intervals overlap.

| Design section 0 layer | Available SGLang evidence | What remains unknown |
| --- | --- | --- |
| 1. Kernel work | Historical GPU activity union: 1290.420 us/step; 11,493 kernel calls total, 359.156/step. The largest named group is the cuBLAS BF16 `gemvx` kernel: 3504 calls, 31,108.158 us summed duration. Triton attention stage1/stage2 and norm/activation/KV kernels are separately named. | GPU intervals include memory stalls and are not an arithmetic-only counter. A new matched-engine native Qwen kernel-time comparison is pending. |
| 2. Copies and placement | Historical trace: 82 copy activities, summed 2.824 us/step. | Exact DRAM/PCIe traffic and per-step KV/weight placement costs are not measured by this trace. A resident-weight model is not an offload experiment. |
| 3. Launch/submission | Historical launch API sum: 200.152 us/step; all CUDA API interval union: 449.932 us/step. Capture manifests retain actual launch geometry, parameters and graph replay identities. | These overlapping CPU intervals cannot be added to GPU time or interpreted as removable OS overhead. Same-engine native submission cost is pending. |
| 4. Scheduling/batching | The new baseline uses synchronized closed-loop request concurrency 1 and 4. Server logs retain actual admission batches; B4 traffic need not be one four-request GPU batch. Historical framework CPU interval union: 305.063 us/step. | The framework union is not an isolated scheduler measurement. Queueing, padding and batching contributions are not separately identified. |
| 5. Request path | New baseline: pretokenized HTTP/SSE, fixed token budget, no EOS stop; full timed request records and 12 zero-error throughput cells are retained. | HTTP parsing, dispatch, queueing and SSE transport are not an exclusive time partition. A native binary-TCP rate would need a matched transport/engine control. |
| 6. Allocation/page faults | Source and launch records identify buffers and allocator call sites. | This run does not instrument allocator time or page-fault counts. They remain `unknown`; absence of a trace record is not zero cost. |

The historical union busy fraction is 0.844617; the gaps are 237.397 us/step.
A GPU gap is not automatically an OS cost. The source profile explicitly
warns against summing CPU, CUDA API and GPU spans into a time partition.
Preserving those limits is necessary before attributing a performance gain
to ModelOS.

The unchanged BF16 SGLang engine fails three CPU/FP32 short reference
streams, while four 128/128 reference streams match completely. This is
recorded before any native copied-kernel result is interpreted. A native
single-operator fixture can establish loading and arithmetic for its own
inputs; it does not establish 320/320 Qwen tokens, full-model kernel quality,
serving tok/s, or a six-layer OS advantage.
