# Strata baseline — in progress

Boundary for every row: packaged Strata 0.1.45.3 (`586dc5e`), stock Linux
6.12.113/NVIDIA 615.78.08, RTX 5090, 32768 MiB guest, 24 vCPUs;
GPTQ NVFP4 experts, native dense, FP8 PLE, INT8 KV; production chat HTTP/SSE
over host TCP/QEMU user networking, including tokenization, common SGLang
SSE-comment-compatible client. Batch-slot/context settings are listed below;
2048 input IDs including chat template, concurrency four, exactly 16 actual
output IDs per request. Throughput divides 64 actual outputs by the full
client cohort wall time, including prefill and network; TTFT ends at the first
nonempty content/reasoning SSE frame. Fresh guest, one 64/16 warmup, production prefix reuse
retained. These are individual observations, not uncertainty estimates.

| RAM; slots / maximum context | Aggregate output tok/s | TTFT P50 s | Mean disk GB/request | Disk busy-time GB/s | Initial expert VRAM/RAM/file GiB |
| --- | ---: | ---: | ---: | ---: | --- |
| Automatic; 4×64K / 262K | 1.136 | 34.91 | 33.85 | 2.736 | 15.28 / 21.00 / 27.0 |
| Fixed 20 GiB; 4×64K / 262K | 1.211 | 31.67 | 34.51 | 2.762 | 15.28 / 20.00 / 28.0 |
| Automatic; 4×8K / 262K | 1.397 | 27.73 | 29.64 | 2.789 | 18.67 / 21.00 / 23.6 |

The disk tier is the approved g485-local image through virtio-blk,
`cache=none`; all model components use it. Disk bytes are guest block sectors,
not physical NAND traffic, and cover slightly wider observer brackets.
Busy-time rate differs from wall-time rate; C4 attribution is a cohort mean.
Expert allocations exclude dense/KV/MTP/scratch; file-tier experts may be
cached by Linux. No three-tier route fraction or outside-GPU fraction is yet
qualified. The unchanged engine fits and completes this shape. Slot/context,
measured-disk planner and forced-unbuffered controls, the remaining HTTP/pipe
cells, the engine's own benchmark and fixed-prompt BF16 quality remain pending.
No ModelOS performance result or comparison with llama.cpp follows.

Native migration has component gates for journaled host-bank capture and
concurrent read-only virtio-blk, captured immutable bank references, file-offset
Image extents and pinned ring-0
production NVFP4 expert computation.
CPU arithmetic matches Linux linking the same object on a real expert with a
synthetic activation; it is not an LLM token gate. Real-engine segmented
capture, alias restore, production placement/pool binding and full ModelOS
HTTP serving remain unqualified. Direct physical NVMe-to-GPU DMA would need
another passthrough device: g485's root NVMe stays behind virtio.
