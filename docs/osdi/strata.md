# Strata baseline — resident-expert target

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
cached by Linux. These three rows record the old default/disk-expert placement,
which Q53/Q73 rejects. Further disk-expert tuning is stopped. They do not
establish an OS advantage or a same-shape comparison with llama.cpp.

The new target keeps every routed expert in VRAM/RAM; disk holds cold n-gram
rows only. First run the unchanged NVFP4 engine with enough guest RAM, then
public mixed 3-bit GGUF at 32768 MiB, falling back in bit width only if resident
placement fails. Production Strata supports these GGUF experts; preparation
uses its existing pack/MTP tools. The required HTTP shapes are 2048/16 C4 and
128/128 C1/C4. Output throughput, engine input-prefill throughput, HTTP input
wall throughput and TTFT have distinct boundaries. Cells require exact actual
output counts and no runtime expert-file reads. Both systems use the same
HTTP client and long numbered-output prompts; the old rows above used their
original prompts and cannot quantify the matched cost of disk.

Quality uses the preserved BF16 rendered IDs and EOG exclusions at HTTP C1,
batch disabled: integer QA accuracy and exact-token agreement are reported
separately. Exact agreement is sensitivity, not a quality failure rate.
Resident speed/quality and the outside-GPU account remain pending.

Native migration has component gates for journaled host-bank capture and
concurrent read-only virtio-blk, captured immutable bank references, file-offset
Image extents and pinned ring-0
production NVFP4 expert computation. The low-bit bridge now reuses production
IQ AVX2 gate/up and IQ4_NL down for the supported mixed-format subset; the
complete low-bit Engine and worker pool remain unported.
CPU arithmetic matches Linux linking the same object on a real expert with a
synthetic activation; it is not an LLM token gate. Real-engine segmented
capture, alias restore, production placement/pool binding and full ModelOS
HTTP serving remain unqualified. Direct physical NVMe-to-GPU DMA would need
another passthrough device: g485's root NVMe stays behind virtio.
