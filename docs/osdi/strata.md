# Strata baseline — resident-expert target

Completed HTTP rows use packaged Strata 0.1.45.3 (`586dc5e`), stock Linux
6.12.113/NVIDIA 615.78.08, RTX 5090, 24 vCPUs; GPTQ NVFP4 experts,
native dense, FP8 PLE, INT8 KV. The boundary is production chat HTTP/SSE
over host TCP/QEMU user networking, including tokenization, with the common
SGLang SSE-comment-compatible client. Inputs include chat-template IDs;
every request passed its actual requested-output-ID gate. Output throughput
uses full cohort wall time, including prefill/network. Input prefill rate
excludes reused IDs and divides by summed production prompt_ms; HTTP input
rate uses full cohort wall time. TTFT ends at first nonempty content/reasoning.
Fresh guest, one 64/16 warmup, production prefix reuse retained; individual
observations, not uncertainty estimates. All performance rows have four slots.

| Guest GiB; placement; slot/max context | Input/output; C | HTTP output tok/s | Input prefill / HTTP tok/s | TTFT P50 s | Disk GB/request | Disk busy GB/s | Initial expert VRAM/RAM/file GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 32; old auto; 64K/262K | 2048/16; 4 | 1.136 | — | 34.91 | 33.85 | 2.736 | 15.28 / 21.00 / 27.0 |
| 32; old RAM20; 64K/262K | 2048/16; 4 | 1.211 | — | 31.67 | 34.51 | 2.762 | 15.28 / 20.00 / 28.0 |
| 32; old auto; 8K/262K | 2048/16; 4 | 1.397 | — | 27.73 | 29.64 | 2.789 | 18.67 / 21.00 / 23.6 |
| 52; resident; 8K/8K | 2048/16; 4 | 8.558 | 1188.90 / 1095.39 | 5.165 | 0.000301056 | 0.008137 | 21.90 / 42.56 / 0 |
| 52; resident; 8K/8K | 128/128; 1 | 83.853 | 287.19 / 83.85 | 0.458 | 0.005361664 | 0.089361 | same initial allocation |
| 52; resident; 8K/8K | 128/128; 4 | 127.175 | 324.63 / 127.17 | 1.096 | 0.000156672 | 0.005222 | same initial allocation |
| 32; UD-Q3_K_XL resident rejected; 8K/8K | startup, no tokens | — | — | — | — | — | 22.59 / needs 29.40, available 27.69 / forbidden |

The disk tier is the approved g485-local image through virtio-blk,
`cache=none`; all model components use it. Disk bytes are guest block sectors,
not physical NAND traffic, and cover slightly wider observer brackets.
Busy-time rate differs from wall-time rate; C4 attribution is a cohort mean.
Expert allocations exclude dense/KV/MTP/scratch; file-tier experts may be
cached by Linux. The first three rows record the old default/disk-expert placement,
which Q53/Q73 rejects. The resident control uses a 2048-token prefill chunk
and keeps all 455 lendable experts backed in RAM; RAM includes those mirrors,
so VRAM and RAM allocations overlap. Expert-file read deltas are zero in all
three resident cells. Further disk-expert tuning is stopped. These rows do not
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
The resident NVFP4 quality run scores 12/12 integer QA; full-generation token
agreement is 3/12 for QA and 5/12 for general generations, with actual 8/16
output IDs respectively. This is HTTP C1, batch disabled for hard EOG bans,
with the same BF16 rendered IDs. It does not certify C4 bitwise agreement.
The UD-Q3_K_XL row is a startup capacity result, not an HTTP measurement:
packaged engine, mixed UD experts/dense, Q4_0 PLE, production Q2_0 MTP with
the shipped CJK subset, INT8 KV; four 8K slots, max-context 8K, prefill 512,
32768 MiB, no swap. The whole complement does not fit; the resident gate
rejects its soft disk-expert fallback before any request, so no throughput or
quality follows. Continue with public IQ3_S at the same resident-only gate.
The 32-GiB low-bit resident speed/quality and outside-GPU account remain pending.

Native migration has component gates for journaled host-bank capture and
concurrent read-only virtio-blk, captured immutable bank references, file-offset
Image extents and pinned ring-0
production NVFP4 expert computation. The low-bit bridge now reuses production
IQ AVX2 gate/up and IQ4_NL down for the supported mixed-format subset; the
complete low-bit Engine and worker pool remain unported. That subset's real
first-layer expert passes the ring-0 CRC gate against Linux linking the same
production object (one synthetic activation, no GPU/TCP/LLM token gate).
CPU arithmetic matches Linux linking the same object on a real expert with a
synthetic activation; it is not an LLM token gate. Real-engine segmented
capture, alias restore, production placement/pool binding and full ModelOS
HTTP serving remain unqualified. Direct physical NVMe-to-GPU DMA would need
another passthrough device: g485's root NVMe stays behind virtio.
