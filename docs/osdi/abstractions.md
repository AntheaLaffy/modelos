# Model objects as the OS boundary

**Baselines:** Qwen3-0.6B: stock SGLang 0.5.23 BF16 and its production kernels;
Flash-Next: unchanged Strata 0.1.45.3; resident NVFP4 with enough RAM,
then resident low-bit experts at 32 GiB, with cold n-gram rows on disk;
OS control stock Linux/NVIDIA 615.78.08/libcuda, identical engine/cubins and
strong user-space tuning. Alpin is the interim same-cubin cold control.

| Object | OS decision | Strong stock substitute | Stock API cannot expose |
| --- | --- | --- | --- |
| Model Image | Immutable identity, reservation, activation. | Cached raw image, mlock, minimal C loader. | Arbitrary recorded RM-resource import. OS necessity remains unproven. |
| Instance | Engine ownership, batch phases, channel lifetime. | Continuous batching, CUDA Graph, persistent worker. | Raw QMD maintenance fields. |
| Request | Admission, fenced KV lifetime, prefix invalidation. | SGLang radix cache; CUDA VMM. | Arbitrary GPU physical frames/PTE flags. Policy is not OS-exclusive. |
| Job | Future cross-tier/training admission. | Expert prefetch; O_DIRECT/io_uring, pinned staging. | Private DMA operations are candidates only. Native Flash policies remain unqualified; training absent. |
| Task | Future fence/reset/kernel-handoff epoch. | Drain, checkpoint, reload. | CUDA-context adoption across kernel replacement. C2 is separately scoped. |

| Candidate / boundary | Result |
| --- | --- |
| Service parity, cached production TCP | **836/836** exact tokens, **14/14** Requests retired, **4** prefix hits; bounded cache, not full radix. |
| Cold VM spawn → first correct token | **7.846 s ModelOS / 10.918 s Linux C**, **1.39x**; one observation each. SGLang pending. |
| Warm process/context restart | **0.405 s Linux C**; ModelOS restart API absent. Reconnect does not count. |
| Below CUDA Graph | Serve's VRAM/root/no-WFI path reaches **1.28 ms**. Further invalidation and memory-clock measurements pending. |
| GPU mappings | Stock VMM minimum/recommended allocation granularity **2 MiB**. Actual weights/KV PTE control unmeasured; l2's GSP queue DMA table is a different boundary. |
| Beyond VRAM | Strata IQ3_S, 32 GiB, HTTP 128/128 C4: 192.069 output tok/s, TTFT P50 0.607 s; expert-file reads zero. Native HTTP 128/128 C1: 2.445 output tok/s, TTFT 26.088 s; 128 actual IDs, no MTP or OS gain. |

Cold controls use four vCPUs/24 GiB, cached weights, no Python collector;
Linux verifies and locks every weight page. VM timing includes guest prefetch;
process timing excludes it. SGLang/Alpin stack differences cannot establish OS
value. No new C1/C2/C3 acceptance follows from this single cold pair.

Prior scheduling goodput was ModelOS **917.0/853.3**, Linux **926.1/860.6 tok/s**:
approximately 7.5% on both, not C1. Continuous admission, prefix reuse and
expert-aware policy likewise exist in user space.

**Linux-patch obligation:** identify required closed-libcuda image/RM import or
QMD controls, kernel/GSP physical-MMU changes, or kernel-handoff epoch adoption.
Show why process/context lifetime must change. A custom user-mode RM/QMD
implementation may reproduce cold activation without kernel/GSP changes;
necessity is not established. Allocation granularity is not hardware PTE size.
Raw logs stay outside Git. [Interface and limits](../../serve/core/README.md).

Strata already has three tiers, O_DIRECT, pinned workers and adaptive placement.
The accepted placement keeps routed experts in VRAM/RAM and only cold n-gram
rows on disk; policy alone is not an OS result.
Its existing pre/post graphs split at each routing doorbell: GPU-segment capture
plus a thin dispatch/CPU/I/O port is plausible; whole-token static replay is not.
The segmented recorder passes real-engine checkpoints and exact output-ID
counts. Native memory/alias/channel restoration and a thin kernel-only
virtio-blk reader pass component gates. Native GPU/CPU execution consumes
64 prompt IDs from position zero and matches 16/16 output IDs (IQ3_S/IQ4_NL,
32 GiB, C1, greedy, MTP off, no TCP). Repeated production HTTP/tokenizer
requests match 32/32 outputs at 64/16 C1; first HTTP 128/128 C1 is 2.445
output tok/s, below Linux 122.739. This is optimization mismatch, not OS gain.
Pinned production CPU experts cover the accepted IQ3_S pack's format pairs;
the fixed AVX2 component CRC matches Linux linking the same object. Adaptive
placement, MTP and complete CPU/reader optimization parity remain absent. The Linux baseline
uses the production chat HTTP/SSE server including tokenization, with the same
SGLang client on both systems; token-pipe figures are internal controls only.
Logical file routes and actual block bytes must stay separate. Linux CUPTI GPU-activity union leaves 26.95% outside GPU at HTTP 2048/16 C4
and 14.20%/20.99% at HTTP 128/128 C1/C4 (IQ3_S/IQ4_NL, 32 GiB,
observer runs). This is an attribution bound, not an OS gain. g485 exposes its root NVMe
through virtio, so direct physical NVMe→GPU DMA needs another passthrough device.
