# Model objects as the OS boundary

**Baselines:** target stock SGLang 0.5.23 BF16; production SGLang kernels;
OS control stock Linux/NVIDIA 615.78.08/libcuda, identical engine/cubins and
strong user-space tuning. Alpin is the interim same-cubin cold control.

| Object | OS decision | Strong stock substitute | Stock API cannot expose |
| --- | --- | --- | --- |
| Model Image | Immutable identity, reservation, activation. | Cached raw image, mlock, minimal C loader. | Arbitrary recorded RM-resource import. OS necessity remains unproven. |
| Instance | Engine ownership, batch phases, channel lifetime. | Continuous batching, CUDA Graph, persistent worker. | Raw QMD maintenance fields. |
| Request | Admission, fenced KV lifetime, prefix invalidation. | SGLang radix cache; CUDA VMM. | Arbitrary GPU physical frames/PTE flags. Policy is not OS-exclusive. |
| Job | Future cross-tier/training admission. | Expert prefetch; O_DIRECT/io_uring, pinned staging. | Private DMA operations are candidates only. No native Flash/training Engine. |
| Task | Future fence/reset/kernel-handoff epoch. | Drain, checkpoint, reload. | CUDA-context adoption across kernel replacement. C2 is separately scoped. |

| Candidate / boundary | Result |
| --- | --- |
| Service parity, cached production TCP | **836/836** exact tokens, **14/14** Requests retired, **4** prefix hits; bounded cache, not full radix. |
| Cold VM spawn → first correct token | **7.846 s ModelOS / 10.918 s Linux C**, **1.39x**; one observation each. SGLang pending. |
| Warm process/context restart | **0.405 s Linux C**; ModelOS restart API absent. Reconnect does not count. |
| Below CUDA Graph | Serve's VRAM/root/no-WFI path reaches **1.28 ms**. Further invalidation and memory-clock measurements pending. |
| GPU mappings | Stock VMM minimum/recommended allocation granularity **2 MiB**. Actual weights/KV PTE control unmeasured; l2's GSP queue DMA table is a different boundary. |
| Beyond VRAM | Prior best Linux: pinned H2D, **0** warm disk reads. NVMe-only warm-scene bound **1.000x**; supplied idle-fill ceiling **1.263x**. No native Flash Engine. |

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
