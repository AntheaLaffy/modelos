# Model objects as the OS boundary

**Three baselines (Q59):** target stock SGLang 0.5.23 BF16; kernel starting
point its production kernels; OS control stock Linux/NVIDIA 615.78.08/libcuda,
same engine/cubins, strongest measured user-space tuning. Alpin is the interim
same-cubin control, not the production-kernel starting point.

| Object | OS decision / candidate | Hard user-space substitute | What ordinary stock libcuda cannot expose |
| --- | --- | --- | --- |
| Model Image | Reserved image; recorded activation. | Cached raw image, mmap/mlock/hugepages; minimal C loader. | Import arbitrary recorded RM/queue resources. |
| Instance | QMD/pushbuffer maintenance and lifetime. | CUDA Graphs/streams; persistent user-space worker. | Raw invalidation/wait fields; context reconstruction internals. |
| Request | GPU PTE/physical placement. | CUDA VMM-supported granularities; pinned memory. | Arbitrary physical frames/PTE flags. VMM controls must be tried first. |
| Job | Memory beyond VRAM; eventual training. | Expert prefetch, O_DIRECT/io_uring, pinned staging, cuFile where supported. | Private queue/DMA operations are candidates, not proven necessities. No native Flash/training Engine exists. |
| Task | Fences and kernel-change state. | Drain/checkpoint/reload; persistent process/RPC worker. | A normal CUDA context surviving kernel replacement through a stock API. C2 remains separately scoped. |

## Results and current measurement boundary

Prior deadline/round-robin SLO goodput: ModelOS **917.0/853.3**, Linux
**926.1/860.6 tok/s**. All five streams pass TTFT <=1 s / ITL <=50 ms.
The approximately 7.5% gain on both is **not C1**
([full prior table](https://github.com/yunwei37/modelos/blob/d90ddd8/docs/osdi/abstractions.md)).
Continuous admission and prefix caching are required service features (Q60),
not C1: stock SGLang already provides both. The Rust core owns admission, exact
scope/token keys, publication, invalidation and lifetime; GPU qualification is pending.

| New candidate | Boundary / control | Result |
| --- | --- | --- |
| Service parity | Continuous admission / exact prefix ownership in Rust; no OS claim. | Cached production TCP: 196 continuous + 640 prefix tokens exact; 14/14 Requests retired; 4 prefix hits. Not C1. |
| Cold Model Image | VM spawn to first correct token; reserved RAM versus cached stock-user-space weights. Include same-cubin C loader and tuned SGLang. | **7.846 s ModelOS / 10.918 s Linux C**, 1.39x; cached/mlocked weights, no Python collector. One observation each; SGLang pending. No speedup yet. |
| Warm service restart | Full process/context recreation, page/compiler cache retained. TCP reconnect does not count. | **0.405 s Linux C**; ModelOS restart operation absent. |
| Launch maintenance | Same cubins; one QMD/pushbuffer change; decode ms/step and actual memory clock. | Unmeasured. |
| GPU mappings | Same stream/decode, direct PTE change versus CUDA VMM. | Stock VMM min/recommended allocation granularity: **2 MiB**. Actual weight/KV PTE experiment blocked: l2 owns GSP queue DMA tables, not the demonstrated SM MMU root. |
| Beyond VRAM | Tuned Linux first; direct-DMA/prefetch bound before implementation. | Best prior Linux uses pinned H2D; warm disk reads **0**. NVMe-only bypass bound **1.000x** for that warm scene; expert-prefetch idle-fill bound 1.263x. Native Flash Engine absent. |

Startup uses four vCPUs/24 GiB and token IDs, without tokenization/TLS.
Host files are cached; guest prefetch is included in VM-to-token, excluded from
process-to-token, and checked with mincore. Different SGLang/Alpin stacks mean
Python startup cost is not automatically an OS benefit. Cold timing alone does not establish C1/C2/C3 or a process-model impossibility.

**Linux-patch obligation:** identify kernel/RM resource import and closed-libcuda
submission changes, GSP-RM PTE controls, or kernel handoff/device-epoch adoption.
Show why process/context lifetime must change. A matching persistent worker,
raw-image loader, direct-RM substitute or CUDA API rejects OS necessity. A custom user-mode RM/QMD implementation may reproduce cold activation without
a kernel/GSP change; such necessity is not established for this result. Raw logs stay outside Git.
[Commands, pins and limits](../../serve/core/README.md).
