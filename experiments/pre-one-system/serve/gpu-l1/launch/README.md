# Recorded CUDA Graph input inventory

Inventory snapshot: `78288b42d358`. **5 files, 424,565 bytes**.
Bytes/SHA256 describe immutable Git blobs. Content commits identify last blob
changes, not necessarily the experiment's source revision. See the
[owner report](../../../docs/gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed) for source pins, commands, scope, actual verdict and
cleanup. Qualified graph inputs are a restricted model-image contract;
full logs and raw observations remain owner-reviewed externalization candidates.
The [ordinary-kernel fixture](../../../docs/gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3)
adds `graph-optim.json` and an independent numerical oracle. These kernels pass
as independent launches; the initial captured five-node chain timed out. The
fixture does not establish a production attention library or optimized-model
performance. No artifact bytes, generators, guests or pending lane files were changed.

The [multi-CTA model input](../../../docs/gpu-serve/l1.md#multi-cta-decoder-and-measured-selection-quote-45-step-4)
adds a witnessed one-node Graph of the full parallel decoder. It is distinct
from a tuned per-layer DAG. The published corrected five-node optimization
chain now passes; the initial timeout above remains historical.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [graph-optim.json](https://github.com/yunwei37/modelos/blob/907c062a6595c3fd3df9f98df66a5d30df9a6b13/serve/gpu-l1/launch/graph-optim.json) | 73,520 | `7d0c538c5cedd3b8f15f438237b1e440717eae881bde12fe8bfd61d83eb3be9e` | `907c062` | Recorded typed kernel input or independent numerical oracle; preserve fixture boundary |
| [graph-parallel.json](https://github.com/yunwei37/modelos/blob/907c062a6595c3fd3df9f98df66a5d30df9a6b13/serve/gpu-l1/launch/graph-parallel.json) | 176,879 | `5d9263eeeb317b71d0715d8fcdf2a88c587358142656354c7ed23d2a462e977d` | `907c062` | Recorded source/input/measurement or exact-run check; preserve its scope |
| [graph-qwen.json](https://github.com/yunwei37/modelos/blob/11ca7c2ccef3441f8bb9f512d1e84cc181213b2b/serve/gpu-l1/launch/graph-qwen.json) | 160,921 | `2eda6c8474cd76be89894a2e2c3631b19043cf1669b8ee915d4f5668d0136aec` | `11ca7c2` | Recorded typed kernel input or independent numerical oracle; preserve fixture boundary |
| [graph-smoke.json](https://github.com/yunwei37/modelos/blob/11ca7c2ccef3441f8bb9f512d1e84cc181213b2b/serve/gpu-l1/launch/graph-smoke.json) | 12,296 | `eedb405993380a8f4b54f7b8105cc8542f49c7dc298f8f99df6edb7ab404a6ce` | `11ca7c2` | Recorded typed kernel input or independent numerical oracle; preserve fixture boundary |
| [optim-oracle.json](https://github.com/yunwei37/modelos/blob/9f997bc38192063a7885ac0b7ea8251eda941f52/serve/gpu-l1/launch/optim-oracle.json) | 949 | `28b9b3a2e51773f412350b038eb0a8d91826a655035c3aa4be614feb4dcb72d7` | `9f997bc` | Recorded typed kernel input or independent numerical oracle; preserve fixture boundary |
