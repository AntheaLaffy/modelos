# Recorded CUDA Graph input inventory

Inventory snapshot: `6a3cc448ae41`. **2 files, 173,217 bytes**.
Bytes/SHA256 describe immutable Git blobs. Content commits identify last blob
changes, not necessarily the experiment's source revision. See the
[owner report](../../../docs/gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed) for source pins, commands, scope, actual verdict and
cleanup. Qualified graph inputs are a restricted model-image contract;
full logs and raw observations remain owner-reviewed externalization candidates.
No artifact bytes, generators, guests or pending lane files were changed.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [graph-qwen.json](https://github.com/yunwei37/modelos/blob/11ca7c2ccef3441f8bb9f512d1e84cc181213b2b/serve/gpu-l1/launch/graph-qwen.json) | 160,921 | `2eda6c8474cd76be89894a2e2c3631b19043cf1669b8ee915d4f5668d0136aec` | `11ca7c2` | Recorded executable graph-node payload and typed binding input; qualified subset only |
| [graph-smoke.json](https://github.com/yunwei37/modelos/blob/11ca7c2ccef3441f8bb9f512d1e84cc181213b2b/serve/gpu-l1/launch/graph-smoke.json) | 12,296 | `eedb405993380a8f4b54f7b8105cc8542f49c7dc298f8f99df6edb7ab404a6ce` | `11ca7c2` | Recorded executable graph-node payload and typed binding input; qualified subset only |
