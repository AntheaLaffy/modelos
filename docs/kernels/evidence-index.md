# Production-kernel source provenance

The [owner report](PROVENANCE.md) distinguishes build, numerical qualification and
performance at the actual engine/precision/request boundary. Passing selected
Qwen inputs does not qualify new inputs or a production service. Failed
precision/engine controls and rejected rates remain literal. Sources and license
notices are retained with their owning lane; full binaries stay on the PVC.

Inventory snapshot: `e99dc7430248`. **2 files, 21,914 bytes**.
Sizes are logical Git blob bytes. SHA256 and content commits identify immutable
records, not necessarily the experimental source pin. The owner report retains
commands, source/config pins, literal verdicts and cleanup. Raw build products,
models and trace archives remain outside Git; full logs and dense measurements
are owner-reviewed externalization candidates. No artifact bytes were changed.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [dependencies.json](https://github.com/yunwei37/modelos/blob/5001b92ab601475abf368cad135c6329cfa514fc/docs/kernels/dependencies.json) | 5,461 | `b27f652544eec61fa873c7ca1692f4a4fde31b8e1332969b81cdaf7712d8762c` | `5001b92` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [sources.json](https://github.com/yunwei37/modelos/blob/5001b92ab601475abf368cad135c6329cfa514fc/docs/kernels/sources.json) | 16,453 | `ce86549702c3aa15eba3ef6bfe26987fb237aae668d2ca67584a433faf09cc3e` | `5001b92` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
