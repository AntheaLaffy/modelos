# Production-kernel source provenance

The [owner report](PROVENANCE.md) distinguishes build, numerical qualification and
performance at the actual engine/precision/request boundary. Passing selected
Qwen inputs does not qualify new inputs or a production service. Failed
precision/engine controls and rejected rates remain literal. Sources and license
notices are retained with their owning lane; full binaries stay on the PVC.

Sizes are logical Git blob bytes. SHA256 and content commits identify immutable
records, not necessarily the experimental source pin. The owner report retains
commands, source/config pins, literal verdicts and cleanup. Raw build products,
models and trace archives remain outside Git; full logs and dense measurements
are owner-reviewed externalization candidates. No artifact bytes were changed.


The [executed production-kernel inventory](EXTRACTION.md) retains exact module
and function provenance; inventory.json is a 3,803,259-byte generated record,
not a cubin. Full loaded ELF/PTX binaries remain outside Git. The
[native copy fixture](NATIVE.md) checks 96 words per repetition, while exact
production attention fails Xid 13/timeout. No copied-kernel Qwen serving path
or native token/s is qualified; the strict BF16 baseline gate remains separate.

Inventory snapshot: `f645cc7d2308`. **14 files, 4,021,090 bytes**.
Sizes/SHA256 identify immutable Git blobs. Content commits identify the last
blob change, not necessarily the experimental source pin. Owner reports retain
commands, environment, source/config pins, literal verdicts and cleanup.
Original bytes and producer paths are unchanged; full logs/dense generated
measurements are owner-reviewed externalization candidates.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [dependencies.json](https://github.com/yunwei37/modelos/blob/5001b92ab601475abf368cad135c6329cfa514fc/docs/kernels/dependencies.json) | 5,461 | `b27f652544eec61fa873c7ca1692f4a4fde31b8e1332969b81cdaf7712d8762c` | `5001b92` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [families.json](https://github.com/yunwei37/modelos/blob/534e7a8b68d2556c017c65cc417143461aa3d4cf/docs/kernels/families.json) | 67,088 | `13f91df9fb2574ab724898a089c4f9f547e4d89d4fae7b7d149c81178e3f3350` | `534e7a8` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [inventory.json](https://github.com/yunwei37/modelos/blob/534e7a8b68d2556c017c65cc417143461aa3d4cf/docs/kernels/inventory.json) | 3,803,259 | `ea0271c4228b2d7fb6aee83a45a1322891047c52b4da68584394849b87dbc707` | `534e7a8` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-attempts.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-attempts.json) | 7,139 | `4a676ea5f06eb32b3212095f024dea95c364f99fc707c8a0f309a7307c914dca` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-binding.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-binding.json) | 9,897 | `dd3536f237ba81ccb191402d55f698fbe4f0473cff7b09a5e94c2fb2d2dbe250` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-copy-binding.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-copy-binding.json) | 9,897 | `dd3536f237ba81ccb191402d55f698fbe4f0473cff7b09a5e94c2fb2d2dbe250` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-copy-boot.log](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-copy-boot.log) | 21,977 | `561f074b4b9c4850dffdab76d474ed62de8353ce1e56db686017ff284a245032` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-copy-result.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-copy-result.json) | 13,539 | `1e912b8a651f37b9117818680b078502fb9b254479ab8f0d4783f366461ac132` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-prefill-binding.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-prefill-binding.json) | 14,062 | `c4e546e917d2c5b5438d187e35895ec41a35d16ffc14a4510257f51dc9b5f03f` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-prefill-boot.log](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-prefill-boot.log) | 22,062 | `f51deaa1372d0314cb1d84a4530d26f0db9a2d4f4fba06fc92e6b518cd8ffd81` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-prefill-result.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-prefill-result.json) | 18,056 | `9c57a96446c222b9dcb8d01c5c5278b1f2371a56f396f8b930640434a7e3bd1a` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [retention.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/retention.json) | 1,784 | `22eaf9d805dad2e8e5c17c9653b488fd72bacf6a06472aa53f7103018147818d` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [sources.json](https://github.com/yunwei37/modelos/blob/dd7bbe3a9bc8048275ae909ef1aa43484b557ed8/docs/kernels/sources.json) | 21,207 | `9ead902df11854577dbee121e30f4aea63b0da83fd49e84969db789e764224fa` | `dd7bbe3` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [stock-abi.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/stock-abi.json) | 5,662 | `2827c267a5e87bd62e6e802ba1fecb3131a7f3213a56d7ed6a81d018e14b234b` | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
