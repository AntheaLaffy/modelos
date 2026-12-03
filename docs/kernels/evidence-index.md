# Production-kernel source provenance

The [owner report](PROVENANCE.md) distinguishes build, numerical qualification and
performance at the actual engine/precision/request boundary. Passing selected
Qwen inputs does not qualify new inputs or a production service. Failed
precision/engine controls and rejected rates remain literal. Sources and license
notices are retained with their owning lane; full binaries stay on the PVC.

Paths and content commits identify the retained Git records; sizes are logical
blob bytes. Content commits are not necessarily the experimental source pin.
The owner report retains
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
Paths, sizes and content commits identify the inventory records. Content
commits identify the last blob change, not necessarily the experimental source
pin. Owner reports retain
commands, environment, source/config pins, literal verdicts and cleanup.
Original bytes and producer paths are unchanged; full logs/dense generated
measurements are owner-reviewed externalization candidates.

| Artifact | Bytes | Content commit | Purpose |
| --- | ---: | --- | --- |
| [dependencies.json](https://github.com/yunwei37/modelos/blob/5001b92ab601475abf368cad135c6329cfa514fc/docs/kernels/dependencies.json) | 5,461 | `5001b92` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [families.json](https://github.com/yunwei37/modelos/blob/534e7a8b68d2556c017c65cc417143461aa3d4cf/docs/kernels/families.json) | 67,088 | `534e7a8` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [inventory.json](https://github.com/yunwei37/modelos/blob/534e7a8b68d2556c017c65cc417143461aa3d4cf/docs/kernels/inventory.json) | 3,803,259 | `534e7a8` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-attempts.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-attempts.json) | 7,139 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-binding.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-binding.json) | 9,897 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-copy-binding.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-copy-binding.json) | 9,897 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-copy-boot.log](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-copy-boot.log) | 21,977 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-copy-result.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-copy-result.json) | 13,539 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-prefill-binding.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-prefill-binding.json) | 14,062 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-prefill-boot.log](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-prefill-boot.log) | 22,062 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [native-prefill-result.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/native-prefill-result.json) | 18,056 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [retention.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/retention.json) | 1,784 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [sources.json](https://github.com/yunwei37/modelos/blob/dd7bbe3a9bc8048275ae909ef1aa43484b557ed8/docs/kernels/sources.json) | 21,207 | `dd7bbe3` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [stock-abi.json](https://github.com/yunwei37/modelos/blob/5fd907c199cb0ef7acd9ebbfcb48bf80033a211a/docs/kernels/stock-abi.json) | 5,662 | `5fd907c` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
