# Megakernel qualification evidence

The [owner report](README.md) distinguishes build, numerical qualification and
performance at the actual engine/precision/request boundary. Passing selected
Qwen inputs does not qualify new inputs or a production service. Failed
precision/engine controls and rejected rates remain literal. Sources and license
notices are retained with their owning lane; full binaries stay on the PVC.

Inventory snapshot: `e99dc7430248`. **11 files, 256,495 bytes**.
Sizes are logical Git blob bytes. SHA256 and content commits identify immutable
records, not necessarily the experimental source pin. The owner report retains
commands, source/config pins, literal verdicts and cleanup. Raw build products,
models and trace archives remain outside Git; full logs and dense measurements
are owner-reviewed externalization candidates. No artifact bytes were changed.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [automegakernel-import.json](https://github.com/yunwei37/modelos/blob/0ad927a51c2e6057e8e151f3a547f2314680f667/docs/megakernel/automegakernel-import.json) | 3,045 | `c31acf45eff14b5f2ea0ebf1b6f4fdf0a1c3b334be11426df17d4bf0bdec5e14` | `0ad927a` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dps-request-linux-timing-boot.log](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/dps-request-linux-timing-boot.log) | 14,977 | `f07e97a8aeaf21d4d8f6f9a481b9b42134e720b1709ba0edb20b4f59d1009e87` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dps-request-linux-timing-result.json](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/dps-request-linux-timing-result.json) | 2,976 | `02bda81003d5c18d1a6a7efbab78613b461fa13e55fa0f68efed7a76bc5bb363` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dps-request-native-reference-boot.log](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/dps-request-native-reference-boot.log) | 21,039 | `84ab84d329e3bc195fc9d9c87a04129533df70e58fe9bfd8247644c73d1bc581` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dps-request-native-reference-result.json](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/dps-request-native-reference-result.json) | 2,778 | `20209f8714e87ebe37604caa1c9b4292f56a130c2caba24838b29b170ade1510` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [l1-parallel-dps-request-r0-result.json](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/l1-parallel-dps-request-r0-result.json) | 2,826 | `56c5e5e1b503e8172b1db899650f7c86ed25566695ae63a4f50e2c847b2f82e0` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [l1-parallel-dps-request-r0.log](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/l1-parallel-dps-request-r0.log) | 35,569 | `a834ad86999cb8dfefbe9aa9096aa6d242809f69f7ce6c98c1b1953bb24e1c3f` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [mirage-gpu-qualification.json](https://github.com/yunwei37/modelos/blob/43f1df136bef3be1e8582d1e55ed45b004a30128/docs/megakernel/mirage-gpu-qualification.json) | 1,841 | `4be94fb53d2187a0323ce3ff60b90e11e4b2f1618a19c41edfe81663cad11f96` | `43f1df1` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [mirage-source-audit.json](https://github.com/yunwei37/modelos/blob/7c45baa6ad98b5b606b4781af3ee9e63e2cc9ca4/docs/megakernel/mirage-source-audit.json) | 149,702 | `f5c565fa39a1e70da095b7fa00691174c2aaaa569abae88d9d1b2ee3e15f4b75` | `7c45baa` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [paired-results.json](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/paired-results.json) | 20,003 | `809fedc72bf1f9aa21efd22914b409e492d7256090eff5eb237ed1e71482cb60` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [qwen-reduction-check.json](https://github.com/yunwei37/modelos/blob/7c45baa6ad98b5b606b4781af3ee9e63e2cc9ca4/docs/megakernel/qwen-reduction-check.json) | 1,739 | `5d966fcb0bde1bf8fcd9952ac79528e9f3ce61f87ca7a0ee454323cc31e38a66` | `7c45baa` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
