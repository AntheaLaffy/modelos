# Megakernel qualification evidence

The [owner report](README.md) distinguishes build, numerical qualification and
performance at the actual engine/precision/request boundary. Passing selected
Qwen inputs does not qualify new inputs or a production service. Failed
precision/engine controls and rejected rates remain literal. Sources and license
notices are retained with their owning lane; full binaries stay on the PVC.

Sizes are logical Git blob bytes. SHA256 and content commits identify immutable
records, not necessarily the experimental source pin. The owner report retains
commands, source/config pins, literal verdicts and cleanup. Raw build products,
models and trace archives remain outside Git; full logs and dense measurements
are owner-reviewed externalization candidates. No artifact bytes were changed.


The [optimized DPS gate](optimization/native.md) checks 1,792 tokens per OS
at 546.170 Linux / 550.292 ModelOS tok/s using one identical compatible cubin.
Stock-engine tuning reaches 740.884 tok/s on a different TMA binary. The
1.4493x engine gain and observed +0.755% OS-pair difference have separate
boundaries; no causal OS advantage, TCP or broader-input eligibility is inferred.

Inventory snapshot: `f645cc7d2308`. **21 files, 365,906 bytes**.
Sizes/SHA256 identify immutable Git blobs. Content commits identify the last
blob change, not necessarily the experimental source pin. Owner reports retain
commands, environment, source/config pins, literal verdicts and cleanup.
Original bytes and producer paths are unchanged; full logs/dense generated
measurements are owner-reviewed externalization candidates.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [automegakernel-import.json](https://github.com/yunwei37/modelos/blob/0ad927a51c2e6057e8e151f3a547f2314680f667/docs/megakernel/automegakernel-import.json) | 3,045 | `c31acf45eff14b5f2ea0ebf1b6f4fdf0a1c3b334be11426df17d4bf0bdec5e14` | `0ad927a` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dps-debug-prefill-boot.log](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/dps-debug-prefill-boot.log) | 18,135 | `c4a3208bff58b37eb85c903fae6bc578c3805261d36bd944e3f7209228fc7174` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [dps-debug-prefill-result.json](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/dps-debug-prefill-result.json) | 3,028 | `4c8e37f00999fd6cad5a09f0b6505f0b0335dc69952df0e2993021232fced4d2` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [dps-debug-prefill-v3-boot.log](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/dps-debug-prefill-v3-boot.log) | 4,633 | `a22c4ababdcfe74abf32311192561fc46c0169a9e74a7b6bf2a23beeb6948d9a` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [dps-debug-prefill-v3-result.json](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/dps-debug-prefill-v3-result.json) | 2,980 | `8571568f59c49d7c9cdf8f8b5687821875ebda6cd768c6dae6de3df42bd9e091` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [dps-optimized-linux-timing-boot.log](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/dps-optimized-linux-timing-boot.log) | 14,956 | `be405330e51175e21698be986263db623fa550d941b2ccd3d37ec9d73dd2e934` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [dps-optimized-linux-timing-result.json](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/dps-optimized-linux-timing-result.json) | 3,021 | `e58b52658fe74cb9dfe1c1671da4e3ab2126d386cc29a880e5cf70eb574ee3ef` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [dps-optimized-native-reference-boot.log](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/dps-optimized-native-reference-boot.log) | 21,295 | `9fcb0bb12c0e3a9b59f22ca4ce5bf62fd18ed7f1b3d3bcc3b2f7f477370bb72c` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [dps-optimized-native-reference-result.json](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/dps-optimized-native-reference-result.json) | 3,002 | `b007ef4925cd8a5e83226c5ca3c0f8154aff2996dd33e1a939e131cf4799c518` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [dps-request-linux-timing-boot.log](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/dps-request-linux-timing-boot.log) | 14,977 | `f07e97a8aeaf21d4d8f6f9a481b9b42134e720b1709ba0edb20b4f59d1009e87` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dps-request-linux-timing-result.json](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/dps-request-linux-timing-result.json) | 2,976 | `02bda81003d5c18d1a6a7efbab78613b461fa13e55fa0f68efed7a76bc5bb363` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dps-request-native-reference-boot.log](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/dps-request-native-reference-boot.log) | 21,039 | `84ab84d329e3bc195fc9d9c87a04129533df70e58fe9bfd8247644c73d1bc581` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dps-request-native-reference-result.json](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/dps-request-native-reference-result.json) | 2,778 | `20209f8714e87ebe37604caa1c9b4292f56a130c2caba24838b29b170ade1510` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [l1-parallel-dps-optimized-r0-result.json](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/l1-parallel-dps-optimized-r0-result.json) | 2,827 | `7c06bf23bd52e115a436d9ca8aa5a48dea879af3a4bdb4796e25f21525f8e1d8` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [l1-parallel-dps-optimized-r0.log](https://github.com/yunwei37/modelos/blob/f0cd8997626c2e4ce43e3dbed7666129b3ba70c2/docs/megakernel/l1-parallel-dps-optimized-r0.log) | 35,534 | `224a954721e05a4abe638af38fb61e4f21ac25e01086e8864d6929ba7536a76a` | `f0cd899` | Exact-run input, configuration, output, observation or retention receipt; use owner verdict |
| [l1-parallel-dps-request-r0-result.json](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/l1-parallel-dps-request-r0-result.json) | 2,826 | `56c5e5e1b503e8172b1db899650f7c86ed25566695ae63a4f50e2c847b2f82e0` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [l1-parallel-dps-request-r0.log](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/l1-parallel-dps-request-r0.log) | 35,569 | `a834ad86999cb8dfefbe9aa9096aa6d242809f69f7ce6c98c1b1953bb24e1c3f` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [mirage-gpu-qualification.json](https://github.com/yunwei37/modelos/blob/43f1df136bef3be1e8582d1e55ed45b004a30128/docs/megakernel/mirage-gpu-qualification.json) | 1,841 | `4be94fb53d2187a0323ce3ff60b90e11e4b2f1618a19c41edfe81663cad11f96` | `43f1df1` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [mirage-source-audit.json](https://github.com/yunwei37/modelos/blob/7c45baa6ad98b5b606b4781af3ee9e63e2cc9ca4/docs/megakernel/mirage-source-audit.json) | 149,702 | `f5c565fa39a1e70da095b7fa00691174c2aaaa569abae88d9d1b2ee3e15f4b75` | `7c45baa` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [paired-results.json](https://github.com/yunwei37/modelos/blob/ed4d51de40e8827ee2dd8b0f14b1984dc4d299c2/docs/megakernel/paired-results.json) | 20,003 | `809fedc72bf1f9aa21efd22914b409e492d7256090eff5eb237ed1e71482cb60` | `ed4d51d` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [qwen-reduction-check.json](https://github.com/yunwei37/modelos/blob/7c45baa6ad98b5b606b4781af3ee9e63e2cc9ca4/docs/megakernel/qwen-reduction-check.json) | 1,739 | `5d966fcb0bde1bf8fcd9952ac79528e9f3ce61f87ca7a0ee454323cc31e38a66` | `7c45baa` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
