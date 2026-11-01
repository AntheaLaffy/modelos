# GPU evidence inventory

Inventory snapshot: `7e71dd5ebc9a`. **33 files, 284,571 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](l1.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

The [L1 generated-input index](../../serve/gpu-l1/README.md) distinguishes the
2.15-MB incomplete audit candidate from the 6,957-byte workload/template input and accepted symbolic resource trace.
Kexec evidence remains at [its current results location](../../serve/gpu-kexec/results/README.md).
L2 has no committed raw tape; its sizes/hashes and capture gaps are reported in
[the L2 report](l2.md). The following external sizes are copied from the lane
reports, not freshly measured PVC files:

| External observation | Reported bytes | Provenance and boundary |
| --- | ---: | --- |
| L1 `20261101-001103/events.bin` | 309,142,070 | [Measured record](l1.md#measured-record); SHA256 `0c33fc445e39233d76cc3759c509ecb3acda693985c4394207b4114bbbb65ef4`; under `/workspaces/traces/l1/` |
| L2 `joint1/tape.bin` | 160,815,322 | [Joint observations](l2.md#joint-observations-and-the-replay-admission-blocker); SHA256 `b74bac0a098eb3053387fe7b78151c3c9205a6e4b176683be6fc4ac04fd8b057`; under `/workspaces/traces/l2/` |
| L2 `joint2/tape.bin` | 161,058,538 | Same report; SHA256 `bd6de848e0f26360ff3633c8b110635f3ca4e3cab4fffb94e78da0e25f54c1c9`; raw recordings do not qualify RM-free replay |

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [l1-ablate-00000101-boot.log](l1-ablate-00000101-boot.log) | 3,204 | `8492b2f8ea20061e50b7768f80c9af8925223a6251506e7737251f0a83b959f9` | `8ce41c3` | Retained guest console or compiler output |
| [l1-ablate-00000101-result.json](l1-ablate-00000101-result.json) | 2,495 | `f052b20aceeb11da7d4dd1b10a70af0b6080be21a564c104e42b24d2ebf57e51` | `8ce41c3` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-ablate-2080012f-83de0309-boot.log](l1-ablate-2080012f-83de0309-boot.log) | 4,059 | `b257ee8edf740c637c9aec07c6460dac4bd2db1321d73830d0f3c9206c99d9db` | `8ce41c3` | Retained guest console or compiler output |
| [l1-ablate-2080012f-83de0309-result.json](l1-ablate-2080012f-83de0309-result.json) | 2,549 | `5e6481e6e35a7b1f681d4861e600abd52cc203eed0e2d5282cda1c3101b7ca0e` | `8ce41c3` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-ablate-2080012f-boot.log](l1-ablate-2080012f-boot.log) | 4,026 | `288dfcba16944f85d4424ff1e2ce121deba7558de53c4ddcc3781aa71cb21d44` | `8ce41c3` | Retained guest console or compiler output |
| [l1-ablate-2080012f-result.json](l1-ablate-2080012f-result.json) | 2,508 | `6ecf48aab6841fa91fb575d63cb8ecfcd37cbfcb41a3596a02b0f6c7a317a614` | `8ce41c3` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-ablate-2080014a-boot.log](l1-ablate-2080014a-boot.log) | 3,219 | `d4073e7888a63eb11e0f756448bc275e99af6e5278b0b1a5f453aed7d45e6e08` | `8ce41c3` | Retained guest console or compiler output |
| [l1-ablate-2080014a-result.json](l1-ablate-2080014a-result.json) | 2,506 | `af4b85a3148ba22e93c1fdeb39fd207ada928fcf2f8572fd9e94a8766f763b8f` | `8ce41c3` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-ablate-83de0309-boot.log](l1-ablate-83de0309-boot.log) | 4,026 | `6c9e9153dcccddc8e3d00fc572df842b96bf35a6bec01ea8978265d2f63fc1a0` | `8ce41c3` | Retained guest console or compiler output |
| [l1-ablate-83de0309-result.json](l1-ablate-83de0309-result.json) | 2,509 | `63c57201e24f9b0a989f8f030d0b05c708fd513c150f842792f9cd8201ee1f4d` | `8ce41c3` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-generalized-entry.json](l1-generalized-entry.json) | 390 | `563d971589f7b773c3f2b4b360732877304103b6bcb6b10ac0dbca6fad5b3de0` | `7e71dd5` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-modelos-probe-result.json](l1-modelos-probe-result.json) | 2,183 | `8918b5a294e0c5f8ff0d325ab3a5cca44c7587f2e3aba03a8ccbd1da3b64ac56` | `8ce41c3` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-modelos-probe.log](l1-modelos-probe.log) | 19,015 | `87e1026c1d60d19c745c862e8ed5c4c910c5eae697fb35181c44cce4341e57db` | `8ce41c3` | Retained guest console or compiler output |
| [l1-qwen-12g2c-checked.json](l1-qwen-12g2c-checked.json) | 7,081 | `437331a7719a55d65ce2d03ae998ec05d13a2f88f846ff0133c5d2d72a66d32b` | `7e71dd5` | Independent comparison of actual returned GPU token IDs |
| [l1-qwen-12g2c-result.json](l1-qwen-12g2c-result.json) | 2,649 | `0b576b86854f910a316e132d78afa7b9f37696195a7ca6d1bd1510d47be66808` | `7e71dd5` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-qwen-12g2c.log](l1-qwen-12g2c.log) | 46,222 | `b8d94cd4e9a9b513eee61cb55e3aaf4da28cdbaebf58e2f3472f6bf2bb787356` | `7e71dd5` | Retained guest console or compiler output |
| [l1-qwen-8g4c-checked.json](l1-qwen-8g4c-checked.json) | 7,083 | `d5459ca6d23d5609c78f6ce4fc45e1fb86417b2f2ea9c6fd66cf7423a54b1559` | `7e71dd5` | Independent comparison of actual returned GPU token IDs |
| [l1-qwen-8g4c-result.json](l1-qwen-8g4c-result.json) | 2,636 | `69cf93b8d5b07f3a96dc7c675a448240d84dd1708035061ab441a81b3a034f66` | `7e71dd5` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-qwen-8g4c.log](l1-qwen-8g4c.log) | 45,971 | `a96573c262949c7559b510e52a122cebb90d5752d5eac975f9b3112d406b0e06` | `7e71dd5` | Retained guest console or compiler output |
| [l1-qwen-checked.json](l1-qwen-checked.json) | 7,084 | `b82bd983aea567ecebe6409480a1bc1b012d910de0f189a75bbc24b5dc8f133f` | `5d30645` | Independent comparison of actual returned GPU token IDs |
| [l1-qwen-compile.log](l1-qwen-compile.log) | 354 | `61607b6e35e50192456266af30953221176c4a18af9045d69669ef3f22e03b13` | `5d30645` | Retained guest console or compiler output |
| [l1-qwen-result.json](l1-qwen-result.json) | 2,411 | `9037ec2506aadccae051fe1c72784d3a1389c49812ef008a2c1de9abe13c62e6` | `5d30645` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-qwen.log](l1-qwen.log) | 45,113 | `b31bc4fad65c5b4084a49ddcfd979cc2531b5ac40c76760ac97b1c8f736d706b` | `5d30645` | Retained guest console or compiler output |
| [l1-record-boot.log](l1-record-boot.log) | 3,859 | `d4532d73896623de78b7b5e8047836e802d2c1054a4d28759e6788f3b80f0906` | `9617799` | Retained guest console or compiler output |
| [l1-record-result.json](l1-record-result.json) | 2,450 | `4af45776f9a17926391d2939aadcce832938aac0b288fb0d0527358d20090fb5` | `9617799` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-replay-matrix.json](l1-replay-matrix.json) | 6,175 | `2702db9c6327ab486bbe7b89d2292517a9ebdc4bd9b98d409c1bb92941f0dba1` | `7e71dd5` | Two fresh guest configurations, identical image/trace and 320/320 per run |
| [l1-replay-result.json](l1-replay-result.json) | 2,244 | `4c9fa2820be2ab250da75261e881d6aa547d6ce97424604854f8afb939c0d5c4` | `7d68c6e` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-replay.log](l1-replay.log) | 21,010 | `eba87a2d0e6c6ed02149cbaa0bad2694ab65b6f4d3a0d88557fd002b2c1b4145` | `7d68c6e` | Retained guest console or compiler output |
| [l1-resources-result.json](l1-resources-result.json) | 2,268 | `e3936ea3f8ea609dd9ca5d8e5e736f71a50adb439583a436724d759df6ee5e42` | `7d68c6e` | Observed run, source/artifact hashes or format/static check manifest |
| [l1-resources.log](l1-resources.log) | 20,706 | `e594a3ee51fa72ac0ef40479ad54f4f2345d9bc49072e387434422be24f89d4d` | `7d68c6e` | Retained guest console or compiler output |
| [l1-trace-format-check.json](l1-trace-format-check.json) | 398 | `bb98050f8754a3348f7228d789842ccd31ed55ad953101e6e41221c7d8e9a2b8` | `7e71dd5` | Observed run, source/artifact hashes or format/static check manifest |
| [reference-boot.log](reference-boot.log) | 3,951 | `65d601671aac2b45d0f5d8ec9d771c63837b6c9f9e2a5f564696f0bfcbc91689` | `1d9d936` | Retained guest console or compiler output |
| [reference-result.json](reference-result.json) | 2,217 | `8b8be43d9e3c8ccf9b368e29e0938dccfc511c81c56bd4ced0250caa8878fb5d` | `1d9d936` | Observed run, source/artifact hashes or format/static check manifest |
