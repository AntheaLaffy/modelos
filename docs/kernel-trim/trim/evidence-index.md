# Trim checkpoint evidence

Inventory snapshot: `2198e7fbc662`. **55 files, 2,043,156 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../README.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

Keep checkpoint labels (`entry`, `core`, `mm`, `final`, `current`) distinct.
They are historical filenames, not interchangeable source revisions.
[Classification](classification.md) and [direct RM](direct-rm.md) explain the
retained boundaries; this inventory does not promote compile/no-GPU results
into hardware acceptance.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [before-reference-edges.tsv](before-reference-edges.tsv) | 29,128 | `3cdeba62482e44c6121af2c73bf40e3c66c673429ac58bddf3d5cffbe4ca0dc3` | `d4cf528` | Measurement/config/source inventory table |
| [builtin-gpu-boot.log](builtin-gpu-boot.log) | 13,964 | `b5a6c4a31eefb86c1a5c2c7b5cdeebb8c5829bfb221727bbbc20c546dd93692a` | `86e2a32` | Guest serial boot and lifecycle output |
| [builtin-gpu-build.log](builtin-gpu-build.log) | 9,586 | `0334d3937c9cc70c2f06557e0b5b0cd9a56966bda2b6fb4694d87b8023fb6755` | `86e2a32` | Compiler/build output; full-log externalization candidate |
| [builtin-gpu-measure.json](builtin-gpu-measure.json) | 66,769 | `253cadd805a64160f0173f2f242e46a4a775163184e82c745afe06277c1b2680` | `86e2a32` | Image sizes/hashes and detailed symbol/source measurements |
| [core-boot.log](core-boot.log) | 13,706 | `e6c27951b7cb7450c4bad24c98b9fa1b95b503699f6328dbf07884de075a78b5` | `a0f2399` | Guest serial boot and lifecycle output |
| [core-entry.json](core-entry.json) | 383 | `5b7b81e952e78738add4f2f2dd1dc726cd0b46991976daf10f9a92a2167ac3dc` | `a0f2399` | Static source/ELF audit record |
| [core-gpu-boot.log](core-gpu-boot.log) | 13,878 | `4c1b661f14a5caa8a41080c74ec07b115b519e6426995b43a10d0f1343df4f1e` | `a0f2399` | Guest serial boot and lifecycle output |
| [core-gpu-build.log](core-gpu-build.log) | 6,126 | `3fe7d439f3ac3167895738de699b45838d36186501a6edf373bdd259718b1058` | `a0f2399` | Compiler/build output; full-log externalization candidate |
| [core-gpu-entry.json](core-gpu-entry.json) | 387 | `8c1bd6c71ffb2261044c64e572a2d7b38960ff5f85782893fc3fbf00746ea9b0` | `a0f2399` | Static source/ELF audit record |
| [core-gpu-groups.json](core-gpu-groups.json) | 2,108 | `16e2f09c79a545e903e6be0b79f235de96f7af8338409d9d7030eca95b266282` | `a0f2399` | Per-directory linked-input and source-group inventory |
| [core-gpu-measure.json](core-gpu-measure.json) | 65,161 | `6f76284fb0e7f10e6695075749090f38b291fe3225700333b2682dc13178b7ed` | `a0f2399` | Image sizes/hashes and detailed symbol/source measurements |
| [core-groups.json](core-groups.json) | 1,816 | `6650b79c40e5e2324454834aa658181576863a824474425261bbc72467225358` | `a0f2399` | Per-directory linked-input and source-group inventory |
| [core-measure.json](core-measure.json) | 58,463 | `3f59ab74cdbfa6ff8570bb3cbcbd22516b86825381dee15c1501c6056272b936` | `a0f2399` | Image sizes/hashes and detailed symbol/source measurements |
| [core-rust-boot.log](core-rust-boot.log) | 13,842 | `2e7aec22371e19acb03b4562f85a260d31b37794df37dee9f321b4eed4e24c63` | `a0f2399` | Guest serial boot and lifecycle output |
| [core-rust-entry.json](core-rust-entry.json) | 388 | `d50394e0a7beb376df3d6a4d154c57385ea9f00af936d910faa10c7bc3a54b91` | `a0f2399` | Static source/ELF audit record |
| [core-rust-measure.json](core-rust-measure.json) | 59,380 | `437a2cfedf5c03459c0f658346bee389a9192d79c01e1352276ab2b5bea31845` | `a0f2399` | Image sizes/hashes and detailed symbol/source measurements |
| [core-to-current-bloat.txt](core-to-current-bloat.txt) | 131,909 | `2bbeb5aae79361090b1ba5a73ed3453cc430cbfbe80955d6ed426fe7a27a2572` | `d43a0bc` | Full generated symbol-size comparison |
| [current-cpu-boot.log](current-cpu-boot.log) | 10,701 | `9226a46745610deb457f3ae47f8786862b09f63de679c321e77f42fd8db9ebeb` | `d43a0bc` | Guest serial boot and lifecycle output |
| [current-cpu-entry.json](current-cpu-entry.json) | 382 | `edfa8878e1376e79c93b2f9746bd40f8469106d7ec2367b9e13f69a9d5d81417` | `d43a0bc` | Static source/ELF audit record |
| [current-cpu-groups.json](current-cpu-groups.json) | 1,814 | `64b62ff7ac1ddc98697b2c4d5c060736a41d83a199f1e2401e3551c0b047a616` | `d43a0bc` | Per-directory linked-input and source-group inventory |
| [current-cpu-measure.json](current-cpu-measure.json) | 54,626 | `2ae904567d744c8c3475b17617a0cd39cf408cb0ae96a3772bd6453d73307443` | `d43a0bc` | Image sizes/hashes and detailed symbol/source measurements |
| [current-nvidia-boot.log](current-nvidia-boot.log) | 13,886 | `cc49f7ac04e3681aba6d3322824ecbc23fa47477e1de31d6713c19792c838a22` | `d43a0bc` | Guest serial boot and lifecycle output |
| [current-nvidia-build.log](current-nvidia-build.log) | 8,607 | `acc233a127296aade7e8cad2fe376b03643b5f62f47a2e813bbe88920c9987fc` | `d43a0bc` | Compiler/build output; full-log externalization candidate |
| [current-nvidia-entry.json](current-nvidia-entry.json) | 389 | `295e69f37f36e80372e977639d0cb90a1630e038f977061094965ac1c5f8d1f4` | `d43a0bc` | Static source/ELF audit record |
| [current-nvidia-groups.json](current-nvidia-groups.json) | 2,110 | `5bdcc423e99da382c19a5d22e89c7263ea0aeabb9f31035d53268679f9c8b26a` | `d43a0bc` | Per-directory linked-input and source-group inventory |
| [current-nvidia-measure.json](current-nvidia-measure.json) | 64,258 | `34e3ff2d6efff7692eec4f70492c2b353a6bf9f50e5d9f86b5ef0cd348480092` | `d43a0bc` | Image sizes/hashes and detailed symbol/source measurements |
| [current-rust-boot.log](current-rust-boot.log) | 10,840 | `6b5b3bfb43d7fb378a2fc00a9a388a4ba1db5f6cf1f1c7f5eee614b3a9f3b9aa` | `d43a0bc` | Guest serial boot and lifecycle output |
| [current-rust-entry.json](current-rust-entry.json) | 387 | `819bb7486d6f46e67b4fd44754724df73c6f2623f76ec12863a9c3fafa00b42c` | `d43a0bc` | Static source/ELF audit record |
| [current-rust-measure.json](current-rust-measure.json) | 55,543 | `f4c2160d729099397d49de66b7b20fb17e40a6aefd504058894f7cb598fbe7ee` | `d43a0bc` | Image sizes/hashes and detailed symbol/source measurements |
| [driver-core-source-calls.tsv](driver-core-source-calls.tsv) | 23,999 | `5f32b086b0a218cd13e14f4a936748044a20220fb131c88524f5bd71d340db5a` | `a0f2399` | Measurement/config/source inventory table |
| [driver-linux-imports.tsv](driver-linux-imports.tsv) | 3,897 | `75a350604ded1f3d63bdb9e08ea5a75884cf335a704a995df4e2cc5902fd56c8` | `d43a0bc` | Measurement/config/source inventory table |
| [entry-boot.log](entry-boot.log) | 15,606 | `a69cae414d26fcd9c98f68c069b5f6e71e77e7acf27d9b7092d9f12a9ad7d62b` | `7bc9d72` | Guest serial boot and lifecycle output |
| [entry-inventory.tsv](entry-inventory.tsv) | 422 | `9fec3ebbde5311b51160bce6791baa98f18db218b4c12fb6cb8ee7ddbf3471b8` | `7bc9d72` | Measurement/config/source inventory table |
| [entry-measure.json](entry-measure.json) | 77,497 | `3078b099f8a38d53fd786fef3c6556b9f4b6c611ba939c58b721d8744191d45c` | `7bc9d72` | Static source/ELF audit record |
| [entry-nvidia-build.log](entry-nvidia-build.log) | 104,831 | `46f05e301ba44a3d681e745df61ca376a2c94333bb6c9b88ecaabc9c6088779b` | `7bc9d72` | Compiler/build output; full-log externalization candidate |
| [final-boot.log](final-boot.log) | 13,866 | `5ed22d432ffcb35800021832a88d41a51bdcf0857b4888b3912a06d7ffe193c5` | `2eefd82` | Guest serial boot and lifecycle output |
| [final-entry.json](final-entry.json) | 384 | `0ca1df9463c91a6a8dc4392f28a56338e24146e17fcfb7ec49ed8506e62a10cd` | `2eefd82` | Static source/ELF audit record |
| [final-gpu-boot.log](final-gpu-boot.log) | 14,042 | `c3d261d22c1f53913d5a88f238bb0936688d559736e09959aa13fa46f063f8b2` | `2eefd82` | Guest serial boot and lifecycle output |
| [final-gpu-build.log](final-gpu-build.log) | 6,131 | `e460c504a0b7f587363c74b05fe1c11ae821d340fddfb1fc7146f5bd3fb7cb6a` | `2eefd82` | Compiler/build output; full-log externalization candidate |
| [final-gpu-entry.json](final-gpu-entry.json) | 388 | `1aa8ec2dbc4d788db2a18a90de44f9bfddc2d819aaa51f10e793c8c5fc4e396f` | `2eefd82` | Static source/ELF audit record |
| [final-gpu-groups.json](final-gpu-groups.json) | 2,110 | `8edb50014f02c96670cc3339b580f208b06621a43f57b600cbc2413c99111154` | `2eefd82` | Per-directory linked-input and source-group inventory |
| [final-gpu-measure.json](final-gpu-measure.json) | 65,470 | `4ba6d19fa1e9024e815d2c4bd354d1380712de046a0f35cc2eb8ae597d61fc79` | `2eefd82` | Image sizes/hashes and detailed symbol/source measurements |
| [final-groups.json](final-groups.json) | 1,817 | `862235b2740015b78a52b80d627610643222e7f97032f22e0441cf8f223f72a5` | `2eefd82` | Per-directory linked-input and source-group inventory |
| [final-measure.json](final-measure.json) | 58,772 | `0db32d81bbf21dec0b37f505e0534c6929d1b1a158250a8775ef54c30df72f92` | `2eefd82` | Image sizes/hashes and detailed symbol/source measurements |
| [final-rust-boot.log](final-rust-boot.log) | 14,004 | `9bb4cdb2db0cf32d785882b96a897a4070fe92602b004a43b527695570c02b37` | `2eefd82` | Guest serial boot and lifecycle output |
| [final-rust-entry.json](final-rust-entry.json) | 389 | `dd56ca3ae530dd587ae809fcf68efa79ecd194347c93faa5e2cfafaacde46773` | `2eefd82` | Static source/ELF audit record |
| [final-rust-measure.json](final-rust-measure.json) | 59,689 | `92a1c1061f8cde7177967ba9eeb2abcc30f7d33b85257c7f316cf0c0231464e5` | `2eefd82` | Image sizes/hashes and detailed symbol/source measurements |
| [final-to-core-bloat.txt](final-to-core-bloat.txt) | 129,158 | `076d7bbdda9bd57b6568963d145d0654c219af21ec4f454efaaaec9b58f0e247` | `a0f2399` | Full generated symbol-size comparison |
| [lifecycle-before-fix.log](lifecycle-before-fix.log) | 12,651 | `890b7f064b03dfed31827c0fe21626279ba8757b6290e4a06c18d23d94363ce2` | `2eefd82` | Retained command, diagnostic or lifecycle log |
| [mm-boot.log](mm-boot.log) | 13,796 | `b4c94b6526310af71689b2466a8da59353bc1896e5f6655c653321a643cb742b` | `f9b27d5` | Guest serial boot and lifecycle output |
| [mm-measure.json](mm-measure.json) | 60,686 | `21655b16f95772c4add394dce97cd24f10eb4539d842ab8e92c1621887c08eaf` | `f9b27d5` | Image sizes/hashes and detailed symbol/source measurements |
| [mm-rust-boot.log](mm-rust-boot.log) | 13,931 | `d4ead90523846f46d43db4512ab51049f41372aa07aebfeebdc40a2a954ddf8d` | `86e2a32` | Guest serial boot and lifecycle output |
| [mm-rust-measure.json](mm-rust-measure.json) | 61,603 | `cf8bbba2af0d4af9e1b3599c7771e2cdabc4cd36a36a4b82a939f07547eeeec1` | `86e2a32` | Image sizes/hashes and detailed symbol/source measurements |
| [mm-to-final-bloat.txt](mm-to-final-bloat.txt) | 574,114 | `0717a2de27a0102ce94b7f1a5c8a7ebab54535ebe4e7dba29cf72925ff7c0d10` | `2eefd82` | Full generated symbol-size comparison |
| [source-exclusions.tsv](source-exclusions.tsv) | 3,366 | `cebbc85ac735fded6c4080f899e6aec640cb942df769f8a47bd3f8bf1215dc4c` | `f9b27d5` | Measurement/config/source inventory table |
