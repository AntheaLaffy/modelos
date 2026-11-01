# CPU rerun evidence: 2026-11-01-183106Z-686884

Inventory snapshot: `7e71dd5ebc9a`. **26 files, 357,434 bytes**.
Sizes/SHA256 describe committed Git blobs. Content commits identify the last
change to each blob, not necessarily the experiment's source revision.
[Owner report](../../2026-10-31-summary.md) records commands, source pins and acceptance boundaries.
Artifact contents, generators and lifecycle are unchanged by this inventory.

Retain the literal suite and static/runtime verdicts. Functional success does
not override the common serving-image source-deletion audit.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [host-check.json](host-check.json) | 859 | `9064639073f8d4ce5b7375c072f7f149c6ff03e6d079079508e597739f6516d6` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [integration-boot.log](integration-boot.log) | 38,253 | `e103bcacc9276af676773779a9fe1800a274ae178de1dfed82c68b1ce042caf9` | `86cb8fc` | Observed guest console and lifecycle |
| [integration-build.log](integration-build.log) | 99,417 | `ccaa618f5f927040ad08cc48af9df1282dfea779db3e3c42df56f6783c56cc2c` | `86cb8fc` | Observed guest console and lifecycle |
| [integration-client.log](integration-client.log) | 1,242 | `162f2194b7c9303e28e21fe2d0acb480a92c761f195943fee0f4cf0e98876965` | `86cb8fc` | Observed guest console and lifecycle |
| [integration-controller.log](integration-controller.log) | 251 | `ba06da184b4182b1cf9afb1072a684f82129779afd506d8f0d6d5a1e0d4aef5d` | `86cb8fc` | Observed guest console and lifecycle |
| [integration-results.json](integration-results.json) | 11,309 | `ba3afd06d044aff8843e79b84b98051e3dc27bdc33579c97ce31a17255e8bc14` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [integration-static.json](integration-static.json) | 2,123 | `8ec947222fc40cb53e1a10c62dfff0fc9848e7da2b8ec03462afbfbb0698bd20` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [integration-stop.log](integration-stop.log) | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `86cb8fc` | Observed guest console and lifecycle |
| [kernel-entry-audit.log](kernel-entry-audit.log) | 716 | `90edad0cc6e6c3a9c1821a62d84f4c74feaaebd3708e2e7dae682aa3151e25ed` | `86cb8fc` | Observed guest console and lifecycle |
| [kernel-image.json](kernel-image.json) | 911 | `618d50c6f808281fa8a76c6bf6edadbda6a618e45ee2d62be5c3230370a7963f` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [kernel-profiles.json](kernel-profiles.json) | 2,442 | `962d9f7f30eef3f4733467fed9b07da7554af01c63ae1a96173f6f1a8307541b` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [kernel-series.json](kernel-series.json) | 2,632 | `281c740ace060fa0832056d1a262b3697018eebb17ea9dc2c910cd77e8f7c6da` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [kernel-series.log](kernel-series.log) | 589 | `adb36593b906d67fb942e7389e8700cc4acefd74a83ce8e2b5b28dfc1ef52f77` | `86cb8fc` | Observed guest console and lifecycle |
| [modelos-trim-cpu-boot.log](modelos-trim-cpu-boot.log) | 10,699 | `142933ab09073f9755b237b7706b5c00b32d4cc8756ff3cf9d89a563c0252137` | `86cb8fc` | Observed guest console and lifecycle |
| [modelos-trim-cpu-build.log](modelos-trim-cpu-build.log) | 65,815 | `a47dcaf35d40e18317d9d6f9040cb8e50de1e6d267ed9093deda8b990016ddc6` | `86cb8fc` | Observed guest console and lifecycle |
| [modelos-trim-cpu-entry-audit.log](modelos-trim-cpu-entry-audit.log) | 382 | `edfa8878e1376e79c93b2f9746bd40f8469106d7ec2367b9e13f69a9d5d81417` | `86cb8fc` | Observed guest console and lifecycle |
| [modelos-trim-cpu-image.json](modelos-trim-cpu-image.json) | 818 | `8a1f3c911fa8c65dc12cdde96fe927b1c6b19f0f7b058051bbde25ec5aebd1ca` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [modelos-trim-cpu-rust-boot.log](modelos-trim-cpu-rust-boot.log) | 10,830 | `5468011ed451892c9b4a5c0e19e4ae92d0335dd54f024de2ec65e724701cbe4a` | `86cb8fc` | Observed guest console and lifecycle |
| [modelos-trim-cpu-rust-build.log](modelos-trim-cpu-rust-build.log) | 67,169 | `6e9cf9f0c15b5aaffb575e97ed26b03fdf732469870d27d3b55b526db6f2954a` | `86cb8fc` | Observed guest console and lifecycle |
| [modelos-trim-cpu-rust-entry-audit.log](modelos-trim-cpu-rust-entry-audit.log) | 387 | `819bb7486d6f46e67b4fd44754724df73c6f2623f76ec12863a9c3fafa00b42c` | `86cb8fc` | Observed guest console and lifecycle |
| [modelos-trim-cpu-rust-image.json](modelos-trim-cpu-rust-image.json) | 823 | `fd28db1a574401d1c0594f42c765000866a94604ad8d28785e0d769da49cb8b1` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [numerics.json](numerics.json) | 28,102 | `cac60b728cf8f134cd23780a41eafceba7df3e2d6babc4a63952166c3c2b9afb` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [reference.json](reference.json) | 10,053 | `6640f1e9f52b326c9db6c1a28aff0313149c86d061202dd3d6655bbc15e6b612` | `86cb8fc` | Observed result, source/artifact hashes and cleanup |
| [unit-host.log](unit-host.log) | 690 | `dce23ef290fae61ba6c1e06800f48dafe8318cbc5f4de95f4d22b0b55e06e7c4` | `86cb8fc` | Observed guest console and lifecycle |
| [unit-numerics.log](unit-numerics.log) | 61 | `da2a3fed93faea69e5f9c1d577d33ba4542549090635f74c0571a7fa0396eb7a` | `86cb8fc` | Observed guest console and lifecycle |
| [unit-reference.log](unit-reference.log) | 861 | `0d5eb2d19ea40334db9e9c6144d6731b6edc66f9745e5faa2416269630a3b919` | `86cb8fc` | Observed guest console and lifecycle |
