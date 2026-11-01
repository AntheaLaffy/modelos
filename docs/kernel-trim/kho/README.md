# Minimal KHO receiver evidence

Inventory snapshot: `7e71dd5ebc9a`. **8 files, 87,274 bytes**.
Sizes/SHA256 describe committed Git blobs. Content commits identify the last
change to each blob, not necessarily the experiment's source revision.
[Owner report](../README.md#kho-receiver-integration-2026-11-01) records commands, source pins and acceptance boundaries.
Artifact contents, generators and lifecycle are unchanged by this inventory.

Ordinary Linux to the trimmed receiver passed actual warm-KHO continuity:
2,097,152 bytes checked, no receiver initrd/user init, four CPL-0/mm-none busy
workers and QMP exit 0. The receive-only production profile is 648,192 bytes,
4,096 bytes above its same-source CPU control. The continuity probe is linked
only into a separate test image. This is RAM-only evidence: GPU K1/K2, retained
model state and first-token performance are not established.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [cold-boot.log](https://github.com/yunwei37/modelos/blob/755785fa5c0686e232e2d28eb5f6e1a0dff812b8/docs/kernel-trim/kho/cold-boot.log) | 10,821 | `fb36fdc0a3539b6653b4d92e6cf847f88396d68cdfb51682da865249db70bdef` | `755785f` | Observed guest console and lifecycle |
| [control-measure.json](https://github.com/yunwei37/modelos/blob/755785fa5c0686e232e2d28eb5f6e1a0dff812b8/docs/kernel-trim/kho/control-measure.json) | 755 | `4628fd8a5c3b3e9bf8b80768ee9557bc9b09a8006b4bb341659545cfe1302b1b` | `755785f` | Size/hash and retained-symbol measurement |
| [producer.config](https://github.com/yunwei37/modelos/blob/755785fa5c0686e232e2d28eb5f6e1a0dff812b8/docs/kernel-trim/kho/producer.config) | 49,962 | `84d3ec8a1597920de89cce388e2aa91f2dd2ace86897759a5eb8b4598f3bce82` | `755785f` | Resolved producer configuration |
| [receiver-entry.json](https://github.com/yunwei37/modelos/blob/755785fa5c0686e232e2d28eb5f6e1a0dff812b8/docs/kernel-trim/kho/receiver-entry.json) | 386 | `93467adb4cf1fb4f4aece9f4e823b227595600206da2be9f14a0736d94eae5a2` | `755785f` | Static entry audit |
| [receiver-measure.json](https://github.com/yunwei37/modelos/blob/755785fa5c0686e232e2d28eb5f6e1a0dff812b8/docs/kernel-trim/kho/receiver-measure.json) | 759 | `4f472326af26663917087929cfa323ec2627f124463472ed5dae846234a52a1b` | `755785f` | Size/hash and retained-symbol measurement |
| [serving-four-symbol-refs.json](https://github.com/yunwei37/modelos/blob/755785fa5c0686e232e2d28eb5f6e1a0dff812b8/docs/kernel-trim/kho/serving-four-symbol-refs.json) | 710 | `754e266b77cc01031700b74a0c002847a02fdf31545ba48d533390c8238fee02` | `755785f` | Source references for unresolved serving symbols |
| [warm-boot.log](https://github.com/yunwei37/modelos/blob/755785fa5c0686e232e2d28eb5f6e1a0dff812b8/docs/kernel-trim/kho/warm-boot.log) | 22,490 | `bd74e043800237e6dbe5ed72653822535db20944282af972b05b13438c1da4b2` | `755785f` | Observed guest console and lifecycle |
| [warm-result.json](https://github.com/yunwei37/modelos/blob/755785fa5c0686e232e2d28eb5f6e1a0dff812b8/docs/kernel-trim/kho/warm-result.json) | 1,391 | `9ba084040375ba7e3c9a074d4813fa44ea31e795638dceff06ec75751b28e3ff` | `755785f` | Observed result, source/artifact hashes and cleanup |
