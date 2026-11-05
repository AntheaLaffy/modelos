# Engineering audit evidence

Bytes and SHA256 describe Git blobs; links are immutable. A content commit
identifies the last blob change, not necessarily the experiment's source pin.
The [owner report](../../../../../docs/audit/README.md) and run manifests retain
commands, versions, environment, actual verdicts and cleanup. Failed startup,
protocol-only records and partial captures are not accepted benchmark results.
Full generated logs/dumps are owner-reviewed externalization candidates;
curated manifests, required configs and source inputs remain reproducible.
No artifact bytes, generators, guests or source trees were changed here.

The [ordinary-kernel/CPU/recovery audit](../../../../../docs/audit/2026-11-01-optim-cpu.md)
independently checks the compiler result, CPU acceptances and retained K1
records. A18 limits paged-KV qualification: the full-set permutation oracle
cannot discriminate wrong page selection. A17 accepted binary availability
also stays open; later owner outputs do not replace earlier artifact bytes.

The [multi-CTA/native-RM audit](../../../../../docs/audit/2026-11-01-parallel-rm.md) independently
rechecks outputs, current component builds, retained CPU/recovery records
and complete sequenced control-message reassembly. A17 exact artifact retention,
A18 oracle discrimination and A13 exact-section/family labeling remain open.
The standalone parallel builder output-directory prerequisite is an A12
reproduction detail; the ordered preparation recipe remains a separate scope.

Sizes are logical Git blob bytes. SHA256 and content commits identify immutable
records, not necessarily the experimental source pin. The owner report retains
commands, source/config pins, literal verdicts and cleanup. Raw build products,
models and trace archives remain outside Git; full logs and dense measurements
are owner-reviewed externalization candidates. No artifact bytes were changed.

The [throughput/numerical audit](../../../../../docs/audit/2026-11-01-throughput-numerics.md)
independently checks TCP arrays/SLO, DPS rejection and stock BF16 gates.
It distinguishes 13,784 checked outputs from 13,684 individually retained IDs,
records the missing final-public vmlinux, and adds A21 ambiguous function/module
metadata binding. A later source synchronization is not fresh CPU acceptance.


The [reclaim/controls audit](../../../../../docs/audit/2026-11-01-reclaim-controls.md) independently
rebuilds the 23-patch kernel/default CPU service and closes A02 at its exact
snapshot. Earlier failed source-binding records remain valid. Buddy capacity,
L2 controls and numerical/provenance findings retain their scoped limits;
no audit GPU experiment or full C1/C2 acceptance is inferred.

Inventory snapshot: `4d29d15cb6a5`. **19 files, 1,132,239 bytes**.
Logical sizes/SHA256 identify immutable blobs. Content commits identify the
last blob change, not necessarily experimental source pins. Owner reports
retain commands, actual source/config/environment, verdict and cleanup.
Original bytes/paths remain unchanged; full logs and repeated numerical arrays
are owner-reviewed externalization candidates.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [2026-11-01-builds.tsv](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-builds.tsv) | 154 | `8310423964820e237ca64ac423b63aa820bfe4576b2609ab208d37800c26c8f2` | `c9d836f` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-checks.json](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-checks.json) | 8,961 | `a4c26a8c63b583529ce901058a1d0912e9f61f86ab26bae63ada961d228478b2` | `c9d836f` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-control-repro.json](https://github.com/yunwei37/modelos/blob/30a6d1e196eb9945063fdc252c905dc06d819cec/docs/audit/evidence/2026-11-01-control-repro.json) | 65,066 | `382d53420adbff2f30b3c2f4fa3f46b9db4140db65a67ab7fd1b0ff74e16eb24` | `30a6d1e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-controls-backend.json](https://github.com/yunwei37/modelos/blob/d9ee38507b2d35ad8b65e7214a43ce7a6d1db659/docs/audit/evidence/2026-11-01-controls-backend.json) | 88,439 | `7b065c5fb1750e756a82feff017b17fed1e89b9672f892a43d25d51f09da6b00` | `d9ee385` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-cpu-publication.json](https://github.com/yunwei37/modelos/blob/c2678595f02bce1006a0bcdb468eea7665cc0996/docs/audit/evidence/2026-11-01-cpu-publication.json) | 12,405 | `85ad6d141a01cbc5b3cc4958b2d1d4dcc24876c54516f675702c70c059525a6d` | `c267859` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-cpu-run.json](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-cpu-run.json) | 10,404 | `0d5bfea836eb7c82ce054784bda1aa2f8e56e8d4b0368e6e8bb8451aa86a4a5b` | `c9d836f` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-dps-continuity.json](https://github.com/yunwei37/modelos/blob/6d0a2d2ad39b35d3461ea71fd453831c0e1d85db/docs/audit/evidence/2026-11-01-dps-continuity.json) | 80,357 | `b419c7efc9c340ffbff6b970cb1c7d3be9fe4658528ec1377c8d8bfa30f85dd7` | `6d0a2d2` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-follow-up.json](https://github.com/yunwei37/modelos/blob/261c325deacba3e1a406dd0dd4c30127e91847d2/docs/audit/evidence/2026-11-01-follow-up.json) | 38,431 | `7848418d7d133ea37c5109977dfe94ddfe8266bfdcbcfef3b5223963b58e397e` | `261c325` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-graph-pat.json](https://github.com/yunwei37/modelos/blob/3f7fd89166cbe977f2a4c73c500acb27265d8784/docs/audit/evidence/2026-11-01-graph-pat.json) | 45,334 | `0788ccd86f80e5297e01201077f3a509785cd655a24ed5618acfa7ccd4a0d8c6` | `3f7fd89` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-l2-firmware.json](https://github.com/yunwei37/modelos/blob/90197e53adedcfa04fa56183f94a1837eb599fa0/docs/audit/evidence/2026-11-01-l2-firmware.json) | 35,254 | `7e011dc8bc78712d7d040cf854bf31add8d538a7d64f5fa31d33dd22e18e84f3` | `90197e5` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-native-publication.json](https://github.com/yunwei37/modelos/blob/cd07278dd05cd5da454cc319bed1eeeac880d85b/docs/audit/evidence/2026-11-01-native-publication.json) | 61,889 | `bcd1a6171809fc4feb89336e9d1681d2794642a3d7b82ebb1ada1f6c662e242e` | `cd07278` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-optim-cpu.json](https://github.com/yunwei37/modelos/blob/f3219f5d10e2b11d6ce9f24f135c97c706158a18/docs/audit/evidence/2026-11-01-optim-cpu.json) | 50,798 | `d655e44f5aa243ef94016eefdca5c44669a400512b4cfb270f2cc2db430c0d8d` | `f3219f5` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-parallel-rm.json](https://github.com/yunwei37/modelos/blob/37febaa1777cf04b0c143082d05f4e2f04a78216/docs/audit/evidence/2026-11-01-parallel-rm.json) | 87,568 | `1c42d020e5ce3373fd6a73f3be315c2a221b87f35e995090c225c1534ff29c2a` | `37febaa` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-receive-recovery.json](https://github.com/yunwei37/modelos/blob/526c2af2b297a3fbbf974a32080717b31d9098d4/docs/audit/evidence/2026-11-01-receive-recovery.json) | 79,886 | `e24d4dacd895157f8c77d434541274e87074790b8b4ad9b737472f73440ce392` | `526c2af` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-reclaim-controls.json](https://github.com/yunwei37/modelos/blob/ea481937c2fc4f36f371d639d36e30aa6df44213/docs/audit/evidence/2026-11-01-reclaim-controls.json) | 330,907 | `3009132ac59565805daa541883a06d76fb4f898f31cc362c2f916bc58682b71b` | `ea48193` | Exact input, observation, output or provenance; preserve the owner verdict |
| [2026-11-01-runtime.json](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-runtime.json) | 11,310 | `61551c2164435d4878144fc82d30bef96d4b528b60fb97c51bf10bd472c7129f` | `c9d836f` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-serve-entry.json](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-serve-entry.json) | 550 | `94fb515617b3dbed40213e964099d26b3270b906ba0ba14e4ab19b3eeeb5a874` | `c9d836f` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-serving-performance.json](https://github.com/yunwei37/modelos/blob/31f5671f734e0bc901e66e5262c4979c4d6143c4/docs/audit/evidence/2026-11-01-serving-performance.json) | 73,729 | `2e8b45243e29f5720a8c13fb66e4bb74e7ab50ee8c369fa455ccc3da6723bd69` | `31f5671` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [2026-11-01-throughput-numerics.json](https://github.com/yunwei37/modelos/blob/f41f08cc1349bc64bb5c545afdbb8960cb89c8bc/docs/audit/evidence/2026-11-01-throughput-numerics.json) | 50,797 | `f092670d3a52217d5d18d22f24d48b63da8282dad03bc401fa83759c692c0723` | `f41f08c` | Independent throughput/numerical/source-provenance checks and A21 witness |
