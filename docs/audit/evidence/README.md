# Engineering audit evidence

Inventory snapshot: `258324ed9335`. **10 files, 327,239 bytes**.
Bytes and SHA256 describe Git blobs; links are immutable. A content commit
identifies the last blob change, not necessarily the experiment's source pin.
The [owner report](../README.md) and run manifests retain
commands, versions, environment, actual verdicts and cleanup. Failed startup,
protocol-only records and partial captures are not accepted benchmark results.
Full generated logs/dumps are owner-reviewed externalization candidates;
curated manifests, required configs and source inputs remain reproducible.
No artifact bytes, generators, guests or source trees were changed here.

The [ordinary-kernel/CPU/recovery audit](../2026-11-01-optim-cpu.md)
independently checks the compiler result, CPU acceptances and retained K1
records. A18 limits paged-KV qualification: the full-set permutation oracle
cannot discriminate wrong page selection. A17 accepted binary availability
also stays open; later owner outputs do not replace earlier artifact bytes.

The [multi-CTA/native-RM audit](../2026-11-01-parallel-rm.md) independently
rechecks outputs, current component builds, retained CPU/recovery records
and complete sequenced control-message reassembly. A17 exact artifact retention,
A18 oracle discrimination and A13 exact-section/family labeling remain open.
The standalone parallel builder output-directory prerequisite is an A12
reproduction detail; the ordered preparation recipe remains a separate scope.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [2026-11-01-builds.tsv](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-builds.tsv) | 154 | `8310423964820e237ca64ac423b63aa820bfe4576b2609ab208d37800c26c8f2` | `c9d836f` | Run, source, independent check or literal owner finding |
| [2026-11-01-checks.json](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-checks.json) | 8,961 | `a4c26a8c63b583529ce901058a1d0912e9f61f86ab26bae63ada961d228478b2` | `c9d836f` | Run, source, independent check or literal owner finding |
| [2026-11-01-cpu-run.json](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-cpu-run.json) | 10,404 | `0d5bfea836eb7c82ce054784bda1aa2f8e56e8d4b0368e6e8bb8451aa86a4a5b` | `c9d836f` | Run, source, independent check or literal owner finding |
| [2026-11-01-follow-up.json](https://github.com/yunwei37/modelos/blob/261c325deacba3e1a406dd0dd4c30127e91847d2/docs/audit/evidence/2026-11-01-follow-up.json) | 38,431 | `7848418d7d133ea37c5109977dfe94ddfe8266bfdcbcfef3b5223963b58e397e` | `261c325` | Run, source, independent check or literal owner finding |
| [2026-11-01-graph-pat.json](https://github.com/yunwei37/modelos/blob/3f7fd89166cbe977f2a4c73c500acb27265d8784/docs/audit/evidence/2026-11-01-graph-pat.json) | 45,334 | `0788ccd86f80e5297e01201077f3a509785cd655a24ed5618acfa7ccd4a0d8c6` | `3f7fd89` | Run, source, independent check or literal owner finding |
| [2026-11-01-optim-cpu.json](https://github.com/yunwei37/modelos/blob/f3219f5d10e2b11d6ce9f24f135c97c706158a18/docs/audit/evidence/2026-11-01-optim-cpu.json) | 50,798 | `d655e44f5aa243ef94016eefdca5c44669a400512b4cfb270f2cc2db430c0d8d` | `f3219f5` | Run, source, independent check or literal owner finding |
| [2026-11-01-parallel-rm.json](https://github.com/yunwei37/modelos/blob/37febaa1777cf04b0c143082d05f4e2f04a78216/docs/audit/evidence/2026-11-01-parallel-rm.json) | 87,568 | `1c42d020e5ce3373fd6a73f3be315c2a221b87f35e995090c225c1534ff29c2a` | `37febaa` | Recorded source/input/measurement or exact-run check; preserve its scope |
| [2026-11-01-runtime.json](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-runtime.json) | 11,310 | `61551c2164435d4878144fc82d30bef96d4b528b60fb97c51bf10bd472c7129f` | `c9d836f` | Run, source, independent check or literal owner finding |
| [2026-11-01-serve-entry.json](https://github.com/yunwei37/modelos/blob/c9d836f1e60172832bf9aa4267c0cb87ec1f7377/docs/audit/evidence/2026-11-01-serve-entry.json) | 550 | `94fb515617b3dbed40213e964099d26b3270b906ba0ba14e4ab19b3eeeb5a874` | `c9d836f` | Run, source, independent check or literal owner finding |
| [2026-11-01-serving-performance.json](https://github.com/yunwei37/modelos/blob/31f5671f734e0bc901e66e5262c4979c4d6143c4/docs/audit/evidence/2026-11-01-serving-performance.json) | 73,729 | `2e8b45243e29f5720a8c13fb66e4bb74e7ab50ee8c369fa455ccc3da6723bd69` | `31f5671` | Run, source, independent check or literal owner finding |
