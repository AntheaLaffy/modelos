# CPU test evidence: 2026-10-31-235652Z-532171

Inventory snapshot: `2198e7fbc662`. **9 files, 254,416 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../summary.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

The [consolidated summary](../../2026-10-31-summary.md) preserves overall FAIL despite runtime PASS.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [integration-build.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/integration-build.log) | 99,452 | `b4c2915c3e7ed8e7498f2dd999882625fd3a871feb0473eb90f4e0f7c2d55f6f` | `96b3b39` | Compiler/build output; full-log externalization candidate |
| [kernel-profiles.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/kernel-profiles.json) | 878 | `57751d9b3a439596bbc0b4029eedd6c712b5dde1c0042c723ca257b0ab323d0d` | `96b3b39` | Structured observed run/audit record; inspect fields for scope |
| [modelos-trim-cpu-audit.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/modelos-trim-cpu-audit.json) | 382 | `edfa8878e1376e79c93b2f9746bd40f8469106d7ec2367b9e13f69a9d5d81417` | `96b3b39` | Static source/ELF audit record |
| [modelos-trim-cpu-boot.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/modelos-trim-cpu-boot.log) | 10,695 | `5070e2e58c2322cf518134fd29afefb4783880ce92167a4452d16e1a46ab2e8d` | `96b3b39` | Guest serial boot and lifecycle output |
| [modelos-trim-cpu-build.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/modelos-trim-cpu-build.log) | 65,220 | `ac461cc46555d4099ad193aa7aebae4b333308319a1a4819ef074f62d3dd778e` | `96b3b39` | Compiler/build output; full-log externalization candidate |
| [modelos-trim-cpu-rust-audit.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/modelos-trim-cpu-rust-audit.json) | 387 | `819bb7486d6f46e67b4fd44754724df73c6f2623f76ec12863a9c3fafa00b42c` | `96b3b39` | Static source/ELF audit record |
| [modelos-trim-cpu-rust-boot.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/modelos-trim-cpu-rust-boot.log) | 10,835 | `7271a1a53b4413cfcac5cc15c5719aa066443d9c9ed6ba17e80f0ad9d337b659` | `96b3b39` | Guest serial boot and lifecycle output |
| [modelos-trim-cpu-rust-build.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/modelos-trim-cpu-rust-build.log) | 66,567 | `2f6b3b7f29b86843a5a26f2a784cce90a757bdb15079ba51ce31646f6458f128` | `96b3b39` | Compiler/build output; full-log externalization candidate |
| [unit-reference.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-235652Z-532171/evidence/unit-reference.log) | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `96b3b39` | Retained command, diagnostic or lifecycle log |
