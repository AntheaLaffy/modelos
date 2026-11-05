# CPU test evidence: 2026-10-31-000518Z-578011

Inventory snapshot: `2198e7fbc662`. **7 files, 140,533 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../summary.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

The [consolidated summary](../../2026-10-31-summary.md) preserves overall FAIL despite runtime PASS.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [host-check.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-000518Z-578011/evidence/host-check.json) | 860 | `3db0905887790786f557ad119aa740c9fc11e0dc8c0c4dd27d01de3f14c4242b` | `96b3b39` | Host-engine numerical/token comparison |
| [integration-build.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-000518Z-578011/evidence/integration-build.log) | 99,907 | `a100ce4ef3f875004a11e6c4ef7566cc2567c372ff50f28c56b464092a2ef4de` | `96b3b39` | Compiler/build output; full-log externalization candidate |
| [numerics.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-000518Z-578011/evidence/numerics.json) | 28,102 | `cac60b728cf8f134cd23780a41eafceba7df3e2d6babc4a63952166c3c2b9afb` | `96b3b39` | Per-layer/position/capacity numerical comparisons |
| [reference.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-000518Z-578011/evidence/reference.json) | 10,052 | `b9dfbdcdd0c03d82bbd7aca1f2d55e93d568419628df55e653106f7fd4554211` | `96b3b39` | Pinned model/token reference and hashes |
| [unit-host.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-000518Z-578011/evidence/unit-host.log) | 691 | `ce0a51ce350f974cd9605a51a52eb70ba17703ecdb131636076a944e95dd2bc2` | `96b3b39` | Retained command, diagnostic or lifecycle log |
| [unit-numerics.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-000518Z-578011/evidence/unit-numerics.log) | 61 | `da2a3fed93faea69e5f9c1d577d33ba4542549090635f74c0571a7fa0396eb7a` | `96b3b39` | Retained command, diagnostic or lifecycle log |
| [unit-reference.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-000518Z-578011/evidence/unit-reference.log) | 860 | `b2023aee683dac730a15f1ee432871709ef73ed5ce191f0d1ed223a7964c989b` | `96b3b39` | Retained command, diagnostic or lifecycle log |
