# Test results and evidence

Inventory snapshot: `6ebc249604ce`. **13 files, 72,442 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. Inventory rows link immutable
commit content, so later updates to dated aliases do not invalidate these
snapshot hashes. See [the current owner report](2026-11-01-summary.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

Start with the [current consolidated CPU result](2026-11-01-summary.md) and
[owner handoff](2026-11-01-lane-handoff.md). At this inventory snapshot, the
latest full CPU run passes Unit, canonical C/Rust kernel build/static/KVM,
and serving static/runtime acceptance. The four historical serving symbols
are absent from the rebased image. Earlier failed run verdicts remain intact.
The test lane did not run GPU acceptance; GPU-owner reports carry that
separate evidence. The full matched performance protocol remains not_run;
ordinary-Linux baseline measurements are separate. C1 is unproved, K1 single-request KV/cursor
restoration is lane-demonstrated but misses 5 seconds, broader C2 has unqualified boundaries
and a protected-design wording conflict, and C3 is deferred.

| Run | Role | Evidence entrypoint |
| --- | --- | --- |
| [235652Z](2026-10-31-235652Z-532171/summary.md) | Original clean build; kernel pass, initial harness/reference failure retained | [Files and provenance](2026-10-31-235652Z-532171/evidence/README.md) |
| [000518Z](2026-10-31-000518Z-578011/summary.md) | Fresh reference/numerics and serve build; partial integration retained | [Files and provenance](2026-10-31-000518Z-578011/evidence/README.md) |
| [0012 runtime](2026-10-31-0012-runtime/summary.md) | Independent runtime checks and static failure; same fresh serving image | [Files and provenance](2026-10-31-0012-runtime/evidence/README.md) |

The [215247Z storage failure](2026-11-01-215247Z-1647057/summary.md) remains
FAIL, with an explicitly recovered receipt and partial bytes. The later
[221341Z full retry](2026-11-01-221341Z-1754356/summary.md) passes on the new
11-patch trim source; its reference-format and post-run disabled-GPU-source
checks are separately identified, not rewritten into the original run.

The run names are retained literally. Run summaries/manifests, rather than
lexicographic filename order, establish the sequence and exact source commits.

Latest committed CPU rerun: [2026-11-01 consolidated summary](2026-11-01-summary.md).
Performance/isolation protocol files that say NOT RUN are not claim acceptance.

Latest completed run at this snapshot: [002819Z report](2026-11-01-002819Z-2312034/summary.md),
[exact source pins and guest cleanup](2026-11-01-002819Z-2312034/source-provenance.json).
The [001401Z checkpoint](2026-11-01-001401Z-2255050/summary.md) preserves the preceding 13-patch PASS. The current 15-patch tree is `15fcec011bfbb3a6af5d99e28091decd41ad7ea1`.
This clean all run passes at serving source `805e7ba2` and trim source `4c53bcc1`;
[230810Z](2026-11-01-230810Z-1933980/summary.md) remains the earlier passing
13-patch checkpoint at its own serving pin.
Earlier retained results also include the passing
[225448Z checkpoint](2026-11-01-225448Z-1873256/summary.md) before the trim pin
advanced from 11 to 13 core patches. That earlier 13-patch checkpoint passes all CPU suites;
its matching source-only tree was checked during that run.
A18 page-selection qualification remains open: positive fixture outputs are
permutation-invariant, so a semantic wrong-mapping control is required before
that mechanism is admitted. This is not a new GPU miscompute or C3 gate.
The dated summary above is the mutable latest-run entrypoint; the hash table
below is this immutable content inventory. The earlier
[184337Z inventory](2026-11-01-184337Z-773664/evidence/README.md) is retained.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [2026-10-31-all.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-all.json) | 5,858 | `2dbc70b1389d689d618d71c284a044943f5b27a244434ac2fc230b085a891bc5` | `96b3b39b` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-10-31-cpu-summary.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-cpu-summary.json) | 1,576 | `6d931e7a506fb45f78467b5bd6910142ca75cd70be364b9346f7518e537c7731` | `96b3b39b` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-10-31-integration.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-integration.json) | 4,141 | `177e66839e34c8bc53ba20d67bf6704722c0e404b9d549fbc530bc9e265a0bc0` | `96b3b39b` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-10-31-kernel.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-kernel.json) | 1,208 | `e86404b9176d49b755267ce2b06359272bd71812a405854c9691e5e56f2d611b` | `96b3b39b` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-10-31-unit.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-unit.json) | 515 | `adace50e2d120b39c69e8045be91d36abb8f9e99b9568a6ae0052d1d45cb9c5d` | `96b3b39b` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/1d86eebc6d309c7e66a3f6d4aa3f7a3161763a96/docs/test-results/2026-11-01-all.json) | 6,846 | `49678ec8a8229961c49db9093a1055c76a3badea4fb8d9d2f092d81fb4e6f2d0` | `1d86eebc` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/1d86eebc6d309c7e66a3f6d4aa3f7a3161763a96/docs/test-results/2026-11-01-cpu-summary.json) | 8,322 | `c1676938a14673abb9b9246320e9229a332f9dfdef38b7fa52ce3ba6be38e14b` | `1d86eebc` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/8bdec87be0a84dc18710d30f466036bfb48dd8b1/docs/test-results/2026-11-01-gpu-status.json) | 24,693 | `0e03775873f8be671dd4c699cb78be85e70e3d0937683c9a5a2a0d3dfc50681c` | `8bdec87b` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/1d86eebc6d309c7e66a3f6d4aa3f7a3161763a96/docs/test-results/2026-11-01-integration.json) | 1,229 | `df1af668150eebad43f0667e2c9d5ac7f85b89527a06fa195d60959943ae0100` | `1d86eebc` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/17e8dd5636fac92a704b266bb3ad45c74af290a8/docs/test-results/2026-11-01-isolation.json) | 1,857 | `e24707df33c5608c5306a791bfba970782a5a8cb4ffa2a565bf922ba3f71908a` | `17e8dd56` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/1d86eebc6d309c7e66a3f6d4aa3f7a3161763a96/docs/test-results/2026-11-01-kernel.json) | 3,006 | `eaddf8f5596a2ac927842f1c7cf0518b758e2e02e6e1707a1d39646001c349a0` | `1d86eebc` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/1d86eebc6d309c7e66a3f6d4aa3f7a3161763a96/docs/test-results/2026-11-01-performance.json) | 12,674 | `2e83b9b9208c78e03277be4e9b28e48f1465e212940c01df2da065c231a6cd68` | `1d86eebc` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/1d86eebc6d309c7e66a3f6d4aa3f7a3161763a96/docs/test-results/2026-11-01-unit.json) | 517 | `1cad756d5fd96ba86d569a60302d7b19ea58f0dd774d26b72271364c5434000d` | `1d86eebc` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.
