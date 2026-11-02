# Test results and evidence

Inventory snapshot: `3de1074fe7e5`. **13 files, 79,320 bytes**.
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

Latest completed run at this snapshot: [015157Z report](2026-11-01-015157Z-2575733/summary.md),
[exact source pins and guest cleanup](2026-11-01-015157Z-2575733/source-provenance.json).
This fresh all run passes at serving source `805e7ba2` and trim source `f1524636`;
its 17-patch source-only tree is `c6d8a9af6e76523735339efd992be87bfe0632bd`.
The [011621Z](2026-11-01-011621Z-2457003/summary.md) checkpoint preserves the
preceding seventeen-patch PASS. [010052Z](2026-11-01-010052Z-2404893/summary.md)
and [002819Z](2026-11-01-002819Z-2312034/summary.md) are fifteen-patch passes;
[001401Z](2026-11-01-001401Z-2255050/summary.md) and
[230810Z](2026-11-01-230810Z-1933980/summary.md) are thirteen-patch successes;
[225448Z](2026-11-01-225448Z-1873256/summary.md) retains eleven-patch acceptance.
Each run has its own source pins and actual trees.
GPU-owner receipts now qualify DPS and an explicit patched FP32 AlpinDale
mode for bounded stock numerics. [Array/reference readback](2026-11-01-015157Z-2575733/backend-readback.json)
was CPU-only; native backend replay and matched OS/SLO acceptance remain pending.
Lossless L2 ELF storage is verified independently, while A13 exact/family
labels remain wrong in the latest audit. Earlier negatives remain unchanged.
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
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/3de1074fe7e58498f0e55f5d20ac04845055d271/docs/test-results/2026-11-01-all.json) | 6,577 | `b983daf5143a0869f750155bda6b426350a7e48bd6f208892f04b5d9e590bf89` | `3de1074f` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/3de1074fe7e58498f0e55f5d20ac04845055d271/docs/test-results/2026-11-01-cpu-summary.json) | 8,184 | `9ff86c85b699969589d50da0a5a6074fb4137c6c9a21b605435ee07544c9a576` | `3de1074f` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/3de1074fe7e58498f0e55f5d20ac04845055d271/docs/test-results/2026-11-01-gpu-status.json) | 31,978 | `3e42d4205e54460d0161c516f05c30d37c1aea35669f9ce8cde2d0de2adbc9a0` | `3de1074f` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/3de1074fe7e58498f0e55f5d20ac04845055d271/docs/test-results/2026-11-01-integration.json) | 1,228 | `8e7551b6481ca3dc1ccd837bbc5a00bba2e2140bffe70b70adee41df983761be` | `3de1074f` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/17e8dd5636fac92a704b266bb3ad45c74af290a8/docs/test-results/2026-11-01-isolation.json) | 1,857 | `e24707df33c5608c5306a791bfba970782a5a8cb4ffa2a565bf922ba3f71908a` | `17e8dd56` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/3de1074fe7e58498f0e55f5d20ac04845055d271/docs/test-results/2026-11-01-kernel.json) | 3,007 | `c2a8e0c25da1c64bf9ef15ac28162b477f9c6619a0e29cd45f02a494b42dc8e0` | `3de1074f` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/3de1074fe7e58498f0e55f5d20ac04845055d271/docs/test-results/2026-11-01-performance.json) | 12,674 | `c5ff99b700a13aa14c51630b65cade8cbd758bd61a95baba90b7f554a1f89fdc` | `3de1074f` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/3de1074fe7e58498f0e55f5d20ac04845055d271/docs/test-results/2026-11-01-unit.json) | 517 | `e907dbb88ca3252bfb242ee95165b0070b51fe3bb7ca4bd418985cdcd5adc144` | `3de1074f` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.
