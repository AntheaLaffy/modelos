# Test results and evidence

Inventory snapshot: `0739094f407a`. **13 files, 81,998 bytes**.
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

Latest completed run at this snapshot: [022031Z report](2026-11-01-022031Z-2705975/summary.md),
[exact source pins and guest cleanup](2026-11-01-022031Z-2705975/source-provenance.json).
The [021024Z ENOSPC attempt](2026-11-01-021024Z-2649627/summary.md) remains an infrastructure FAIL; this full retry is a separate PASS.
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
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/ac07865794a8f0508cf31b469a307c8c6231c3f9/docs/test-results/2026-11-01-all.json) | 7,145 | `64b29abfff482a46da06571882e6396bddc97f69cc26407d624b369f77bf0eb8` | `ac078657` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/ac07865794a8f0508cf31b469a307c8c6231c3f9/docs/test-results/2026-11-01-cpu-summary.json) | 8,166 | `78e02e2bd86392539c46632e48c3955f89967d8f9d93a2860e3230381d927aa7` | `ac078657` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/0739094f407a153beb034f4fcc43917f378da02b/docs/test-results/2026-11-01-gpu-status.json) | 34,108 | `dafbdf5fbd7e87126b0c3a019480b8d647ade7a137b8fceb8d4c36b5446496d8` | `0739094f` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/ac07865794a8f0508cf31b469a307c8c6231c3f9/docs/test-results/2026-11-01-integration.json) | 1,228 | `3e3156a10814a4f46f7a411191629438b5a16769077450844c7476b904cccb35` | `ac078657` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/17e8dd5636fac92a704b266bb3ad45c74af290a8/docs/test-results/2026-11-01-isolation.json) | 1,857 | `e24707df33c5608c5306a791bfba970782a5a8cb4ffa2a565bf922ba3f71908a` | `17e8dd56` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/ac07865794a8f0508cf31b469a307c8c6231c3f9/docs/test-results/2026-11-01-kernel.json) | 3,006 | `5bd53b0e181dfe9f640b3d6dac98339702c7e0b8e6d56d3a39cad5eff2ecf75f` | `ac078657` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/ac07865794a8f0508cf31b469a307c8c6231c3f9/docs/test-results/2026-11-01-performance.json) | 12,674 | `f1bada3553113c240fe8a7efbc4946e0f1bf3de206d2a78db65543ed495ffce8` | `ac078657` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/ac07865794a8f0508cf31b469a307c8c6231c3f9/docs/test-results/2026-11-01-unit.json) | 516 | `f059494a3211423f051402c731a04616a24ed2fe71abc1fe3e55b9c1cf332044` | `ac078657` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.
