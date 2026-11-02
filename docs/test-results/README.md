# Test results and evidence

Inventory snapshot: `1fe40ca7d38a`. **13 files, 77,327 bytes**.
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

Latest completed run at this snapshot: [011621Z report](2026-11-01-011621Z-2457003/summary.md),
[exact source pins and guest cleanup](2026-11-01-011621Z-2457003/source-provenance.json).
This fresh all run passes at serving source `805e7ba2` and trim source `f1524636`;
its 17-patch source-only tree is `c6d8a9af6e76523735339efd992be87bfe0632bd`.
The [010052Z](2026-11-01-010052Z-2404893/summary.md) and
[002819Z](2026-11-01-002819Z-2312034/summary.md) checkpoints preserve preceding
fifteen-patch passes. [001401Z](2026-11-01-001401Z-2255050/summary.md) and
[230810Z](2026-11-01-230810Z-1933980/summary.md) are separate thirteen-patch
successes; [225448Z](2026-11-01-225448Z-1873256/summary.md) retains the earlier
eleven-patch acceptance. Every run retains its own source pins and trees.
New GPU-owner receipts report DPS stock-GPU numerical qualification and scoped
L2 DMA-owner passes. Native DPS replay, same-engine OS performance and standalone
RM-free L2 remain unqualified; the test lane only read those published outputs.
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
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/1fe40ca7d38a9636afea41ad42af1c8e95c8a141/docs/test-results/2026-11-01-all.json) | 6,613 | `ca8e5c2db88e37d8b99fff9f5ce17982f9fa266d8c6468289dff31b5fb729e04` | `1fe40ca7` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/1fe40ca7d38a9636afea41ad42af1c8e95c8a141/docs/test-results/2026-11-01-cpu-summary.json) | 8,103 | `c280e9c1401be08f972cbf42bbb91befc3165c7351297c8b24edbd90fda8766a` | `1fe40ca7` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/1fe40ca7d38a9636afea41ad42af1c8e95c8a141/docs/test-results/2026-11-01-gpu-status.json) | 30,029 | `c09c84b2d849aec9c587ea907fc59d87bfbc562ce82ed4953d15878836eb6aa0` | `1fe40ca7` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/1fe40ca7d38a9636afea41ad42af1c8e95c8a141/docs/test-results/2026-11-01-integration.json) | 1,229 | `33aa3dbea33b61e19f0b0f721201a56660e887f54712fd66813f29960cb5af35` | `1fe40ca7` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/17e8dd5636fac92a704b266bb3ad45c74af290a8/docs/test-results/2026-11-01-isolation.json) | 1,857 | `e24707df33c5608c5306a791bfba970782a5a8cb4ffa2a565bf922ba3f71908a` | `17e8dd56` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/1fe40ca7d38a9636afea41ad42af1c8e95c8a141/docs/test-results/2026-11-01-kernel.json) | 3,007 | `6101fac9fcb64ada2df55c7fd2b7738565b6a98c8f78fae1d9b94680d6ea8b30` | `1fe40ca7` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/1fe40ca7d38a9636afea41ad42af1c8e95c8a141/docs/test-results/2026-11-01-performance.json) | 12,674 | `3d9f5206622b0a7a4447639e4ffccbfca699e44d18d15c771418bf440a83c429` | `1fe40ca7` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/1fe40ca7d38a9636afea41ad42af1c8e95c8a141/docs/test-results/2026-11-01-unit.json) | 517 | `7a6bd01bfe4cf161c043e825ab5c63e755bd47e1319423e69a64b828b3d1235f` | `1fe40ca7` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.
