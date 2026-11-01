# Test results and evidence

Inventory snapshot: `3f0e894a84a0`. **13 files, 47,950 bytes**.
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
ordinary-Linux baseline measurements are separate. C1 is unproved, warm K1
reconstruction is lane-demonstrated, broader C2 has unqualified boundaries
and a protected-design wording conflict, and C3 is deferred.

| Run | Role | Detailed evidence inventory |
| --- | --- | --- |
| [235652Z](2026-10-31-235652Z-532171/summary.md) | Original clean build; kernel pass, initial harness/reference failure retained | [Files and provenance](2026-10-31-235652Z-532171/evidence/README.md) |
| [000518Z](2026-10-31-000518Z-578011/summary.md) | Fresh reference/numerics and serve build; partial integration retained | [Files and provenance](2026-10-31-000518Z-578011/evidence/README.md) |
| [0012 runtime](2026-10-31-0012-runtime/summary.md) | Independent runtime checks and static failure; same fresh serving image | [Files and provenance](2026-10-31-0012-runtime/evidence/README.md) |

The run names are retained literally. Run summaries/manifests, rather than
lexicographic filename order, establish the sequence and exact source commits.

Latest committed CPU rerun: [2026-11-01 consolidated summary](2026-11-01-summary.md).
Performance/isolation protocol files that say NOT RUN are not claim acceptance.

Latest completed run at this snapshot: [204646Z report](2026-11-01-204646Z-1420134/summary.md),
[exact source pins and guest cleanup](2026-11-01-204646Z-1420134/source-provenance.json).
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
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/3f0e894a84a0d4e713fc49bbdd5f550864064c3f/docs/test-results/2026-11-01-all.json) | 6,467 | `d4ce4554eecc31b1dcaf1e23f0586598a7f4e6218f614b5685380d949b4d3976` | `3f0e894a` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/3f0e894a84a0d4e713fc49bbdd5f550864064c3f/docs/test-results/2026-11-01-cpu-summary.json) | 8,617 | `7172d9d09a8a52d9da6a4febf0d4553d4ee3b6362c39f863128618f5031083ff` | `3f0e894a` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/3f0e894a84a0d4e713fc49bbdd5f550864064c3f/docs/test-results/2026-11-01-gpu-status.json) | 5,867 | `ec82fa05020f6567bbd1e2bd551a71aa221d13701eeff6c6bf94c307d9c31807` | `3f0e894a` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/3f0e894a84a0d4e713fc49bbdd5f550864064c3f/docs/test-results/2026-11-01-integration.json) | 1,229 | `bf6f5b6371a5b369204005c21337bd7f5b901ff426aaac9895472ac5ca4d1306` | `3f0e894a` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/3f0e894a84a0d4e713fc49bbdd5f550864064c3f/docs/test-results/2026-11-01-isolation.json) | 1,857 | `90eacccf828207af36babdfb0653e390e3ecba84ab4574a5e561a70f44e614f7` | `3f0e894a` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/3f0e894a84a0d4e713fc49bbdd5f550864064c3f/docs/test-results/2026-11-01-kernel.json) | 2,851 | `b3a75b107667946aae5844ed3eb3fa6f8d24ac6f0f17384b46a5221782800f3c` | `3f0e894a` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/3f0e894a84a0d4e713fc49bbdd5f550864064c3f/docs/test-results/2026-11-01-performance.json) | 7,248 | `18b152266d7fa3cdbb56eebdd247ba89025a15c370e3c3173779b790f823a5a4` | `3f0e894a` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/3f0e894a84a0d4e713fc49bbdd5f550864064c3f/docs/test-results/2026-11-01-unit.json) | 516 | `0f93b41fbd4e232b27ed1746582b2e0d2210bb139d5927415e6e68688cd7f133` | `3f0e894a` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.
