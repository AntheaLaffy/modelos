# Test results and evidence

Inventory snapshot: `4e338fa43bf8`. **13 files, 44,144 bytes**.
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
separate evidence. Performance remains not_run, C1 unproved, C2 partial and
C3 deferred.

| Run | Role | Detailed evidence inventory |
| --- | --- | --- |
| [235652Z](2026-10-31-235652Z-532171/summary.md) | Original clean build; kernel pass, initial harness/reference failure retained | [Files and provenance](2026-10-31-235652Z-532171/evidence/README.md) |
| [000518Z](2026-10-31-000518Z-578011/summary.md) | Fresh reference/numerics and serve build; partial integration retained | [Files and provenance](2026-10-31-000518Z-578011/evidence/README.md) |
| [0012 runtime](2026-10-31-0012-runtime/summary.md) | Independent runtime checks and static failure; same fresh serving image | [Files and provenance](2026-10-31-0012-runtime/evidence/README.md) |

The run names are retained literally. Run summaries/manifests, rather than
lexicographic filename order, establish the sequence and exact source commits.

Latest committed CPU rerun: [2026-11-01 consolidated summary](2026-11-01-summary.md).
Performance/isolation protocol files that say NOT RUN are not claim acceptance.

Latest completed run at this snapshot: [202048Z report](2026-11-01-202048Z-1348371/summary.md),
[exact source pins and guest cleanup](2026-11-01-202048Z-1348371/source-provenance.json).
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
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/4e338fa43bf88197d54898c777689f0fabd43c58/docs/test-results/2026-11-01-all.json) | 6,295 | `947198a91662f0b4e1756dba4ca9a5815361ea4c9579c31a096e4da78b3ccb4a` | `4e338fa4` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/4e338fa43bf88197d54898c777689f0fabd43c58/docs/test-results/2026-11-01-cpu-summary.json) | 7,396 | `1b616af7e5d1db8f2784d6e160bbb08e4b2df42d74e3ed8d8582521273dff3fd` | `4e338fa4` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/97586d956391d8bbe552c2cc0699382042d55117/docs/test-results/2026-11-01-gpu-status.json) | 3,457 | `cbd9c4dd3a0a10c3e53f13853299a092845bfba901875e34515aaec204967562` | `97586d95` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/4e338fa43bf88197d54898c777689f0fabd43c58/docs/test-results/2026-11-01-integration.json) | 1,227 | `7945f5443dbfe9ed0dbf52b990958a92af212cc3e02c1c98956db335dbb0d417` | `4e338fa4` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/97586d956391d8bbe552c2cc0699382042d55117/docs/test-results/2026-11-01-isolation.json) | 1,857 | `37b5d6b0fcb56bdf30a027f0d1702b5f9978be400e09b62587522a752f0d6ac1` | `97586d95` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/4e338fa43bf88197d54898c777689f0fabd43c58/docs/test-results/2026-11-01-kernel.json) | 2,850 | `86955b1030a15c735a3f8c0e596e482250cfd5b41b5e236fb6a19376bf59efdd` | `4e338fa4` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/97586d956391d8bbe552c2cc0699382042d55117/docs/test-results/2026-11-01-performance.json) | 7,248 | `07b2699811fe059c7337f2670e0256db432a1c5509c2b08e018adf6dac7622a4` | `97586d95` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/4e338fa43bf88197d54898c777689f0fabd43c58/docs/test-results/2026-11-01-unit.json) | 516 | `1d058a2cb91a6e8903d9e43fbcca0acfb35ca16aec2883246288cfdd8de1be94` | `4e338fa4` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.
