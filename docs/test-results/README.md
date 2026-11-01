# Test results and evidence

Inventory snapshot: `7e71dd5ebc9a`. **8 files, 21,667 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](2026-10-31-summary.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

Start with the [consolidated CPU result](2026-10-31-summary.md) and
[static failure handoff](2026-10-31-serve-static-failure.md). Unit/numerics,
kernel and serving runtime checks pass; retained user-entry/user-MM symbols
still make integration and overall acceptance FAIL. The test lane did not
run GPU acceptance; the GPU lane reports carry that separate evidence.

| Run | Role | Detailed evidence inventory |
| --- | --- | --- |
| [235652Z](2026-10-31-235652Z-532171/summary.md) | Original clean build; kernel pass, initial harness/reference failure retained | [Files and provenance](2026-10-31-235652Z-532171/evidence/README.md) |
| [000518Z](2026-10-31-000518Z-578011/summary.md) | Fresh reference/numerics and serve build; partial integration retained | [Files and provenance](2026-10-31-000518Z-578011/evidence/README.md) |
| [0012 runtime](2026-10-31-0012-runtime/summary.md) | Independent runtime checks and static failure; same fresh serving image | [Files and provenance](2026-10-31-0012-runtime/evidence/README.md) |

The run names are retained literally. Run summaries/manifests, rather than
lexicographic filename order, establish the sequence and exact source commits.

Latest committed CPU rerun: [2026-11-01 summary](2026-11-01-183106Z-686884/summary.md).
Performance/isolation protocol files that say NOT RUN are not claim acceptance.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [2026-10-31-all.json](2026-10-31-all.json) | 5,858 | `2dbc70b1389d689d618d71c284a044943f5b27a244434ac2fc230b085a891bc5` | `96b3b39` | Structured run/protocol record; retain its literal verdict |
| [2026-10-31-cpu-summary.json](2026-10-31-cpu-summary.json) | 1,576 | `6d931e7a506fb45f78467b5bd6910142ca75cd70be364b9346f7518e537c7731` | `96b3b39` | Structured run/protocol record; retain its literal verdict |
| [2026-10-31-integration.json](2026-10-31-integration.json) | 4,141 | `177e66839e34c8bc53ba20d67bf6704722c0e404b9d549fbc530bc9e265a0bc0` | `96b3b39` | Structured run/protocol record; retain its literal verdict |
| [2026-10-31-kernel.json](2026-10-31-kernel.json) | 1,208 | `e86404b9176d49b755267ce2b06359272bd71812a405854c9691e5e56f2d611b` | `96b3b39` | Structured run/protocol record; retain its literal verdict |
| [2026-10-31-unit.json](2026-10-31-unit.json) | 515 | `adace50e2d120b39c69e8045be91d36abb8f9e99b9568a6ae0052d1d45cb9c5d` | `96b3b39` | Structured run/protocol record; retain its literal verdict |
| [2026-11-01-gpu-status.json](2026-11-01-gpu-status.json) | 1,082 | `0e9e2407fceeb58e0cf04d17e1a24030e47c2f8af99158864ed8e46a9b2a9310` | `86cb8fc` | Structured run/protocol record; retain its literal verdict |
| [2026-11-01-isolation.json](2026-11-01-isolation.json) | 1,754 | `8d7e7fe0da82f8b2557313be3a036c89ad6108b7ad97e570c16045305b72671a` | `86cb8fc` | Structured run/protocol record; retain its literal verdict |
| [2026-11-01-performance.json](2026-11-01-performance.json) | 5,533 | `b933639cf67b6b0705a5d96d8e725bf8e59ba134b56e23528208a9186defb4f6` | `86cb8fc` | Structured run/protocol record; retain its literal verdict |
