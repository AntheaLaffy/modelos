# Test results and evidence

Inventory snapshot: `cc4afe4b94b0`. **13 files, 84,866 bytes**.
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
latest full CPU run passes Unit and twenty-patch C/Rust build/static/KVM,
but fails integration at the source consistency gate before compilation.
The current serving image is unbuilt; prior static/runtime passes remain historical.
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

Latest completed run: [030716Z FAIL](2026-11-01-030716Z-2750891/summary.md),
[exact source mismatch and no-guest proof](2026-11-01-030716Z-2750891/source-provenance.json).
Unit and canonical 20-patch kernel pass at trim `0fdc1ad9`; tree
`04f4b18a9175a1e9537601cdadbbb0784f47dc1a` matches the dispatch record.
Integration fails because project `serve_core.c` differs from serving pin
`9b1675cd` at the unchanged builder's cmp gate. No serving ELF/guest exists;
static/runtime/greedy/concurrency/leak checks were not reached. Owner serve/trim.
The [022031Z complete PASS](2026-11-01-022031Z-2705975/summary.md) remains the
prior seventeen-patch/805e7ba2 checkpoint. [021024Z ENOSPC](2026-11-01-021024Z-2649627/summary.md)
and earlier static/storage failures retain their original verdicts.
GPU owner reports now include bounded same-cubin DPS native qualification and
live queue handoff (partial C2); no GPU suite ran here. Full C1/SLO/performance
matrix remains not_run, including new prefill/precision/disk-tier scenes.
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
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-all.json) | 6,364 | `e82e93dd9840b8d09632985c945ee34e7057677b3613cb5b3b4c2199f45913fd` | `55b176c5` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-cpu-summary.json) | 5,921 | `5da6f12dd7f988b477e34f4c579cf55b132bb36e28cac41bf691d17b7ec315bf` | `55b176c5` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-gpu-status.json) | 36,494 | `b796e872cbf159469b3dd7b93add4f4ce651feadbe3f8cbc1debd1648fef5f19` | `55b176c5` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-integration.json) | 1,140 | `e86e68254aec08d115c229ed2f0ac26fc0a1b2f1a144d6b4dda28b630806a571` | `55b176c5` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/17e8dd5636fac92a704b266bb3ad45c74af290a8/docs/test-results/2026-11-01-isolation.json) | 1,857 | `e24707df33c5608c5306a791bfba970782a5a8cb4ffa2a565bf922ba3f71908a` | `17e8dd56` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-kernel.json) | 3,007 | `f5c0f6a52ccfa527b1d84bed2280857453ad8c3979f4ae29d73e0a0865b99c46` | `55b176c5` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-performance.json) | 16,268 | `92aac36ab1bf1b66150a6e753f34736fc89b7ed1159fd5c328efdede8194194b` | `55b176c5` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/55b176c572ea3d8efb2cf8a4fd95b69ab24a2a31/docs/test-results/2026-11-01-unit.json) | 517 | `2279448f541a98fd94a32f07f37252c8f4b553afee7bf6959ee29eb2f56dddc5` | `55b176c5` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.
