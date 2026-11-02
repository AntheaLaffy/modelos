# Test results and evidence

Inventory snapshot: `bf52602d74ea`. **13 files, 91,505 bytes**.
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
ordinary-Linux baseline measurements are separate. C1 is unproved; C2 has partial
request-state reconstruction and live data-plane evidence, with full ownership/
control-plane lifecycle unqualified; C3 is deferred.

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

Latest completed run: [2026-11-01-045632Z-2998474 FAIL](2026-11-01-045632Z-2998474/summary.md),
[exact source mismatch and no-guest proof](2026-11-01-045632Z-2998474/source-provenance.json).
Unit and canonical 20-patch kernel pass at trim `0fdc1ad9`; the source
tree matches the dispatch record. Integration still fails before compilation
because project `serve_core.c` differs from newly selected serving pin
`a2eec0ec`. Static/runtime/greedy/concurrency/leak
checks were not reached. Owner serve/trim must align source/pin without
weakening the equality gate. Prior source mismatches, full passes and storage
failures retain their original verdicts. GPU owner reports provide bounded
native DPS and live data-plane evidence; no GPU was run here. Full C1/performance
matrix remains not_run; full C2 lifecycle unqualified, C3 deferred. A19 public
receiver binding and A18 discriminating page-selection control remain owner
handoffs, not new test-lane GPU experiments.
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
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/bf52602d74ea835a66e925e8724612e7a5a57ef9/docs/test-results/2026-11-01-all.json) | 6,408 | `f73ec8a4d51f175779ada24e92d3ca79bc50025ab97a1c0ffb0accd5ef0912ca` | `bf52602d` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/bf52602d74ea835a66e925e8724612e7a5a57ef9/docs/test-results/2026-11-01-cpu-summary.json) | 6,053 | `cdbb8d43118c61702c3d5c47372a156c0d0515a7c85914e83b4ea62da1c8bf00` | `bf52602d` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/f196f6839b0e748aa2185df151227ba0cadb2dd2/docs/test-results/2026-11-01-gpu-status.json) | 41,843 | `cd5eb891acad452e76fd01ace495d637dddb646ae0f84847719584bd9db0516a` | `f196f683` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/bf52602d74ea835a66e925e8724612e7a5a57ef9/docs/test-results/2026-11-01-integration.json) | 1,139 | `bdd4d42efcceed6789780b8c67c908024831cb24df8986ab81b28d0cdd19efc5` | `bf52602d` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/17e8dd5636fac92a704b266bb3ad45c74af290a8/docs/test-results/2026-11-01-isolation.json) | 1,857 | `e24707df33c5608c5306a791bfba970782a5a8cb4ffa2a565bf922ba3f71908a` | `17e8dd56` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/bf52602d74ea835a66e925e8724612e7a5a57ef9/docs/test-results/2026-11-01-kernel.json) | 3,007 | `80358474f92af72ba7564569c5d089a33076bef5d627874b17a55543bd8de27a` | `bf52602d` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/87d459834799c6303374e8a81bd5a06a5b9e0442/docs/test-results/2026-11-01-performance.json) | 17,383 | `fc3eb8b83bdaa3f016e5c214c8259d81b37ea8a67658f48d5adb316277c9c1c7` | `87d45983` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/bf52602d74ea835a66e925e8724612e7a5a57ef9/docs/test-results/2026-11-01-unit.json) | 517 | `229e0628d4de911feceac59636e6aa09b2d32ee41027b787bd7ed5c84c8a6f9f` | `bf52602d` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.
