# Test results and evidence

Inventory snapshot: `94b1191537c3`. **13 files, 108,454 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. Inventory rows link immutable
commit content, so later updates to dated aliases do not invalidate these
snapshot hashes. See [the current owner report](2026-11-02-summary.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Committed inventory blob bytes and recorded producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

Start with the [current consolidated CPU result](2026-11-02-summary.md) and
[owner handoff](2026-11-02-lane-handoff.md). The latest full CPU run `2026-11-02-092049Z-3668193` passes Unit, 26-patch C/Rust build/static/KVM,
and serving source/static/runtime checks at its exact recorded pins. Older
source/static/storage failures are historical and remain retained.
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

Latest committed CPU rerun: [2026-11-02 consolidated summary](2026-11-02-summary.md).
Performance/isolation protocol files that say NOT RUN are not claim acceptance.

Latest completed run: [2026-11-02-092049Z-3668193 PASS](2026-11-02-092049Z-3668193/summary.md),
[exact source and runtime proof](2026-11-02-092049Z-3668193/source-provenance.json).
Canonical 26-patch reconstruction matches the trim record; both kernel profiles
pass. Serving pin `d6deb569` passes all four source
comparisons, common static checks, 320 reference tokens, concurrency/cancel and
115 balanced releases. The former source mismatch is resolved by 9483b04 for
this tested image. Earlier source/static/storage failures retain their original
verdicts. GPU owner failures and partial results remain separate; no GPU ran
here, C1/performance remain not_run/unproved, full C2 unqualified, C3 deferred.
A later standalone [unit setup attempt failed](2026-11-01-062722Z-3294813/run.json)
on a full shared PVC before any suite ran. Its original FAIL remains; the
[fresh same-source unit retry](2026-11-01-063132Z-3304086/summary.md) passes
127.9s after test-owned completed inputs were reclaimed. This separate
infrastructure event does not replace the latest full CPU PASS above.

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
| [2026-11-01-all.json](https://github.com/yunwei37/modelos/blob/94b1191537c36fec3f18360646fff9da1314c99d/docs/test-results/2026-11-01-all.json) | 6,507 | `b07c1904ce8e16fb7cd8bbf82a1a9219401acdd39e51baefa78800941c99c6bc` | `94b11915` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-cpu-summary.json](https://github.com/yunwei37/modelos/blob/94b1191537c36fec3f18360646fff9da1314c99d/docs/test-results/2026-11-01-cpu-summary.json) | 8,246 | `ae03382839dac6ce8cba8f3611b1df5dae6777983b90872bdf1e318064a4f276` | `94b11915` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-gpu-status.json](https://github.com/yunwei37/modelos/blob/94b1191537c36fec3f18360646fff9da1314c99d/docs/test-results/2026-11-01-gpu-status.json) | 56,412 | `6809e9bc85b72e85e682a18f326d2b0d3c9081807696af920f366e98d685351b` | `94b11915` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-integration.json](https://github.com/yunwei37/modelos/blob/94b1191537c36fec3f18360646fff9da1314c99d/docs/test-results/2026-11-01-integration.json) | 1,229 | `618ec86a1ce42c34e239bc8d2ebc1d5f2fba3ee8700dfd0d01e76d02ea03da9a` | `94b11915` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-isolation.json](https://github.com/yunwei37/modelos/blob/17e8dd5636fac92a704b266bb3ad45c74af290a8/docs/test-results/2026-11-01-isolation.json) | 1,857 | `e24707df33c5608c5306a791bfba970782a5a8cb4ffa2a565bf922ba3f71908a` | `17e8dd56` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-kernel.json](https://github.com/yunwei37/modelos/blob/94b1191537c36fec3f18360646fff9da1314c99d/docs/test-results/2026-11-01-kernel.json) | 3,006 | `d09fa2d074708442f81b2dbb37e2f27dd7257c173b732e650cee5f703cf558aa` | `94b11915` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-performance.json](https://github.com/yunwei37/modelos/blob/87d459834799c6303374e8a81bd5a06a5b9e0442/docs/test-results/2026-11-01-performance.json) | 17,383 | `fc3eb8b83bdaa3f016e5c214c8259d81b37ea8a67658f48d5adb316277c9c1c7` | `87d45983` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [2026-11-01-unit.json](https://github.com/yunwei37/modelos/blob/94b1191537c36fec3f18360646fff9da1314c99d/docs/test-results/2026-11-01-unit.json) | 516 | `af09c655d16ba7cd851be7a24c78680b139ef42eb5c7ff43b3c36b853e6617a7` | `94b11915` | Structured run/reference/numerical/protocol evidence; retain literal verdict |

The audit's A14 digest drift is closed for this test-owned index by the
immutable links above. The separate minimal-serve index belongs to the serve/
repo owners; this update does not modify it or claim its closure.

The [092049Z retry](2026-11-02-092049Z-3668193/summary.md) completed during the connection outage and was read back after reconnect; the preceding ENOSPC attempt remains FAIL. The [artifact continuity report](2026-11-02-artifact-continuity.json) identifies external raw paths removed by the coordinator on 2026-11-02; committed summaries/hashes are preserved, without fabricated replacements. The [storage citation review](2026-11-02-storage-review.json) lists all retained trees and an empty removal list.

The [2026-11-02 file-level intermediate cleanup](2026-11-02-intermediate-prune/summary.md) removed 35 uncited vDSO command files (172,032 allocated bytes), retained cited/reader-required artifacts, and passed a fresh unit-only check with old intermediates hidden. The combined 40-GiB target remains unmet under the stated protection rules.
