# results/retired

The record of the trees `0cfb03a1` deleted, kept because a live file cites it.
`docs/perf`, `experiments/pre-one-system`, `experiments/archive`,
`experiments/testing` and `serve/multi` were superseded by the design and their
code was deleted. Raw data is never deleted, so the files below were restored
from `0cfb03a1^` byte for byte, under the path they had, with
`results/retired/` in front.

Why these and not the rest: these were the files a **live** file cited — a
`results/` index, a `docs/` page, `bench/`, `serve/` or a measurement report.
A file cited only from inside a deleted tree went with that tree, because
nothing living would fail to resolve it.

What was kept:

- `docs/perf/*.md` — the analysis prose `results/reports.json`, `results/README.md`
  and `docs/osdi/plan.md` quote for their numbers. The prose is the boundary
  statement for a measurement; deleting it leaves a number with no scope.
- `docs/perf/daily/*.md` — the daily records `results/README.md` cites.
- `experiments/pre-one-system/STATUS.md`, `docs/generic-README.md`,
  `serve/core/Makefile.kernel`, `serve/multi/README.md` — the files
  `docs/STATUS.md`, `serve/gpu-l1/generic/README.md`, `docs/capabilities.md` and
  `docs/maintenance/directory-inventory.json` name.
- `experiments/testing/legacy-test-plan.md`,
  `experiments/testing/system/serve/kernels/modelos` — cited by
  `docs/test-plan.md` and the directory inventory.
- `serve/multi/README.md` — cited by four live files, including
  `docs/design.md`.

The 175 capture directories those reports describe are **not** here: they moved
to `results/perf/results/` unchanged, because that is where a reader looks for
the data a report summarises. `docs/perf/results/<x>` reads as
`results/perf/results/<x>`.

A citation that names the original tree path now names `results/retired/<path>`.
A pinned GitHub URL at an old commit was left alone: at that commit the path
was the original one, so rewriting it would break the link.