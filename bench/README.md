# bench

Scenes, the runner that executes them, and the tables they produce. One
experiment is a JSON scene; the manifest names the data it loads; a run writes a
job directory under `results/`. Reporting reads those rows back.

```sh
./modelos bench list                    # the manifest
./modelos bench run <scene>             # dry-run first with --dry
./modelos bench index                   # add finished jobs to results/index.jsonl
./modelos bench report <table>          # render a table from the rows
```

## Layout

- `experiments/<group>/*.json` — one scene per file, grouped by what it
  measures (`headline`, `cold-start`, `cpu-share`, `flash-path`,
  `lifecycle-baselines`, `placement-controls`, `prefill-controls`,
  `activation`). A scene names its image, its model data and its load, and
  nothing about the host.
- `data.toml` — every large input once, keyed. A scene refers to a key as
  `{data:<key>}`; no scene carries an absolute data path.
- `manifest.toml` — the scene registry: which experiments exist and what each
  one runs.
- `tables/*.toml` — a table is a set of rows selected from `results/` plus
  the columns to print. `report_*` functions in `bench.py` build them.
- `bench.py` — the runner, the indexer and the reporters.
- `agreement.py` — text/ID agreement between two runs of the same scene.

## Two rules a scene obeys

A scene is **dry-runnable without a GPU**: `--dry` resolves data keys, prints
the load it would send and exits. The dry run is the discipline, not a gate.

A scene run is a **job directory**, never an edit to `results/` by hand: the
runner writes `done.json` and the measurement files into
`results/<job>/`, and `index` is what adds a row to `results/index.jsonl`.
If a row is missing, the job did not finish; the runner did not choose to
omit it.

## Reading a result

`done.json` says whether the job finished and which image it ran. The
per-shape files carry the raw rows; a table is a *view* of them, and any
number in a table can be traced back to a row. When a table and a row
disagree, the row is right.