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
  measures or what it produces: `headline`, `cold-start`, `cpu-share`,
  `flash-path`, `lifecycle-baselines`, `placement-controls`,
  `prefill-controls`, `activation`, `serving-correctness` (the function-only
  witnesses), `short-requests`, and one group per paper result
  (`result1-two-models`, `result3`, `single-model-floor`, `why-an-os`). A
  scene names its image, its model data and its load, and nothing about the
  host.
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

## A witness is not a perf scene

A `serving-correctness` scene carries a `witness` block instead of a workload.
It asks one question -- does this build still produce the reference tokens and
text for its model -- and records the first-token time without a threshold.

- `witness.model` is the model the request names and the reference is bound to.
  A reference taken from one model does not judge another: `reference_corpus`
  names the expected tokens for THIS model and shape, and the build's default
  oracle is the fallback only for the model it was captured from.
- `witness.activate` names the Image to load first. Without `device` it uses
  the named Image load control and the existing `/generate` body route (a
  carrier Image); with `device` it retains a native Instance copy and routes to
  that Instance id.
- It must carry none of the perf keys (`scene`, `replay`, `closed_shapes`,
  `open_rates`, ...), or the job is promoted to a perf job and the timed shapes
  run first.

`witness-qwen3-8b` runs against the carrier's default model;
`witness-flash-2k1` needs a Flash model Image, which the boot image does not
carry yet.

## Reading a result

`done.json` says whether the job finished and which image it ran. The
per-shape files carry the raw rows; a table is a *view* of them, and any
number in a table can be traced back to a row. When a table and a row
disagree, the row is right.