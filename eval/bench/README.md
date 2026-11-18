# bench

## What it is

Scenes, the runner that executes them, and the tables they produce. One
experiment is a scene; the manifest names the data it loads; a run writes a job
directory whose rows the tables read back.

## Public interface

```sh
./modelos bench list                    # the manifest
./modelos bench run <scene>             # dry-run first with --dry
./modelos bench index                   # add finished jobs to results/index.jsonl
./modelos bench report <table>          # render a table from the rows
```

| Path | What it holds |
|---|---|
| `bench.py` | The runner and the manifest reader |
| `manifest.toml`, `data.toml` | The scenes and the data each loads |
| `scenes/` | One scene per experiment |
| `corpora/` | The prompts a scene replays |
| `tables/` | Rendered tables |
| `agreement.py` | Checks that two runs agree before a number is published |

## Depends on

`eval/` for the guest and the job, `tools/paths.py` for host roots, and the one
GPU lock. The benchmark settings themselves are the operator's; a lane does
not change them.

## Test

Dry-run any scene before submitting it (`./modelos bench run <scene> --dry`);
the harness tests are in `tests/test_bench*.py`.
