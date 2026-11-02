# omp lane spot-check — recomputed headline numbers

Read-only verification of four quoted numbers, run in the Coder Workspace
`yunwei356/modelos-dev` against `/workspaces/repository`. Nothing here re-runs a
measurement; every value is recomputed from committed receipts.

- Script: [`tests/omp/verify.py`](../tests/omp/verify.py) (read-only; exit 1 on
  any FAIL; a missing file or field prints FAIL with its path, never a guess).
- Command: `python3 tests/omp/verify.py`
- Workspace state at run time: branch `main`, `origin =
  https://github.com/yunwei37/modelos.git`, HEAD before this change
  `05a1b560`, UTC `2026-11-02T08:57:30Z`. No GPU was used.

Claims under test, and the receipt each one has to come from:

| Claim | Source of truth |
| --- | --- |
| total matched tokens == 320, steps == 441 | `docs/gpu-serve/l1-qwen-result.json` |
| three measured rates, their median, median / 511.2 ≈ 1.449 | `docs/megakernel/optimization/parallel-prefill-v3/result.json` |
| the 64/1 prefill means, and the selected condition being the smallest | `docs/gpu-serve/l1-throughput-prefill-stages.json` |
| SGLang B1 output token/s == 757.31 | `docs/perf/results/matrix.md` |

Notes on how each number is recomputed, so a PASS here means arithmetic and not
field agreement:

- The prefill means come from the per-repeat
  `docs/gpu-serve/l1-throughput-tcp-<condition>-checked.json` rows
  (`request_mean_ms.gpu_prefill` averaged over repeats), not from the stages
  file itself. "Selected" is `tree64-bf16-pool`, the condition
  `docs/gpu-serve/l1.md:1327` and `:1347` quote for the published 10.700 ms
  pooled 64/1 figure. `qualified-public-base` carries `gpu_prefill_ms: null`,
  so its check is that the receipt rows expose no GPU field either.
- The three decode rates are recomputed as `len(output_ids) / elapsed_seconds`,
  then medianed and divided by 511.2.
- The SGLang cell is compared against the median of that run's three
  `metrics.json` repeats; 757.31 is the 2-dp rendering of that median.

## Result

Pending step 2: run `python3 tests/omp/verify.py` in the Workspace; its output is pasted below by that step.

## Unit rerun

Pending step 3: run `tests/run.sh unit` in the Workspace; exit code and last 20 lines are appended below by that step.
