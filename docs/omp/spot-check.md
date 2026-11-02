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

Run in the Workspace at HEAD `0ceca1b`; script exit code `1`. Verbatim output:

```
# omp spot-check: recomputed headline numbers
root=/workspaces/repository
FAIL  L1 Qwen matched tokens == 320
      source=docs/gpu-serve/l1-qwen-result.json recomputed=MISSING claimed=no token-count field (top-level keys: after, archive, before, classification, command, gate, image_sha256, kernel_ready, mode, needs_host_reboot, pass, probe_pass, qemu_exit, qwen_pass, replay_pass, resources_pass, wall_seconds)
FAIL  L1 Qwen steps == 441
      source=docs/gpu-serve/l1-qwen-result.json recomputed=MISSING claimed=no step-count field (booleans only: probe_pass=true qwen_pass=true resources_pass=true kernel_ready=true pass=true)
      NOTE counters exist in docs/gpu-serve/l1-launch-graph-checked.json ($.stock.tokens=320, $.stock.steps=441)
      NOTE counters exist in docs/gpu-serve/l1-graph-qwen-coverage.json ($.issued_launches=441, $.completed_launches=441)
PASS  parallel-prefill-v3 three measured rates
      source=docs/megakernel/optimization/parallel-prefill-v3/result.json recomputed=['740.621311', '741.549502', '740.884266'] claimed=740.621, 741.550, 740.884
      repeat/ tokens/elapsed_s -> rate: 1: 128/0.172827865=740.621311 (recorded 740.621311); 2: 128/0.172611538=741.549502 (recorded 741.549502); 3: 128/0.172766525=740.884266 (recorded 740.884266)
PASS  parallel-prefill-v3 median rate
      source=docs/megakernel/optimization/parallel-prefill-v3/result.json recomputed=740.884266 claimed=740.884266
      median of the three recomputed rates; file field median_output_tokens_per_second=740.884266
PASS  parallel-prefill-v3 median / 511.2 ~ 1.449
      source=docs/megakernel/optimization/parallel-prefill-v3/result.json recomputed=1.449304 claimed=1.449 (tol 5e-4)
      740.884266 / 511.2 = 1.449304119; file field speedup_over_511_2=1.449304

## 64/1 prefill means (stages receipt vs per-repeat checked rows)
PASS  64/1 prefill means: qualified-public-base
      source=docs/gpu-serve/l1-throughput-prefill-stages.json recomputed={'repeats': 3, 'cpu_prefill_ms': 35.01544485416667, 'gpu_prefill_ms': None} claimed=cpu=35.015445 gpu=null (unmeasured)
      receipt rows=3 expose no positive gpu_prefill field, matching the null in docs/gpu-serve/l1-throughput-prefill-stages.json
PASS  64/1 prefill means: tree64-batch-fixed
      source=docs/gpu-serve/l1-throughput-prefill-stages.json recomputed=27.057224 claimed=27.057224
      mean(gpu_prefill over 3 repeats) from docs/gpu-serve/l1-throughput-tcp-tree64-batch-fixed-checked.json; stages cpu_prefill_ms=27.083359
PASS  64/1 prefill means: tree64-bf16-batch
      source=docs/gpu-serve/l1-throughput-prefill-stages.json recomputed=15.185926 claimed=15.185926
      mean(gpu_prefill over 3 repeats) from docs/gpu-serve/l1-throughput-tcp-tree64-bf16-batch-checked.json; stages cpu_prefill_ms=15.211986
PASS  64/1 prefill means: tree64-bf16-pool
      source=docs/gpu-serve/l1-throughput-prefill-stages.json recomputed=10.700391 claimed=10.700391
      mean(gpu_prefill over 3 repeats) from docs/gpu-serve/l1-throughput-tcp-tree64-bf16-pool-checked.json; stages cpu_prefill_ms=10.723249
PASS  64/1 prefill means: tree64-tensor-batch-fixed
      source=docs/gpu-serve/l1-throughput-prefill-stages.json recomputed=21.765917 claimed=21.765917
      mean(gpu_prefill over 3 repeats) from docs/gpu-serve/l1-throughput-tcp-tree64-tensor-batch-fixed-checked.json; stages cpu_prefill_ms=21.790468

## selected condition is the smallest
PASS  64/1 selected tree64-bf16-pool is smallest
      source=docs/gpu-serve/l1-throughput-prefill-stages.json recomputed=10.700391 claimed=smallest of 4
      tree64-bf16-pool=10.700391, tree64-bf16-batch=15.185926, tree64-tensor-batch-fixed=21.765917, tree64-batch-fixed=27.057224
PASS  64/1 selected tree64-bf16-pool has smallest CPU prefill
      source=docs/gpu-serve/l1-throughput-prefill-stages.json recomputed=10.723249 claimed=smallest of 5
      tree64-bf16-pool=10.723249, tree64-bf16-batch=15.211986, tree64-tensor-batch-fixed=21.790468, tree64-batch-fixed=27.083359, qualified-public-base=35.015445
PASS  SGLang 128/128 B1 output token/s 757.31
      source=docs/perf/results/matrix.md recomputed=757.306114 claimed=757.31
      median of 3 repeats (757.872, 757.306, 755.668) from docs/perf/results/20261101T194608Z-sglang/metrics.json; matrix.md cell=757.306 (757.31 is that median rounded to 2 dp)

## summary
checks=13 failures=2
FAILED L1 Qwen matched tokens == 320
FAILED L1 Qwen steps == 441
```

Two FAILs are the point of the check: `l1-qwen-result.json` publishes no
token/step counters, so 320 and 441 cannot be recomputed from the file the task
names (the NOTE lines give the receipts that do carry them). Everything else
reproduces.

## Unit rerun

Command: `tests/run.sh unit` (documented equivalent of `python3 tests/run.py unit`), run in the Workspace at commit `2016507de4a4419243373e3eb8b6f647509d1b11`.

Exit code: `0`

Last 20 lines of its output:

```
# CPU test run 2026-11-02-090132Z-3620941

Commit: `2016507de4a4419243373e3eb8b6f647509d1b11`. Overall: **pass**.

- unit: **pass** (67.2 s)

Evidence and commands: this run directory. Sandbox retained outside Git at /workspaces/build/tests/2026-11-02-090132Z-3620941/workspaces.
No GPU was used. Functional rates are observations on a shared host, not performance acceptance.
```

The suite passed. It wrote its own evidence directory under `docs/test-results/` (that path belongs to the test lane, not this one), so it is left uncommitted here; this lane changed only `docs/omp/` and `tests/omp/`.
