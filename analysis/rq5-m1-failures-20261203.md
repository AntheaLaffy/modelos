# RQ5-M1 startup and receipt failures, 2026-12-03

The 11:00 g485 run is [47091605869](https://github.com/yunwei37/modelos/actions/runs/47091605869),
source `6c5d62bb8`, recorded by `957cd344b` in
`results/bench/20261203T110010Z-6c5d62bb8-modelos-g485.json`.
The 11:30 lab run is [47096512450](https://github.com/yunwei37/modelos/actions/runs/47096512450),
source `a58a37004`, recorded by `e5bf82cb4` in
`results/bench/20261203T113010Z-a58a37004-modelos-lab.json`.
Both failed-step logs were read with `gh run view --log-failed`.
All original results, job directories and captures remain in place.

## Linux Image control

The g485 job
`/workspaces/modelos/jobs/bench-rq5-27b-linux-image-sample20-1796295616124384493/done.json`
reports `ValueError('The build did not finish: /workspaces/core/mtp-build/runtime-build.json')`.
The resolved scene is retained under
`/workspaces/modelos/evidence/ci-device/47091605869-1-modelos-g485/eval/bench/scenes/`.

`suite.prepare` added `closed_repeats`, `open_repeats` and `boundary` to the
capability-only `source_control` scene. `eval.build.needs_modelos` recognizes
the lone source-control key as an independent Linux control, but those extra
fields changed the selected path to a ModelOS runtime build. The leftover
fields would also be sent to the generic capabilities freezer after removing
`source_control` in `eval.job.prepare_submission`.

The suite now preserves the original source-control configuration. The actual
resolved scene is classified as independent of the ModelOS runtime; a missing
or unfinished runtime receipt no longer prevents this control from being
prepared. Time released by baseline reuse goes to the Linux control: 840 seconds
inside the unchanged 900-second batch, with 60 seconds left for CPU preparation
and margin. This avoids keeping a 180-second control cap while most of its
batch sits unused. The shared Rust runner and Flash/MTP implementation are outside this
change, as assigned to the Linux runner tasks.

Lab's JSON records exit 1 after 18.874 seconds without a source-control result.
Its raw job directory is not mounted in this pod and that workflow published
no downloadable artifacts. The exact lab job exception has not been read;
the configuration-shape fault is reproduced locally from the same suite code.

## M1 baseline attempts

The suite previously read historical summaries only for its current runner.
The g485 temporary checkout retained its newly indexed jobs in its evidence
directory, rather than the shared `results/index.jsonl`. Consequently lab did
not find the three existing M1 attempts and attempted their preparation again.
It stopped before submitting any M1 job because
`/workspaces/core/vllm-8b-capture-tool-r7/capture.so` was absent.

Baseline lookup now reads the committed summaries from both runners, while
native comparison sources remain specific to the current runner. Reused
records retain their source runner, source commit, run URL, censoring and
original missing-output list, including on a runner without the raw files.
This cites existing M1 attempts under quotes 496/498 without requiring lab to
publish an observer for another attempt.

The three g485 jobs each reached the suite's 180-second startup limit:

| Scene | Job suffix | Suite elapsed (s) | Completed log observations (s) |
|---|---|---:|---|
| vLLM 27B | `1796295616532075036` | 174.535 | Weight-loading components 34.78 and 2.38; model loading 51.821990 |
| SGLang 27B | `1796295791086378596` | 173.849 | Target weight loading 33.06; MTP weight loading 1.55 |
| Strata Flash | `1796295964949602531` | 173.842 | No completed engine-stage log message |

Their `worker-done.json`/`perf-done.json` receipts record termination by signal
15. vLLM's server log ends during native kernel preparation after weight
loading; SGLang's ends at FlashInfer autotuning; Strata's server log is empty.
The selected scenes allow 1020 seconds for readiness, but the outer suite cap
terminated startup earlier. Request and graph measurements were not reached.

`eval/bench/evidence/m1-*-stages-sample20.json` retain these observations and
original raw paths, source commit and runner. Component durations are separate;
they are not summed or substituted for a complete M1 stage breakdown. The next
suite report cites them, preserving all unmeasured fields and the failed,
censored outcome. It does not report full M1 completion.

The original g485 M2/M3 CPU trace-analysis receipts are retained in
`eval/bench/evidence/m2-model-idle.json` and `m3-agentx-state.json`, with original
provenance added alongside their unchanged numbers. Both runners reference
these receipts instead of rerunning the trace analysis or requiring copies of
its source datasets.

## Validation and remaining observations

The 27 existing benchmark submission, identity and replay-report tests pass.
The complete RQ5-M1 dry run with `RUNNER_NAME=modelos-lab` resolves the Linux
source control, references all three existing M1 receipts, includes the two CPU
receipts and never starts a GPU. The resolved Linux configuration contains only
`source_control`; its `needs_modelos('gpu', cfg)` result changes from true to
false. No frozen corpus, engine setting or measurement verdict is changed.

The full M1 driver/staging/graph/first-token breakdown cannot be recovered from
these interrupted receipts. Those fields remain explicit missing outputs. No
baseline or device was rerun. The next scheduled RQ5 rotation must observe the
Linux control; the exact original lab exception still needs its remote job log.

A dry run using g485's existing RQ4 receipts also exposed a summary failure:
`figure_inputs` constructed `dict(source=inputs_path, **disk)`, but real
`model_disks` records already contain `source`. Python raised a duplicate-key
`TypeError` before the final report was saved. The comparison now preserves
the disk's original fields and names its enclosing receipt `input_receipt`.

Compilation checks passed for both `modelos-core` and `modelos-models`, selecting
both packages in ordinary and `--features kernel` `cargo test --no-run --lib
--tests` invocations. The actual `x86_64-unknown-none` release kernel role build
with build-std also passed. No Rust source or tests changed in this task.
