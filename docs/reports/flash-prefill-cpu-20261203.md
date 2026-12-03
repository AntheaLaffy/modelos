# Flash prefill CPU work, 2026-12-03

## Recorded request timings

Both receipts use `flash-sharegpt-1client-function`: the same five ShareGPT requests, 128 output tokens each, one client. The benchmark configuration, SLO and Image are unchanged. The source review started at `e340ea94a`.

| Receipt commit | Request | Input tokens | TTFT ms | Guest admission ms | Guest admission to final flush ms | Client first token to done ms |
|---|---:|---:|---:|---:|---:|---:|
| 735c31710 | 0 | 158 | 12800.739 | 1.717665 | 16764.928 | 4042.107 |
| 735c31710 | 1 | 158 | 13893.951 | 0.000925 | 10590.280 | 3535.632 |
| 735c31710 | 2 | 154 | 13918.495 | 0.000663 | 10513.698 | 4028.320 |
| 735c31710 | 3 | 142 | 11774.524 | 0.000877 | 7474.585 | 3643.042 |
| 735c31710 | 4 | 155 | 12063.336 | 0.000673 | 10155.574 | 3512.423 |
| 7e87b877c | 0 | 158 | 12968.502 | 1.693497 | 17695.945 | 4805.370 |
| 7e87b877c | 1 | 158 | 14630.162 | 0.001182 | 10140.951 | 3285.225 |
| 7e87b877c | 2 | 154 | 14695.470 | 0.001267 | 11015.435 | 4247.137 |
| 7e87b877c | 3 | 142 | 12647.639 | 0.001229 | 7498.150 | 3778.225 |
| 7e87b877c | 4 | 155 | 12812.162 | 0.002072 | 10618.677 | 4233.927 |

TTFT is the load generator's scheduled-arrival-to-first-token interval (`eval/loadgen/client.py::Request.ttft`). Guest intervals above use only guest timestamps; client intervals use only client timestamps. They are separate observations, not additive stages of prefill. In particular, admission-to-final-flush includes generation of all 128 output tokens.

Raw jobs:

- `/workspaces/modelos/jobs/bench-flash-sharegpt-1client-function-1796270406736117917`: `guest/eval-boot.log`, `requests-observed.jsonl`, `profile.json`.
- `/workspaces/modelos/jobs/bench-flash-sharegpt-1client-function-1796274006714699981`: `guest/eval-boot.log`, `requests-observed.jsonl`, `profile.json`.

Receipts: `results/bench/20261203T040006Z-735c31710-modelos-g485.json` and `results/bench/20261203T050006Z-7e87b877c-modelos-g485.json`. The 04:00 receipt records TTFT p50 12800.739 ms, p99 13918.495 ms and original SLO 0/5. The 05:00 receipt records TTFT p50 12968.502 ms.

## Stage information retained by these jobs

| Interval | 04:00 ms | 05:00 ms | Boundary |
|---|---:|---:|---|
| Activation body Moves | 1938.721 | 1981.263 | `ROLE_GRAPH_BODY move_elapsed_ns`, before request admission |
| Prefill weight/Expert source reads | Not recorded | Not recorded | No per-round records |
| Prefill COPY | Not recorded | Not recorded | No per-round records |
| Prefill GPU kernels | Not recorded | Not recorded | No per-round records |
| Prefill CPU Experts | Not recorded | Not recorded | No per-round records |
| Prefill dependency waits | Not recorded | Not recorded | No per-round records |

The two raw guest logs contain zero `ROLE_ROUND_PROFILE` records (9787 and 10621 bytes respectively). Both receipt builds have `cargo_features: []`; `os/log/trace.rs::ON` is false without the existing `trace` feature. `profile.json` has null engine stage counters. These artifacts do not provide the requested stage milliseconds or establish which stage is largest. The activation body interval above is not attributed to the measured TTFT.

## Removed serialization

At `e340ea94a`, `runtime/prompt_body.rs::step` executed each CPU Expert in the walk on one AP. Only `runtime/window.rs::native_body` appended the existing ASSIST workers. Prefill therefore did not use the worker pool already allocated by activation. This is a source-level finding; these receipts do not quantify its cost.

Prompt and window rounds now publish CPU entry ranges and their actual routed row view on the existing work board. Workers claim whole Experts, retain their existing private scratch, and publish completion before the walk can reuse source slots or row tables. The first prompt batch starts after the PCIe entries; later batches start at zero. Prompt progress uses the same round fence that stops ASSIST workers, including consecutive prompt chunks and the transition to a native window. The old prompt-only per-Expert function and duplicate serial window loop are removed. The production arithmetic, Expert singleton choice, source reader, COPY operands, grouping order and GPU kernel sequence are unchanged.

Host validation on parent `295574133`: all four ordinary/kernel `os`/`models` `cargo test --no-run --lib --tests` builds passed, as did the actual `x86_64-unknown-none` release role build. The 93 focused tests passed and matched the `e340ea94a` baseline by test name and result, including the final merged Program binding and BAR1 changes. Production Rust decreased by 16 lines; test lines changed by zero. The existing prompt preparation test checks all helper indices and round/layer arguments, plus reset COPY and retained-round reuse; test lines do not increase.

## Device follow-up

改后设备数字：未上设备。Quote 660 moves follow-up to the existing hourly real RQ4 batch: `agentx-flash-modelos-sample20` and its existing W2 windows, alongside the existing 27B job. The suite passes `--trace` through the generated scene's `build_options` to the official builder; the job's frozen `inputs.json` build runtime `cargo_features` is copied into `suite.json`, with null retained if no build receipt exists. The old 04:00/05:00 CI receipts have no per-round stage breakdown; neither does historical short-request source `a885b9082`. New trace records cannot recover those missing historical stages.

`ROLE_ROUND_PROFILE` now carries the original Step ID and actual batch size. `TRACE_REQUEST` uses the same `(instance, step)` key and records each row's `session`, `request`, `handle`, input `position`, actual posted `rows` and `prefill` flag (1 prefill, 0 decode). Session/request links to the existing `ROLE_REQUEST_ADMITTED` and `ROLE_REPLY_FLUSHED` lines; first-output rows are identified from prompt position, not from log order across concurrent requests. Step ID is retained on the Flight while prefix publications can consume later serials. Zero-token prompt chunks remain in the profile. These are the existing trace formatter, RAM ring and raw guest serial stream, not a second collector.

The same job directory retains the pre-boot `inputs.json`, `done.json`, `guest/eval-boot.log`, window configurations, original `window-*-observed.jsonl` and client timing receipts; `suite.json` retains that directory, the submission/build log and requested build options as well as actual features. The submission log is retained even when a build fails before the job inputs are frozen. Field values in the trace are sixteen-digit hexadecimal. Device intervals overlap; they must not be summed as disjoint wall-time stages. Trace serial output is part of this diagnostic build condition; its numbers must keep that condition attached. No extra device job, short-request scene or historical rerun was added or started here.


The unused `eval/counters.py::round_profiles` decoder and its synthetic decimal
fixture are removed together. Repository search found only that fixture as a
caller; perf uses `decode`/`decode_instances`, which remain. The native trace
formatter writes hexadecimal, and this change retains those original lines
rather than adding another profile reader or a second derived collection.


Host validation of the real-RQ trace wiring: ordinary/kernel no-run builds for
both os and models, and actual x86_64-unknown-none release roles with trace off
and on passed. The 52 kernel/trace owner and log tests match parent `4fc27b9a5`
by name and outcome. The real RQ4 dry run resolves both native jobs with
`--trace` and their existing 19 windows each; submission-lock and retained
counter-decoder tests pass. Production code decreases by 7 lines overall
(Rust +12, Python -19); test lines decrease by 12. Original checks, frozen
configurations and logs are retained under Workspace
`coordinator/pod-agents/t-0812-trace-real-rq/evidence/`. No device number is
claimed by these host checks.

## Follow-up: CPU source reads before GPU group readiness

Source review at `20d7624f4` found another prefill dependency in
`runtime/prompt_body.rs::step`: before publishing the PCIe COPY or `flag_a`,
the worker filled a request containing the PCIe Experts and the first batch
of CPU Experts. Every resident GPU group therefore waited for that CPU
batch's disk reads too. The request timings above locate the slow first-token
interval; they do not measure this dependency separately or rank its cost
against the arithmetic kernels.

The PCIe Experts already have kept, GPU-mapped RAM sources: the policy's
`at_hand` facts come from `RamTier::kept_gpu`, and the Step retains those
sources. The worker now reads those same addresses directly, retains the
declared COPY completion wait, writes the group tables and publishes
`flag_a` before filling any CPU Experts. CPU batches still use the same
source reader, claimable capacity and helper board; the combine still waits
for their final `flag`. The PCIe prefix is removed from source requests,
along with the single-caller `filled_gpu` lookup. No arithmetic kernel or
benchmark configuration changes.

This removes a source-level dependency and an owner request when a layer
has only GPU work. There are no post-change device timings in this report.
The next established CI batch will check the original output/completion and
TTFT/TPOT fields; the existing trace request owns stage timing collection.

Host validation: all four ordinary/kernel `os`/`models` test builds and the
actual `x86_64-unknown-none` release role build passed. The 17 ordinary
walk/prompt tests match the `20d7624f4` baseline by name and result; the 14
kernel tests also passed. Production Rust decreased by 15 lines, with no
net change in test lines. The existing source test now checks the kept GPU
address without issuing a second source request.
