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

改后设备数字：未上设备。The existing hourly device queue receives this change with the original Flash scenario. A trace-enabled diagnostic of that same scenario is needed to record source, COPY, GPU, CPU and wait intervals, and to relate the first prompt round and final head to request timestamps. Device intervals overlap; they must not be summed as disjoint wall-time stages. No additional device job was launched here.
