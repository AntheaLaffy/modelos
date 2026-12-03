The first lab UTC :30 check with the original mixed-model scene completed on 2026-12-03.

Scheduled at `2026-12-03T01:30:01Z` and done at `2026-12-03T01:43:41Z`: **820 seconds (13 minutes 40 seconds)**, including fetch, dry runs, canonical builds, scene execution, teardown and summary. The receipt-to-summary interval is 819.373422 seconds. Both are below 30 minutes.

Batch commit: `f4a34164c393d8f1945b3203a548ba492fe90f0e`. CPU affinity is `0-7,20-23`; the existing small profiles use eight guest vCPUs and 32768 MiB guest RAM. The sequence remains `short-requests-modelos:180`, `qwen38-27b-nvfp4-modelos:300`, `headline-qwen2-mixed-modelos:780`; three jobs exited 0, with no recorded job error. Flash and activation remain on g485. No scene, request count, arrival scale, timeout, input recipe or benchmark setting changed.

| Scene / shape | Complete | Median latency (ms) | First token (ms) | tok/s | Job id |
| --- | --- | --- | --- | --- | --- |
| short-requests-modelos b1 in64 out1 | 5/5 | 2.513127 | 2.464427 | 397.910651 | bench-short-requests-modelos-1796261436502067021 |
| short-requests-modelos b1 in512 out1 | 5/5 | 6.300627 | 6.237268 | 158.714363 | bench-short-requests-modelos-1796261436502067021 |
| short-requests-modelos b1 in1024 out1 | 5/5 | 12.642697 | 12.547667 | 79.097047 | bench-short-requests-modelos-1796261436502067021 |
| qwen38-27b-nvfp4-modelos b1 in128 out128 | 5/5 | 1780.927679 | 60.343666 | 71.872655 | bench-qwen38-27b-nvfp4-modelos-1796261493779759283 |
| qwen38-27b-nvfp4-modelos b1 in2048 out128 | 5/5 | 1973.795496 | 197.384367 | 64.849677 | bench-qwen38-27b-nvfp4-modelos-1796261493779759283 |
| qwen38-27b-nvfp4-modelos b16 in128 out128 | 80/80 | 3398.292543 | 626.517946 | 602.655591 | bench-qwen38-27b-nvfp4-modelos-1796261493779759283 |
| headline-qwen2-mixed-modelos 178-request mixed replay | 178/178 | 583.840861 | 59.513754 | 38.126878 | bench-headline-qwen2-mixed-modelos-1796261591127856131 |

The mixed replay completed 22838 output tokens over its recorded 599 second arrival window. Its token rate above is completed output tokens divided by that window; the latency and first-token columns are the replay's recorded p50 fields. Per-model counts and due-to-first/end p50 values follow without mixing them into the overall latency field.

| Model route | Complete | Due-to-first p50 (ms) | Due-to-end p50 (ms) |
| --- | --- | --- | --- |
| qwen3-0.6b-half | 111/111 | 59.413149 | 406.263670 |
| qwen3-8b-half | 67/67 | 60.078469 | 1507.649266 |

Raw receipt: `/workspaces/.agent-state/lanes/design-1129/lab-receipts/lab-20261203T01`. All job outputs, serial logs, request observations and previous receipts remain. The installed summarizer already appended the per-scene numbers to `design-1129/lab/test-runs.md`; the same file now also records the scheduled-to-done interval. Its exact append is retained in `lab/g485-pending/lab-20261203T01.md` for collection; no g485 write is claimed.

The local queue fix recorded in `docs/reports/lab-multimodel-install-20261203.md` was used throughout this scheduled run. Every cargo call used the queued wrapper, and the role and text archives stayed in the canonical target. The loop resumed its heartbeat after the batch. No additional device measurement was launched. Production Rust and test line deltas for this task are zero.

Final validation at `3b048e80cb042367ce06d5ed48b0f4620fe1883f` passed: os and models `cargo test --no-run --lib --tests`, each without and with `--features kernel`, plus the real x86_64-unknown-none release role build. The mixed dry run, stored-summary replay and scheduled three-scene check cover the operational changes. No test source was added or changed. Evidence: `/workspaces/modelos/evidence/lab-multimodel-20261203/`. Structured result: `results/lab-multimodel-run-20261203.json`.
