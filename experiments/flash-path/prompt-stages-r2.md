# Flash prompt stages after descriptor batching and quiet counters

One affected standard `flash-sharegpt-c1-cpu-share-auto` job,
`/workspaces/modelos/jobs/bench-flash-prompt-stages-r2`, 2026-11-13.
This is a combined-change diagnostic, not a repeated3+3 or final c1/c4 floor.

The canonical Flash build passed, and **5/5 requests /640tokens** completed.
HTTP TTFT p50 is **488.900202ms**, TPOT p50 **7.594387ms**. All five prompts
have status0,49runs each; all230 GPU Expert spans,230 wall spans and230
same-layer pairs are valid, with no timestamp errors. Descriptor publication
on COPY4 and the compute LIST dependency therefore executed successfully in
this scene. Full reset remains147copies/464,517,508B. Teardown failure paths
have host regression coverage, not a claim of measured GPU fault recovery.

Mean over the five prompts:

| Elapsed region | ms |
|---|---:|
| prompt total | 400.777 |
| PLE row fetch | 14.414 |
| GPU Expert interval before CPU join | 185.387 |
| eligible wall interval minus nested GPU Expert interval | 31.975 |
| remainder outside PLE/eligible wall | 169.000 |
| draft cells, contained in remainder | 3.077 |
| remainder excluding draft | 165.924 |

The Expert interval includes kernels, copies and waits. The wall-minus-Expert
region includes readback, host planning, shared preparation and the CPU join;
it is not pure CPU time. The remaining166ms includes attention, routing,
resident-only first layers, combine, setup and host work; it is not a kernel
sum. These disjoint elapsed regions partition this stream only because the
wall and Expert observations are explicitly paired by layer.

Other host counters are also elapsed intervals and overlap GPU work:
`complete_wait_ns` averages260.195ms, CPU pool work117.955ms. CE-path
`upload_ns` and `post_ns` report about0.002/0.018ms of host bookkeeping,
respectively; the actual descriptor DMA executes on the GPU and is not a
0.002ms bandwidth measurement.

The previous r2 auto1 run averaged451.697ms prompt total,184.911ms Expert
interval,79.913ms wall-minus-Expert and173.277ms remainder. Here the Expert
interval is essentially unchanged while wall-minus-Expert drops about48ms;
main run-wait also stays near379ms. This supports the inference that removing
per-layer console output accounts for most of the observed improvement.
The combined changes and one-run population do **not** isolate logging or
49 removed descriptor handshakes. The historical58ms run-start budget is
not demonstrated as descriptor-upload savings by this result.

No independent exact-stream oracle is available (`exact_gate_unavailable=5`).
Against the previous auto1 job, observed IDs are identical on4/5requests;
the remaining request differs at97/128positions (97/640overall). This is
reported without an identical-token gate and establishes no new quality
claim. Different output/speculative work also limits TPOT attribution.

Raw `done.json`, `perf-done.json`, `requests.json`,
`requests-observed.jsonl`, `profile.json` and `guest/eval-boot.log` stay in
the job. Derived rows stay in
`/workspaces/.agent-state/lanes/ws/dma/stages-r2-analysis.json`.
The current canonical model-disk receipt and actual file both state
1,381,441,536B; the older truncated-size failure reported by the supporting
lane is not present in this successful job/current receipt.

Next: identify exact GPU entries responsible for the remaining attention/
routing/resident-layer region. Completion deltas are execution envelopes
with intervening waits, not pure kernel durations. Profiling must retain
chain-tail observations and preserve their operational D releases, rather
than silently omit those samples or relabel a fixed-duration cutoff as
kernel time. The final standard c1/c4 run remains after the changes.
