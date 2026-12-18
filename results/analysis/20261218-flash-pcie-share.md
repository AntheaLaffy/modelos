# Flash PCIe source selection

The December 18 RTX 5090 traces show the following milliseconds per round.
The single-request receipt ends in `1797607280551771460` (runtime `e828179d6`);
the long-prefill receipt ends in `1797609614475872064` (runtime `02a29e7be`).
Values come from their retained `guest/eval-boot.log` `ROLE_ROUND_PROFILE`
records; the decode row averages the 100 records for steps 10 through 109.

| Round | wall | fill | copy | kernel | CPU sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-request decode | 71.0332 | 33.1330 | 0.1356 | 70.3439 | 741.1682 |
| 45-row prefill, step 1 | 1182.6033 | 1499.8521 | 47.5185 | 1129.4127 | 12931.9388 |
| Long prefill, step 658 | 2518.9919 | 3823.0832 | 1.1323 | 2519.3374 | 32683.4830 |

These counters are not a partition of wall time. `Source::fill` returns the
weight reader's sum of overlapping per-read intervals, including PLE reads.
CPU time sums callback execution across the walk and helpers, including polls
that find no ready work. Kernel time includes waits inside the retained Program.
The round's copy counter includes Step Move completions and reader completion
handling; it omits the expert copies driven directly by the prompt worker or
captured Program. The small copy counter does not establish PCIe utilization.

RAM caching is present: assignment reuses held keys, released blobs remain in
the clock pool, and the ranked seed retains pinned sources for PCIe. Both traces
report 2,613 seeded sources at share 64/256. The reported 35/35 VRAM chunks prove
the selected resident cache mapped, rather than the whole expert dictionary
fitting. These traces do not separate cold expert reads from PLE traffic or
isolate arithmetic time from polling, so they cannot quantify cache churn or
SIMD efficiency. CPU source dispatch already begins before prompt COPY and the
owner progresses disk reads alongside PLE completions.

One concrete loss occurs after the policy publishes source availability.
Captured Probe selection takes the last `floor(misses * pcie / 256)` misses,
then filters out CPU-only keys. Prompt grouping makes the same choice in
ascending expert order. Eligible sources earlier in the list cannot fill the
unused quota. Increasing the automatic fraction alone does not correct this
selection rule; the configured fraction and available sources are separate.

Selection now takes that suffix from eligible sources. Four misses with a 50%
share and targets `[Probe, Probe, Cpu, Cpu]` previously selected zero GPU experts;
both grouping paths now select two. Existing regression cases reproduce both
failures before the change. Adaptive swaps retain priority and their overwrite
checks; source ownership, staging limits, row order, kernels, routing weights
and benchmark settings are unchanged. No allocation or new parameter is added.

This removes unnecessary CPU expert groups when pinned inputs were skipped.
It does not remove cold disk fills: those sources still require the CPU path.
Host checks establish selection and grouping behavior, not a throughput gain.
The scheduled device replay must measure prefill/decode latency and output
agreement; no additional device workload was launched for this change.
