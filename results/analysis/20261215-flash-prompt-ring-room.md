# Flash prompt StreamRing room

Prompt Expert placement offers the PCIe path `room = 2 * GROUP` (32) blobs per
layer; every other routed Expert runs on the CPU in eight-row batches. The ring
is sized larger than that, but filling it is not faster.

Raising the room to the whole ring (PR #76) regressed the single-model Flash
device benchmarks between consecutive hourly runs:

| Benchmark | Before | After |
| --- | --- | --- |
| RQ5-M1 (`20261215T030011Z` -> `20261215T080012Z`) | 3/5 complete, 708.6 s | 1/5 complete, 933.5 s, up to 8.66 s per prompt chunk |
| RQ4 (`20261214T210011Z` -> `20261215T070028Z`) | prefill 7.74 s, decode 1.53 s | prefill 48.87 s, decode 23.51 s |
| RQ1-large Flash (`20261215T060038Z`) | n/a | decode 367.75 s, prefill 66.46 s |

The room bound is restored to `2 * GROUP` and the ring-capacity field and COPY
list bound added by #76 are removed. No other placement change is made; the
hourly device benchmark measures the recovery.
