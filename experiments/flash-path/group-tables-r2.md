# Flash grouping tables in VRAM: affected scene

`/workspaces/modelos/jobs/bench-flash-group-tables-r2`, 2026-11-13:
the ordinary profile0 build passed and5/5requests/640tokens completed.
No hang, timestamp error or independent exact-stream oracle was observed.
The earlier r1 wrapper failed before starting any build/GPU job and supplies
no measurement. All raw outputs stay.

HTTP TTFT p50 is **421.694764ms**, versus488.900202ms in the prior profile0
`bench-flash-prompt-stages-r2` scene: **13.746% lower**, one affected scene per
version, not a repeated A/B or final floor. TPOT p50 is7.898959ms versus
7.594387ms; different output/speculative work prevents a decode speed claim.
Observed IDs match4/5prior streams; the remaining stream differs at103/128
positions,103/640overall. This is reported without an identical-token gate
or a quality conclusion.

The new table mirror publishes86,272bytes per run,4,227,328bytes per prompt
across49runs, exactly as intended. Every prompt has46valid Expert spans,
46valid wall spans and46explicit matched pairs; all230pairs are valid.
The metadata object is90,112allocated bytes after page alignment. It is
private to this Flash owner and retained through the same final stream fences.

| Mean elapsed region | Before, ms | VRAM tables, ms |
|---|---:|---:|
| prompt total | 400.777 | 350.276 |
| PLE rows | 14.414 | 13.956 |
| GPU Expert interval | 185.387 | 147.756 |
| paired wall minus nested GPU Expert interval | 31.975 | 34.143 |
| remaining outside PLE/paired wall | 169.000 | 154.422 |
| main run-wait (overlapping counter) | 378.976 | 328.530 |

Expert intervals contain copies and waits; none of these differences is an
isolated kernel-time saving. The automatic CPU split also changes when GPU
metadata costs change. The first two prompts mostly disable sharing, later
ones enable it; CPU work falls from117.955ms to48.151ms on average. Across
the five prompts, recorded Expert plus CPU-result upload bytes **increase**
from7,937,448,960 to21,599,052,800. This result does not claim less PCIe traffic
or that table-read latency alone accounts for the whole end-to-end gain.
It confirms the placement mechanism and a faster affected first-token path.

The remaining prompt region averages154.422ms, and total prompt350.276ms
still exceeds the186.47ms first-token target before reset/other HTTP work.
Source audit confirms all300native dense matrices and773dense references in
the current prompt table already map to GPU banks; moving them from system
RAM is not a missing optimization. The retained Strata capture instead shows
different cuBLAS shape dispatch/split-K choices from the two generic CUTLASS
tiles currently selected by ModelOS. The existing module artifacts already
contain these upstream variants; no new GPU code is required to inspect or
use them. Next compare exact captured geometry and parameter ABI, then build
the corresponding host dispatch. The full standard c1/c4 confirmation remains
after the implementation batch.

Derived prompt counters are retained in
`/workspaces/.agent-state/lanes/ws/dma/group-tables-r2-analysis.json`.
