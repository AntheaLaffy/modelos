# Result self-review

Run status: valid for all seven planned VFIO/KVM cells. Tested hypothesis:
supported for native DPS request KV/cursor continuation at outputs 8/32. Research
value: supporting C2 evidence. Paper impact: additional RQ evidence, not a C1
thesis/performance win. Next paper decision: use the qualified retained-request
backend for an external recovery/sequence test rather than repeat instance boots.

The complete fixed matrix contains 3+3 successful handoffs and the semantic cursor
rejection control. All 19,172 independently checked numerical comparisons pass,
including 1,968 actual resumed suffix tokens and 756 recomputation-control tokens
in ModelOS. Thirty-six parked requests are stitched to exact complete references.
Source split controls pass; non-mutating probes prove GPU progress after both
shutdown stages. Correctness includes every token, slot, position, count and
expected stage, not only runtime PASS strings. There are no executed GPU failures
or discarded preflights. All inputs/images/cubins match across cells.

The malformed position has a valid checksum but is rejected before any target
GPU command, with command/ack still 50. No GPU pointer is supplied externally.
This is validation of a bounded trusted-input experiment, not a general isolation
proof. Consumer cursors are not a durable restartable ledger; device resources
are not retired or reclaimed except by VM exit. Those limitations are explicit.

Marker medians are about 0.403s from kexec but have 100ms resolution. Source
publisher polling explains split-dependent full-pause differences. No external
TTFT/P99/goodput or 1.3x claim follows. Recompute uses identical math but is a
component ablation run later, not a tuned Linux competitor or complete restart.
Linux itself passes the continuation operation, so avoided work is not OS-only.
Snapshot byte captures are absent here (diagnostic not emitted); only runtime
free-page validation and the prior independent buddy evidence are asserted.

Self-review only: user prohibits agents. Exact measured public source is separated
from the forwardported integration tree. Protected design and other lanes are
not edited. The remaining scientific bottleneck is a real service recovery
boundary and the same-backend Linux alternative, not another checker or run ID.
