# Flash prompt PCIe row priority

The adverse December 18 RTX 5090 observations in
[the source-selection audit](20261218-flash-pcie-share.md) expose CPU/source
work during prefill: 45 rows take 1,182.6033 ms wall, with 12,931.9388 ms
summed CPU callbacks and 1,499.8521 ms summed read intervals. Long-prefill
step 658 takes 2,518.9919 ms wall with 32,683.4830 ms CPU sum. These
intervals overlap and include polling; they do not isolate arithmetic.

## Audit

`walk.rs` shares eight-row expert batches across the walk and helpers,
with at most eight batches per callback. The OS CPU backend already shares
quantized input rows between experts and invokes the existing batched kernels.
The prompt body publishes CPU source work before polling its expert COPY,
and the source owner can submit expert reads after the remaining PLE rows
have been submitted. The expert catalogue binds source parts once; Live
ports retain scratch and source geometry. Native state publication and MTP
follow their existing Step and Commit boundaries. None supplies evidence
for changing arithmetic, polling limits, PLE priority or the automatic share.

A concrete scheduling loss remains in `walk/prompt.rs`: all experts in a
layer have the same blob size, but the planner selects eligible sources by
ID rather than routed work. At a fixed copy count it can leave a heavily
routed group on the CPU while copying a nearly unused group. Scan can even
spend a slot on an unrouted source ahead of a routed source.

The planner now selects the largest routed row counts within the existing
quota `min(available, floor(misses * pcie / 256), room)`. Equal counts prefer
the higher Expert ID. Selection partitions the not-yet-live offsets scratch;
classification still emits ascending GPU and CPU groups, preserving each
expert's original pair order and output mapping. This adds no allocation
or configuration. Only eligible, already-retained sources can be selected.

## Host evidence and limits

The existing grouping tests cover mixed resident/eligible/CPU-only targets,
captured pair order, empty Scan rows and scratch reuse. The expanded invalid-ID
case also checks Probe and Scan over four PCIe fractions and five room limits.
For row counts `[45, 8, 2, 1]`, one copied blob formerly covered one row at
25% share; it now covers 45. CPU rows fall from 55 to 11 with the same
one-blob transfer. With two copies they fall from 53 to three. These are
planner work counts, not measured throughput or latency. Captured decode
selection and its adaptive swap priority are outside this change.

The original planner fails the strengthened host regression cases. The next
scheduled device replay must establish prefill latency and output agreement;
no additional device workload was started. The existing adverse measurements
remain unchanged, and no claim is made that this closes their full gap.
