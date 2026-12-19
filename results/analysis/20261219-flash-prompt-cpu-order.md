# Prompt CPU source ordering

The December 19 01:00 UTC RQ4 receipt ending in `1797642065103015655`
ran revision `fc07e871d`. Its retained `guest/eval-boot.log` records these
512-row prefill chunks for request 2, session 6. Times below are seconds;
step IDs are decoded from the hexadecimal trace fields.

| Step | Input position | Wall | Fill sum | CPU sum | COPY | Kernel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 236 | 11264 | 19.0328 | 35.3998 | 197.7201 | 0.0012 | 18.9780 |
| 238 | 11776 | 12.3424 | 17.3994 | 118.6346 | 0.0010 | 11.9721 |
| 240 | 12288 | 15.6901 | 19.4081 | 156.9660 | 0.0010 | 15.6241 |
| 242 | 12800 | 17.3855 | 25.0428 | 170.7511 | 0.0146 | 16.9939 |
| 244 | 13312 | 15.1385 | 23.1051 | 134.9619 | 0.0010 | 14.5657 |

These are overlapping counters, not a wall-time partition. CPU time includes
helper callbacks that poll without ready work. Fill time sums concurrent
reader intervals. The retained GPU program waits for CPU publication, and
prompt expert transfers use the worker's COPY channel rather than ordinary
Step Move accounting. These records establish the regression but cannot
separate arithmetic, source latency and polling, or prove PCIe utilization.

At parent `c4f6441ee`, `runtime/prompt_body.rs` already publishes the CPU
source request before polling expert COPY. Helpers compute landed sources
while other reads continue; the walk also assists during COPY. Input rows
are quantized once per layer and shared across experts. Arithmetic uses the
existing eight-row CPU kernels and private hidden scratch. There is no
layer-wide arithmetic mutex. The board uses atomic batch claims and a
completion fence; its CPU sum alone does not establish contention there.

`walk/prompt.rs` previously appended CPU experts in ascending ID order.
`RamTier::assign` claims the ordered prefix that fits; `Source` issues cold
parts in that order. `Walk::dispatch` advances to another prefix only when
both helper readers and source writers drain. A heavily routed expert late
in the tail can therefore start its read and row batches after smaller groups,
reducing the opportunity to hide its work. Layer L+1 routing is produced by
the GPU after L's combine; no routing-independent next-layer prefetch is
introduced here.

The CPU tail now orders by descending routed row count, with ascending ID
for ties, before building offsets. GPU quota selection and ascending GPU
order are retained. Zero-row Scan keys follow routed CPU groups. Each expert's
original pair order and output destinations are retained. The sort reuses
the offset scratch before offsets become live and allocates no storage.

The existing host case now uses 512 routed rows with counts `[1, 2, 8, 501]`.
At zero PCIe share the CPU source order changes from `[0, 1, 2, 3]` to
`[3, 2, 1, 0]`: the 501-row expert starts first instead of fourth. Probe and
Scan cases cover every existing quota and room combination, GPU ordering,
CPU ordering, pair mapping and invalid IDs; other existing cases retain
tie, empty-input and unrouted Scan coverage. This proves scheduling order,
not a device latency gain. The same source and compute work remains; changing
the order can also change cache victims and read locality. The scheduled
device replay must establish the net throughput effect on the original
workload. No additional device workload or benchmark-setting change is made.
