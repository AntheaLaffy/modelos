# 27B cold-start module stores, 2026-12-03

The existing lab RQ2 sample is job
`bench-cold-start-27b-modelos-sample20-1796311815608912769`, runtime
`26a4e50e3`, recorded with figure extraction `f5588740c`. It completed one
128/1 request with output ID 17 and text `2`. No guest was started or sample
rerun for this change. The existing llama.cpp comparison remains
36.241377345 seconds, source `efe643a4c`; neither receipt is modified.

## Existing timing partition

Source: the job's `cold-0/perf-done.json` and `cold-0/guest/eval-boot.log`,
retained locally under
`/workspaces/modelos/evidence/t-1540-suite-figure-numbers/raw/workspaces/modelos/jobs/`.
All sample counts here are one.

| Host interval | Seconds |
|---|---:|
| QEMU start to first token | 23.107922573 |
| QEMU initialization, before guest resume | 7.539757264 |
| Guest resume to first token | 15.568165309 |
| Guest resume to serial-observed SERVE_READY | 4.529627631 |
| SERVE_READY observation to first token, by subtraction | 11.038537678 |

The largest top-level interval is guest resume to first token. Its largest
remaining interval after the existing startup markers is model activation
following HTTP SERVE_READY. SERVE_READY only announces the HTTP listener;
it does not announce that the model has completed loading.

The guest owner clock partitions that activation interval further:

| Guest interval | Seconds |
|---|---:|
| SERVE_READY to final body read fence | 5.902817448 |
| First accepted body read to final body read fence | 5.869521270 |
| Final body read fence to work_data_ready | 5.050261484 |
| SERVE_READY to work_data_ready | 10.953078932 |

Body records 21,234,802,688 logical transfer bytes. Tensor DMA already overlaps
those reads: its elapsed interval is 5.686895336 seconds and it records one
outstanding disk read at posts. The final read-to-ready interval includes
module relocation/BAR publication, Code, Resources and Acceptance. Existing
records do not separately time those stages, so the full 5.050261484 seconds
is not assigned to BAR stores. The first request's guest receive-to-flush
interval is about 82 milliseconds, after work_data_ready. Host serial marker
intervals and guest owner intervals have different observation boundaries.

## Removed work

Code publishes each distinct relocated module through
`gpu::page_tables::bar::Window::write`. The original loop used two volatile
32-bit stores for every aligned eight bytes of fresh code. It now uses one
volatile 64-bit store. Code Objects and BAR interval boundaries are page
aligned; the only production caller supplies the whole page-aligned relocated
image. A typed eight-byte chunk walk also removes the fallible four-byte
slice conversion and separate word-count slicing. A partial final chunk
still uses byte stores. Each BAR segment keeps its existing sequentially
consistent fence and posted-write readback before Uploaded can be published.
No additional path, cache or resource owner is introduced.

This removes half the complete-word CPU store operations in that module
publication loop. It is a static operation count, not measured cold-start
acceleration. Relocation, module ownership, inherited BAR translations,
tensor/initialization Steps and first-execution dependencies are unchanged.
The next scheduled RQ2 batch must provide the changed-source cold-start result.

## Verification

The existing cross-segment store test now writes two full 64-bit words before
the gap and three tail bytes afterwards, retaining the untouched inherited-BAR
assertion. Test source lines do not increase. Baseline and changed-source
focused results, all four os/models host compilation checks and the actual
freestanding role build are retained in
`/workspaces/.agent-state/coordinator/pod-agents/t-1915-cold-start-perf/verification/`.
These host checks establish neither physical PCI transaction grouping nor a
cold-start latency improvement. Benchmark, frozen plan, paper and recorded
measurements are unchanged.
