# Flash CPU batch turns under colocation and long prefill

Reviewed source at `5297614a4` and the original RTX 5090 receipts recorded by
`4084f276b` (RQ1-large, 2026-12-13 19:00Z, runtime `c22ff9b38`) and
`a071b3d89` (RQ5-M1, 16:00Z, runtime `7157bddf5`). The original inputs,
deadlines, measurements and logs are retained.

RQ1's raw job suffix `1797188413816584253` records Flash prefill
57.547557093 s and decode 429.881996332 s for 448/24, with 1/5 Flash
requests complete. Its `guest/eval-boot.log:50,73` records zero expert VRAM
cache chunks and zero seeded RAM experts. Lines 349 and 609 sample Flash
round wall/source-fill/CPU-Op intervals of
20.754800091/0.574247795/182.660892852 s and
47.533792844/1.794052156/313.958381529 s. The CPU intervals include waits
and overlap across workers; GPU Program intervals include flag waits.
They cannot isolate arithmetic time or attribute all latency to one cause.

RQ5's raw job suffix `1797177613931883968` records 35 expert VRAM cache
chunks and 2,613 seeded RAM experts (`guest/eval-boot.log:50,58`). It
completes 3/5 prompts; the 27,648-input prefill is 79.966623093 s and the
48,064-input prefill is 137.738238722 s. The two longer prompts time out
without a first token. These observations identify source/CPU execution as
an exposed path under cache pressure; they do not prove a PLE-only stall.

`Fills::take` still drained every available eight-row batch inside one AP
callback. Returning Pending for disk waits did not bound this arithmetic
callback. A large routed group could therefore retain the AP across many
batches before shared-ring and cache/TLB service ran again. Both prompt
and captured decode workers use this path.

The shared AP dispatcher (`os/engine/cpu/dispatch.rs`) visits each registered
ring through `Worker::run_one` (`os/engine/worker.rs`). Cache/TLB service runs
before entering that callback, so it cannot interrupt an unbounded drain.
The trace counters above motivate fixing this scheduling exposure; they do
not establish that it accounts for the entire observed slowdown.

Each call now claims at most one original eight-row batch. Each worker
retains its source cursor so later batches of a long expert do not rescan
pending keys. The walk also yields between source requests and completed
layers. Board credits, exclusive row claims, source quiet fences, COPY
completion and PLE-gated layer publication keep their original ordering.
No placement share, kernel, arithmetic or benchmark setting changes.

The existing source-pool test now checks one credit after the first turn,
then complete, nonoverlapping row coverage across four concurrent helpers,
including zero-row credits and a stale board fence. The original code
completes five credits at that first boundary and fails the new assertion.
This is a host scheduling regression check, not a measured device speedup.
The next scheduled hardware replay must establish latency and completion.
