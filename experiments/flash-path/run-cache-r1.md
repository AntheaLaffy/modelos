# Immutable code and constants within a published prompt run

The segment diagnostic completed5/5 requests with every expected interval
recorded, and identified135.907ms mean Expert ready-chain intervals plus
about106ms of mixed/setup ready-chain intervals. These include scheduling
and marker flushes. They do not isolate a cache cost. The result and its
limits are in [the diagnostic report](segment-ready-r1.md).

Every existing native root packet carries method021c with1011: instruction,
data and constant cache invalidation. Its fresh root QMD also enables all
refresh flags. The owner publishes **all** QMDs and CB banks for the run
before compute passes LIST, and then retains immutable banks/code and both
channel tickets until retirement. Thus repeated instruction/constant
invalidation within that run discards bytes that cannot have changed.
The existing native dependent-QMD ABI already uses this invariant.

The offload call site now retains the first root's exact global1011 method
and QMD refresh. Subsequent roots retain DATA10 and all QMD data refreshes,
but clear only instruction/constant bits. Resident gather children follow
the same dependent-QMD rule instead of reenabling these two bits. A new run
resets D to0 and again uses a full first-root refresh, including after another
producer, new descriptor upload, or virtual-address reuse. Serial diagnostic
runs still have a full refresh at every fresh run. Data, CWD membars, FE SYS,
release0 D, release1 R, C/LIST acquires and dual-ticket lifetime stay intact.

`prefill-cache.h` modifies only documented host method/QMD fields, with no
native API, program, kernel, math, tile, channel, post or wait change. Its
fixture consumes the actual Rust native encoders and checks exact first
packet retention, subsequent bit-only changes, high addresses, unchanged
R/D/SYS/CWD and per-run refresh restoration. Actual segment fixtures also
check packet selection, and metric reset checks the counters. One ordinary
PF0 affected scene will establish whether this candidate helps; no gain is
inferred from removing flags. Full c1/c4 remains after the overall batch.


After push, the actual native-encoder/cache-policy fixture passes; its first
version's512B CB was smaller than the native driver's required0x380-byte
bank, corrected to1024B in967b4dba. Actual command fixtures pass PF0/PF2/PF6,
including initial full packet restoration after run_start and subsequent
DATA-only packet selection. Actual metric observers/reset pass, and the
complete prompt image TU syntax check passes. No GPU/device code authored;
no runtime gain inferred. Driver AST and official existing-scene dry-run
pass before the one pending PF0 build/scene.


The PF0 affected scene completed5/5 requests and640 tokens on2026-11-14,
01:16:08–01:17:33, after its successful01:13:16–01:16:08 build. Raw job
`/workspaces/modelos/jobs/bench-flash-run-cache-r1`; analysis retained as
lane `run-cache-r1-analysis.json`. Every prompt had49 full roots and
704/700/637/631/612 reused roots. All230 paired GPU/wall observations valid.
Foreground resets remained0.202–0.218ms.

TTFT p50 **399.454696ms**, versus prior PF0 pipeline **438.709393ms**;
TPOT8.307549551 versus7.483504843ms. This is one affected scene each;
CPU automatic sharing, traffic and residency also change. Do not assign
39.25ms wholly to cache invalidation or call this the full floor. Mean prompt
371.892191ms, PLE12.206915, paired GPU179.897606, paired wall
209.658688, wall-minus-GPU29.761082, remainder150.026587ms.
The paired-wall subset excludes one layer on the fourth prompt; it is not
a complete all-layer disjoint time partition. Output position differences
versus the previous PF0 scene: [{'case': 'sg5-0', 'different': 0}, {'case': 'sg5-1', 'different': 42}, {'case': 'sg5-2', 'different': 0}, {'case': 'sg5-3', 'different': 103}, {'case': 'sg5-4', 'different': 0}]. Independent oracle unavailable5.
Goal~213ms median and147.70tok/s four-client throughput remain unfinished.


## Subsequent-root CWD scope

A later source audit finds the generated root retains CWD L1_SYSMEMBAR=1
although it follows the previous segment's D FE_SYSMEMBAR and the current
C/LIST SYS acquires. Original captured window QMDs predominantly use
L1_MEMBAR=3, which the existing dependent-QMD encoder also selects for
GPU-only producer data. Subsequent prefill roots now use this device L1
scope too. The first root of every run keeps L1_SYSMEMBAR; every primary
and secondary FE_SYSMEMBAR, data-cache invalidation, ring-reader release,
CPU join and both actual channel tickets remains unchanged. No NONE
barrier, device code or generic native-launch change is introduced.

This removes a redundant system scope at a specific already-fenced boundary;
it does not establish how much of the cold prompt gap it costs. The existing
actual-encoder fixture checks the scope and unchanged unrelated words. GPU
execution/performance remains pending in the fixed long-prompt batch, rather
than another five-request c1 scene per small change.
