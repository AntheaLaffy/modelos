# Timing existing compute boundaries without separate CE launches

The standard full confirmation remains435.903418ms c1 median and
101.363826tok/s c4, with explicit missing-oracle/c4-dispatch limits in
[the full report](full-flash-r1.md). Both goals remain unmet. A new mechanism
batch follows; no unchanged full scene is repeated to search for a better
number.

The automatic CPU-share path recorded four boundary timestamps per eligible
layer with standalone CAB5 NONE+SYS releases. Three have an existing compute
completion at exactly the needed boundary: route tail (wall start), shared
input quantize tail (GPU Expert start), final down/fixup tail (GPU Expert end).
The fourth is after the CPU output H2D join, which has no equivalent QMD tail.

PF0 now uses a free secondary QMD release for those three compute timestamps,
FOUR_WORDS with payload1, GPU time at+8 and FE_SYSMEMBAR. Primary release0 D
is unchanged. A gather's release1 R is never overwritten: the helper rejects
an occupied slot before writing anything. G0/G1 waits remain before Expert
compute/CPU output join. Route completion still retires the wall-start
payload before CPU reads routing and before command reuse. The final wall
end continues to use the ordered CE boundary after CPU output publication.
Both actual channel tickets and all object/command lifetimes stay intact.

No GPU kernel/module/ABI/channel/post is added, and no CPU/GPU share formula,
EMA denominator, cold exclusion, CPU task choice or whole-arm gate is changed.
Intervals still include copies/dependencies. QMD/CE timestamp clocks already
share the hardware timeline in the original completion profiler, but actual
GPU pairs must validate the new path before any speedup is inferred.

Existing instrumented modes retain their original final CE markers: profile
bridges and segment diagnostics append methods after QMD completion, so
retiring a route directly at its QMD would release command storage too early.
This is diagnostic lifetime preservation, not a new profile or admission gate.
The actual command fixture covers both paths, route completion and pending
tickets; the low-level helper fixture checks high addresses, occupied-slot
rejection, primary D/SYS preservation and survival through the real native
chain and diagnostic tail. Counters `qmd_marks`/`ce_marks` reset per prompt.
One existing affected PF0 five-request scene checks actual markers/pairs and
outputs; full c1/c4 waits until the next implementation batch ends.


After push, actual command fixtures pass PF0/PF2/PF6, including ordered GPU
start/end, route completion on an unshared/no-H arm, diagnostic final-marker
precedence and both tickets. The first added route fixture needed its mock
descriptor extent initialized;08c4c8c2 fixes the fixture and adds the explicit
PF6 bridge-retirement case. Actual secondary timestamp/ring helpers pass
high-address, occupied-slot rejection, native chain/profile preservation.
Actual metric observers/reset pass. Complete image TU syntax passes PF0,
PF2 andPF6. Driver AST and official existing-scene dry-run pass. Actual GPU
time validity, counts, output and serving effect remain pending; no gain
is inferred from CPU tests or fewer CE methods.


Affected GPU scene completed5/5 requests and640 tokens on2026-11-14,
02:51:27–02:52:52, after successful02:48:31–02:51:27 build. Every prompt
recorded140 QMD marks; CE marks46/46/46/47/46. All230 paired GPU/wall samples
were valid, with no GPU/wall invalid counters. Actual QMD/CE clock boundaries
work in this scene. Raw job `/workspaces/modelos/jobs/bench-flash-qmd-timing-r1`,
analysis lane `qmd-timing-r1-analysis.json` retained.

TTFT median429.227465ms versus full standard c1435.903418ms. TPOT12.616174386
versus7.892315748ms; dispatch qualification false and oracle unavailable5.
This does not demonstrate a clean serving improvement. Mean prompt
391.788252ms,PLE16.366231,pairedGPU178.829280,pairedwall218.654835ms;
one fourth-prompt wall layer is unpaired, and these intervals include
copies/dependencies. Output differences versus fullc1: [{'case': 'sg5-0', 'different': 0}, {'case': 'sg5-1', 'different': 103}, {'case': 'sg5-2', 'different': 21}, {'case': 'sg5-3', 'different': 106}, {'case': 'sg5-4', 'different': 0}]. No accuracy
claim. Keep the functional mechanism, avoid a timing-mode campaign, and
continue from the current full435.903418ms/101.363826tok/s boundary.
