# Ready-chain versus prerequisite-wait diagnostic

Expert pipeline PF0 completed5/5 but did not improve prompt median, and
all actual Expert banks mapped2MiB. The remaining166.9ms outside paired
Expert wall and PLE is still not a pure GPU kernel sum. Existing per-QMD
completion deltas include waits and host gaps.

Optional `MOS_PREFILL_PROFILE=6` brackets each existing segment with three
CAB5 NONE+SYS timestamp markers, each followed by its own FE acquire:
before its original D/C acquires, after those acquires, and after the
unchanged root chain's actual D release. It changes no GPU program, QMD
release, copy packet, ring R dependency or host wait. The last compute post
retires the last diagnostic timestamp (or the later route-wall marker),
not its earlier D; the independent CE ticket also remains mandatory.

Each segment retains its launch count and exact host phase bitmask;
mixed-phase chains remain labelled mixed rather than assigned to their
last kernel. The phase bit order is setup/PLE/attention/route/shared/
Expert/combine. Aggregates report recorded versus expected segments and
invalid intervals separately. Missing/nonmonotonic timestamps cannot
become durations. Existing private262144B diagnostic RAM holds at most5461
three-slot records, reset before each single/multi prompt. PF0 emits no
markers or phase-tracking writes and allocates no diagnostic RAM.

Dependency intervals include marker costs; ready-chain intervals include
root submission, scheduling, SM work and marker flushes. They are not
isolated kernels, CE service bandwidth or production TTFT. This diagnostic
adds stream serialization and can perturb CPU sharing and copy overlap.
One existing five-request scene provides affected-path evidence; no mode,
shape, ring-size, clock or transfer-size sweep. The detached driver restores
the sole canonical build to PF0 in its finally path; raw diagnostic job
and logs stay. Full standard c1/c4 serving confirmation remains later.


Published host checks pass for actual PF0/PF2 command paths and PF6 segment
ordering. They check D/C precede the ready marker, original D and final
marker addresses including high VA bits, mixed phase masks, final-route
marker precedence, both-ticket retention, bounded record storage, invalid
interval accounting and repeat-report reset. Two fixture-only omissions
(the u16 alias and otherwise-unused shared helpers) were repaired and
pushed; actual complete image TU syntax passed for PF0 and PF6. No GPU
result is implied. Official existing-scene dry-run and driver AST passed.


The diagnostic completed5/5 requests and640 output tokens on2026-11-14,
00:58:52–01:00:17. All751/722/574/648/704 recorded segments matched their
expected counts, with zero invalid intervals. The final PF0 build returned0
at01:03:11. Raw job: `/workspaces/modelos/jobs/bench-flash-segment-ready-r1`;
aggregate analysis: lane `segment-ready-r1-analysis.json`.

| Phase mask | Included host phases | Mean dependency ms | Mean ready-chain ms |
|---|---|---:|---:|
|13|setup, attention, route|0.005805|7.567674|
|16|shared|0.987059|15.271597|
|32|Expert|50.282931|135.907123|
|64|combine|0.003002|0.028538|
|76|combine, attention, route|0.157453|88.526816|
|78|combine, PLE, attention, route|0.006317|9.996499|

These are instrumented stream brackets, not pure kernel durations; masks76
and78 deliberately remain mixed. The diagnostic's TTFT p50 was392.917789ms,
TPOT8.463402677ms. They are not a production gain over PF0: instrumentation
changed CPU gate/share and copied bytes, including fewer shared layers on
the first two prompts. Three output streams match the prior PF0 pipeline
scene; the other two differ at6 and76 positions (82/640). Independent oracle
is unavailable on all five. No new production number or accuracy claim.

The ready-chain intervals identify repeated root work as a useful next
source difference. Every root pushbuffer currently invalidates instruction,
data and constant caches (`serve/gpu-native/src/launch.rs:222`), and every
root QMD additionally invalidates them (`:118`). Descriptor/parameter banks
are all published before the run's LIST acquire; no code or bank changes
within that run. The existing child-chain ABI already suppresses repeated
instruction/constant refresh (`ffi.rs:573`). The next host-side change keeps
the first root's global full refresh and every root's data refresh, and
suppresses only subsequent immutable-code/constant refresh. This is a
candidate, not evidence of an isolated cache cost or performance gain.
