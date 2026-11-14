# First batch-end standard Flash confirmation

The implementation batch now includes the CPU/GPU sharing repair, dedicated
copy engine, published VRAM grouping/QSA metadata, prepared idle reset,
last-gather ring ownership, immutable code/constant cache reuse and
copy-free resident-group chains in original order. External native disks
remain published in the one canonical build; their logical lengths no
longer reserve phantom whole-Image RAM. Original GPU binaries/precision are
retained. No new device kernel was authored.

Direct GEMM retirement completed its affected scene but did not improve
serving (469.272069ms versus prior373.418838ms, with different budget/input/
CPU-sharing state). Restore the previously functional parallel default;
keep explicit direct dispatch available. This is not an isolated speedup
claim, and no repeated mode campaign follows.

Run the requested original `flash-sharegpt-1client` and
`flash-sharegpt-4clients` once after this batch, PF0, using the existing
`mtp-many-inputs.json`, normal canonical build/GPU locks and original
benchmarks. Both scenes use the production automatic CPU-share default
from `serve/image/policy.h`; their benchmark files are unchanged. The driver
holds the build writer through both scenes, submits each through the official
runner after its dry-run, and preserves distinct raw jobs. A failed scene
does not become a timing value.

This confirmation supplies the current standard boundary, even if either
~213ms median first token or147.70tok/s target remains unmet. Do not transfer
affected-scene bests, old fastest-prompt Strata186.47ms, native mixed-image
functional results or unavailable exact-output gates into those claims.
Further mechanism work follows actual remaining differences. Full results
will be recorded when the detached driver completes; none is claimed here.


One final serving cleanup: the Flash completion path previously queried
GSP/PMU synchronously for every request in PF0. The existing query can poll
up to1s; this diagnostic may stall subsequent owner work. It now runs only
under existing `MOS_PREFILL_PROFILE` instrumentation, while normal CPU/
kernel summary counters stay. No GPU clock setting, new profile, native
family binding or device program changes. Existing PMU rows did not prove
low GPU clocks; the helper removes avoidable serving control traffic,
without attributing the earlier latency gap to it. Actual helper checks
cover default/PF0 absence of RPC and diagnostic success/error receipts.


After push, restored-default parallel plus explicit direct ABI/ordering
fixtures pass. Full prompt image TU syntax passes. Actual clock helper
passes default/PF0 zero-RPC and diagnostic success/error cases; full engine
TU syntax passes PF0 andPF2. No build object mutated by these checks.
Detached driver AST and both original-scene official dry-runs pass. The
canonical build and two full scenes remain pending; no result is invented.


The canonical PF0 build completed0 at02:24:47 on2026-11-14. Both requested
standard scenes then completed: c1 at02:24:47–02:26:12 and c4 at02:26:12–
02:26:59. Raw jobs are `/workspaces/modelos/jobs/bench-flash-full-r1-c1` and
`/workspaces/modelos/jobs/bench-flash-full-r1-c4`; lane analysis stays in
`full-flash-r1-analysis.json`.

| Standard scene | Completion | Current result | Goal |
|---|---|---|---|
|flash-sharegpt-1client|5/5 requests,640 tokens|TTFT median435.903418ms, p99477.412816ms; TPOT7.892315748ms|~213ms median|
|flash-sharegpt-4clients|4/4 requests,512 tokens|101.363826tok/s; TTFT median947.119892ms; TPOT32.312533244ms|147.70tok/s|

The c4 throughput denominator is the last common due-to-end wall interval,
**5.051111633s**, not the1ns arrival window's meaningless request rate.
All four rows were due together; each output128 tokens. C4 dispatch
qualification was **false** (154.242us p999); c1 was true. Both remain
diagnostic for exact output: independent oracle unavailable5/4. These
limits prevent an independently qualified correctness/fairness claim.
Both raw targets remain unmet; earlier affected best373.42ms is not the
current standard result. No freeze or task-complete claim.

Both guests reported other_models0 and Expert RAM24,580,556,800B. No
ROLE_FLASH_CLOCKS RPC receipt appeared. C1 parallel GEMMs336/prompt;
c4 used144 in the433-row three-sequence prompt and336 in the154-row final
single-sequence prompt (small internal projection shapes still qualify).
Both c4 prompt batches completed, followed by all output streams. Captured
source weights/data banks are promoted to their device tier during bind;
initial RAM views alone do not prove that dense GPU weights stayed in RAM.
Continue with source-backed control/compute differences, not another full
run without changes. The next candidate is replacing three standalone CE
timestamp markers per eligible layer with existing QMD completion timestamps,
preserving the route/readback and before-CPU-join boundaries.
