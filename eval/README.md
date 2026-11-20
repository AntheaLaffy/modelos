# eval

## What it is

The evaluation harness: one controller for a VM run, the guest launcher, the
baselines and counters, and the Step replay that prices a recorded job without a
device. It is the layer under `./modelos bench`, `./modelos perf` and
`./modelos replay`.

## Public interface

| Module | What it does |
|---|---|
| `job.py` | The single VM-suite controller: one job directory, one guest, one `done.json` |
| `boot.py` | The boot suites' modes: what a boot waits for, what it then claims, and `run(job, config, result, vm)` — the boot wait over a launched guest |
| `native_request.py` | One selected original reference case through the boot guest; included in the frozen worker dependencies |
| `guest.py` | Launch a guest (kernel, Image, disk), and stop it |
| `baselines.py`, `compare.py` | The pinned comparator and the paired comparison |
| `counters.py`, `health.py`, `boundary.py` | Profile counters, health, and the boundary a number was measured at |
| `build.py` | Build the artifacts a job needs |
| `replay/` | Step replay: price a recorded job with no device |

A job writes its inputs, its source revision, its raw output and a `done.json`.
Every guest suite goes through `job.py`, `./modelos test boot` included: a boot
is a suite, and `boot.py` supplies its modes rather than a second controller.
For `--mode native-request`, `--reference` and `--case` select existing cases
from the unchanged model reference. Repeat `--case` and use `--requests N` to
cycle them over N independent connected clients on the SAME guest. The default
is one client per selected case, preserving the original single-case command.
Each client keeps its original prompt/output budget and independent body/SSE/
result under `native-requests/`; comparisons never decide completion. The
runtime owns admission, chunking and actual Step shapes: client concurrency
alone is not evidence of a GPU batch of that size. This is functional D
coverage, not a new benchmark setting, reference or boot runner.

`--observe-logits-step N` optionally observes the original head/cast operands
after output N's model retirement using GDB on that same native-request guest.
The sole build can retain DWARF with `--debug-info`. The helper and read-only
page-table snapshot decoder live in `tests/`; the existing PRAMIN selector is
restored before the debugger detaches. An unavailable observation is recorded
beside the request, and never changes its completion outcome or sampling.
For a cohort it observes the sampled Program retirement ordinal, retaining
the actual Work batch and stage-row selection. Client-order reference
histories are separate observations: they imply no client-to-device-row
correspondence. A padded sink or a missing matching source row remains
unavailable for operand comparison.
`--observe-gdn-state` opts into retained first-layer conv/SSM reads at the
previous and selected completed Program retirements. It uses actual original
kernel parameters, schema dimensions and GPU state indices. Previous rows
match current rows by Request, slot and adjacent token position, including
intervening hidden-Program records; this readout changes no model operations.
It also reads completed prefill Programs up to that selected retirement,
including their actual state indices, initial-state flags, sequence boundaries
and chunk offsets, plus the first completed decode Program. Decode and prefill retain their distinct original ABIs;
the per-sequence cell follows its Request, not the flattened token row.
Diagnostic `--observe-stages` builds also retain first-layer prefill
intermediates for two actual sequences' last64 tokens in the same scratch
Mapping. The GDN readout downloads only live rows. For the 27B Image this adds
16,351,232 scratch bytes and at most28 ordered CE copies to a prefill Program.
These copies change dispatch boundaries and diagnostic wall time; a changed
result under observation needs that qualification.
The snapshot is after each GPU Step. Inferring a current pre-state from its
predecessor is reported with those boundaries, not an extra execution fence.

## Depends on

`tools/paths.py` for host roots, the one GPU lock under `/workspaces/gpu.lock`,
and the job directory under `/workspaces/modelos/jobs`.

## Test

`eval/` is exercised by the guest suites (`./modelos bench run --dry` first)
and by the harness tests under `tests/test_*.py`.

Native request timeouts retain received token prefixes and SSE arrival records
in each child result. A partial prefix keeps the request incomplete and the
original transport error; it is never promoted to a completed inference.

`modelos test boot --mode native-request --request-file requests.json` uses the
same boot, client and owner for functional shapes. The JSON names `model` and
`requests`; each request has `case_id`, `input_ids` and `output_tokens`.
`--requests N` can cycle those records. Each stream retains its own input,
budget, raw output and completion. These files have no numerical reference:
`comparison` is null and comparison availability is false. Existing `--case`
and `--reference` commands retain their original data and comparisons. A
functional shape check does not change benchmark recipes or qualify timing.

Bounded host workers default to one glibc allocation arena, recorded as
`malloc_arena_max` in `memory.json`. This lets the independent HTTP clients
share allocator address space under the existing host limit; it changes
neither the guest RAM budget nor the RSS accounting. A client-thread launch
failure aborts the connected cohort barrier and retains one receipt per
requested client, including clients that never started. No POST is retried.

The existing native-placement check lets an owner-initiated capacity rebuild
reach Ready before asking that same Instance to park. Both request cohorts and
all raw files remain in the same guest; first-cohort files move into
`before-park`. Reference differences and fenced width remain observations.
