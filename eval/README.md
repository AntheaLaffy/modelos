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

## Depends on

`tools/paths.py` for host roots, the one GPU lock under `/workspaces/gpu.lock`,
and the job directory under `/workspaces/modelos/jobs`.

## Test

`eval/` is exercised by the guest suites (`./modelos bench run --dry` first)
and by the harness tests under `tests/test_*.py`.

Native request timeouts retain received token prefixes and SSE arrival records
in each child result. A partial prefix keeps the request incomplete and the
original transport error; it is never promoted to a completed inference.
