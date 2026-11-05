# CPU test run 2026-11-01-010052Z-2404893

Commit: `0ad927a51c2e6057e8e151f3a547f2314680f667`. Overall: **pass**.

- unit: **pass** (105.8 s)
- kernel: **pass** (299.4 s)
- integration: **pass** (251.9 s)

Evidence and commands: this run directory. Sandbox retained outside Git at /workspaces/build/tests/2026-11-01-010052Z-2404893/workspaces.
No GPU was used. Functional rates are observations on a shared host, not performance acceptance.

Fresh sources: trim `4c53bcc1dbfc8f116e5aa8575247dc9e5b8ebac9`, serving `805e7ba2d809bc1d2993153850cbc5ce9868345b`. All 15
exported core patches apply to pristine v6.18.57; tree `15fcec011bfbb3a6af5d99e28091decd41ad7ea1` matches the
owner record. Both CPU images are 644,096 bytes;
serving is 1,057,792 bytes, all within budget. Recorded ELF
hash differences are provenance only.

The four historical symbols (`do_mmap`, `handle_mm_fault`, `start_thread`,
`user_mode_thread`) are absent. Actual 5x64 token arrays, four concurrent
streams and one cancelled reference prefix match; after 100 extra requests
counters are 110/110, finally 115/115 with zero active/live/arena bytes and
zero user tasks. All workers execute at CPL 0/mm=none. QMP shutdown exits 0;
PID/socket are absent. [Exact source and cleanup proof](source-provenance.json).

No new CPU product failure or harness failure occurred. All historical
static failures and the ENOSPC attempt retain their original records. GPU
suites were not run here. [Owner handoff](../2026-11-01-lane-handoff.md) and
[GPU receipt boundaries](../2026-11-01-gpu-status.json) preserve unresolved GPU
and backend failures. New mature-backend source/build evidence does not yet
qualify a same-engine C1 comparison.

The refreshed performance stub is **not_run**, exit 2/pass=null; exact matrix
and metric definitions remain in the [test plan](../../../../../docs/test-plan.md). C1 is
unproved; C2 has bounded owner request-data evidence and remains incomplete;
C3 is deferred. No product code or protected design/operator files changed.
