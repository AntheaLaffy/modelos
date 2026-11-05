# CPU test run 2026-11-01-015157Z-2575733

Commit: `d9ee38507b2d35ad8b65e7214a43ce7a6d1db659`. Overall: **pass**.

- unit: **pass** (110.0 s)
- kernel: **pass** (272.3 s)
- integration: **pass** (288.4 s)

Evidence and commands: this run directory. Sandbox retained outside Git at /workspaces/build/tests/2026-11-01-015157Z-2575733/workspaces.
No GPU was used. Functional rates are observations on a shared host, not performance acceptance.

Seventeen official core patches from trim `f152463669f2e3d20b6bdb814b33e6f65784d218` apply to pristine
v6.18.57; the actual compiled tree `c6d8a9af6e76523735339efd992be87bfe0632bd` matches the current owner
record and all 17 ordered patch hashes. Both CPU bzImages are
644,096 bytes; serving is
1,057,792 bytes, all within budget. The trim image comparison
uses the current controls/sysfs after-stage hashes as provenance only.
Serving source remains independently pinned to `805e7ba2d809bc1d2993153850cbc5ce9868345b`.

All four historical symbols (`do_mmap`, `handle_mm_fault`, `start_thread`,
`user_mode_thread`) are absent. The regenerated independent FP32 reference
matches all five actual 64-token outputs, four concurrent streams and the
cancelled prefix. After 100 extra requests counters are 110/110; finally
115/115, with zero active/live/arena bytes and user tasks. All workers make
progress at CPL 0/mm=none. QMP shutdown exits 0, with no remaining guest PID
or socket. [Source and cleanup proof](source-provenance.json).

No new CPU product failure or harness failure occurred in this run. The
harness now selects the new 17-patch record and its image provenance; actual
17/15/13/11 manifests and rejection of mismatching hashes were checked.
Historical static failures, the ENOSPC failure and earlier passing runs are
preserved. [Owner handoff](../2026-11-01-lane-handoff.md) retains unresolved
GPU/backend failures; no GPU suite was executed here.

The refreshed exact-matrix performance protocol remains **not_run**, exit 2,
pass=null. C1 is unproved; C2 has bounded owner request-data evidence and
remains incomplete; C3 is deferred. [Plan and claim map](../../../../../docs/test-plan.md).
Only tests and their owned documentation/results changed; product code and
protected operator/design files were not edited by this lane.
