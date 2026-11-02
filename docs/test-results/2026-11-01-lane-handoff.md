# CPU test run 2026-11-01-061439Z-3240235

Overall **PASS**, clean committed snapshot `c8fdd469d358edd9795b063fd7cdc3b0136e2195`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
unit PASS 106.5s; kernel PASS 291.6s; integration PASS 327.2s.

The official 23-patch deletion export applies to pristine v6.18.57. All ordered
patch hashes and tree `fcc8d67ccfc56129a5450ea0df855c8b82915804` match the trim record
`docs/kernel-trim/genl/series-application.json`, producer `c32c72bb350c2b291bf7e1928dfd46188e01a14e`. C/Rust build/static/KVM checks pass;
actual sizes are modelos-trim-cpu: 644096 B, modelos-trim-cpu-rust: 644096 B, within the 708608-byte budget. ELF hashes are
compared with owner records as provenance only.

The serving source/pin binding passes all four unchanged product comparisons
at `d6deb5692e3ea5fe4d792997f3b6e262057b95a8`. Its image is
1008640 bytes within the 1510503-byte budget. Common entry
checks find no forbidden user-entry symbols or syscall-return instructions.
The earlier `do_mmap`, `handle_mm_fault`, `start_thread`, `user_mode_thread`
static failure is resolved for this actual built/tested image.

All 5x64 greedy tokens equal the freshly regenerated FP32 reference. Four
concurrent full streams match; the fifth cancels after 4
matching prefix tokens. After 100 extra requests, 110/110 are balanced; after
all checks, 115/115 are balanced with active/live/arena bytes 0/0/0. All workers
execute at CPL 0/mm=none, with zero sampled user address spaces. QEMU exits 0.
These are domain counters and bounded functional tests, not a general kernel
allocation-leak proof, production soak or performance advantage.

[Exact source/hashes/counters](2026-11-01-061439Z-3240235/source-provenance.json),
[static receipt](2026-11-01-061439Z-3240235/evidence/integration-static.json),
[full token/runtime results](2026-11-01-061439Z-3240235/evidence/integration-results.json),
[build output](2026-11-01-061439Z-3240235/evidence/integration-build.log), [suite receipts](2026-11-01-061439Z-3240235/run.json).
The prior 052518Z source mismatch and older static/storage failures keep their
literal verdicts; commit 9483b04's synchronization is now tested in this run.
No GPU was accessed; performance remains not_run. C1 unproved, C2 partial
owner evidence/full lifecycle unqualified, C3 deferred.

CPU owner handoff: A02 passes source equality, fresh build, common entry audit
and actual CPU runtime at the exact pins above. The 052518Z pre-fix FAIL and
053758Z post-fix 20-patch PASS remain distinct from this 23-patch full PASS.
No product code was changed by the test lane.

GPU/coordination owner handoffs (published receipts only; no GPU execution):

- Serve/L1 + mega: the old ceb6c01e DPS cubin reproduces broader 128/128
  case 6 / seed 4700128 failure at zero-based output 10 (actual 1, FP32 reference 198).
  Preserve original-case positives and do not generalize this witness to all
  newer/static variants. Remaining planned 64/1 cases were not reached.
- Kernels +Claude: the original BF16 SGLang Linux baseline matches 2/5 strict
  FP32 short streams. Preserve that conformance/quality witness separately
  from native-versus-identical-Linux-backend fidelity; freeze the intended
  numerical contract, source/precision and baseline before new qualification.
- Serve/L1: public TCP correctness/cleanup pass is bounded; earlier a2 B4 tails
  missed. New d6 persistent-session samples meet the stated SLO, separately
  from sustainable capacity. Closed-loop
  drain/cohort rates do not establish offered-window sustainable capacity/C1.
  The old accepted full ELF is unavailable; keep its historical audit distinct
  from a fresh audit and retain exact future accepted images/configs/ELFs.
- L2: standalone RM-free bootstrap remains pending. Keep firmware 17.51% image
  savings distinct from 10.82% named RM text removal (89.18% remains). A13 must
  expose exact .data (636992 B) and .data..percpu (98976 B)
  separately from their 735968-byte family sum; preserve
  artifact identities when correcting labels.
- Mega/trim: A19 concerns the old direct native-L1 patched receiver's public
  source binding, separately from the public K receiver. Mega owns A20 exact
  measured generator/runner/helper snapshots; preserve historical identities.
- Kexec: four of six preload logs lack LOAD_END; durations stay unknown.
  Existing valid token/quiescence intervals remain. New whole-request DPS
  instance continuity does not establish interrupted-request resume, gateway
  recovery or reusable epoch/cancel/reclaim/RM-control-plane adoption. Full C2
  remains unqualified, including the RAM-quarantine cost.
- Repo +Claude: update current root README/protected-design status from this
  actual 23-patch full CPU PASS and separate bounded GPU evidence. Earlier
  CPU failures are historical. Only Claude edits the protected design/quotes.

[Source-bound GPU statuses and hashes](2026-11-01-gpu-status.json) retain exact
owner reports. C1 remains unproved, full C2 unqualified, C3 deferred. The exact
matched performance protocol remains not_run. Repository publication is the
handoff; no claim of owner consumption is made.

Separate infrastructure handoff: [062722Z setup FAIL](2026-11-01-062722Z-3294813/run.json)
did not start a unit test: its 4-MiB reserve write hit ENOSPC.
[Precise triage](2026-11-01-062722Z-3294813/infrastructure-triage.json) and
[063132Z fresh unit retry PASS](2026-11-01-063132Z-3304086/summary.md) retain
this environmental failure/recovery independently from the full all PASS.
No product fix or functional-unit regression is implied.

A separate completed [063256Z unit PASS](2026-11-01-063256Z-3307718/summary.md)
was also observed at the identical source commit. Its official-runner receipt
is retained as reported; its initiator is not asserted and it is not used as
our full-all execution. Our independent full061439Z and unit063132Z evidence
remain the acceptance basis. Shared dated unit aliases identify this latest
standalone invocation; per-run manifests identify each exact source/result.
