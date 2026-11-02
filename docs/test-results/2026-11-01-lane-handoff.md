# CPU test run 2026-11-01-055205Z-3165994

Overall **PASS**, clean committed snapshot `463281f592aaa5434cec34c1db212a166a09a99e`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
unit PASS 121.5s; kernel PASS 394.8s; integration PASS 374.2s.

The official 23-patch deletion export applies to pristine v6.18.57. All ordered
patch hashes and tree `fcc8d67ccfc56129a5450ea0df855c8b82915804` match the trim record
`docs/kernel-trim/genl/series-application.json`, producer `c32c72bb350c2b291bf7e1928dfd46188e01a14e`. C/Rust build/static/KVM checks pass;
actual sizes are modelos-trim-cpu: 644096 B, modelos-trim-cpu-rust: 644096 B, within the 708608-byte budget. ELF hashes are
compared with owner records as provenance only.

The serving source/pin binding passes all four unchanged product comparisons
at `a2eec0eca9ca30319bf8529fca26d5925873c7e3`. Its image is
1020928 bytes within the 1510503-byte budget. Common entry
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

[Exact source/hashes/counters](2026-11-01-055205Z-3165994/source-provenance.json),
[static receipt](2026-11-01-055205Z-3165994/evidence/integration-static.json),
[full token/runtime results](2026-11-01-055205Z-3165994/evidence/integration-results.json),
[build output](2026-11-01-055205Z-3165994/evidence/integration-build.log), [suite receipts](2026-11-01-055205Z-3165994/run.json).
The prior 052518Z source mismatch and older static/storage failures keep their
literal verdicts; commit 9483b04's synchronization is now tested in this run.
No GPU was accessed; performance remains not_run. C1 unproved, C2 partial
owner evidence/full lifecycle unqualified, C3 deferred.

CPU owner handoff: A02 source/pin synchronization now passes clean build,
static and runtime acceptance at the exact pins above. Historical failures
remain. This is a bounded closure for the default CPU recipe.

GPU owner handoffs (read-only publications, no test-lane GPU execution):

- Mega/trim: A19 needs the accepted DPS receiver bound to an exact tested
  public-fork revision/tree; preserve the positive base-plus-patch acceptance.
- GPU L1: selected a2eec0ec TCP candidate's private parent-plus-patch acceptance
  is bounded SIMT/tensor-prefill evidence, not DPS TCP or full C1 qualification.
  A18 still needs a page-selection-sensitive independent wrong-mapping control.
- L2: retain successful partial RM pruning and explicit watchdog/VA cleanup;
  standalone RM-free initialization remains pending. Do not call it a passed
  `gpu-l2` suite.
- Kexec: live queue continuation is positive partial C2, with substantial RAM
  quarantine; reusable epoch/cancel/reclaim/control-plane and gateway/reusable lifecycle
  backend qualification remain open.

Exact owner source hashes and scopes: [GPU status](2026-11-01-gpu-status.json).
No GPU wrapper or matched performance matrix was executed in this lane.

Latest source-bound GPU follow-up: the pinned ceb6c01e DPS cubin fails new
128/128 case6/seed4700128 at zero-based output10 (1 vs198) in two stock
control guests. Preserve original-case positives; remaining planned64/1
cases were not reached and newer/static variants are not rejected by this
witness. Serve/L1+mega own broader numerical/serving qualification. Public
GPU TCP has a separate bounded functional PASS but misses some B4 SLO tails;
closed-loop drain/cohort rates do not establish open-loop capacity or C1.
The historical accepted full ELF is unavailable after outside cache cleanup;
retain the historical static receipt without inventing a fresh audit. A13
section-family labels remain with L2; README/protected-design status A10
corrections remain with repo/Claude. Exact owner sources are hashed in the
GPU status JSON. No test-lane GPU was run.

Latest source-bound GPU follow-up: the pinned ceb6c01e DPS cubin fails new
128/128 case6/seed4700128 at zero-based output10 (1 vs198) in two stock
control guests. Preserve original-case positives; remaining planned64/1
cases were not reached and newer/static variants are not rejected by this
witness. Serve/L1+mega own broader numerical/serving qualification. Public
GPU TCP has a separate bounded functional PASS but misses some B4 SLO tails;
closed-loop drain/cohort rates do not establish open-loop capacity or C1.
The historical accepted full ELF is unavailable after outside cache cleanup;
retain the historical static receipt without inventing a fresh audit. A13
section-family labels remain with L2; README/protected-design status A10
corrections remain with repo/Claude. Exact owner sources are hashed in the
GPU status JSON. No test-lane GPU was run.
