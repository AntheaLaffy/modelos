# CPU test run 2026-11-02-082450Z-3537817

Overall **PASS**, clean committed snapshot `4d29d15cb6a5a607f69e555b3b84de3a7a73e98a`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
unit PASS 107.6s; kernel PASS 271.9s; integration PASS 297.3s.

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

[Exact source/hashes/counters](2026-11-02-082450Z-3537817/source-provenance.json),
[static receipt](2026-11-02-082450Z-3537817/evidence/integration-static.json),
[full token/runtime results](2026-11-02-082450Z-3537817/evidence/integration-results.json),
[build output](2026-11-02-082450Z-3537817/evidence/integration-build.log), [suite receipts](2026-11-02-082450Z-3537817/run.json).
The prior 052518Z source mismatch and older static/storage failures keep their
literal verdicts; commit 9483b04's synchronization is now tested in this run.
No GPU was accessed; performance remains not_run. C1 unproved, C2 partial
owner evidence/full lifecycle unqualified, C3 deferred.

Owner handoffs (repository publication; consumption is not asserted):

- Serve/trim: no CPU failure in this run. Source equality, clean build, common
  static audit and actual KVM acceptance pass at the exact recorded pins.
  The October 31 four-symbol failure and older source/storage failures remain
  historical with their original receipts.
- Serve/mega: immutable static and parallel DPS extensions fail the broader
  53-case corpus (51/53 each); final-FP32-head candidate also fails (50/53).
  Their narrow six-case positives do not qualify broader service throughput.
  Explicit FP32 Alpin stock candidate passes all 53 cases (2640 tokens); native execution
  and an eligible timing rate remain absent. Original BF16 is not qualified.
- Kernels/L1: copied small-copy production operator passes separately, while
  production attention fails Xid 13/timeout despite a passing stock control.
  No composed copied-kernel native Qwen service is qualified.
- Kexec: six-guest external TCP handoff qualifies 2688 logical/1536 new tokens,
  ACK/dedup and stale-generation rejection. Both same-core Linux and ModelOS
  succeed. Observed client-pause medians 0.475/1.355 s are diagnostic bounded C2
  evidence. No production networking/durability, request cancel/resource
  retirement, repeated switch or RM control-plane adoption is established.
  Boot/retry differences and higher ModelOS command interval block a C1 claim.
- L2: guarded BIF replacement removes one query, retaining 82.07% of named RM
  text. BAR2 root observation retains dynamic root/queue/IOMMU dependencies.
  Standalone RM-free bootstrap/replay is still unqualified; gpu-l2 pending.
- Repo/Claude: only Claude edits protected design/operator files. Keep the
  current CPU PASS distinct from historical failures and the bounded GPU-owner
  results. C1 unproved, full C2 unqualified, C3 deferred; performance not_run.

[Source-bound GPU-owner records](2026-11-02-gpu-status.json) are read-only
publications, not test-lane GPU wrapper runs. Shared dated aliases may be
replaced by standalone callers; exact per-run manifests remain authoritative.
