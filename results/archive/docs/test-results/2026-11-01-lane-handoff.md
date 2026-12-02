# CPU test run 2026-11-01-072903Z-3482952

Overall **PASS**, clean committed snapshot `3179efb92dcddc9d4a615c75d0c9262da5c61b5e`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
unit PASS 106.1s; kernel PASS 263.6s; integration PASS 211.3s.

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

[Exact source/hashes/counters](2026-11-01-072903Z-3482952/source-provenance.json),
[static receipt](2026-11-01-072903Z-3482952/evidence/integration-static.json),
[full token/runtime results](2026-11-01-072903Z-3482952/evidence/integration-results.json),
[build output](2026-11-01-072903Z-3482952/evidence/integration-build.log), [suite receipts](2026-11-01-072903Z-3482952/run.json).
The prior 052518Z source mismatch and older static/storage failures keep their
literal verdicts; commit 9483b04's synchronization is now tested in this run.
No GPU was accessed; performance remains not_run. C1 unproved, C2 partial
owner evidence/full lifecycle unqualified, C3 deferred.

Owner handoffs (repository publication; owner consumption is not asserted):

- Serve/trim: no CPU failure in this run. The original four-symbol static
  failure is historical; the actual serving image passes source/static/runtime.
- Kernels/L1: production attention fixture still fails Xid 13/timeout despite
  a passing identical-text stock control. The copied small-copy operator passes
  separately; no composed copied-kernel Qwen service is qualified.
- Mega/L1: optimized native DPS has a bounded six-case/1792-token compatible-
  binary qualification. Its observed +0.755% B1 component difference does not
  establish C1. Both unchanged optimized extensions now fail the broader 53-case service corpus (51/53 each); the FP32-head candidate also fails (50/53). Resolve those gates before promoting their serving rates. Narrow six-case positives remain valid.
- Kexec: new split8/split32 interrupted-request continuation is positive bounded
  data-plane evidence. Validate network delivery/acknowledgments, reusable
  request cancel/release, RM control-plane ownership and subsequent handoffs
  before claiming full C2. Historical whole-request-only evidence stays separate.
- L2: latest named RM text removal is 17.93%, with 82.07% remaining. Actual standalone
  RM-free replay is still unqualified and gpu-l2 stays pending.
- Repo/coordinator: source-bound current CPU PASS is recorded alongside earlier failure summaries;
  only the coordinator edits protected design/operator files. C1 unproved, C2 partial,
  C3 deferred. No GPU suite or performance benchmark ran in this test lane.

[Exact owner reports/hashes](2026-11-01-gpu-status.json) distinguish published
GPU-owner results from test-lane execution. Per-run receipts are authoritative;
shared dated aliases may be replaced by other standalone invocations.

Latest published-owner follow-up (read-only, no test-lane GPU execution):
Kexec now qualifies bounded external token-ID reconnect/ACK/dedup across one
planned switch: 2688 logical tokens, 1536 newly generated receiver tokens,
0.475s ModelOS versus1.355s Linux median client pause. Both same-core OSes
succeed. Previous network-transport pending statements are historical for
this bounded path; cancellation/resource retirement, repeated switch, durable
multi-client delivery and RM control-plane ownership remain open. Diagnostic
boot/retry and higher ModelOS GPU-command wall time block a C1 speedup claim.
Serve/mega's explicit FP32 Alpin stock path passes53/53; retain its positive
separately from the failing DPS variants and original BF16. Native port and
eligible timing remain pending. L2 BAR2 observation does not remove dynamic
root/IOMMU ownership dependencies. Exact hashes are in the latest GPU status.
