# CPU test run 2026-11-01-053758Z-3115222

Overall **PASS**, clean committed snapshot `c2a01f56b22e5bb96a6da5b32eed688e48580590`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
unit PASS 115.7s; kernel PASS 292.6s; integration PASS 309.0s.

The official 20-patch deletion export applies to pristine v6.18.57. All ordered
patch hashes and tree `04f4b18a9175a1e9537601cdadbbb0784f47dc1a` match the trim record
`docs/kernel-trim/dispatch/series-application.json`, producer `0fdc1ad915600d46ac95ccf32e3032fd7a702f59`. C/Rust build/static/KVM checks pass;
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

[Exact source/hashes/counters](source-provenance.json),
[static receipt](evidence/integration-static.json),
[full token/runtime results](evidence/integration-results.json),
[build output](evidence/integration-build.log), [suite receipts](run.json).
The prior 052518Z source mismatch and older static/storage failures keep their
literal verdicts; commit 9483b04's synchronization is now tested in this run.
No GPU was accessed; performance remains not_run. C1 unproved, C2 partial
owner evidence/full lifecycle unqualified, C3 deferred.

No CPU suite failure in this run. GPU owner handoffs remain separate.
