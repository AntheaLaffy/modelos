# CPU test run 2026-11-02-092049Z-3668193

Overall **PASS**, clean committed snapshot `833e181c089bf1f837d8bfabb84f13ff81f462a4`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
unit PASS 116.0s; kernel PASS 289.5s; integration PASS 271.3s.

The official 26-patch deletion export applies to pristine v6.18.57. All ordered
patch hashes and tree `479c6e1a1294fcbd1d15973f4711e3e384d11bf9` match the trim record
`docs/kernel-trim/notifications/series-application.json`, producer `93cac5643adfe623614d82bc511ed888fc7013ff`. C/Rust build/static/KVM checks pass;
actual sizes are modelos-trim-cpu: 640000 B, modelos-trim-cpu-rust: 640000 B, within the 708608-byte budget. ELF hashes are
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

[Exact source/hashes/counters](source-provenance.json),
[static receipt](evidence/integration-static.json),
[full token/runtime results](evidence/integration-results.json),
[build output](evidence/integration-build.log), [suite receipts](run.json).
The prior 052518Z source mismatch and older static/storage failures keep their
literal verdicts; commit 9483b04's synchronization is now tested in this run.
The preceding 090904Z attempt passed unit/kernel but failed serving compilation/result writing with shared-PVC ENOSPC. Its failed receipts remain unchanged. This fresh all-run verifies the harness source-peak fix: the checked temporary kernel source was reclaimed before integration while eight final-artifact hashes remained unchanged.
No GPU was accessed; performance remains not_run. C1 unproved, C2 partial
owner evidence/full lifecycle unqualified, C3 deferred.

Resume verification, 2026-11-02: the retry finished normally during the control-channel outage. Actual token arrays, all 26 ordered patches/tree, eight source-reclamation artifact hashes and all twelve retained final images/configs/maps/ELFs were rechecked after reconnect. No rerun was launched. [Post-run readback](post-run-source-check.json).

[Artifact continuity](../2026-11-02-artifact-continuity.json): original raw paths removed by the coordinator on 2026-11-02 retain committed summary/hash evidence. No GPU raw file was regenerated here. [Storage review](../2026-11-02-storage-review.json): 49 trees / 52544679936 allocated bytes reviewed; 48 have repository citations, and a small probe has unknown origin. Removed after resume: none. Cited originals remain.

Performance target: at least 1.3x the strongest eligible same-hardware baseline, with engine, TCP boundary, batch, precision and token gate. The 1.3x-over-511.2 brief threshold was coordinator-derived; 740.88 tok/s has not met acceptance.
