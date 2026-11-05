# CPU test run 2026-11-02-084100Z-3580535

Overall **PASS**, clean committed snapshot `6d07b358763aa8e699fad8c2386b684bd028183d`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
unit PASS 148.8s; kernel PASS 273.2s; integration PASS 205.4s.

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
No GPU was accessed; performance remains not_run. C1 unproved, C2 partial
owner evidence/full lifecycle unqualified, C3 deferred.

[Retention receipt](input-retention.json): completed private source/model/repository inputs reclaimed; final built images, ELFs, configs/maps and all raw result evidence retained.
