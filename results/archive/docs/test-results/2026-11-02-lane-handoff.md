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

[Exact source/hashes/counters](2026-11-02-092049Z-3668193/source-provenance.json),
[static receipt](2026-11-02-092049Z-3668193/evidence/integration-static.json),
[full token/runtime results](2026-11-02-092049Z-3668193/evidence/integration-results.json),
[build output](2026-11-02-092049Z-3668193/evidence/integration-build.log), [suite receipts](2026-11-02-092049Z-3668193/run.json).
The prior 052518Z source mismatch and older static/storage failures keep their
literal verdicts; commit 9483b04's synchronization is now tested in this run.
The preceding 090904Z attempt passed unit/kernel but failed serving compilation/result writing with shared-PVC ENOSPC. Its failed receipts remain unchanged. This fresh all-run verifies the harness source-peak fix: the checked temporary kernel source was reclaimed before integration while eight final-artifact hashes remained unchanged.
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
- Repo/coordinator: only the coordinator edits protected design/operator files. Keep the
  current CPU PASS distinct from historical failures and the bounded GPU-owner
  results. C1 unproved, full C2 unqualified, C3 deferred; performance not_run.

[Source-bound GPU-owner records](2026-11-02-gpu-status.json) are read-only
publications, not test-lane GPU wrapper runs. Shared dated aliases may be
replaced by standalone callers; exact per-run manifests remain authoritative.

Latest read-only audit/L2 publication handoff:
- Kernels owns A22: bind the actual complete compiled private tree, initialize
  prerequisites and fix the clean native fixture recipe. Keep binary hashes and
  small-copy PASS separate; no causal attention diagnosis or A02 reopening.
- coordinator/repo: cde4638 corrects A10's phase-control attribution and below-SGLang wording. The earlier audit remains historical. The corrected no-TCP, B1, engine result still does not meet the strongest-baseline target; precision/token gates and transport boundaries must remain explicit. Protected files were not edited by this lane.
- L2's latest bar2-typed profile retains2724362B named RM text (82.07%) and
  177/193 RPCs; live dynamic roots/queues/bootstrap remain. Restore/repoint
  hash-bound joint2 input before claiming a fresh FIFO regeneration.
- GPU/serve/test owns the logical paged-KV wrong-map/bypass negative; no new
  GPU wrapper pass is inferred. Missing preload durations remain unknown.
These later reports are read-only owner/audit evidence. The frozen audit's
A02 closure and this newer26-cut full CPU execution have distinct source scope.

aux read-only spot-check (owner publication at 8696ff2): 11 of 13 arithmetic/source checks pass. The two failures identify absent token/step counters in `docs/gpu-serve/l1-qwen-result.json`; separate graph receipts carry 320/441. L1/repo owns the receipt/claim linkage. Missing fields do not prove incorrect GPU tokens or reopen this default CPU acceptance. No GPU was run here. [Exact source and output](../../../../docs/aux/spot-check.md).

Resume verification, 2026-11-02: the retry finished normally during the control-channel outage. Actual token arrays, all 26 ordered patches/tree, eight source-reclamation artifact hashes and all twelve retained final images/configs/maps/ELFs were rechecked after reconnect. No rerun was launched. [Post-run readback](2026-11-02-092049Z-3668193/post-run-source-check.json).

[Artifact continuity](2026-11-02-artifact-continuity.json): original raw paths removed by the coordinator on 2026-11-02 retain committed summary/hash evidence. No GPU raw file was regenerated here. [Storage review](2026-11-02-storage-review.json): 49 trees / 52544679936 allocated bytes reviewed; 48 have repository citations, and a small probe has unknown origin. Removed after resume: none. Cited originals remain.

Performance target: at least 1.3x the strongest eligible same-hardware baseline, with engine, TCP boundary, batch, precision and token gate. The 1.3x-over-511.2 brief threshold was coordinator-derived; 740.88 tok/s has not met acceptance.
