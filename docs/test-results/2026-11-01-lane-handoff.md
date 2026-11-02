# CPU test run 2026-11-01-030716Z-2750891

Overall **FAIL** at project `6fc6ce12a9c788c8b613bca891d8ab203879e6e7`.
Unit **PASS** (105.3s); twenty-patch kernel **PASS**
(247.9s); integration **FAIL** (766.8s).

The official 20-patch export applies to pristine v6.18.57; actual tree
`04f4b18a9175a1e9537601cdadbbb0784f47dc1a` and all ordered hashes match the dispatch record.
Both C/Rust builds, static audits, size budgets and KVM checks pass.

The unchanged `serve/build.sh` fails its source consistency cmp: project
`serve/serve_core.c` differs from pinned Linux `init/modelos_serve/serve_core.c`
at serving pin `9b1675cd48a9c64360caf24a5b00c76492ea1f51` (char 775, line 31).
Source cloning/fetch completed; this is not a network failure. No serving
ELF/VM exists, so serving static/runtime, 5x64, concurrency/cancel and leak
checks were **not reached**. The old four-symbol failure is not a new verdict
for this unbuilt image. Owner **serve/trim** must publish matching host files
and fork pin; test lane does not change or bypass the product gate.

[Exact source hashes/lifecycle](2026-11-01-030716Z-2750891/source-provenance.json),
[source diff](2026-11-01-030716Z-2750891/evidence/serve-core-source-mismatch.diff),
[raw build command output](2026-11-01-030716Z-2750891/evidence/integration-build.log).

No GPU was accessed. Performance protocol remains not_run; C1 unproved,
C2 bounded owner data-plane evidence/full lifecycle incomplete, C3 deferred.
Earlier complete passes and ENOSPC failures retain their original verdicts.

GPU owners: DPS same-cubin B1 native qualification now passes within its exact
24-request/1792-token contract; full TCP/B16/training/SLO matrix stays unrun.
Resident queue continuation is partial C2 (24 tokens, 3.715 s median pause),
with large RAM quarantine and no imported safe cancel/reclaim/control plane.
L2 checked VAS ownership/no-range passes retain RM; earlier failed removals
remain historical. Latest source/metric boundaries are in GPU status JSON.
