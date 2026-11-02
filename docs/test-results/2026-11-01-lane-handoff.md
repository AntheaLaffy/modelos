# CPU test run 2026-11-01-045632Z-2998474

Overall **FAIL**, clean committed snapshot `403a63e38fb2fdadb4e89d3a9781b5b6ce2d245e`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
Unit **PASS** (113.8s); kernel **PASS**
(291.4s); integration **FAIL**
(23.1s).

The official 20-patch deletion export applies to pristine v6.18.57. All ordered
patch hashes and source tree `04f4b18a9175a1e9537601cdadbbb0784f47dc1a` match the trim
record at producer `0fdc1ad915600d46ac95ccf32e3032fd7a702f59`. Both C/Rust builds, static audits,
644096-byte actual images within the 708608-byte budget and four-vCPU/1-GiB KVM checks pass. Image hash
comparisons with the trim record remain provenance only.

Serving pin advanced to `a2eec0eca9ca30319bf8529fca26d5925873c7e3`. The product's
unchanged `serve/build.sh` still rejects its repository/fork source binding:

```text
/workspaces/repository/serve/serve_core.c /workspaces/src/linux-serve/init/modelos_serve/serve_core.c differ: char 775, line 31
```

Source checkout completed successfully. No serving ELF or guest was created;
serving static, 5x64 greedy equality, four concurrent + one cancel and the
100-request reclamation checks were **not reached**. This is a source/pin
publication failure for **serve/trim**, not a new runtime or four-symbol static
verdict. Preserve the equality gate; publish matching intended CPU sources
and pin, then rerun the clean suite. No product code was changed.

[Exact hashes and no-guest evidence](2026-11-01-045632Z-2998474/source-provenance.json),
[source diff](2026-11-01-045632Z-2998474/evidence/serve_core.c-source-mismatch.diff),
[raw serving build output](2026-11-01-045632Z-2998474/evidence/integration-build.log),
[all suite receipts](2026-11-01-045632Z-2998474/run.json).

The prior `043050Z`, `041320Z` and `034256Z`/`a2eec0ec`, and `030716Z`/`9b1675cd` source mismatches and older `022031Z`/`805e7ba2`
full PASS remain separate retained runs. Neither substitutes for this result.
No GPU was accessed. GPU wrappers remain owner-run only; performance protocol
is **not_run**. C1 unproved; C2 partial owner evidence/full lifecycle
unqualified; C3 deferred.

GPU owner handoffs (read-only publications, no test-lane GPU execution):

- Mega/trim: A19 needs the accepted DPS receiver bound to an exact tested
  public-fork revision/tree; preserve the positive base-plus-patch acceptance.
- GPU L1: selected a2eec0ec TCP candidate's private parent-plus-patch acceptance
  is bounded SIMT/tensor-prefill evidence, not DPS TCP or full C1 qualification.
  A18 still needs a page-selection-sensitive independent wrong-mapping control.
- L2: retain successful partial RM pruning and explicit watchdog/VA cleanup;
  standalone RM-free initialization remains pending. Do not call it a passed
  `gpu-l2` suite.
- Kexec: the newer selected DPS/TMA instance path checks 10752 post-handoff
  tokens across six guests, issuing new whole requests on retained code/VRAM.
  This qualifies a bounded instance data plane. Keep interrupted-request
  continuation, streaming TTFT, gateway recovery and reusable epoch/cancel/
  reclaim/control-plane acceptance separate. Large RAM quarantine persists.
- Test: A12 prose errors are corrected: actual image 644096 bytes versus
  budget708608, and the current canonical record has20 patches. Raw receipts,
  thresholds and historical verdicts are unchanged.


Exact owner source hashes and scopes: [GPU status](2026-11-01-gpu-status.json).
No GPU wrapper or matched performance matrix was executed in this lane.

Publication follow-up: the production-kernel owner has published source/license
provenance under docs/kernels/. Capture/native acceptance remains pending.
These standalone GPU tools do not alter the tested CPU inputs and were not
executed here. See the per-run source-provenance.json freshness record.

Latest L2/audit owner follow-up: GA10x-only firmware and regenerated inputs
pass the owner fixed-cubin/cleanup gates, with a 78541824-byte image and 10.82%
named RM reduction; 89.18% of named RM text and bootstrap/backing/context/
transport remain. Standalone RM-free acceptance is pending. Mega owns A20: exact
measured optimization runner/generator/helper source bindings must be published
without replacing historical hashes. Kexec owns missing preload LOAD_END in
four of six logs: durations stay unknown; valid recovery intervals are unchanged.
Exact source hashes and scope are in the GPU status JSON. No GPU ran here.

Production-kernels owner / numerical-contract decision by Claude: the new
original-flags BF16 SGLang baseline fails the strict short FP32 gate (2/5
complete streams; all 320 IDs checked; matching-prefix sum 198/320). Cases 0/1/3
first differ at positions 9/46/18. The 512/512 long-case match does not close
this gate. Preserve the arrays and reference; qualify any new precision/math
with fresh provenance and its own baseline before unchanged-cubin serving
acceptance. This ordinary-Linux result does not identify a native-loader
defect. Sources/hashes and timing boundaries are in the GPU status JSON.
