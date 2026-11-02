# CPU test run 2026-11-01-034256Z-2845124

Overall **FAIL**, clean committed snapshot `cd07278dd05cd5da454cc319bed1eeeac880d85b`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
Unit **PASS** (100.4s); kernel **PASS**
(274.4s); integration **FAIL**
(40.5s).

The official 20-patch deletion export applies to pristine v6.18.57. All ordered
patch hashes and source tree `04f4b18a9175a1e9537601cdadbbb0784f47dc1a` match the trim
record at producer `0fdc1ad915600d46ac95ccf32e3032fd7a702f59`. Both C/Rust builds, static audits,
644096-byte image budgets and four-vCPU/1-GiB KVM checks pass. Image hash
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

[Exact hashes and no-guest evidence](2026-11-01-034256Z-2845124/source-provenance.json),
[source diff](2026-11-01-034256Z-2845124/evidence/serve_core.c-source-mismatch.diff),
[raw serving build output](2026-11-01-034256Z-2845124/evidence/integration-build.log),
[all suite receipts](2026-11-01-034256Z-2845124/run.json).

The prior `030716Z`/`9b1675cd` source mismatch and older `022031Z`/`805e7ba2`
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
- Kexec: live queue continuation is positive partial C2, with substantial RAM
  quarantine; reusable epoch/cancel/reclaim/control-plane and gateway/optimized
  backend qualification remain open.

Exact owner source hashes and scopes: [GPU status](2026-11-01-gpu-status.json).
No GPU wrapper or matched performance matrix was executed in this lane.
