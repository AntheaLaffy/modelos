# CPU test run 2026-11-01-034256Z-2845124

Overall **FAIL**, clean committed snapshot `cd07278dd05cd5da454cc319bed1eeeac880d85b`.
Command: `JOBS=4 tests/run.sh all`, `yunwei356/modelos-dev` on lab.
Unit **PASS** (100.4s); kernel **PASS**
(274.4s); integration **FAIL**
(40.5s).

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

[Exact hashes and no-guest evidence](source-provenance.json),
[source diff](evidence/serve_core.c-source-mismatch.diff),
[raw serving build output](evidence/integration-build.log),
[all suite receipts](run.json).

The prior `030716Z`/`9b1675cd` source mismatch and older `022031Z`/`805e7ba2`
full PASS remain separate retained runs. Neither substitutes for this result.
No GPU was accessed. GPU wrappers remain owner-run only; performance protocol
is **not_run**. C1 unproved; C2 partial owner evidence/full lifecycle
unqualified; C3 deferred.

Prose correction (A12): 644096 is the measured image size; 708608 is the
acceptance budget. Raw receipts and the passing kernel verdict are unchanged.
