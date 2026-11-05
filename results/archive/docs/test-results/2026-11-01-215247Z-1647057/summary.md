# Recovered infrastructure failure — 2026-11-01-215247Z-1647057

Overall **FAIL**. Unit and canonical C/Rust kernel checks passed. The shared
PVC filled during serving build/result writing, before guest acceptance. The
outer evidence collector also received ENOSPC and omitted its receipt. After
reclaiming only completed test-owned duplicate model inputs, this lane copied
the retained original evidence and recovered this explicitly labeled receipt.
The empty raw integration result is retained as integration.json.partial.
No product regression, integration pass or GPU execution is inferred.

Owner: test/infrastructure. Retry the full entrypoint after fixing collection
and restoring space; retain this run and its literal failure.
