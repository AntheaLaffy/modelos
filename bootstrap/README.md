# Historical bootstrap

The old isolated-rootfs bootstrap built a different ModelOS service and is
retired. Its sources and former instructions are preserved in
`experiments/testing/system/bootstrap`; the pins and lock here remain frozen
dependency records. They do not provide a second product CLI.

Use `./modelos build` and `./modelos test`; see `docs/getting-started.md` for
the current prepared inputs and `docs/test-plan.md` for validation. Portable
asset packaging remains incomplete; the historical bootstrap is not evidence
that the merged image builds on a clean host from no licensed/model inputs.
