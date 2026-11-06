# Environment bootstrap

The current entry point is `./modelos bootstrap`; see
[environment.md](../docs/environment.md) for exact inputs, commands and the
remaining full-image blockers. `--unit` prepares a pinned public Ubuntu 24.04
unit environment. `--gpu` extracts explicitly supplied licensed inputs and
checks the GPU reservation after hash verification. The full-image path can
restore verified retained inputs, but is not clean-machine CPU qualification.

## Historical bootstrap

The old isolated-rootfs bootstrap built a different ModelOS service and is
retired. Its sources and former instructions are preserved in
`experiments/testing/system/bootstrap`; the pins and lock here remain frozen
dependency records. They do not provide a second product CLI.

Use `./modelos build` and `./modelos test`; see `docs/getting-started.md` for
the current prepared inputs and `docs/test-plan.md` for validation. Portable
asset packaging remains incomplete; the historical bootstrap is not evidence
that the merged image builds on a clean host from no licensed/model inputs.
