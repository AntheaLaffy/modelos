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

The native input producer is built from the pinned ModelOS/Linux/NVIDIA source
lines with `./modelos bootstrap --capture-producer OUT --firmware-dir FW
--ptxas PTXAS`. It then enters the same job queue for two idle-context captures.
Context ABI 2 requires an actual owned VRAM/VA extent, compute and CAB5 objects,
and the recorded CPU mapping of the returned doorbell. Its paired plan is an
input artifact: capture success is neither replay nor native inference success.
It replaces the sole `/workspaces/core/mtp-build` under the normal exclusive
build lock and reads source directly from this checkout. No second source tree,
kernel build or retained kernel/ELF copy is produced. Submission freezes the
canonical kernel under a shared lock and checks its producer generation; a
serving rebuild that intervenes is reported instead of capturing another
kernel. The queued job retains its raw snapshot and capture evidence.

The service build interface remains `./modelos build --out DIR`; the kernel is
`DIR/arch/x86/boot/bzImage` and its paths/hashes are in `DIR/build-done.json`.

## Native channel topology

`replay.h` provisions two compute TSGs and two dedicated copy TSGs (COPY4 and
COPY5), with independent queues, error pages and returned tokens. The copy
runlists must differ from compute and each other. The existing record42 ABI
carries all four contexts; no model kernels run during provisioning.
`python3 -m unittest bootstrap.test_copy_channels` executes the actual producer
and copy-pool selection against CPU doubles. Actual allocation/copy success and
serving reference equivalence still require their functional GPU receipts.

The compute pair uses the original RM channel-interleaved runlist policy:
channel0 has LOW interleave and channel1 HIGH, and both request CTA compute
preemption before handoff. The producer propagates a rejected policy/preemption control.
GB202 accepts these SET controls but returns NV_ERR_NOT_SUPPORTED for the
optional GET_INTERLEAVE_LEVEL query, so no readback result is claimed. This is not evidence that an
in-flight compute kernel has actually been preempted; the hardware functional
probe must establish independent progress before serving acceptance.
