# Named-RAM GPU handover acceptance, 2026-11-01

Owner report: [kexec.md](../../../../../../docs/gpu-serve/kexec.md).
`artifacts.json` pins the source, target/producer images, configs, firmware,
compiled metadata and real model/cubin inputs. Each `*-result.json` records
its immutable raw-run directory, complete QEMU command, host PCI state,
checked token and host-monotonic timing. Excerpts contain bounded console
observations; full raw logs and binaries remain in `/workspaces/kexec/`.

Cold and K1 use the same target binary and named-RAM/direct-map source path,
with different physical placement/alignment. Cold begins at QEMU spawn;
K1 begins immediately before kexec and excludes preparation. These one-off
functional numbers do not establish a performance advantage. The CPU reference
first token is checked independently of the target's printed expected value.

K2 is a completed precise-negative experiment, not a token pass. See
`summary.json` and `k2-excerpt.log`. The raw `rm_ready_seconds` field denotes
a driver-registration message which also appears after failed GPU probe;
it is not a successful GPU readiness measurement.
