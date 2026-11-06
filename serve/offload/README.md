# Offload on the Step engine

`mailbox.rs` is the core CPU Device port over the booted role cores.
`native.rs` binds it to `role_cpu_post`/`role_cpu_done`; it retains descriptors
through their acquire/release fence, drains failed kernels, and quarantines
uncertain mailbox ownership. Workers keep the FPU enabled from boot.
`mailbox.h` exposes the production row callback binding. The serialized owner
passes a shared role boundary and changes worker count between drained phases.

The canonical `./modelos build` includes the retained layer-47 IQ expert
component in the same disk and image. `prepare.py` rebuilds the unchanged
production dispatch/math objects and validates the retained oracle's CRC and
hashes. CPU acceptance checks 102400 output bytes through actual AP mailboxes,
plus a 16-row port check at one and two workers. The independent source inputs
live under `/workspaces/build/core-step/role-expert`; no weights enter Git.
`expert-probe.c` reports each row phase's selected worker count and wall time;
these different-sized phases are functional diagnostics, not a speedup pair.

This qualifies a CPU component only. Full-model GPU/CPU/disk Steps, the exact
128/128 C1 pair, hot-expert GPU mapping, and second-model activation still need
their own gates on this image. The existing archived native offload remains
the control until that pair passes.
