# Kernel build boundary

`role/runtime.rs` is a no_std static archive boundary re-exporting the sole
`modelos-core` crate from `os/`. It contains no second object table, model
adapter or owner loop. Rust entry definitions and boot glue live in
`os/platform` and `os/boot`; the canonical role Kbuild is `os/boot/Kbuild`.

`./modelos build --runtime-only --dry-run` describes the archive build.
`./modelos build --runtime-only` replaces its output in the sole build directory,
`/workspaces/core/mtp-build`. `./modelos build` additionally attempts the Linux
link and boot image. An archive receipt does not qualify a linked kernel, boot,
physical device handoff or serving. These runtime integrations remain unfinished.
No arbitrary output directory or second kernel/image/base is supported.

`modelos.config` and `configs/` contain kernel configuration. `conformance.py`
inspects the configured syscall/entry contract. `capture/` contains offline
producer patches; the consolidated capture root is `kernels/capture/`. Raw
recordings and historical measurements remain outside build outputs and are
never removed as part of cleanup.
