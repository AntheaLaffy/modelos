# Role archive boundary

`runtime.rs` re-exports the sole `modelos-core` crate. `Cargo.toml` describes its
freestanding static archive; mechanisms, allocator state, entry and model
composition remain in `os/` and `models/`. `idle.patch` belongs to the Linux
entry/idle boundary, not another runtime implementation.

The public build interface is `./modelos build --runtime-only`, preceded by
`--dry-run`, with all output under /workspaces/core/mtp-build. The build receipt
records the actual source and retained diff. It proves archive construction;
it does not prove a Linux link, boot, physical devices or serving.

The bounded UMONITOR/UMWAIT implementation and its tests live in `os/platform`.
GPU/native model tests live in `tests/` and compile the sole OS crate. Deleted C
fixtures and the former role build script are not compatibility paths.
