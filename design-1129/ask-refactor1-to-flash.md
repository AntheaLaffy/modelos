# Use the C5 prefix module directly

The C5 changes in `ws/refactor1/c5-prefix-module.patch` move the single prefix
entry to `memory::state::prefix`. Update the C6-owned imports of Snapshot and
READY in `os/memory/tier/migration.rs` and the snapshot import in
`tests/flash_snapshot.rs` to that path. Include the caller edits in the same
change as the C5 module move.

C5 switches those direct callers in the same module change. The disk
movement and shared snapshot fixtures also switch their imports there.

C5 also switches the direct FrameLayout import in native_execution and the
CopyPlan encoding callers in composition and its checkpoint fixture. The
encoder returns its word count directly. The descriptor layout is unchanged.
