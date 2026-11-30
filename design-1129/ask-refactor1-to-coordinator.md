# Update the shared snapshot fixtures with the C5 module move

`ws/refactor1/c5-prefix-module.patch` moves the single prefix entry to
`memory::state::prefix`. Change the corresponding imports in
`os/disk/movement_tests.rs` and `tests/support/snapshot_disk.rs` in the
same feature. C4 and C6 have their own caller changes.
