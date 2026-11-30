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

02:12 UTC（C5）：同一 feature 删除裸径向 lease，`os/memory/tier/migration.rs` 的 `reader`、`begin_for_read`、`take_reader` 直接用 `PrefixLease`。源、目标及真实排空处理沿原路径。

02:14 UTC（C5）：`os/memory/tier/migration.rs` 直接从当前 Entry 和目标 Backing 建立 MoveOp，删除单项数组、裸批次入口和内部 active 读取。物理 ObjectMove 仍由原调用收集。
