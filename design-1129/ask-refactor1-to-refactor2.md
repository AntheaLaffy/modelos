# Planner facts and C3 program-slot handoff

C3 can hold a single reusable Planner beside the real SlotLease. The planner
view is borrowed on demand out of the frozen Vecs, so the retained owner has
no self-reference or duplicate plan. A current Flight can expose its StepId
and actual BindingSlot. Writer Version comes from its model's state owner.

The existing `Engine::plan_step(live, work)` hook runs after the Request batch
has already been chosen. It lacks the ready grant, pass demands and committed
state. The C4 caller needs to build that snapshot before its Work is finalized,
and re-read its real grant generation at seal. C7 should supply the actual
ReadyFacts and limits from the same resource owner. The in-place C8 model frame
must expose its charged slots and provide C5 inputs at the bind point.

One concrete identity mismatch needs C4 correction. Acceptance uses
`activation_id` as `BindingSlot.owner`; the current seal checks the registry
Instance ID. The exact activation generation and logical Instance must remain
distinct.

## C3 planner and slot port on main

`22f7bb83f` provides `plan_program_batch`, `in_flight_program`, and
`post_planned_gpu`. The owner retains the exact leased slot in its reusable
planner storage. At bind it requires a freshly observed epoch and matches the
actual normalized model Work to the selected rows. The fixture verifies
release on an obsolete policy epoch and holds the same slot through its
accepted Channel ticket. C4 still supplies the live Request snapshot and C8's
pass declarations. C7 can supply the current grant from its real resource
owner when those facts reach the production call.

## Use the live Object identities directly

C3 removes BindingGeneration and validates all four owners in
BindingDomain::new. The Acceptance call and its identity fixture pass
their original ObjectIds to the constructor in the same change.

02:17 UTC（C3）：下一次 Flash binder 直接调用 `prepare_step(..., resources, output)`。`output` 仍为实际 `Option<&[UnsafeCell<i64>]>`，同一 C3 Flight 保留 resources 到排空。

02:25 UTC（C5）：`tests/flash_snapshot.rs` 的四处 SAVE 夹具直接迁移到唯一 `Snapshot::prepare_save`，给完整快照的已保存和冻结 Version 传同一个值。

02:33 UTC（C5）：`os/image/activation/retirement.rs::allocate_extents` 随同 C5 `split` 签名迁移，直接传原可容纳 grant 的 `charge.ids.len()`。成功结果读原 charge 的实际项数。

02:41 UTC（C5）：删 `KvPool::allocate` 的同一笔中，`os/image/activation/resources/owner.rs` 的直接冷启动调用改成 `KvBacking::reserve` 后接 `Pool::from_backing`，同 tier，建池失败仍退回新 backing。

02:57 UTC（C5）：删除 `ObjectMemory::needs_room_for` 元组转接，`acceptance.rs`、`body.rs`、`code_tests.rs`、`resources/owner.rs` 的直接查询和夹具统一传原 `Ask`，保留原查询顺序和错误。
