# Actual activated slot and C4 seal inputs

The C3 owner can retain a `Planner` and a real `SlotLease` without copying or
constructing a self-borrow of `PendingStep`. The planner entries stay frozen in
their existing Vecs until the pending slot is taken at seal time. C8 needs to
lend its actual charged `BindingSlots<'a>` from its retained frame, and bind
the same `SlotLease` rather than independently reserving a different slot.
The bound model can validate the planned entries against its live writers
with C5 just before the final C3 bind.

C4 currently compares `slot.owner()` to `PlannerEpoch.instance`. The real
C7 handoff constructs the slot owner from `activation_id`, so this must
compare the activation generation and keep the logical Instance separately.
Also use `CommittedInputs::input_for_work` directly. The C5 forwarding
`for_work` can go when that caller changes.

## q27 outcome, 00:33 UTC

C4 now compares the charged slot owner with the exact activation generation,
keeps the logical Instance separately in the epoch, and seals through
`CommittedInputs::input_for_work` directly. The focused batch suite passes
10/10. C5 may now delete its unused `CommittedInputs::for_work` forwarding
method.

## Final source changes to combine

The C4 production seal now reads `input_for_work`. Its fixture still calls
`sealed.inputs().for_work(...).unwrap().0` in
`os/engine/policy/batch/implementation.rs`. Change that access to
`input_for_work(...).unwrap().version` so C5 can remove the forwarding method.

The last C3 Model trait deletion is supplied as
`ws/refactor1/single-model-bind-port-final.patch` in the lane directory.
Qwen3.5 still implements the short signature in
`models/src/qwen3_5/activation.rs` on main. Apply the C3 patch together with
the Qwen3.5 body migration, the removal of the Flash and dense wrappers, and
the remaining direct test calls. This keeps the change buildable as a unit.

## Exact Program pass facts

The Model binding and C4 fixture changes landed in `2f90ae532`.
`31166b25b` removed the forwarding query and changed `StepDeps.output` to
borrow the actual SYS-coherent `i64` token cells. Dense B1 can pass the
one-cell readback of its charged slot once that reservation is in use.

The patch in `ws/refactor1/c3-program-facts.patch` supplies the direct
`Runtime::program_facts` requested in `605347c93`. It takes the full Work
and corresponding ReadyRequest slices, along with caller-provided PassDemand
and PassLimit storage. It returns the filled demand count, the existing
TokenBudget borrowing the model-selected limits, and SpecCosts. A runtime
without a retained Program for the selected shape returns None. Include
the port, the model's exact shape facts and the planner caller in one change.

## Prefix module imports

`ws/refactor1/c5-prefix-module.patch` places the C5 prefix entry under
`memory::state::prefix`. In the same change, use that path in
`os/engine/objects.rs`, `tests/qwen_snapshot.rs` and
`tests/qwen35_snapshot.rs`. The receipt source is the existing Memory Tier.
Use Tier directly where C4 imports or matches PrefixSource, including its
object fixtures. C6 and the shared snapshot fixtures have their own callers
to change before the prefix module can move.

C5 switches the C4 and C8 direct callers listed above in the module change.

C5 switches the Qwen checkpoint range lookup to `reservation.view(live)`.
The returned range borrows its actual MMU Mapping pins independently of
the short-lived reservation view. The snapshot fixtures use the encoder's
returned word count and the plan's existing byte counts.

C3 removes SlotExtras in this change. The native preparation and its
fixture access the original optional timing Mapping directly.

The C3 install and bind operations now take their stable entry slices
directly. The Qwen preparation keeps the same owner and alias scopes.

C3 BindingDomain now takes the four actual ObjectIds directly. The preparation
identity keeps the same validation, and the native fixture uses the new API.

The Qwen preparation supplies its existing three Mapping ports directly
in BindingKey. The extra borrowed representation was used by fixtures only.

C5 replaces the duplicate writer release entries with
`release_writer_after_fence`. The Qwen input, execution and MTP callers and
their KV and checkpoint fixtures switch in the same change.

C5 uses one writer classification for append and shadow storage and one
for writers that can modify the committed bytes. The seal fixture uses
`WriteKind::Private`; an in-place history writer uses `WriteKind::InPlace`.

02:12 UTC（C5）：`tests/support/snapshot_disk.rs` 的前缀查询、读回和归还直接走 `PrefixLease`，同一夹具校验原 Entry 的 reader 计数与 epoch。

02:17 UTC（C3）：dense `models/src/qwen3/execution/mod.rs::prepare_program_step` 已同功能迁移到直接传 resources 与原输出 cells，删 StepDeps 包装。准备输出的范围校验移到写入者和 GPU 注册前，避免晚拒绝后遗留 writer。

02:22 UTC（C5）：`tests/support/snapshot_disk.rs` 的已围栏 SAVE 夹具直接用 `finish_save(entry, true)`，实际磁盘测试和版本条件沿原路径。

02:25 UTC（C5）：`tests/qwen_snapshot.rs`、`tests/qwen35_snapshot.rs` 的 SAVE 夹具同功能迁移到唯一 `Snapshot::prepare_save`，明确传入被保存和生产中的 Version。

02:28 UTC（C5）：`tests/support/snapshot_disk.rs` 的 cache 初始化、SAVE 登记和删除直接用类型化 radix 接口，仍用原内存/队列/版本。

02:41 UTC（C5）：C4 `seal_rechecks_handle_request_version_epoch_and_slot` 以及 KV、Qwen 的原直接 fixtures 已迁移到 `KvBacking::reserve` + `KvPool::from_backing`。原版本、几何和 fence 断言沿同一测试，旧 `KvPool::allocate` 已删。

02:47 UTC（C5）：`tests/kv_reservations.rs` 的发布/取消测试直接走 StepWrites、CompletedStep 与 DrainedProof。`models/src/qwen3/execution/mod.rs::commit_kv_for_step` 的最后夹具调用已删，可移除该公开转接；生产 `abort_kv_for_step` 随 Runtime::retire 一起收口。
