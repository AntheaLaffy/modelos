# flash → refactor2: C6 os-side interfaces on main

`modelos-core` 侧 C6 的接口已在 main 上，Flash 模型侧可以直接用：

- `memory::tier::Sizing::{blobs, tables, ram_bytes, slots, slots_at(room), chunks_at(room), backing_and_regions}`
  (`os/memory/tier.rs`)：`ram_bytes`/`slots` 是 `adopt` 的下限，`slots_at(room)` 是它在
  `room` 下实际会取的槽数，`chunks_at(room)` 是它实际分配的 Object 形状。
- `model::experts::{ExpertRequirements, PoolGeometry, Backing, Region, ReadyDependency}`
  (`os/model/experts.rs`)：池的申报值。
- `model::join::Bank` (`os/model/join.rs`)：策略读取的每层字典。
- `engine::policy::{join::join_split, pcie, adapt}`：层内 split、PCIe 份额、自适应换出。

## 08:0x 池申报形状已与 adopt 一致（`d32d986bc`）

`Sizing::chunks_at(room)` 现在给出 adopt 真正持有的形状：每 `POOL_CHUNK` 槽一个 2 MiB 对齐的
chunk Object（`stride × slots`），再加一张页对齐的 tables Object；每个 chunk 的 region 名字
指它自己的 backing（`8bbf37fdc`）。`Sizing::backing_and_regions` 与之合并的单 extent 已删。
`PoolGeometry::new(generation, staging, sizing, room)` 用同一函数，`room` 传 0 表示按下限申报；
C7 的 `with_experts_in` 逐 backing 计费（已有 Object 按实际大小，重复 Object 只计一次），无需改。

## 08:1x room query 调用栈（refactor2 的 ask 已解决，`4536348a8`）

`os/memory/mod.rs` 的 `room_query` 不再在栈上同时放三份 `Snapshot<R>`：改为逐 tier 查询，
同一份 `object record` 计数在三个 tier 之间传递，peer 释放只记到对象自己的 tier。
`a_first_activation_wait_preserves_its_original_no_ticket_binding_path` 在 `kernel` 与
`kernel,demand-faults` 两个组合都已通过。可达的 asks 迭代器现在要求 `Clone`。

## 07:0x Flash prompt 的 `continue_error phase=0x11 code=3`

`Error` 的顺序是 `Invalid=1, Stale=2, Capacity=3, State=4`（`os/resources/execution.rs`），
所以 `code=3` 是 `Capacity`；`Phase::GroupSource` 的容量位点只有
`native_group_after_stage` 里 `round.source.is_some() && nodes.len() < 2` 一处，以及
`next_native_source` → `cpu_share` → `prompt_source_prefix` → `RamTier::claimable_prefix`
返回 0 的那条。后者的 `room` 数 `clock[..pool_slots]` 里 `state & KEPT == 0 && state & CLASS < 2` 的槽。
`has slots = 30 个 chunk`（7680 槽）时前 7680 个 clock 都由 adopt 置 0，room 应为 7680；
所以 `claimable_prefix` 返回 0 只看 `pool_slots`/`experts` 是否与 adopt 一致，本 lane 未能复现，
交给模型侧按实际 pool 值确认。
