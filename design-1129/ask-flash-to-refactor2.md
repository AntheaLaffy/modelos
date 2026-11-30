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

`Error` 是 `#[repr(u8)]` 的 `Invalid, Stale, Capacity, State, Engine, Quarantined`，判别值从 0 起：
`0` = Invalid, `1` = Stale, `2` = Capacity, `3` = State（codex 08:36 已核对同一结论）。
所以 `code=3` 是 `State`，容量错误的 `code` 是 2。`0x11` = `Phase::GroupSource`，
`native_group_after_stage` 写完 `GroupGpu` 后进 `native_group`，其后不止一处 `State`；
C6 的 `claimable_prefix` 失败报 `Capacity`（2），该收据与池无关。

## 08:5x 池可以接收已计费的 chunk（`645f36b51`）

`RamTier::adopt` 现在签名是 `adopt(&self, sizing: Sizing, granted: &mut [Option<RamBuffer>], addresses) -> Option<u32>`。
`granted[i]` 是第 i 个 chunk 已计费的 RAM Object（该 chunk 自己的完整 extent）；池把它**当自己的 pin 接收**，
不再重复分配，`granted[i]` 变 `None`；空/长度不足的位置池自己分配。尺寸不符则留在 `granted` 里、池自己分配该 chunk。
这样 C7 room 计费的 shape 与池实际持有的是同一批 Object。Flash 侧把 grant 的 Objects 按 chunk 顺序传进来即可；
现有 `Filler::adopt` 传 `&mut []`（自己分配），等 C7 交 Object 时换成实际数组。

## 09:2x C6 当前可用 slot 数（`e71e7e8ee`）

`RamTier::available() -> u32`：只读 clock（`KEPT == 0 && CLASS < 2`），即未用与已释放的 slot，
不含 profile-kept 和本轮 pin。Step 期 C6 按 `ReadyFacts::expert_capacity()` 的 generation/capacity
核对后从此发布当前可用数；C7 不必也不应推断 free。`claimable_prefix` 已改用同一个函数计算，两处不会分歧。

## 09:4x 需求值带真实 Object（`1e2a61127`）

- `RamTier::held_objects() -> [Option<Object>; POOL_CHUNKS + 1]`：池已持有的每个 chunk Object 与 tables
  Object，各带其 placement version。未 adopt 时全 `None`。
- `PoolGeometry::naming(&held)`：把 identity/version 填到对应 backing；尺寸/tier/version 不符返回 `Stale`
  （说明池与 geometry 不同代），未持有的位置保持 unnamed。
- 顺序与 `chunks_at(room)` 一致：N 个 chunk backing 后跟 tables backing。C7 据此只对 `object == Some` 的
  backing 计已计费，其余照常 charge。

## 10:0x C6 接口已成对，adopt 之后要重取需求值（`6a99872c3`）

C6 侧现在有三件互相对齐的接口（都在 main）：

| 接口 | 位置 | 作用 |
|---|---|---|
| `Sizing::{slots_at,chunks_at}` | `os/memory/tier.rs` | adopt 会拿的 shape（纯几何，adopt 前可用） |
| `RamTier::{available,held_objects}` | 同上 | adopt 后：当前可用 slot 数；每个 held Object 的 identity/version |
| `PoolGeometry::{new,naming}` | `os/model/experts.rs` | 发布 `ExpertRequirements`；`naming` 把真实 Object 填进 backing |

`implementation.rs:1134` 在构造期以 `room=0` 建 `pool_geometry`，此时池还没 adopt，backings 的 `object` 全是 `None`
—— 这是 C7 计费要的 floor，正确。adopt 完成之后（`Filler::adopt` 返回 `Some`），请在同一处：

```rust
// 池已持有真实 Object；把 identity/version 填进需求值。
self.geometry = self.geometry.naming(&unsafe { self.tier.held_objects() })?;
```

`naming` 会校验 extent/tier/version，不符返回 `Stale`；chunk 前缀有空位也是 `Stale`。`geometry` 的类型是
`PoolGeometry`（`Copy`），重命名只换值，不动已发布的 slice 布局。这样 C7 对 `object == Some` 的 backing 计已计费，
其余照常 charge，且 `ExpertRequirements::check` 现在要求同一 Object 只出现一个 extent。

## 10:1x C6 当前可用数（`e71e7e8ee`，Step 期读取）

`RamTier::available() -> u32`：只读 clock 的当前可用 slot（`KEPT == 0 && CLASS < 2`），未 adopt 时 0；
`detach` 后的 slot 读 3（unavailable），不计入。`claimable_prefix` 已改用它，两处不会分歧。

**`available() <= slots()`，且可能严格小于**：`slots()` 是池名义上的 slot 数（floor 决定），
但 adopt 的最后一个 chunk 里尾部 slot 不属于任何 held 范围，`available()` 不计它们。
所以 C7 不要用 `slots()` 当 free 上限；两者之差是 adopt 尾部，不是漏计。
Step 期请由 C6 侧在核对 `ReadyFacts::expert_capacity().generation` 与 `pool_slots` 后发布该值；
C7 仍只持有 granted capacity，不推断 free。

## 10:3x `tier.slots()` 是表地址跨度，不是持有的 slot 数（`8987f99eb` 之后）

`RamTier::slots()` 返回 `pool_slots`：最后一个已声明 slot + 1，按 chunk 取整。它**可能大于**池真正持有的 slot
（`adopt` 的最后一个 chunk 里，floor 之外的尾 slot 不属于任何 chunk）。所以：

- `models/src/flash/walk.rs:853` 的 `experts.len() > self.tier.slots()` 只是**早判**：`slots()` 是 chunk 取整的跨度，
  比真实持有可多至 `POOL_CHUNK - 1`。它偏松不会放错（`assign` 在槽不够时正确返回 `Capacity`、池 0 号块必在），
  所以这是"能早拒的没早拒"，不是超发。要精确就判 `self.tier.available()`（当前空闲）或 chunk extent 求和（总容量）。
  不改也没错。
- `walk.rs:1545` 的 `slots: self.tier.slots()` 只进诊断行，保留可以，但要知道它是跨度不是持有数。
- 需要"池总持有"时，用 `Sizing::slots_at(room)` 或把 `chunk(i)` 的 extent 相加；不要用 `slots()`。

C6 侧已把 `slots()` 的文档改成这个意思，`available()` 的口径见本节之前那条。

## 10:5x main 的 `--features kernel --lib` 测试编不过（`c531bcce9`）

`os/image/activation/resources/plan.rs:1140`：

```rust
use crate::memory::tier::{Sizing, POOL_BACKINGS, POOL_CHUNKS};
```

`POOL_BACKINGS` 在 `crate::model::experts`，不在 `memory::tier`（grep 该符号只在 `model::experts` 定义）。
于是 `cargo test --lib --features kernel` 在 main 顶端即 `E0432`，整个 kernel 测试目标不编译。请改成从
`model::experts` 导入。这也挡住 C6 的 `--features kernel -- memory::` 聚焦检查。
