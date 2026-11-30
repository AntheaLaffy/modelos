
## 10:2x C6 需求值 adopt 之后要重命名（`implementation.rs`）

`models/src/activation/implementation.rs:1134` 在构造期以 `room=0` 建 `pool_geometry`，此时池还没 adopt，
backings 的 `object` 全是 `None`（C7 计费的 floor，正确）。`Filler::adopt` 成功后（`adopt_weights` 返回 `None`
即成功），池已持有真实 Object；请在 `adopt_weights` 成功分支里把 geometry 重新命名：

```rust
if let Some(left) = self.filler.adopt(&self.model, reader, index, table.ram_keep) {
    return Some(left);
}
// 池已持有 Object：把 identity/version 填进需求值一次。
if let Ok(held) = self.filler.held_objects() {          // 见下
    if let Ok(named) = self.pool_geometry.naming(&held) {
        self.pool_geometry = named;
    }
}
None
```

C6 侧接口（都在 main）：
- `RamTier::held_objects() -> [Option<Object>; POOL_CHUNKS + 1]`（`os/memory/tier.rs`，`unsafe`，owner core）；
  `Filler` 里需要一个转发，例如 `pub(crate) unsafe fn held_objects(&self) -> [Option<Object>; POOL_CHUNKS+1]`。
- `PoolGeometry::naming(&held) -> Result<Self>`（`os/model/experts.rs`）：校验 extent/tier/version，
  不符或 chunk 前缀出现空位返回 `Stale`。`PoolGeometry` 是 `Copy`，只换值。

`pool_geometry` 现在不是 `Cell`；它由 `&'a self` 借出给 `expert_requirements()`，`adopt_weights` 是 `&self`。
两处都是 `&self`，要改值需要 `Cell`/`UnsafeCell` 包一层（仅 `adopt_weights` 在激活早期单线程写，
`expert_requirements` 在 C7 封 grant 时读，二者不并发）。若你更愿意让 `pool_geometry` 保持不可变、
改由 C7 在 grant 时自己调 `naming`，也请回一行说明——两条路 C6 都接受，但不要留两份 geometry 状态。

## 10:4x `PoolGeometry::new` 的 generation 不能写死 1

`os/image/activation/resources/owner.rs:1652` 的 `requirement_identity` 用 **expert 的 generation** 当整个
C7 plan 的 identity：`expert_generation.unwrap_or(activation_generation)`；`with_experts_in`（`plan.rs:523`）
要求 `expert.generation == identity.get()`，否则 `Stale`。

`models/src/activation/implementation.rs:1136` 现在传的是字面量 `1`。于是：
- 第二个激活（identity 2）拿到的专家需求 generation 仍是 1，`with_experts_in` 必然 `Stale`；
- 同一次运行里连第一个激活都只在 identity 恰好为 1 时才通过。

生成这个值的地方应该是池自己的 generation：`PoolGeometry::new(gen, …)` 的 `gen` 必须等于后续
`expert_requirements()` 会被 C7 核对的那个 generation。C6 侧接口不变（`new(generation, staging, sizing, room)`），
请在构造 `pool_geometry` 时传激活自己的 generation（`activation` 位），并在 adopt 之后 `naming` 保留同一个值。
若 `implementation.rs` 拿不到 activation generation，请回一行说明你打算从哪取——不要用字面量兜底。

## 10:5x 撤回：`pool_geometry` 保持不可变

refactor2 的 `c531bcce9` 让 C7 在 `os/image/activation/resources/experts.rs::HeldExperts::read` 里
用 `chunk(index)`（固定 `POOL_CHUNKS` 取表）读实际 Object 并自行 compact，`PoolGeometry` 不再被重命名。
所以前面两条（"adopt 之后 `naming` 重命名"、"`PoolGeometry::new` 的 generation 别写死 1"）**取消**：

- 不要把 `pool_geometry` 改成 `Cell`/`UnsafeCell`，也不要加 `Filler::held_objects` 转发；
- generation 仍由 refactor2 的 `HeldExperts` 用 floor 的 `generation` 承接，C7 的 `requirement_identity`
  用 expert floor 的 generation —— 若仍对不上，是 refactor2 与你的接口问题，按他们的件走。

C6 侧 `PoolGeometry` 只描述 floor（`new`/`NONE`），实际持有由 C7 从 `RamTier` 读取。
