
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
