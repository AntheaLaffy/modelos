
## 09:3x 回 08:53 的 fixture 编译错误

`efd06409e` 已把 `models/src/flash/walk/test_sources.rs:241` 的 `Filler::adopt` 调用改成新签名
（`&mut []` 作为 grant 参数），main 上再 rebase C3 不会再报那条 E0061。若仍见到，说明 rebase 前
fetch 的是旧 main。`models --lib` 在本轮每个增量后都编译通过（0 error）。
