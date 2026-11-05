# 运行时模型对象与核心角色（quote 101）

`serve/core/src/memory.rs` 是单 owner、无 heap 的对象表和字节范围分配器。
RAM、VRAM、可选磁盘 byte extent 使用相同代码；E820 的保留区必须先扣除。
对象类型为 tensor、KV block、expert、gradient、program，ID 含 namespace 和
防 stale 的 generation，placement 有 version。分配大小与对齐不绑定页。
对象级 first-fit 保留精确字节区间；free 自动合并空洞，元数据满或空间不足
返回 admission 错误，不退回 Linux。Image placement 只通过 `import` 导入。

core 的 move Op 从 `begin_move` / `begin_move_at` 取得源、目标和字节数；hw
在 copy 与 GPU 页表/TLB 更新全部完成后调用 `commit_move`。在途 Op 的 Lease
阻止移动和释放。失败且 DMA 未 fencing 时 `quarantine` 保留两端；确认 reset
或 completion fence 后才可 `resolve_fenced`。这层只管理所有权，不伪造硬件完成。

role profile 从 E820 加入 RAM，扣掉低 1 MiB 和内核范围，将 Image 初始范围
导入对象表。Rust freestanding adapter 在 `kernel/role/`。六项内存测试覆盖
非页大小、初始导入、相邻 E820 区间、溢出、metadata capacity、stale ID、pin、
quarantine 和同 tier 整对象碎片整理。

核心通过单 owner mailbox 的 release/acquire 序号和 IPI 改变角色，无上下文切换。
role 更改只能在上一 Op 完成后发布，并携带单调 Step boundary；CPU Op 完成后
由 owner 收割。三个 AP 均实际经历 idle → CPU worker → idle，执行已有 memcpy
实现的对象迁移，原区域在完成后才回收。该测试在 fixture HTTP 请求之间的
quiescent boundary 运行，不声称已接入真实 GPU 每个 decode Step。

[启动与角色日志](dynamic/roles.log)、[CPU/token/idle/NMI](dynamic/roles.json)、
[该阶段 conformance](dynamic/roles-conformance.json)。此中间阶段仍用 COM2，
下一步替换为真实 TCP；历史结果不充作 TCP 资格。
