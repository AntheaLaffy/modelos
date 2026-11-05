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

## 真实 TCP（第 3 步）

COM2 transport 已从源码与 launcher 删除。实际路径是共享 `guest.py` 的四核
2 GiB BIOS role guest，tap/vhost-net、独立 `10.0.7.0/24` 子网，已有 net 的
modern virtio split-ring 与 smoltcp 0.12，生产 `serve/cpu-text` HTTP/SSE/tokenizer。
fixture 检查每个 prompt ID 后返回既有参考序列，不计算模型。该 fixture owner
一次串行处理一个 HTTP 请求，等待期间继续 poll TCP；不冒充生产 M1 多连接 owner。

驱动复用 `drivers/modelos-net/poll.c` 的实际协议代码。role-only 平台层以直接
PCI 配置访问和模型对象 DMA 取代 Linux PCI/DMA allocator；新旧发送 ABI 均保留。
接入上游批量 avail 发布后，owner 睡眠前必须 flush。MSI-X、IPI 和一次性 TSC
TCP deadline 共用向量 0xf1，只唤醒 owner；全部包处理在 owner poll 内。没有
Linux IRQ registration、softirq、timer tick、hrtimer 或 scheduler。唤醒前先屏蔽
中断、发布 descriptor、检查 RX/TX used-ring，最后 STI/HLT，防止丢失唤醒。
NIC reset 未确认时不会释放其 DMA 对象。

- [30 秒编译生成器](dynamic/tcp.json)：270/270 条精确 SSE，34,560 output token；
  加 8 次直接请求共 35,584 token / 278 次对象迁移。重复同一 prompt 是显式 fixture
  诊断，不是生产性能数据。该轮 dispatch 合格；仍不能用作生产性能结论。
- [最终 32 GiB / 5% netem](dynamic/joint.json)：84/84 条精确 SSE、11,776 个校验 token、
  1,198 个实际丢包、92 次对象迁移；四核后续空闲一秒均 0 tick，NMI 均打印/停机。
  该轮 dispatch 合格，但短 fixture 验收不表示生产性能优势。
- [坏 Image 拒绝](dynamic/image-rejection.json)仍全部在 tokenizer 前失败。
  CPU 测试将 GPU vendor probe 改为必报错，并验证无 lock、VFIO、loader，验证
  vhost worker 与全部 affinity；各自 launcher 和 gzip 原始请求位于同目录。

曾用与 net lane 相同的 10.0.3 子网导致请求连到它的 token-421 fixture，精确检查
拒绝了该轮。正式结果使用独立子网，并核对本 guest 的输入和对象迁移计数，不能
只靠外部端口响应宣称通过。`kernel/test-role.py` 现在只验证 TCP，不保留旧 COM2
测试路径。新增 `mos_net_next_poll_ns` 将 smoltcp 的下一截止时间交给无 tick 的
owner；没有截止时间时只等待 NIC 唤醒。

## 高地址准备与 GPU 集成阻塞（第 4 步）

[32 GiB CPU guest](dynamic/joint.json)通过真实 TCP：84 条编译生成器流加 8 条
直接流，共 11,776 个 token、92 次对象迁移；四核空闲各 0 tick，NMI 均停机。
E820 对象在 `0x87fffff00`（高于 4 GiB）真实写入、读回并释放。NIC BAR 位于
`0x380000000000`（56 TiB）；原低地址映射不够，现启动时一次建立至 64 TiB
的 1 GiB 大页直接映射，内核代码别名用 2 MiB 页，不在运行时分配页表。
要求 CPU 支持 1 GiB 页、AVX2/FMA/F16C、RDRAND 与 TSC deadline；不支持时
明确停止。只将 E820 RAM 加入对象池，不把 MMIO aperture 作为可分配 RAM。

最终 [conformance](dynamic/final-conformance.json)：text **4,996,222 B**，
13 个指定 Linux 符号均缺失（LTO 下仍表示删除或内联）；源码/Kbuild 不选 Linux
调度器、任务、软中断、RCU、workqueue、timer、buddy、SLUB、vmap 或 TCP。
`mm` 现在计入对象内存管理，`net` 计入 smoltcp 和实际 polled NIC；新增名称规则
记录于 JSON，历史行保留各自规则，分类仍是 LTO 符号名近似。
最终固定源码的 32 GiB 丢包轮首个完整 HTTP 响应 **0.830 s**（单次），84/84 条编译流
及 8 条直接流共 **11,776 token**，四核 idle 各 0 tick。Image 验证新增“有映射
但不是 RAM”与“超出直接映射”两种区分，六类坏 Image 全部在 tokenizer 前拒绝。

**GPU 集成未完成，未取得 GPU 锁。** 截至本轮读取，hw 的 M3 README 未宣告
checkpoint (b)。截至仓库 `642af83`，消费者验证了 196 个回复/181 次发送后
在必要 compute class `0xcec0` 停滞；hw 正在补充 invariant GR 输入并恢复完整
初始化序列。尝试 cubin 不等于已通过 checkpoint。
GPU 启动、VRAM 对象迁移和 GPU 页表更新都不能从 CPU 资格推断。

| 交接者 | 已可用 / 还需交付 | trim 集成位置 |
|---|---|---|
| hw | 已有 no-RM 消费者、typed timer/PCI/RAM 记录；还需 checkpoint (b) 的 live GPU/cubin 证据、完整初始 RAM/FB 范围、动态页表/必要 GSP 接口及 fence | 将初始捕获范围作为模型对象导入；从磁盘读 Image；以直接 PCI/MMIO、TSC/poll 取代消费者的 Linux PCI/iomap/usleep/ktime；用真实 b artifact 构建 GPU profile，再按共享 GPU 锁/健康规则启动 |
| serve | 新多连接 owner 已落库；仍是 Linux bootstrap/FPU/vmalloc 平台 | 接 role 的常开 FPU、对象 arena、时间与唤醒；删除 RCU quiescent 调用，替换 CPU fixture 为 hw 的 post/poll 设备；保留生产 HTTP/tokenizer |
| core | Step、CPU ring、RoleBlockQueue/post-poll 已落库；新 memory.rs 可分配/移动/释放 RAM/VRAM 对象 | Move Op 在 copy、页表与 TLB fence 后发布新 placement；将生产 CPU queue 接 AP loop，在 quiescent Step boundary 重分配角色；取消/失败保留对象直到完整 fence |

M3 的初始物理地址可以固定，但不是模型运行时 API。页表 writer 和 Move Ops
尚需硬件资格；当前 role fixture 验证的是 RAM 对象和 memcpy Op，不宣称 GPU、
生产 CPU offload、训练或完整 M5 服务通过。该 GPU 合并仍由 trim 负责；阻塞条件
解除后直接接入 b 的实际产物，不能以恢复 Linux 线程/分配器代替。

复现当前 CPU profile：按 `kernel/build-role.sh` 设置 tokenizer、oracle、冻结的
text runtime 后构建，再运行 `kernel/test-role.py ... --oracle ... --disk ...`。
`--memory-mib 32768` 验证高 RAM 和高 BAR；`--loss 5 --duration 10` 验证重传。
测试使用冻结副本的编译生成器，并同时检查输入 ID、输出 ID、最终文本、本 guest
对象迁移/角色计数、vhost/affinity 和 NMI。所有路径均由共享 guest launcher 记录。

固定源码、ELF、System.map、Image、AOT/runtime 与配置哈希见
[build-inputs.json](dynamic/build-inputs.json)。最终构建对应仓库 `25d8f25`、
Linux `1a79786e4`；core 27 项测试通过。30 秒 TCP 轮来自前一构建，独立
kernel 哈希保存在该结果中，首 HTTP 为 0.469 s；两轮均为含启动器准备的单次墙钟
观察，不构成性能比较。仅 RAM/VRAM 分配器接口经过共同测试，VRAM 实机仍未验收。
