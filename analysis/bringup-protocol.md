# 启动协议：ModelOS 和 GPU 固件（GSP）之间的消息

范围：KVM guest 里的冷启动，从 GPU 固件启动到第一次 GSP 回复，再到交出通道。
数据来源：`docs/bring-up.md`、`os/gpu/bootstrap/execution.rs`、`os/gpu/gsp.rs`、
`/workspaces/modelos/jobs/*/guest/eval-boot.log`（1,900 份）、录制文件
`/workspaces/modelos/assets/native-capacity-boot-r2/compiled/plan.bin`（126 MB，31,882 条记录）。
没有读到的东西标明"未核实"。

## 1. 启动时偶发的 GSP 拒绝

**现象。** `ROLE_GSP_RECEIVE_ERROR code=1 head=0xbadf2100 tail=4 header=0`，随后
`ROLE_GPU_BOOTSTRAP_ERROR code=4`，guest 不再前进，等到被 harness 杀掉。

**频率（1,900 份 boot 日志，其中 580 份走到 GPU 启动）。** 26 份在同一处失败，4.5%。
- 11-18 到 11-21：19/268。
- 11-22 到 11-28：0/212。
- 11-29 到 12-01：7/100。
- 11-29 起日志里多了 `ROLE_GSP_RECEIVE_ERROR` 一行，这一行出现的 5 份全是
  `head=0xbadf2100 tail=4 header=0`。11-29 之前的 21 份只有 tape 偏移（同样落在
  `0x743a8ca`、op 5），没有 head 值，所以只能说位置相同，不能说值相同。
- 所有失败都在同一个 tape 位置：第 5 次 GSP 接收，`address=0x25`，期望 33 字节。

**条件。** 看不出相关性：
- 距上一个 guest 结束的间隔：<10 s 为 3/68，<60 s 为 4/69，<10 min 为 8/265，≥10 min 为 11/166。
- 上一个 guest 的场景：失败多发生在 `flash-sharegpt-1client` 之后，但它本身就占样本的大头。
  只有 1 次紧跟在另一个失败之后。
- 自己的场景：`flash-sharegpt-1client` 13/152，其余场景各 1–3 次。
- 日志里没有记录 GPU 复位方式（QEMU 用 `vfio-pci,host=` 打开设备，复位由 QEMU/VFIO 做）。
  所以"复位方式"这个条件无法从日志判断。
- 11-22 到 11-28 的 212 次没有失败，原因未查明（那几天的 Image 和 tape 版本没有逐个比）。

## 2. 出现的时机

接收路径（`os/gpu/gsp.rs` 的 `Queue::receive`）第一步读 `RX_HEAD`（BAR0 `0x110c80`），
算 `ready = head - rx`。`ready > 63` 就返回 Invalid。失败时读到的 head 是
`0xbadf2100`，这是 BAR 读失败时返回的 `0xbadf____` 故障码（NVIDIA 内部特权总线 PRI
的错误返回样式），不是队列游标。`0x2100` 的低半部分没有对照公开头文件，未解码。

位置：录制里第 2147 条记录是 OS 发给 GSP 的一帧（`0x26`，4096 字节），之后连续 16 条
接收是 GSP **自己发出**的事件，不是对某个请求的回复：功能号 `0x101c`（33 字节）、
`0x100c`（56、64 字节）。第 5 次接收是 `0x101c` 事件连发的第一条，GSP 此刻正在初始化。
读 `RX_HEAD` 恰好落在 GSP 内部忙的窗口里，才会得到故障码。执行器每次 poll 读一次，
绝大多数 poll 读到正常值，所以 4.5% 的启动落进窗口。

这是对证据的解释，没有在设备上复现：5 份带 head 值的日志都符合，日志里没有第二种
形态（回复内容不符的失败会带回复细节，这里一份都没有）。

## 3. 修复

`Queue::receive` 读到 `head >> 16 == 0xbadf` 时返回 `Ok(None)`，和 `ready == 0`
走同一条路：回复还没到，下一次 poll 再读。
- 没有新的重试循环、没有 sleep。等待仍然是执行器已有的"回复没到就下次 poll"。
- 上限仍然是外层的：Engine Step 的自治进度截止时间和 harness 的 deadline。
  GSP 永远不再给出有效值时，guest 和以前一样停在这一步被杀，错误现象不变。
- 真正的垃圾值（不是 `0xbadf____` 且 `ready > 63`）仍然返回 Invalid。
- `ReceiveObservation` 和 `ROLE_GSP_RECEIVE_ERROR` 是为这次问题加的诊断。
  连续冷启动确认后可以删掉（约 40 行）。

## 4. 启动时的消息顺序

录制由三种东西组成。OS 逐条执行（`execution.rs` 的 `advance`），每一次 poll 前进一条
或一个 4 KiB 块。

| 阶段 | 记录数（录制） | 谁产生 |
|---|---:|---|
| PCI 配置写（kind 11） | 13 | 原样重放，BDF 由 op33 的硬件事实核对 |
| BAR0 写（kind 1） | 19,052 | 原样重放；写 `0xb830b0` 且最高位为 1 时，等该位清零再继续 |
| 寄存器轮询、断言（kind 2、7、20） | 266、16、202 | OS 读设备，和录制值比较，不符返回 Invalid（轮询类则继续 poll） |
| RAM、物理、VRAM 存储（kind 3、13、23） | 1,852、590、9,402 | 原样重放；kind 3 长度为 `0x81000` 的那条建立 GSP 消息环（`0x400200000`） |
| 环初始化后读 BAR0（kind 16、17） | 4、41 | OS 执行 |
| 安全时钟偏移（kind 6） | 1 | **OS 生成**：读 GPU 时钟（`0x118f58/54`，三次读取高位一致才用）、读墙钟，写 `0x118df8/f4` |
| 带时钟的字（kind 14） | 12 | **OS 生成**：读 `0xbb0080/84` 的 GPU 计时器，写进 RAM 里的一个字 |
| 发给 GSP 的帧（kind 10，原始帧） | 202 | 原样重放；两处补丁由 OS 生成：`0x26` 帧且负载 2296 字节时，偏移 520 处写入时钟偏移；`0x25` 控制 `0x20801803`（272 字节）把偏移 72 之后清零 |
| 从 GSP 接收（kind 5） | 218 | **不重放**。OS 用 `Queue::receive` 读真实环，比较类型、长度、字节和录制值；比较通过才推进 |
| 复制、VRAM 搬运（kind 24） | 1 | OS 执行 |
| 元数据（kind 27–31、33） | 6 | 不执行：owner、原生上下文（2 条）、域、硬件事实 |

固件加载和 FSP 阶段（`docs/bring-up.md` 表中 "SYS and firmware loads"、"FSP firmware"，
共约 38 万条）是上面的 BAR 写、存储和轮询，先于 GSP 帧。GSP 帧部分（我读的这份录制里）是：

1. 第 2147 条：OS 发 `0x26` 帧。
2. 第 2149–2179 条：GSP 自己发出的事件连发（`0x101c`、`0x100c` 等，33–64 字节），OS 只接收和比较。第 5 次接收是失败点。
3. 第 2181 条起：控制和分配交替：OS 发 4096 字节以上的帧，GSP 回一条。功能号 `76` 带 `0x2080xxxx` 控制码，
   `103` 带分配类。号码来自 `docs/bring-up.md` 所说的 `rpc_global_enums.h`，没有逐个对照。
4. 末尾：通道、引擎上下文（kind 30）和交接（kind 0 结束）。

录制之后，OS **自己生成**初始调度：`post_initial_schedule` 发的控制帧（运行列表、抢占），
回复也走真实环，进入 `topology`、`preemption`、`identity`、`schedule` 四个 Trace。
回复里的信息（通道身份、拓扑）来自 GSP 的真实回复，不是录制值。

`next_sequence` 由 OS 跟踪：每发一帧取 payload 里的序号加一。

## 5. 要在裸机上跑还缺什么

现在跑在 KVM guest 里，下面这些由 QEMU、VFIO 和宿主 Linux 提供。裸机上要 OS 或固件做。
没有做过，都是未验证的清单。

- **GPU 复位和电源。** guest 启动前 VFIO 复位 GPU，OS 拿到的是复位后的状态。裸机上要么 OS 自己做 FLR 或
  次级总线复位，要么保证固件交出的 GPU 处在可冷启动的状态。g485 已发生过 GPU 进 D3cold 后挂死
  （需要整机断电恢复），所以电源状态也要由 OS 管。
- **PCI 枚举和 BAR 分配。** guest 里 BAR 由 QEMU 的虚拟配置空间给定。`docs/bare-metal.md` 里的假设是固件已经枚举并分配好 BAR，
  OS 只核对 op33 的身份。裸机上的 BDF 和 BAR 基址和录制不同，kind 11 的配置写要按实际 BDF 改写，由 `hardware::Plan` 核对。
- **DMA 和 IOMMU。** guest 里 IOMMU 把 guest 物理地址翻译成宿主地址。裸机上 GPU、NVMe 用直接物理地址，
  固件若留下启用的非恒等映射必须先处理（见 `docs/bare-metal.md`）。
- **固定的 SYS 区和消息环位置。** 录制里的 `0x400200000` 等地址要在真实 E820 里是可用内存。
- **时钟。** kind 6、14 和 `0x26` 帧要的墙钟，guest 里是 kvmclock，裸机上要有自己的墙钟源（RTC 加 TSC 校准）。
- **FSP 固件启动。** 录制的 FSP 阶段假定 GPU 刚复位，由 FSP EMEM 队列把 GSP 启动帧交给固件。
  裸机冷启动是否一样，没有在真机上验证。
- **FLR 之间的间隔。** 1.5 节里间隔和失败没有相关性，但那只是 KVM 环境里的数据。

### NVMe 到 GPU 的 P2P

`docs/design-status.md` 写的是：VFIO/KVM 配置下 NVMe P2P 不可用，已实现的 peer API 不能算成实测的直连磁盘。

代码现状：
- `os/disk/peer.rs` 有 `PeerDma`，但没有调用方。它把 `Tier::Ram` 交给原来的 RAM 映射，把 `Tier::Vram` 通过 `Window::bus`
  翻译成 NVMe 看到的 BAR 总线地址，并在前后调用 `Visibility::before/after`。
- `os/disk/mod.rs:237` 的 `validate_plan` 接受 Disk→Vram 的 Move 形状。真正的拒绝在下面：
  `os/disk/mod.rs:158` 的 `validate_memory` 和 `post_to` 只接受 `Tier::Ram`；NVMe 的 `nvme_block.rs` 用自己的
  `DmaAddress`，默认实现对非 RAM 返回 Invalid（`nvme_block.rs:19-31`）。没有人把 `PeerDma` 作为 `DmaAddress` 交给 NVMe 队列。

在裸机上接上它要做：
1. **BAR 窗口。** 创建 `Resource::inherit(gpu, nvme, bus, bytes, vram, offset, root)`：
   `bus` 是 NVMe 的 DMA 域里 GPU BAR1 的基址，不是 CPU 物理地址。BAR1 必须大到覆盖要读的 VRAM
   （可调整 BAR 大小，或分段映射，`Window::bus` 现在要求整个 VRAM 都在窗口里）。
   `map_bar` 在继承来的 BAR1 页表上建好永久 PTE，读回确认后得到 `Window`。
2. **IOMMU 和路由。** NVMe 发出的 DMA 要能到 GPU BAR1：IOMMU 关闭或做恒等映射；PCIe 拓扑上两者在同一个 root port
   之下，或交换机/根复合体支持 P2P，并且 ACS 不重定向。这是 `Resource::inherit` 的 `# Safety` 里写明的前提，代码不检查。
3. **`Visibility` 用 owner 的通道 fence。** `before` 在 NVMe 读 VRAM 前，等 GPU 之前对该区域的写落地；`after` 在 NVMe 写完 VRAM 后，
   让这些写对 GPU 用户可见（GPU L2 的失效或 flush）。实现用 GPU owner 现有的通道发一个带 fence 的操作并 poll 其完成，
   返回 `Ok(false)` 表示还没完成、保留租约，下次再来。NVMe 的完成队列条目本身不保证 GPU 缓存可见。
4. **接线。** NVMe 队列的 `DmaAddress` 换成 `PeerDma`；`Queue` 的 `validate_memory`、`max_bytes_to`、`post_to` 放开 Vram；
   Disk→Vram 的 Move 才不被拒。接线和调用方要在同一个提交里，否则 `PeerDma` 继续是没有调用方的代码。

在现在的 KVM 环境里能先验证什么：
- **能验证：** 纯 CPU 部分。`Window::bus` 的范围和偏移计算、`PeerDma` 对 `Tier` 的分派、`Visibility` 的 Busy/重试语义，
  都可以用主机测试的替身 `Visibility` 和 `Window` 覆盖（这类测试在 `tests/` 里没有看到，未核实）。
  放开 Vram 后 `Queue` 的参数检查也在此列。
- **不能验证：** NVMe 的 DMA 真的写到 GPU BAR1。guest 里的 NVMe 和 GPU 是 VFIO 直通的两个设备，
  DMA 经宿主 IOMMU，设备间 P2P 的路由和 ACS 由宿主决定，QEMU 不模拟设备间 P2P；
  `docs/design-status.md` 已记录此配置下做不到。GPU 缓存可见性（`Visibility` 的真实 fence）同样要真实 NVMe 写入才有意义。
- **折中：** 把 BAR1 窗口 + `Visibility` 的 fence 用 **CPU 写代替 NVMe 写** 来测：OS 通过窗口的 PTE 之外，
  用 GPU 自己的拷贝引擎把数据放进 VRAM，再用 `Visibility::after` 的 fence 序列检查 GPU 能读到。
  这只验证 fence 的顺序，不验证 P2P 路径，不能当作 P2P 的数据。
- 把 NVMe 和 GPU 同时直通给一个 guest 后，设备间 P2P 能否成立取决于宿主的 PCIe 拓扑和 ACS，没有试过，未核实。
