# g485 裸机试启动方案（待 operator 批准）

本次只在 `yunwei356/modelos-vfio` Workspace 构建、生成磁盘文件并测试 QEMU。
**没有在 g485 host 执行命令，没有添加启动项、写物理磁盘、改固件、重绑设备、
kexec 或重启。** 本文是可审查的安装/试启动方案；物理启动仍需 operator 明确授权。

## 已完成的准备与证据

系统仍只有一个 `./modelos build` 镜像：EFI stub、早期 x86 引导和 ModelOS role
入口在同一个 bzImage 中。UEFI 直接进入 ModelOS；前面和旁边没有 Linux。
`serve/image/esp.py` 把该镜像放入 GPT/FAT32 ESP 的 `EFI/BOOT/BOOTX64.EFI`，
把原来的 MOSGPU01 Image 放入另一 GPT 分区。分区类型为
`c8f9d9b5-1323-4b19-a3a8-4d4f53494d47`；Image 中的 sector 相对这个分区。
这是一份安装介质布局，不是另一个 OS/kernel profile。

自有 NVMe admin/I/O queue 使用 model-object DMA、PRP、phase-tag 轮询，关闭
中断，不经过 Linux block/NVMe driver。只读 namespace / Image；关闭或错误时
先 reset/fence，再释放 DMA 对象。无法确认 reset 时保留所有权并停机。
GPT 检查 header/partition-array CRC、Image 分区唯一性和范围。

`10ec:8126` 使用同一 NIC/TCP 接口的 RTL8126A backend；其余 QEMU 测试使用
原有 virtio backend。RTL8126A 的 ring 单测和编译通过，**没有硬件测试**。
QEMU 不模拟这个芯片；PHY、链路、真实 DMA 和 cold-reset 仍是首次试启动项目。
详见 [RTL8126 的资料、固件 pins 和限制](hardware/rtl8126/RTL8126.md)。

[复现说明](../serve/image/README.md)；Workspace 中的证据目录：

| 检查 | 结果/位置 |
|---|---|
| EFI 从 NVMe ESP 启动，无 `-kernel`/initrd/loader 注入 | `/workspaces/bare/efi-stage1` |
| 自有 NVMe 读取 raw Image 后服务 | `/workspaces/modelos/jobs/bare-nvme-raw` |
| 同一 NVMe 上的 ESP + GPT Image，depth8 完成环回绕 | `/workspaces/modelos/jobs/bare-uefi-nvme-wrap` |
| RTL8126 生产 ring 的 ASan/UBSan 单测、完整 unit | `/workspaces/bare/unit-nic-final` |
| 最终同一镜像的原有 virtio CPU 套件 | `/workspaces/modelos/jobs/bare-default-final` |
| 最终同一镜像的 UEFI/NVMe CPU 套件 | `/workspaces/modelos/jobs/bare-nic-uefi-final` |

CPU 套件使用现有 HTTP/SSE、tokenizer 和 fixture：8 请求/1,024 token IDs
与最终文本一致，流量/背压、空闲、8 核 NMI、6 种损坏/缺盘拒绝均验证。
它没有模型计算，也不等于真实 GPU/NIC/磁盘验收。所有 CPU 检查不接触 GPU PCI，
不获取 `gpu.lock`。物理 GPU cold boot、BAR/IOMMU、xAPIC/ACPI、E820 布局及
实际控制台需要首次硬件验收；不把 QEMU 结果外推为这些结果。

## operator 批准前还需填实的主机条件

已有 [只读设备清单](../serve/hw/BARE-METAL.md)记录：T710 NVMe `01:00.0`
(`c0a9:5428`)、RTL8126 `82:00.0`、RTX5090 `02:00.0`、Intel iGPU `00:02.0`。
这些是旧清单，不是本次重新检查 host。安装者需要在批准的维护准备阶段核对：

- ESP、root/LUKS、现有 GPT/BootOrder/BootCurrent、Secure Boot 状态；保存 GPT、
  原有启动项和旧系统恢复所需资料。不得把设备名称猜成 `/dev/nvme0n1`。
- T710 的 namespace/LBA 格式、可用于 Image 的**已确认未占用**分区/空间，
  以及 ModelOS 固定放置区在物理 E820 中确为可用 RAM。当前 GPT 路径限定512B
  logical block；raw4KiB 分支没有 QEMU/硬件验收。
- 当前端口假定 firmware 已枚举并分配 PCI BAR；DMA 使用直接物理地址。
  若 firmware 留下启用且非 identity 的 IOMMU 映射，必须先解决交接，不能带着
  未知 DMA 转换试启动。当前 reader 选第一个 NVMe controller 的第一个 active
  namespace，安装布局必须吻合；不能把 Image 随意放到第二块盘。
- g485 上现有 Workspace、GPU lanes、KVM、node-local workloads 和卷的停机/
  恢复所有者；从另一台机器管理维护窗口。不能依靠会随 host 停止的 Workspace。
- 下述**独立复位路径与串口**实际存在并可用。没有它们，试启动不获准。

## 如何安装启动项，同时保留旧系统为默认

以下是未来执行模板，**本次一条也没有执行**。实际磁盘、ESP 分区号和新 Boot ID
须由上面的清单填入并复核；不是可直接复制执行的主机部署脚本。

1. 在 Workspace 冻结 `build-done.json` 中的 kernel/Image 路径、字节数、
   source/firmware commits 和构建条件，并把完整介质和 receipt 保存到 g485
   以外。安装后读回，与原介质逐字节对照。
2. 保持原有 root、LUKS、ESP 中的旧系统 loader 和默认启动顺序。若 T710 没有
   已确认可用的 Image 分区空间，停止安装，重新审查存储方案；不缩分区或覆盖
   root 来凑空间。MOSGPU01 必须是 NVMe 可直接读的专用分区内容，不能只是
   Linux 文件系统里一个 `.raw` 文件。GPT 上该分区标注上面的类型 GUID。
3. 在原 ESP 的独立目录 `\EFI\ModelOS\modelos.efi` 放置**同一个** bzImage。
   不替换旧系统 loader，也不替换主机已有的 `\EFI\BOOT\BOOTX64.EFI`。
   QEMU 介质的 removable fallback 路径只是测试/安装介质入口。
4. 使用 `efibootmgr --create-only` 创建新 entry；它不把 entry 加入 BootOrder。
   创建前后比较完整 BootOrder，必须保持原值和旧系统第一项不变。

   ```text
   efibootmgr -C -d <核实的ESP所在磁盘> -p <ESP分区号> \
     -L ModelOS-trial -l '\EFI\ModelOS\modelos.efi'
   efibootmgr -v
   ```

5. 维护窗口到来、operator 明确批准重启、控制台和独立复位已就绪后，只设置一次
   `efibootmgr -n <新BootID>`。再次核对 BootNext 指向 trial，BootOrder 仍是旧系统。
   不执行 `--bootorder` 来永久提升 ModelOS，也不修改 GRUB 默认项。

UEFI 会在把控制交给 BootNext entry **之前**删除 BootNext；下一次复位就按原
BootOrder 回到旧系统。[UEFI Boot Manager 规范](https://uefi.org/specs/UEFI/2.10_A/03_Boot_Manager.html)
说明这个一次性机制；[`efibootmgr` 源码/文档](https://github.com/rhboot/efibootmgr)
说明 create-only 和 bootnext。主机 firmware 的实际行为仍需恢复演练确认。

## 失败如何自动回退

BootNext 只解决**下一次启动选谁**，不能复位挂死的 ModelOS。
当前 panic/fault 会打印并 halt，没有已验收的物理 watchdog driver。
EFI 的 boot-services watchdog 也不能当作 ExitBootServices 后的保障。
因此试启动依赖一个在 g485/Workspace 之外、由维护所有者控制的独立复位器：
经过确认的 BMC watchdog，或现有 KVM/ATX 控制路径加外部 deadline controller。
不能假定 g485 有 BMC 或已经装有 watchdog，也不能把普通网卡 SSH 当作复位路径。

批准后的恢复演练必须先在旧系统上证明：外部控制器在预设截止时间没有收到成功
确认时能复位 g485，复位后旧系统默认启动、管理网络和 Workspace/卷恢复正常。
这次演练本身也会重启，仍要 operator 的 word，本次没有执行。

试启动时先从外部 arm deadline，再设置一次 BootNext 并进行批准的重启。
超时、串口停住、Image/PHY/GPU fault 或 HTTP/token 检查失败时，不取消 deadline；
外部复位器复位后，已消费的 BootNext 让 firmware 自动选择原来的旧系统。
成功条件由外部 client 的完整 token/text/SSE 检查确认，不能只看 `SERVE_READY`。
首次窗口即使成功，也按批准的复位安排回旧系统检查持久状态；下一次 trial 重新
单次设置 BootNext，绝不自动循环重试。硬件 reset/自动 fallback 尚未在 g485 证明。

## 控制台和恢复操作

当前 ModelOS runtime 只向 **legacy COM1 `0x3f8`** 输出，不提供 Linux tty、
SSH、USB-serial driver 或 GOP framebuffer console。需要主板真实 UART/COM header
或经确认映射到 COM1 的 BMC SOL，firmware 开启并初始化为115200、8N1。
串口适配器接在另一台机器上，并在重启前开始持续录制。
插到 g485 USB 口的 USB-serial 适配器不能替代这个 runtime UART。

KVM 接 Intel iGPU/固件显示输出用于 UEFI 设置、选回旧 entry、处理解密或 loader
问题；它不等于 ModelOS runtime 的串口。没有已验证的 COM1/SOL 时，不带着
“应该能看到日志”的假设继续。QEMU 的 serial stdio 已通过，物理串口未知。

当前 owner 的地址是 `10.0.2.15/24`、gateway `10.0.2.2`、TCP8000；没有 DHCP。
外部测试机须在批准的测试二层网络上可直接到达它，并使用现有 client/gate 与
冻结的 oracle 验证 `/generate` 的完整流。模型、tokenizer、bring-up 数据和 PHY
固件全部从本地介质/镜像取得，不依赖 Workspace 文件分享或 host 的 CUDA 环境。

若自动恢复未完成，维护所有者从独立 KVM/BMC 手动 reset，选择原有旧系统 entry；
通过独立旧系统/恢复介质核对原 BootOrder。回到旧系统后可用 `efibootmgr -N`
清除残留 BootNext；仅在核实 ID 后以 `efibootmgr -b <新BootID> -B` 删除 trial entry。
只移除 ModelOS 的独立 ESP 目录；不删除旧 loader，不格式化原磁盘/ESP，不在故障
现场重分区。GPU warm-reset 状态异常时由既有硬件维护所有者决定 cold power cycle，
本 lane 不发出该动作。

目前交付边界：QEMU 和 unit 已准备并验证的代码/介质，加本待批准方案；
主机安装、独立复位/串口演练、真实 RTL8126/NVMe/GPU 启动与实际重启均待批准后执行。
