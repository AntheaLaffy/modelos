# Capture 与 Image 工具收拢

2026-11-15 UTC。完整合并检查 `selected-rebuild-r4` terminal 0。
一个 `./modelos capture` 入口从显式保留输入重建并比较所有所选输入；
模型 Image、boot Image 和 base 均未重新发布。

| 比较内容 | 0.6B | 8B |
|---|---:|---:|
| checkpoint 张量字节 | 1,192,099,840 | 16,381,470,720 |
| 权重对齐零字节 | 329,728 | 276,480 |
| 完整 Program bank 字节 | 168,034,304 | 60,891,976 |
| rotary 字节 | 20,971,520 | 10,485,760 |
| bank／目录对齐零字节 | 3,430 | 4,019 |

两份 v3 目录和头由原发布器重新编码检查。Flash cold Program 与 initializer
分别精确匹配 54,525,952、642,781,184 字节；named bootstrap 匹配
126,273,744 字节、32,297 个操作，paired bootstrap 元数据完全一致。
原 tokenizer、reference、Image catalogue 使用原构建 admission。
这不是新 CUDA 捕获、模型推理、一致性或性能结果。

0.6B 的七个角色（metadata、assertfail、rms_norm、qk_norm、rope、kv_store、
add_rms_norm）来自原 Image 的显式 ELF 记录。当前上游 helper 重新编译不等于
旧 ELF；该失败已保留，没有放宽字节比较。记录仅证明原字节可重打包，不证明
新的上游编译来源或 clean-machine 重现。原记录在
`/workspaces/modelos/jobs/capture-input-source-r{1,2}/native06/`。

收拢提交 `34dd6186`、`5bcba690`、`df87a2e1`、`dbba29ec` 删除旧启动器，
移动 Image、recording、environment、offload 和训练导出器及其调用者。
CPU 编译器为 `kernels/capture/cpu.py`，保持原 Strata／ggml／musl 编译与
canonical production.o/role-runtime 合并。Flash 的四处运行时模型事实已改从
Image 读取；Qwen 与 engine/model 由 a lane 按分工继续。

`563a3285`、`18deea65` 用 Rust 桥读取未改动的 ggml host MMQ 配置，96 行
全部匹配。`75023b83` 重打包完整 Program bank；`e0b8359b` 添加合并入口与
`image/rebuild.json`；`e791cb78` 分开验证目录和零填充；`82d4330f` 以两把 SH
保护无发布的重建，派生 MMQ 工具单独串行；`68ed4127` 统一 bootstrap 路径类型。
真正的 Image 发布仍持有两把 EX。

修复和失败均保留：stream encoder 的变量遮蔽曾截断一个派生 named gzip，
`2c219470` 修复并从未改动的 compiled plan 按原参数恢复，损坏字节、差异和
修复记录留存；没有修改期望大小绕过 admission。之后的目录误判、缺少路径转换、
取锁超时均留在各自原 job。旧派生构建副本已清理；最后一次产物与原始数据保留。

CPU 检查为 125 项合并子集通过；最后路径修复的 12 项现有用例另有通过回执，
与 125 有重叠。原 Expert 检查另计 worker 9 项和 host 数值对照 1 项。
本 lane 真实 guest 始终是 3 次启动、3 次 HTTP、1 次 Expert 精确数值通过；
收拢过程新增 guest/GPU 为 0。a lane r4 的外部资源激活通过不计入本 lane，
也不代表模型算术。

原始成功回执在
`/workspaces/.agent-state/lanes/ws/cpu/selected-rebuild-r4/{done,profile,result}.json`；
完整输入配方和命令见 [capture README](../../kernels/capture/README.md)。
18 UTC 新清单的功能改名与训练归位已经完成；未改设计、论文、故事或 benchmark。

18 UTC 后续归位：`be018766` 把 capture 的 `strata_*`／`vllm_*` 模块及其
调用者改为功能名；原 family/origin 标识与 catalogue JSON 内容保持原样。
`9752c9fd` 将离线训练导出器移到 `tools/training`，同步 worker 冻结清单和
路径根；`recipe.json`、`text.txt` 字节不变。改名后 Image/目录检查 10 项、
训练导入与冻结检查 98 项、offload 检查 23 项各自通过；输入 re-encode 与
构建 dry-run 通过，没有重跑已通过的完整字节比较或 GPU 检查。
联合 CPU 队列工作由 Flash 驱动，CPU 数值侧使用原 `CpuKernels` 表接口。

CPU 负责的完整输入重建、capture 功能命名（新 item 7）、训练工具归位
（新 item 9）均已完成。联合 item 4 尚未完成：host 数值侧已通过同一队列的
完整 Expert 与六个分块 Op；2f210c8d 已删除完成数值验证后
的 debugger-only C 入口及其 CLI/helper；平台独立 Mailbox 仍由 Flash 合并，
不能报告 AP 队列合并已完成。没有为此重复 canonical build 或 GPU。
