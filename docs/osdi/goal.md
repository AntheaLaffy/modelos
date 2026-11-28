# The goal of the ModelOS critical-path lane (quotes 120, 121, 130, 131, 133, 137, 138 and 139)

> Dated record, not current evidence (`docs/README.md`): the order of work is `docs/todo.md`, the numbers and their receipts are `docs/numbers.md`.

This file is the exact goal of the local development lane `core`, which took over from the Workspace lane `trim` on 2026-11-07 (quote 139). Only the coordinator changes it.

```text
目标：在唯一的代码库里，按 docs/osdi/plan.md 第 6 节 “Feature list, in order” 的顺序，把 ModelOS 的全部功能一次做完，然后转入优化。

唯一代码库：只有 yunwei37/modelos 的 main 和 yunwei37/linux 的 modelos/v6.18.57 两条主线（NVIDIA fork 只在构建机捕获时用）。所有改动小步提交、测试通过后直接进主线；不留长期分支、副本、第二个镜像、第二套构建或测试。handoff/*、lane/*、bare/boot 等分支合进主线后删除；被文档引用的旧提交先打 tag 再删分支；用完的 worktree 删除。

顺序：
0. 收尾合并：合入 handoff/m6、handoff/m5、handoff/env 和 bare/boot，删除被替代的路径和分支。
1. 完整原生 Step：所有 kernel 类别由 OS 自己启动，decode 和 prefill 在没捕获过的 batch 和长度上通过精确门禁。
2. GPU 上随负载搬动：服务中通过页表写入器在显存和内存之间移动 KV 与权重。
3. M5：offload 与多模型在同一引擎上，CPU Op、随负载放置、停放与激活作为 Step。
4. owner 空闲睡眠：单一唤醒路径，空闲 CPU 接近零。
5. UEFI 从 NVMe 启动（在 QEMU 中）。
6. GPU 故障或复位后的恢复：检测、隔离、复位、重放启动、恢复 Instance，请求失败或继续；用注入故障测试。
7. 训练 Job：Qwen3-0.6B 的 LoRA 前向、反向、优化器 Step，梯度是模型对象，loss 曲线与 PyTorch 对照。
8. 弄懂启动过程，而不只是重放：每一步都有名字和解释。
9. 多 GPU 或多机：每个设备一个 owner、跨设备 Step，在 g485 的 KVM 能测的范围内测试。
10. 管理与观测：一个控制接口完成统计、drain、加载和卸载模型。
11. 多租户隔离（第 41 条曾说暂不考虑，所以放最后）。
然后：优化，以 docs/osdi/workload.md 的排序和每日性能审核为依据。

论文优先（第 146 条“这些都要去做, 现在就去”）：第 3 项先做出在运行中把 Qwen3.8-Flash-Next 激活到 Qwen3-0.6B 旁边，也就是完整 IQ3_S offload（第 150 条：不要找莫名其妙的模型，不用 SmolLM2 或 Base 变体）；然后做多模型场景（Q3：激活、停放代价、能停多少、冷启动）和 offload（Q4）的 ModelOS 一侧；再做第 6、9、11 项。对手一侧由 uefi 测，原生性能和 Q1 由 perfaudit 测。

并行（第 133、139 条）：最多三条线，都在本地 a lane 上。你是 core，做关键路径：第 3、6、9、11 项，然后优化；第 1、2 项已于 2026-11-06 通过。perfaudit 让两种 GPU 路径都可用（第 137 条“两种路径应该都要支持”：捕获程序和原生 Step 都在唯一镜像里，按形状逐 Step 选择），并追回原生 Step 的性能；不要再删除捕获路径。uefi 做完第 5 项后按 10、4、8、7 接手停下的线。别的线改到你在改的文件时，以 main 为准 rebase。先做设计要求的事，场景放在后面（第 138 条）。

每项做完先自己测试：unit、CPU 套件、GPU 套件、与控制镜像的配对；请求完整结束、token 数对就算通过，token 和文本的不一致只记比例，不算失败（第 157 条：不要太严格，禁止增加不必要的 gate/check/阻止）；然后开始下一项。GPU 检查在跑时不干等，继续做不依赖它的下一件事。汇报不是停点。全部在 KVM 里做，不测真网卡。只有账号、重启 g485 或规则冲突时写 /workspaces/.agent-state/lanes/local/core.blocked 停下。
```
