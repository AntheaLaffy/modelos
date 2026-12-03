# 27B 2048/128 B1 prefill，2026-12-03

依据 `d5e68ae21` 开始检查。只读取既有设备记录，没有启动设备。计时口径沿用 [profile-20261202.md](profile-20261202.md)：五次请求全部保留，整数 profile 按十六进制解析，每个会话先求和再取中位。原始数据和测量条件均保留。

检查 52 使用 `8aae79a99`，job 为 `/workspaces/modelos/jobs/bench-qwen38-27b-nvfp4-modelos-1796252949305655903`；SGLang 收据使用 `488638ef1`，job 为 `/workspaces/modelos/jobs/bench-qwen38-27b-nvfp4-sglang-client-r1`。

| 2048/128 B1 边界 | 检查 52，ms | SGLang，ms |
|---|---:|---:|
| 客户端总耗时 | 1959.361174 | 1774.839587 |
| 客户端首 token | 195.726619 | 152.335868 |
| 准入入口至准入完成 | 1.826721 | 未记录对应边界 |
| 准入完成至首输出观察 | 193.449138 | 未记录对应边界 |
| 至首输出 profile Σwall | 195.268492 | 未记录对应边界 |
| 至首输出 GPU Program | 178.579584 | 未记录对应边界 |
| 末输出观察至 flush | 0.686262 | 未记录对应边界 |
| 客户端首 token 减 guest 入口至首输出 | 0.513389 | 未记录对应边界 |

总耗时差为 +184.521587 ms，首 token 差为 +43.390751 ms。检查 53 的 `095e1e7eb` 收据记录该形状总耗时 1957.046 ms、首 token 195.704 ms（协调文件 `test-runs.md` 第 60 行）。本次修改后的设备数字：**未上设备**。

检查 52 的五个长输入会话为 55、60、65、70、75（guest 日志第 354–683 行），各自实际 prompt 均为 2055 tokens。首输出之前均有两个 profile：

| 轮次 | wall 中位，ms | GPU Program 中位，ms |
|---|---:|---:|
| 2048-token 主块 | 167.970326 | 151.435520 |
| 剩余 prompt 的尾块与首输出 | 27.285497 | 27.115456 |

至首输出的逐会话 `Σwall−ΣGPU Program` 中位为 16.688908 ms。这是采样边界差，不能单独记成 CPU 准备或等待耗时。fill、copy、CPU Op、flag wait 字段都记录为 0；Program 内的 COPY 没有独立计时，不能由这些 0 推出没有 COPY。最大的可见区间是 GPU Program，主块的逐 kernel/COPY 时间尚未记录；本次只据原始代码确认其中的重复工作，不把 +43.390751 ms 全部归给它。

两个 job 都是 small guest、32768 MiB、8 vCPU 绑定 CPU 0–7，GPU 为 `0000:02:00.0`，I/O 线程绑定 20–23；客户端都使用五次闭环请求，形状为 128/128 B1、2048/128 B1、128/128 B16。ModelOS 使用原始 NVFP4/FP8 entry、2048 行 prompt wave 和 MTP，Image 的 context 为 262144。SGLang 使用该收据提交的 `eval/bench/scripts/sglang-27b-nvfp4.sh`：0.5.23、BF16、`modelopt_fp4`、context 8192、static memory fraction 0.85、chunked prefill 8192、decode graph 最大 batch 16、禁用 prefill CUDA graph。配置保持这些原值，没有更改 benchmark 或把双方配置写成相同。

原始 KKT 仅写 64×64 矩阵中十个 16×16 下三角块，recompute 会读取完整矩阵，所以保留首次清零。原先每个 GDN 层都清零 PromptA；同一轮的全部 48 个 GDN 层使用相同的 varlen 请求、chunk 表和独立 PromptA span，下一层 KKT 完整覆盖相同的下三角块，上三角仍为零。现在在第一层 input norm 前清零本轮 live PromptA 一次，后续层直接覆盖下三角。下一轮仍重新清零自己的 live 范围，包括 ragged 请求和 scratch shape 切换。原始 kernel、矩阵形状、MTP hidden rows、KV/recurrence 写入、输出和真实 Step fence 保持原有执行语义。

2048×48×64×2 = 12,582,912 bytes，原来 48 次共写 603,979,776 bytes，现在一次写 12,582,912 bytes；少写 591,396,864 bytes（564 MiB）。现有 doubling COPY 每次 13 条，故少 611 条 COPY。这些是源代码和 host recipe 的操作数，不是设备延迟收益。staging 只保留一次 reset 的容量。无生产调用方的 `prompt::Gdn` 包装删除，原有四项测试直接使用生产 `forward::Wave` 和 composer。

验证证据在 `/workspaces/.agent-state/coordinator/pod-agents/t-0037-27b-long-prompt-perf/evidence/`。`baseline-prompt.log` 的原四项测试 4/4 通过；最终验证及代码量记录在同目录。测试覆盖全部 48 个 KKT/recompute 对、两种重复使用的非零 scratch、125/2048 tokens、ragged 请求、原 entry 参数和 Sequence 编码；没有增加测试用例。用于验证的新 recipe 只写 header/directory/schema 元数据 preview，权重和原始 module 仍从唯一的 27B Image 读取，没有另建 Image。

os/models 普通和 kernel 的四种 `cargo test --no-run --lib --tests` 均通过；`x86_64-unknown-none` release role 真正构建通过。普通/kernel 的原四项聚焦各 4/4 通过，现有完整 prompt 用例再覆盖 2048-token B1，两配置各 1/1 通过，无新增失败。生产代码按 `prod-lines.py` 的 os/models 范围净减 57 行；host recipe 生成器另增 8 行，合计净减 49 行。测试文件净减 6 行，测试函数数量不变。

新 recipe 发布时仅就地替换唯一 27B Image 的 `modelos.recipe` 目录记录，保持权重、rotary、modules、schema 和 architecture 的原始 bank/record；沿用 canonical build 的两把锁。设备请求合入已有每小时 27B 场景，保持 2048/128 B1、五次重复以及原始输出和完成数口径；记录新 commit 的首 token、总耗时、主块/尾块 GPU Program、准入及 flush，实际数值出来后写回协调文件。没有启动新的测量或创建第二份 Image。

同步主线 `b657b4368` 时保留其 prefill convolution 初始化删除；本任务仅合并 PromptA reset。合并后的普通/kernel 聚焦各 4/4 通过，四种编译和真正 role 构建均通过。一次默认 policy 的 core 编译收到 SIGKILL，原日志为 `publication-models-no-run.log`；同条件重跑通过，最终日志为 `publication-retry-*`。矩阵哨兵检查按连续字节比较相同的完整内容，全部 48 层、重复使用和 ragged 请求的覆盖保持原样。


检查 55（`71823c90c`）和 56（`4108898a6`）已包含 `302f43692`、
`b657b4368` 及 `dcdb091d7`。原三种形状、每组五批、out128 的总耗时、
首 token、吞吐已回填到
[检查54–56表及B16分段](27b-batch16-prefill-20261203.md)
和三个原设备请求下。这是多个提交合在一起的场景结果，不归因到单个提交。
前文“未上设备”是提交当时状态；本次只读取现有日志，没有重跑。
