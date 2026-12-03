# 27B B16 prefill 初始化，2026-12-03

以 `c7f60fe4d` 核实后实现，合入 `de3c1351b` 的互斥 backend/layout
所有权调整。原测量和场景均保留；没有启动设备、guest 或全套测试。

## 既有记录的边界

检查 52：`8aae79a99`，128/128 B16，5 个批次，80 个请求；small
profile、8 vCPU、32768 MiB，原客户端形状不变。来源为
[已有 profile 报告](profile-20261202.md) 和
`/workspaces/modelos/jobs/bench-qwen38-27b-nvfp4-modelos-1796252949305655903/guest/eval-boot.log`
684–1711 行。这里按批次累计 profile，不除以 16，所有中位数都保留 5 批。

| 边界 | ms |
|---|---:|
| 客户端首 token | 570.305596 |
| 准入入口至最后一个请求准入完成 | 0.027882 |
| 准入完成至首输出观察 | 432.422595 |
| 至首输出累计 profile wall | 432.445744 |
| 至首输出累计 GPU Program | 271.949312 |
| 逐批 wall 减 GPU Program，再取中位 | 160.280400 |
| 客户端首 token 减 guest 入口至首输出 | 139.526971 |
| vLLM 客户端首 token | 168.908477 |

客户端首 token 差为 +401.397119 ms，总耗时差为 +972.336367 ms。
现有记录中最大的设备区间是两轮 prefill GPU Program：第一轮中位
138.945952 ms，第二轮 133.066656 ms。每轮的矩阵均使用原始 2048-row
特化；guest 的 16 个 prompt 合计 2106 token，checkpoint 边界把它们
分为 1728 和 378 token。首轮返回 0 个输出事件，第二轮返回 16 个。
首输出前每批记录 16 次 prefix 保存，共 2,523,398,144 字节。

wall 减 GPU 包含 checkpoint 准备、映射、COPY、轮询及其他 owner 工作，
不是独立 CPU busy；Program 内部 COPY 没有单独时间戳。fill、copy、CPU Op
及 flag wait 字段均为 0，不能据此写成这些工作不存在。batch 规划和
prefill 排队没有各自的计时边界，客户端与 guest 的差也不能单列为主机
CPU。vLLM 没有相同设备分段，因此不能将 +401.397119 ms 全部分配给某个
kernel 或 COPY。逐批原字段和行号保存在任务证据的 `g52-b16-breakdown.json`。
检查 53 已有 B16 首 token 为 569.450 ms、吞吐 621.6 tok/s；条件及
原始收据按协调者现有记录保留，不把本次改动记入该提交的数字。

## 删除的工作

`Wave::lower` 的 embedding 阶段原来先清零新请求的 convolution 和
recurrent 两种状态，再运行原始 parallel prompt convolution。
原始 `_causal_conv1d_fwd_kernel` 在 `has_initial_states=false` 时直接
生成零历史，不读旧 convolution state；随后把整段新历史写回。
输入少于 history 长度时，同一分支将左侧历史补零，也完整写回。
因此 prompt 路径的 convolution 清零是重复写入。recurrence 的原始
`USE_INITIAL_STATE=true` 仍然读取初始状态，其清零保留。

依据是现有源文件
`/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/sglang/kernels/ops/mamba/causal_conv1d_triton.py`
136–184、186–293 行；原始 specialization/ABI 由
`models/qwen3_5/prefill.py` 的 Convolution 记录导入。
`metadata::Round::write` 对 fresh row 写 `has_initial=false`，
`initialize_slots` 只包含本轮新请求。修改让现有初始化函数消费
`Round::Prompt` 这个事实；decode 保留两种状态清零，复用已有 zero-prefix
COPY 编码器，删除重复的 doubling 循环。原始 kernel、head、checkpoint、
MTP、batch 上限、token budget、Program slot 与 fence 次序保持原路径。
无需重新发布 Image。

48 个 GDN 层、16 个 fresh request、每个 convolution cell 61,440 字节，
原来首行需要 5 条 doubling COPY，其余 15 行各 1 条：共 960 条 COPY、
47,185,920 字节。修改后这一项为 0；这只是命令与字节数量，不能换算成
设备延迟收益。B1 同一项为 240 条 COPY、2,949,120 字节。

## 验证和设备数字

`os`、`models` 的普通/kernel 四种 `cargo test --no-run --lib --tests`
和真正 `x86_64-unknown-none` release role 构建通过。普通配置 MTP 8/8、
prompt 4/4 通过，forward 4 过/1 失败。该失败在改前同名测试已出现：
`original_cold_waves_encode_state_initialization_before_any_gdn_reader` 的
COPY 数量为实际 2338、断言 1282；改后仍是相同数值。kernel 配置 MTP 8/8、prompt 4/4 通过，
forward 4 过/1 失败，也保持该同名断言；没有新增失败。

原有 prompt 用例检查每条 COPY 的目标不在 convolution state 区间内；
原有 MTP 双 slot/非连续 fresh slot 用例检查 recurrence 清零仍在 Program
中，保留首次录制和缓存重放的命令对照。初始化测试复用已有 Image 输入
fixture，删除重复读取代码，不新增测试用例。生产 Rust 净减 13 行，
os/models 内测试行数净变 0，仓库外层集成测试净减 6 行；合计测试净减
6 行。原始验证日志位于
`/workspaces/.agent-state/coordinator/pod-agents/t-0037-27b-batch16-perf/evidence/`。
实际 GPU 数值、性能由既有统一 27B 设备队列覆盖。

| 条件 | 首 token / 总耗时 / 吞吐 |
|---|---|
| 修改前检查 52 B16 | 570.305596 ms / 3295.076353 ms / 见原收据 |
| 本次修改后 | 未上设备 |

未修改 benchmark、论文、设计或原始测量。生产和测试行数按最终提交与其
parent 分开统计，不把同期主线的删除记入本次改动。
