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

## 检查 54–56 的已有设备结果回填

`b657b4368`、`302f43692`、`dcdb091d7` 都在检查 55 和 56 的源码链上。
下面是多个提交合在一起的场景结果，不归因到单个提交；前文“未上设备”
保留为提交当时的状态。沿原 small profile、8 vCPU、32768 MiB，out128，
每组五批，B16 完成 80/80，B1 每组 5/5。没有为回填启动设备。
逐批字段、客户端数值及原 job 路径见
[27b-check54-56-profile.json](../../results/27b-check54-56-profile.json)。

| 检查 / commit | 形状 | 总耗时 ms | 首 token ms | tok/s |
|---|---|---:|---:|---:|
| 54 / `71064735d` | B1 in128 | 1777.091 | 60.103 | 72.0 |
| 55 / `71823c90c` | B1 in128 | 1797.985 | 58.279 | 71.2 |
| 56 / `4108898a6` | B1 in128 | 1797.637 | 58.591 | 71.2 |
| 54 / `71064735d` | B1 in2048 | 1959.554 | 195.510 | 65.3 |
| 55 / `71823c90c` | B1 in2048 | 1977.394 | 189.419 | 64.7 |
| 56 / `4108898a6` | B1 in2048 | 1981.695 | 190.120 | 64.6 |
| 54 / `71064735d` | B16 in128 | 3298.456 | 571.742 | 620.9 |
| 55 / `71823c90c` | B16 in128 | 3345.465 | 574.355 | 612.2 |
| 56 / `4108898a6` | B16 in128 | 3338.962 | 567.348 | 613.4 |

B16 的额外耗时主要出现在首输出之后。按每批累计后取全部五批中位，
两个 prefill round、127 个 decode round 都保留，未除以 16：

| 边界 ms | 检查54 | 检查55 | 检查56 |
|---|---:|---:|---:|
| 准入完成→首输出观察 | 431.295578 | 428.421936 | 428.335634 |
| prefill ΣGPU Program | 271.785536 | 264.855104 | 265.256736 |
| 首→末输出观察 | 2727.564423 | 2772.553899 | 2771.891790 |
| decode Σwall | 2587.079339 | 2627.016978 | 2629.859650 |
| decode ΣGPU Program | 2582.571456 | 2619.377312 | 2620.800928 |
| 逐批 decode Σwall−ΣGPU | 3.205899 | 7.693967 | 7.556322 |
| 末输出→flush | 1.448689 | 1.507764 | 1.485482 |
| 客户端首token−guest入口至首输出 | 140.432591 | 145.908588 | 141.327988 |

54→55 总耗时差 47.008917 ms，首→末输出观察差 44.989476 ms；
decode GPU Program 累计差 36.805856 ms。现有 Program 时间戳没有逐
kernel/COPY 分段，不能再把这 36.805856 ms 分给某个 kernel 或补丁。
fill/copy/CPU Op/flag wait 原字段均为 0；这些区间与 wall 可重叠，
0 不代表没有 CPU 准备或 Program 内 COPY。各列独立取中位，不能相加。

metadata 的独立字段 COPY 每条都通过 `CopySlot` 发 CE release/acquire。
它们位于 `Sequence::start_timing` 之前，因此不归入上述 GPU 增量。
本次把固定表区合并传输，删除字段逐条发布和重复计数字段；输入的三块
padding/位置数据及实际 KV 列表仍各自传输，表区包含完整 launched valid
mask。每轮五条 COPY，仍使用同一 Program、动态端口和真实 Step fence。
这是命令数量的变化，本次代码尚无设备性能数，交既有 27B 队列记录。


主机既有 MTP 录制用例的 2/3 target rows、64-token KV 池中，target
metadata 从 20 条、2796/2804 bytes 改为 5 条、36848/36852 bytes；
整块旧 metadata 为 130908 bytes。这里明确用较大的表区传输换掉 15 次
独立 CE 完成等待；token planes 和实际 KV 列表仍未按最大容量上传。
这些是主机命令和字节数，没有换算成设备加速。


本次四种 os/models 普通/kernel `cargo test --no-run --lib --tests`
及真实 `x86_64-unknown-none` release role 构建全部通过。普通/kernel
的既有 MTP 各 8 项、metadata 各 7 项、prompt 各 4 项均通过，与改前
同名结果一致，无新增失败。生产代码净减 10 行，测试净变 0 行。
原始验证和逐批 profile 字段保存在
`/workspaces/.agent-state/coordinator/pod-agents/t-0346-27b-check55-b16/evidence/`。

## 05:00 CI 与 05:14 检查 57

后续两批的 B1 in128、B1 in2048 和 B16 in128 各 5 个样本，其延迟、首 token、吞吐中位数、job 与版本分别保留在 [两批完整记录](ci-private-medians-20261203.md)。CI 为 `7e87b877c` / run 47039332097；检查 57 为 `cd30193d0`。CI B16 为 3329.320905 ms / 565.255236 ms / 615.140462 tok/s；检查 57 B16 为 3334.654413 ms / 565.711554 ms / 614.156595 tok/s。前文检查 52–56 及历史最优继续保留；没有为补记重跑场景。

## Decode Program 内的重复答案搬运

以 `20d7624f4` 审计检查 54→55 的 decode GPU Program 累计增加
36.805856 ms。已有计时仍只有整段 Program，不能把这段差值分给某个
kernel/COPY，也没有为归因另起设备。上述 metadata COPY 的位置不变。

`qwen3/execution/mtp.rs` 的 target 先将 ArgMax 答案写入 bank 0。
没有 verification 时，一行就是一个 Request，输出已经按请求排序；
但随后每个已到输出阶段的 Request 仍执行一次 `next` fragment，调用
原始 embedding gather，把同一个 token 搬进 NEXT_BANK。prime ids
直接读 bank 0，second ids 读 PRIME_BANK；这些非验证的 `next` 搬运只为
Step 返回值另造一份答案。`Flight::collect` 也直接读取 bank 0。

这条尾部路径位于第一个 target kernel 之后、`Sequence::finish` 的尾
QMD acquire 和结束时间戳之前，属于现有 GPU Program 计时。内部的
FP8 workspace reset、采样 semaphore reset 和 MTP hidden/state 保存
各有原始 kernel 或 checkpoint 读者，这次保留它们。没有新增时钟或
采集路径，也没有把 CPU 准备时间算到 GPU 中。

修改让非验证 Step 直接引用 bank 0，删除对应的 `next` gather；验证
仍通过原始 embedding 从接受列选择最后一个 token，写 NEXT_BANK 后
作为 Step 返回值。COPY、draft handoff、状态保存、时间戳和最终 fence
仍沿同一 Program。B16 的每轮非验证 decode 少 16 次 kernel launch，
127 轮合计少 2032 次；这是静态命令数，没有换算为设备毫秒收益。
旧检查两版都存在这条搬运，不能称它解释了 54→55 的全部增量。

普通/kernel 两种配置的聚焦测试各 8 项通过，四种 os/models no-run
编译和实际 `x86_64-unknown-none` release role 构建通过。原有录制用例
同时检查非验证 decode、prefill 不再写 NEXT_BANK，以及验证仍写接受列，
并保留双 slot 重放和模拟输出对照；生产 Rust 净减 1 行，测试净变 0。
原 Image 尚缺此前提交的新 shape 声明，直接跑有两项入口失败；与改前
一致复用已留存的当前 metadata fixture 和原始模块后，聚焦测试全部通过。
设备数字交下一既定 CI 批次回填，不改 benchmark 或 kernel。原始日志位于
`/workspaces/.agent-state/coordinator/pod-agents/t-0652-27b-b16-decode/evidence/`。

## Real RQ trace follow-up

The existing hourly RQ4 27B AgentX/W2 job now selects the existing `--trace`
builder feature through its generated scene. No fixed-shape B16 or short-request
window is added. `ROLE_ROUND_PROFILE.batch` records the batch that actually ran;
B16 decode means `batch=0000000000000010` with all sixteen linked
`TRACE_REQUEST` rows carrying `prefill=0`; mixed batches retain their per-row
phase rather than being labelled pure B16 decode. If that membership does not occur in the real traffic, the receipt
has no new B16 observation. The historical 36.805856 ms remains tied to checks
54/55; this wiring supplies no new device number or attribution for it.

The profile and each request row share `(instance, step)`, retaining the actual
Step ID across prefix COPY publication. The row includes session/request/handle,
input position and posted row count; its session/request joins the existing
admission and flush records. Actual runtime `cargo_features` and requested
`build_options` are retained in the suite job receipt; the original `inputs.json` and `done.json`,
guest serial stream and per-window client logs remain in its `raw_data` directory.
Trace values are hexadecimal and intervals overlap. No historical scene was
rerun and no device was started for this change.
