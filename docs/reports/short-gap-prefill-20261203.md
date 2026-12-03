# 短请求的末尾归一化和元数据写入，2026-12-03

本次从 `f34f7d4c1` 开始，只使用已有 profile 和源码定位工作，没有启动设备或重新测量历史场景。

## 已有设备数字

单位 ms；每种形状 5 个请求。历史与检查 52 的来源及全部逐请求记录保留在 [profile-20261202.md](profile-20261202.md)；检查 54、55 来自 `/workspaces/.agent-state/lanes/design-1129/test-runs.md` 的同号记录。本次代码尚未由这些检查覆盖。

| B1 输入/输出 | 历史 a885b9082 | 检查52 8aae79a99 | 检查54 71064735d | 检查55 71823c90c | 本次改后 |
|---|---:|---:|---:|---:|---|
| 64/1 | 2.279918 | 2.462475 | 2.508 | 2.381 | 未上设备 |
| 512/1 | 5.031843 | 6.101280 | 5.981 | 6.002 | 未上设备 |
| 1024/1 | 9.104856 | 11.893119 | 12.213 | 11.781 | 未上设备 |

检查52的 512/1024 准入入口至完成中位为 0.398641/0.660019 ms，GPU Program 中位为 4.775936/8.993760 ms，末输出至 flush 为 0.009657/0.013511 ms。历史收据没有 GPU/准备阶段字段，因此不将历史总差值分配给下列具体工作，也不把命令减少换算为 ms 收益。

## 实际删除的工作

`Forward::lower` 原来让 `final_norm` 使用整个 prompt 的 `rows`，随后 LM-head 只读取 `last_rows`。单请求只需要最后一个 hidden/residual 行；dense checkpoint 保存每层 K/V，不保存这些未读取的末尾归一化行。现在仍运行 Image 中的同一个 fused-add norm：单输出从该行的 hidden/residual 地址开始，行数为 1；多请求保持完整行表和 gather。未采样的中间 prompt 块省掉整个末尾 norm，后续块从 embedding 开始，已写 K/V 继续保留。其他层、attention、KV 写入、head、采样和 Step fence 沿用原路径。

| 单请求输入行 | 末尾 norm 原行数 | 现行数 | 省去行数 | 元数据省去的预先清零字节（position=0） |
|---|---:|---:|---:|---:|
| 64 | 64 | 1 | 63 | 1,808 |
| 512 | 512 | 1 | 511 | 14,352 |
| 1024 | 1024 | 1 | 1023 | 28,688 |

上表是参数/布局工作量。元数据以前先清零全部 payload，再覆盖 ids、positions、slots、lengths、indptr 和 context indices；现在直接写这些字段，仅清零 query-prefix/counter 区域。非零 context 还省去其已逐项写入的 indices 区域预清零。对齐填充不被 kernel 读取。输出地址和 metadata ABI 不变。

同时删除 dense seal 对同一个 slot 的第二次 alias 查询，以及不再读取的 ForwardConfig.max_sequences 和 Layout.decode_rows 副本。单输出的最后一行由固定 rows 决定，仍属于已有的模板形状；slot 交替、端口更新和 fence 路径不变。这些改动不需要重新发布 Image 记录。

## 验证和边界

保留现有测试数量。原 norm 命令流测试改用两种 ABI 的实际参数、地址、grid/block/shared 逐项比较，覆盖 1、16、64、128、512、1024 行、混合批次及未采样 4096 行；算子帧、矩阵选择等仍由现有 qwen3 测试覆盖。元数据测试继续从非零缓冲区检查 token、位置、KV indices、indptr、query prefix、counter 和缓冲区边界，并检查无需清零的对齐填充。

原始验证日志保留在 `/workspaces/.agent-state/coordinator/pod-agents/t-0146-short-gap-perf/evidence/`，分别记录改前、改后和最终发布版本；未覆盖原日志。`line-deltas-initial.json` 曾将仓库根 tests/ 路径算入生产，正确的逐文件生产/测试分类另存 `line-deltas-corrected.json`，保留初次记录。

普通/kernel 聚焦各 27 项通过；native 的 `actual_native_continuation4097`、`actual_native_decode5`、`actual_native_mixed` 在改前和改后均失败，没有新增失败。四种 os/models 的 `cargo test --no-run --lib --tests` 和真实 `x86_64-unknown-none` release role 构建均通过。

本次生产 Rust 净变化 0 行；测试净减 9 行，均在仓库根 tests/。设备请求仅加入既有 short-requests-modelos 队列；改后设备耗时为“未上设备”。是否覆盖剩余总差值，需后续设备记录给出，现有历史记录原样保留。
