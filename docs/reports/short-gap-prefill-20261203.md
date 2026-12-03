# 短请求的末尾归一化和元数据写入，2026-12-03

本次从 `f34f7d4c1` 开始，只使用已有 profile 和源码定位工作，没有启动设备或重新测量历史场景。

## 已有设备数字

单位 ms；每种形状 5 个请求。历史与检查 52 的来源及全部逐请求记录保留在 [profile-20261202.md](profile-20261202.md)；检查 54、55、56 来自 `/workspaces/.agent-state/lanes/design-1129/test-runs.md` 的同号记录。检查56包含 `2ba336c4b`，也包含其后的其他主线提交。

| B1 输入/输出 | 历史 a885b9082 | 检查52 8aae79a99 | 检查54 71064735d | 检查55 71823c90c | 包含2ba的检查56 4108898a6 |
|---|---:|---:|---:|---:|---|
| 64/1 | 2.279918 | 2.462475 | 2.508 | 2.381 | 2.448 |
| 512/1 | 5.031843 | 6.101280 | 5.981 | 6.002 | 6.038 |
| 1024/1 | 9.104856 | 11.893119 | 12.213 | 11.781 | 11.892 |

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

本次生产 Rust 净变化 0 行；测试净减 9 行，均在仓库根 tests/。设备请求仅加入既有 short-requests-modelos 队列；后续检查56的设备耗时见首表；该检查包含其他主线改动。现有历史记录原样保留。


## 最后一层的输出投影和 FFN

后续检查从 `86818054e` 开始。最后一层在写完全部 K/V 后，单输出请求只需要最后一行的 output、post_norm、gate_up、activation、down；这五项现在分别由 64/512/1024 行缩为 1 行，各少 63/511/1023 行。三次矩阵运算使用原 recipe 已有的单行 GEMV，两个 norm ABI 和 SiLU 沿用原参数布局。未采样的中间块省掉这些末层尾部计算；多输出批次继续处理完整行表。全部层的 K/V、其他层的计算、head、采样和完成 fence 保留。

元数据准备直接在 seal 的原调用点序列化并绑定八个地址，删除单调用方 prepare_in；上传的源、目标、长度、release fence 和元数据 ABI 保留。本次不改 Image 或 benchmark 设置。原末尾 norm 测试迁入已有 Qwen fixture，复用同一 Forward 构造，并扩展对三次末层 GEMV、post-norm、SiLU 和完整 K/V 行数的核对，测试总行数减少。

改前检查55（`71823c90c`）的 64/1、512/1、1024/1 中位为 2.381、6.002、11.781 ms；刚完成的检查56（`4108898a6`，包含上轮 `2ba336c4b`）为 2.448、6.038、11.892 ms。本次末层删减改后：**未上设备**。历史 `a885b9082` 分别为 2.279918、5.031843、9.104856 ms；原收据没有对应 GPU/CPU/COPY 分段，末层省去的行数不换算为设备耗时，也未给约 2.68 ms 的 1024/1 总差值指定分段归属。

本次原始主线对照、修改后测试和构建日志保留在 `/workspaces/.agent-state/coordinator/pod-agents/t-0238-short-gap-2/evidence/`；静态工作量见 `work-geometry.json`。设备请求仅并入既有短请求队列。

检查56的原日志分段如下（ms，各形状全部5次取中位，列间可重叠，不能相加）。逐请求字段、来源行及原配置入口见 [short-gap-profile-20261203.json](../../results/short-gap-profile-20261203.json)。GPU Program 包含内部 COPY；fill/copy/CPU Op/flag wait 均记录为0，不据此省略 CPU 准备或 COPY 工作。

| 输入/输出 | 准入入口→完成 | 准入完成→输出观察 | profile wall | GPU Program | 输出观察→flush |
|---|---:|---:|---:|---:|---:|
| 64/1 | 0.085108 | 1.907779 | 2.001494 | 1.882080 | 0.009851 |
| 512/1 | 0.435569 | 4.829977 | 5.275152 | 4.798336 | 0.011439 |
| 1024/1 | 0.704763 | 10.730757 | 9.027803 | 8.991520 | 0.014746 |

发布前 `549167abf` 加本次改动的四种 os/models no-run、真实 x86_64-unknown-none role 构建通过；普通/kernel 的 Qwen 参数、元数据、execution 和双槽重放各30项通过。此前两种配置的原生执行各3通过、3项与主线同名同位置失败（continuation4097/decode5/mixed），没有新增失败。生产 Rust 净减18行，测试净减12行；未启动设备。


## 检查56的提交前区间与检查点映射复用

本轮基于 `56d3fb4fa`，只读已有检查56和历史收据，没有启动设备或重跑场景。新计算保留在 [short-gap-boundaries-20261203.json](../../results/short-gap-boundaries-20261203.json)，逐请求保留全部5次及原日志行。原始纳秒字段仍见前一份 JSON。

`posted_at` 可以由 `pass_ns - wall_ns` 还原。它是提交所在 owner pass 的采样时间，采样早于该 pass 的 activation、准备和 GPU post；首次请求可能在同一 pass 准入，因此 `posted_at - admitted_ns` 可以为负。不能把这个差值统一解释为 CPU 准备时间。

检查56的 in1024 后四次均在准入后经过其他 pass 才提交。每次准入和对应 profile 之间都有一条已接受前缀复制的收尾记录：`consumed=0x3ff`、`bytes=0x6fe4000`（117,325,824 字节），来源分别为 guest 日志88、92、96、100行。记录本身没有起止时钟。所有请求保留如下，单位 ms：

| repeat | 准入入口→完成 | 准入完成→post pass采样 | wall | GPU区间 | 输出观察→flush | 客户端总耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.984030 | -0.989956 | 11.146370 | 8.998848 | 0.017300 | 11.606520 |
| 1 | 0.781905 | 1.768616 | 9.027051 | 8.988704 | 0.012765 | 11.971788 |
| 2 | 0.704763 | 1.700565 | 9.030192 | 8.991776 | 0.014746 | 12.047793 |
| 3 | 0.668091 | 1.699189 | 9.021714 | 8.985664 | 0.015142 | 11.892495 |
| 4 | 0.654272 | 1.714769 | 9.027803 | 8.991520 | 0.014531 | 11.875475 |

对应的执行顺序是 `server::stage::pass_once` 准入，再由 `owner_loop::pass_once` 的 activation turn 调用 `image_activation::lifecycle::Resident::poll` → `Gpu::service_prefix` → `Store::poll/advance`。前一个 Flight 在 `Instance::poll_prefix_publications` 等待 SAVE 的 COPY fence 和临时映射退休；`owner_loop::post` 在 Flight 仍在时返回0，之后才可提交下一请求。`Store::finish_save` 写出上面的收尾记录。`/flush_cache` 通过同一 Store 的 invalidate/cancel 路径保留已接受复制直至 drainage。这给出了提交前区间内的具体依赖路径；现有记录没有把其中 COPY、MMU、owner轮询和其他 CPU 工作分别计时，不能给各函数各分配一段毫秒数。

repeat3正好是本组客户端中位请求，可按它自己的时钟边界核对总数：0.668091（准入）+1.699189（准入后至post pass采样）+9.021714（wall）+0.015142（观察后至flush）+0.488359（客户端减guest入口至flush）=11.892495 ms。wall内的GPU区间为8.985664 ms，两者相差0.036050 ms。末项包含入口前处理、网络及客户端工作；它没有被归为CPU耗时。首次请求的负区间保留，不套用后续请求的分段解释。

GPU区间的另一处边界是 `Sequence::start_timing`：初始元数据/描述符 COPY 先发生，首次 compute前才记录起点；后续 Program COPY可以在区间内。因此此前表中“GPU Program包含内部COPY”不包含初始上传，也不包含独立的prefix SAVE。fill/copy/CPU Op/wait为0的字段不能用来排除上述工作。

历史 `a885b9082` 的 in1024 中位9.104856 ms和检查56的11.892495 ms相差2.787639 ms；历史guest日志没有相应准入、post、GPU或flush字段。当前约1.7 ms的提交前区间已定位到上述依赖路径，但这份历史记录无法支持“历史到当前的2.787639 ms全部来自该区间”的逐阶段归因。没有为补齐这些字段重测历史场景。

重复工作删除：dense checkpoint原来每次从全量submission Mapping列表按reservation的ObjectId定位KV首extent及后续extent；`checkpoint_layout`的full/prefix选择和实际`checkpoint`编码都走这次查找。activation已经通过`Resources::kv_mapped`构造完整的KV `MappedRange`，包括多extent和增长后的tail，并将它绑定到`NativeInputs::kv`；检查点现在直接借用它。Hybrid也复用同一运行时持有的`Rounds::state`，原共同查找包装及其Mapping参数一起删除。生效范围是检查点的CPU投影；COPY区域、schema、Version、复制/映射fence及已接受工作的所有者保持原有实现。生产Rust净减17行；没有把查找减少换算为设备毫秒数。

现有bound-Image夹具原先在投影前把非零位置的成功Commit预期为valid=0，并把合法RESTORE投影预期为State错误；与当前主线的Commit及投影行为不符。这里只更新这两个原断言，让现有测试实际执行SAVE、SAVE_PREFIX和RESTORE投影，不添加测试，测试净减1行。原始基线失败和修改后的结果分别保留。

本轮改前设备数字仍为检查56：64/512/1024的客户端中位2.448317/6.038414/11.892495 ms。包含 `f55da64ce` 的后续统一检查数字尚未写回，本轮改后**未上设备**。请求仅加入既有短请求队列。


最终四种 os/models 普通/kernel 的 `cargo test --no-run --lib --tests`、真实 `x86_64-unknown-none` release role 构建通过。普通/kernel 的bound-Image检查点、重复请求重放和execution聚焦分别共9项通过。此前完整聚焦记录每种配置另有dense snapshot的2通过/1原有失败，失败名为`pending_writer_foreign_mapping_and_short_buffers_cannot_project_state`，与主线相同；hybrid snapshot的7项原有忽略保持。没有新增失败或新增测试。

最终构建验证基于 `b9df89cc8` 加本次改动；提交前最后rebase仅包含CI、评估脚本、报告和结果文件，os/models/tests/kernel/tools逐路径未变化。原始基线、各阶段构建/测试日志及对照保留在 `/workspaces/.agent-state/coordinator/pod-agents/t-0337-short-gap-3/evidence/`，包括`publication-checks.json`、`publication-comparison.json`、`last-rebase.json`和`line-deltas.json`。生产Rust由83,593减至83,576，净减17行；仓库根测试净减1行。
