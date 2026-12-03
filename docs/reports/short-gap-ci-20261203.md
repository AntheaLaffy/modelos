# 短请求 05:00 CI 的现有边界，2026-12-03

本次核对 `origin/main` 的 `459610349`，只解析已有收据，没有启动设备。前三次删除的 `2ba336c4b`、`f55da64ce`、`65a222fd7` 均已包含在本次指定的 `7e87b877c` CI 和核对版本中；末层删减和检查点映射复用没有另做一套。

## 两次原始记录

| 记录 | 模型源码 commit | framework commit | guest 日志 | ROLE_ROUND_PROFILE 条数 |
|---|---|---|---|---:|
| 历史短请求 | `a885b9082` | `bd30dc5ec` | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/guest/eval-boot.log`，404 行 | 0 |
| 05:00 CI | `7e87b877c` | `7e87b877c` | `/workspaces/modelos/jobs/bench-short-requests-modelos-1796274159417742699/guest/eval-boot.log`，88 行 | 0 |

CI 来源为 [20261203T050006Z-7e87b877c-modelos-g485.json](../../results/bench/20261203T050006Z-7e87b877c-modelos-g485.json) 的 `/scenes/1`，其中全部 15 条 `closed_loops` 与原 job 的 `done.json` 逐项相同。两次 guest 都是 small、32768 MiB、8 vCPU，固定在 CPU 0–7。源码身份取各自 `done.json` 的 `/configuration/build/source_identity/commit`，历史 framework commit 不当作模型源码 commit。

CI 的 `/configuration/build/runtime/cargo_features` 为 `[]`。`os/log/trace.rs` 的 `ON` 由 `feature="trace"` 决定，`os/engine/objects.rs` 的 `answer_batch` 仅在它开启时输出 `ROLE_ROUND_PROFILE`。因此这份 CI 的 wall、GPU、fill、COPY、CPU Op、flag wait 字段均缺失；历史日志也没有这些字段。下一批仅重复默认构建仍不会提供它们。

## 已有字段的逐请求拆分

下表单位 ms，各列是同形状全部 5 个请求的中位，不删首次请求。原始十六进制字段、日志行号、逐请求数值和 JSON pointer 保存在 [short-gap-ci-boundaries-20261203.json](../../results/short-gap-ci-boundaries-20261203.json)。这批次的数值与检查57 `cd30193d0` 分开记录。两批的全部短请求及 27B 中位数、每组样本数、job 和版本已分别列于 [05:00 CI 与 05:14 检查 57](ci-private-medians-20261203.md)，其中 CI in64/in512/in1024 延迟为 2.323992/6.080597/12.275789 ms；检查 57 为 2.490629/5.987940/11.855640 ms。下表历史值继续保留。

| B1 输入/输出 | 历史客户端 | CI 客户端 | CI−历史 | CI 首 token | CI 准入入口→完成 | CI 准入完成→framed | CI framed→flush | CI 客户端−guest入口至flush |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64/1 | 2.279918 | 2.323992 | +0.044074 | 2.290232 | 0.077805 | 1.905197 | 0.002351 | 0.348471 |
| 512/1 | 5.031843 | 6.080597 | +1.048754 | 6.035361 | 0.403322 | 4.742395 | 0.002878 | 0.493354 |
| 1024/1 | 9.104856 | 12.275789 | +3.170933 | 12.228077 | 0.613147 | 11.141466 | 0.003537 | 0.437811 |

每个请求以 session/request 配对 `ROLE_REQUEST_ADMITTED` 和 `ROLE_REPLY_FLUSHED`，并按原始请求顺序和形状对齐客户端记录。准入入口为 `received_ns`，准入完成为 `admitted_ns`，响应帧完成和 flush 分别为 `framed_ns`、`flushed_ns`。客户端减 guest 是耗时相减，没有相减两个时钟的绝对时间；它仍包含入口前处理、网络和客户端工作。各列中位数不要求相加相等。

1024/1 的客户端中位来自 repeat 1，该请求自身的分区为 0.725469（准入）+11.141466（准入完成至 framed）+0.004192（framed 至 flush）+0.404662（客户端减 guest）=12.275789 ms。这里第二项尚未分开准备、前缀收尾和 GPU；它没有被记为某个函数的耗时。全部 15 个请求的四项分区逐项加总均与其客户端耗时一致。

| 分段 | 历史值 | 05:00 CI 值 | CI−历史 |
|---|---|---|---|
| 准入 CPU elapsed | 缺字段 | 上表 | 缺字段 |
| owner post→完成观察 wall | 缺字段 | 缺字段 | 缺字段 |
| GPU Program 时间戳区间 | 缺字段 | 缺字段 | 缺字段 |
| fill / COPY / CPU Op / flag wait | 缺字段 | 缺字段 | 缺字段 |
| 完成观察→framed | 缺字段 | 缺字段 | 缺字段 |
| framed→flush | 缺字段 | 上表 | 缺字段 |

缺字段在 JSON 中保留为 null，不写成 0。历史有客户端总耗时，不能从它还原上述分段；下一次当前版本的诊断也不能补出历史的逐段差值。

## 对应代码路径与下一批需要的输出

准入段对应 `os/server/serve.rs::admit_body`，其中包含分词和准入。准入完成至 framed 对应 `os/server/stage.rs::pass_once` → `os/engine/owner_loop.rs::pass_once` 的 activation、poll/post → 模型执行 → `serve::drain` 的响应成帧；这一个现有区间覆盖多项工作，不能全部记成 GPU 或 CPU。

其中前次已定位的依赖仍在：activation 的 `Resident::poll` → `Gpu::service_prefix` → `Store::poll/advance`；`Instance::poll_prefix_publications` 等待 SAVE 的 COPY 和映射退休，Flight 保留时后续 post 不启动。05:00 日志有 `ROLE_PREFIX saved` 和 `save_cancelled`，包含字节数和在相邻准入/flush 之间的行序，但没有时间戳；request 字段在这些请求中均为 1，没有 session 或 ticket，不能凭它算 COPY 时间或跨请求归属。

下一整点统一 CI 的短请求诊断请求已登记在 Workspace 的 `test-requests.md`，保持原场景、输入、重复数、内存和绑核：

1. 使用现有 `tools/build.py --trace` 接线，保留 receipt 的 `cargo_features` 条件及全部 guest 原始日志，获取每个 round 的 `wall_ns/pass_ns/kernel_ns/fill_ns/copy_ns/cpu_ns/wait_ns`；同时保留已有 admission 和 flush 行。`eval/ci/device-bench.sh` 通过 `bench run` 重新调用 builder，`eval/bench/bench.py::build_command` 转发的是 scene 的 `build_options`；诊断批次应让实际生成的 builder 命令收到 `--trace`，只提前手工构建 trace 后照常运行默认场景会重新选择空 feature。trace 会输出其他诊断，记录该构建条件，不把它和默认构建混写。
2. 如要继续分开提交前区间，需要 guest 单调时钟下的关联边界：session、Handle、instance、Step/前缀 ticket；prefix SAVE 接受、COPY fence、映射退休、取消完成；实际 post 前后（分别覆盖准备/绑定/上传），以及完成观察。只在这些边界累计并输出，避免逐次 poll 的串口输出进入被测区间。
3. `pass_ns-wall_ns` 还原的是 owner pass 采样点，可能早于同一 pass 的准入，不能当作真实 post 调用时刻。GPU Program 的起点在 `Sequence::start_timing`，初始描述符/元数据上传在首次 compute 的时间戳之前；独立 prefix SAVE 也不在此区间。上述新增边界用于区分这些工作，不能用 `copy_ns=0` 排除它们。

本次没有根据缺失的分段改动执行代码，没有重新测量历史记录。尚缺的是历史到当前的逐段差值，以及由诊断明确支持的下一处重复工作；已把具体缺字段和所需输出交给下一批，而不是再次安排默认构建。

## 验证

发布检查基于 `e97d2cedf`，生产和测试源码与该版本相同；本次只新增报告和既有数据的计算结果，生产代码净变化 0 行，测试净变化 0 行。`os`、`models` 的普通/kernel 四种 `cargo test --no-run --lib --tests` 和真正 `x86_64-unknown-none` release role 构建全部通过。没有受改动的执行模块，未运行全套或设备测试。逐请求分区核对及全部构建原始日志保留在 Workspace 的 `coordinator/pod-agents/t-0537-short-gap-4/evidence/`，包括 `extract.py`、`data-validation.txt` 和 `publication-checks.json`。
