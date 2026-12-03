# 逐轮 profile 合入现有 trace

核对基线：`549167abf`（2026-12-03）。`ROLE_ROUND_PROFILE` 改由现有
`log::trace::positions()` 发布，保留原标签和全部九个字段。使用已有的 Cargo `trace`
feature（`tools/build.py --trace`）采集；没有新开关或第二个记录入口。默认构建不再
为每轮 profile 取 fill 增量、格式化文本或写入 ring。策略的 Observation 发布条件和
数值保持原样；既有分段计数仍按原来的设备完成和 owner 采样更新。

## 字段及来源

| 字段 | 保留的原始来源 |
|---|---|
| `instance / tokens` | owner candidate id / 本次 poll 的结果事件数 |
| `wall_ns / pass_ns` | owner 的 post→完成观察区间 / 同次绝对采样时间 |
| `fill_ns` | `Gpu::fill_since_post()` 对 `fill_base` 取差，来自 `ReadTiming.busy_ns_sum` |
| `copy_ns` | Step 的 `Busy.copy_ns` 加 `fill_since_post()` 返回的填充复制增量 |
| `kernel_ns` | GPU Program 完成的 `Completion.busy_ns` 累计 |
| `cpu_ns` | CPU Op 完成的 `Completion.busy_ns` 累计 |
| `wait_ns` | `Gpu::note_wait()` 累计 CPU Op 被 producer flag 阻塞的 owner 采样区间 |

生产来源：`os/engine/owner_loop.rs` 的完成分支、`os/engine/step.rs` 的
`Step::complete / Gpu::post_gpu / note_wait / fill_since_post`，以及
`os/model/experts/source.rs::Source::fill` 和 `os/disk/weights.rs::ReadTiming`。
原字段数组没有改变。`tokens` 是结果事件数，投机执行时不等同于输出 token ID 数。
分段与 wall、彼此可重叠，不能相加当作总耗时。零结果事件的完成 Step 仍可记录。

## 为什么使用 trace，而非 Observation 或统计快照

- 现有 trace 的 `positions(label, values)` 接受任意这类十六进制字段，直接复用
  `log::fields()` 和原 RAM ring。九个字段均为最大 u64 时，完整行含换行共 245 字节，
  可放入已有的 256 字节 `trace::LINE`，无需扩大存储。原有 trace 格式容量测试改为
  覆盖这条更宽的 profile，保留 Object 和 Commit 的原断言，没有新增测试。
- trace feature 默认关闭；在读取 fill 增量前判断已有的 `trace::ON`，关闭时直接
  跳过该记录。开启时采用现有 trace 在真正 role 上立即 flush 的行为；此次未改变
  trace 的 flush 语义，也没有将其设备开销作为默认构建的性能收益。
- `os/engine/policy.rs::Observation` 仅含 `tokens / elapsed_ns / busy_ns`。
  `Busy::total()` 合并了 GPU、Move copy、CPU，未包含 fill 和 flag wait；
  `Instance::observe()` 用它更新 Step 基线、tier cost 和策略，不发布另一条文本。
  因此保留此策略入口，不能由它重建五项分段。
- `os/server/serve.rs` 的 control stats 只导出 Instance 的
  id、instance、state、image、live，没有上述 timing 数据。
  `eval/counters.py::decode` 对历史 `engine_profile` wire 的解码不是当前生产者；
  基线 `os / models / kernel/role` 中没有该 wire 的写出入口。
  `round_profiles()` 读取的也是原 profile 标签，标签和字段仍保留。

本次没有修改 Image、场景或 benchmark 设置，没有删除原始日志。0.6B 短请求和 27B
并入下一次既有统一设备检查：默认构建观察原输出、完成数、TTFT/TPOT/吞吐和 fence
排空；逐轮分段通过已有 trace 构建采集。没有为本任务单独启动设备或重复测量，
没有改后设备数字，未先记加速。

## 验证

基线和改后 `os / models` 普通、kernel 四种 `cargo test --no-run --lib --tests`
均通过，真正 `x86_64-unknown-none` release role 默认和 trace 构建均通过。
普通/kernel 各 36 项 owner、策略、日志和 busy 计时聚焦测试与基线一致，均通过；
开启 `kernel,trace` 的 owner、日志共 30 项通过，既有 Python profile 解析两项通过。
测试函数数和测试行数未增加，生产 Rust 净减 1 行，Python 生产行数不变。
验证原始日志、逐项结果及基线对照保存在本任务的 Workspace evidence 目录。
