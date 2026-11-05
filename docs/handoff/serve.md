# serve 合并交接

- 唯一继续合并的分支：本仓库 `handoff/serve`；最终文件保留 `0f33232` 的最新 M1，实现不回退到旧 worktree。
- 已发布核心：`03fc0ae` 修复捕获 FIFO 完成计数器；`03411bd` 是 B24/B48 完整文本与 128-token 前缀里程碑；`a634993` 是 recorder 有界回收环；`1b5f7f4` 增加捕获打包/清理与 1024-token 门槛。
- 归档提交（仅供取差异，已经由 ours merge 收入本分支历史）：`4aad7dc` 原 generic/对象桥/捕获工具；`7a02f5c` launch-finish 可选控制；`eced850` resident/grouped 实验。它们不是三个继续开发的实现，不能整树覆盖最新 M1。
- Linux fork `yunwei37/linux:handoff/serve` → `5f587cf1281b1d30a411dd08c3420bcf2873414c`：早期 ring-0 decoder/轮次与计时；tree 无未提交源码，未跟踪的 `drivers/modelos-nvidia` 仅为符号链接。
- NVIDIA fork `yunwei37/open-gpu-kernel-modules:handoff/serve` → `b8b6a51`：把实际使用的私有 RM overlay 中 `os-interface.c` 的 TSC 频率查询改动归档；其余源码与 `3751c479` 相同。
- 共享 checkout 的 GPU-L1 构建/launch/throughput 源码与 origin/main 已逐文件比对相同；不重复提交。perf、megakernel、GPU-L2 和其运行数据未动。
- 保留 `/workspaces/src/linux-serve`：它是 Linux common Git 主目录，core/net 的 worktree 依赖其对象库；其余三个 serve worktree 与本交接 worktree 推送后移除。

构建命令仅供合并者执行，本次交接没有构建、测试或启动作业；以下依赖仍在 PVC，OUT 必须是新目录。
```sh
export PATH=/workspaces/serve/toolchain/usr/lib/llvm-19/bin:/workspaces/serve/toolchain/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu C_INCLUDE_PATH=/workspaces/serve/toolchain/usr/include:/workspaces/serve/toolchain/usr/include/x86_64-linux-gnu LIBRARY_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu
git -C /workspaces/src/nvidia-modelos switch handoff/serve
export TMPDIR=/workspaces/serve/tmp CARGO_HOME=/workspaces/serve/cargo-home MODELOS_TEXT_SOURCE="$PWD/serve/cpu-text" MODELOS_NVIDIA_SOURCE=/workspaces/src/nvidia-modelos
export OUT=/workspaces/serve/merge-build-NEW BASE=/workspaces/serve/m1-chunk-runtime-r3/image; mkdir -p "$OUT"
MODELOS_OWNER_HTTP=0 MODELOS_TEXT_RUNTIME=/workspaces/serve/m1-prefix-runtime-r1/text bash serve/gpu-l1/generic/rebuild-runtime.sh "$OUT/threaded" "$BASE"
MODELOS_OWNER_HTTP=1 MODELOS_TEXT_RUNTIME=/workspaces/serve/m1-http-r1/runtime bash serve/gpu-l1/generic/rebuild-runtime.sh "$OUT/owner" "$BASE"
```
该构建复用同一 opaque memory.bin，GPU 程序不重新编写；新构建须重新过门槛。B24/B48 重建时将 BASE 改为 `/workspaces/serve/m1-buckets-runtime-r9/image`。
以下精确命令复用已通过的不可变产物；runner 内部使用共享 `serve/eval/guest.py` 和 GPU flock，输出目录须新建且一次只能排一个。
```sh
/workspaces/venvs/perf-sglang/bin/python serve/eval/owner.py submit --image /workspaces/serve/m1-prefix-runtime-r1/owner --control /workspaces/serve/m1-prefix-runtime-r1/threaded --output /workspaces/serve/merge-prefix-NEW --closed-shapes 128/128/1 512/128/1 --closed-only --prefix-tokens 128 --text-reference /workspaces/serve/m1-chunk-runtime-r3/owner/text-reference.json
/workspaces/venvs/perf-sglang/bin/python serve/eval/owner.py submit --image /workspaces/serve/m1-buckets-runtime-r9/owner-fifo --control /workspaces/serve/m1-buckets-runtime-r9/threaded-fifo --output /workspaces/serve/merge-buckets-NEW --closed-shapes 128/128/24 128/128/48 --closed-only --text-reference /workspaces/serve/m1-buckets-http-r3/oracle/text-reference.json
```
- 合格边界：Qwen3-0.6B BF16、捕获的调优 SGLang 生产 kernels；热机完整文本 HTTP/SSE/TCP，含客体分词/反分词，排除冷恢复；均是 M5 前诊断。具体结果见 `docs/gpu-serve/status.md`。
- 未完成：合并全桶镜像与 1024-token 前缀的 native 完整门槛；`m1-family-capture-r2` 是停止开发前的捕获，不能当作已合格服务。M3/M4/M5 与此 owner 的整合也未完成。
- 已知限制：单条 immutable prefix cache，非 radix；helper 空闲自旋，CPU 成本回退；idle 仍有慢样本；重复输入 open-loop 是功能诊断，不能作为最终容量或 SLO 优势。
- `a634993` 环回绕仅有 CPU 实际 fault/trap 验证；完整合并捕获的后续资格未完成。`1b5f7f4` 新自动打包/清理及 1024-token client 尚未完整运行，不能标为已验证。
- 合并中删除旧 AlpinDale/DPS/手工 provider 服务入口及 `serve/gpu-l1/{launch,throughput}/` 的旧构建/测量控制（本次只归档，未删除）。
- 统一 runner 后删除 `generic/{enqueue.py,stock-http.py,linux-prepare.py,linux-server.c,account-net.py}` 与 production 的独立 QEMU guest/旧 cold/tails runners；把仍需的功能收进 `serve/eval/`，不能再保留多套启动框架。
- `production/build.sh`、`engine.h`、`batch-engine.h`、`shared-engine.h` 是被替代的手工服务；保留真正复用的 `production/boundary.py`、输入选择和 split-plan 工具。先迁移 CLI 对旧 runner 的调用再删入口。
- 保留一个 capture/compile/install + owner 服务；`resident.py` 和 grouped launch 为未合格实验，应从生产入口移除；FIFO 观察/原始提交和已通过 DMA 路径保留。
测试命令（本次未运行）：
```sh
cargo test --manifest-path serve/core/Cargo.toml --lib
python3 -m py_compile serve/eval/{guest,chunks,owner,owner-client}.py serve/gpu-l1/generic/{capture,compile,install,family-hook}.py serve/kernels/{image-stream,image-recorder.patch}.py
```
- 上述对象/Step/memory 测试覆盖在途预算改变、延期 prefix 发布、flush、取消与 fence 生命周期；owner client 检查所有完整 token 和最终文本、取消、arena drain，不能降低门槛。最终压测统一使用 `serve/eval/loadgen/`，旧 Python arrival generator 删除。
