# net 合并交接（停止开发，不启动任务）
仓库 `yunwei37/modelos`：`handoff/net` 冻结于 `37e8c81`；分支 HEAD 仅增加本文。
代码：`af4eaf5` 是 Step flush、直接 DMA、稀疏 socket 和 CPU fixture；`11292a1` 是负载器有界 SSE 解析/完成时刻；`c5beb10`、`1774733` 是初版栈/CPU launcher。
Linux `yunwei37/linux`：`handoff/net` 的 `e59214da319a5f9f463ac095995f0a0b3cdc310f` 仅保存三处 fixture 注册钩子。
其祖先 `d3d1a85ae` 是独立 polled virtio；`cfee3a48e` 是批量通知/直接 DMA；`7c1f30458` 保持旧 copy-send 即时提交。未改 NVIDIA fork。
Linux 未跟踪的 `init/modelos_net_fixture/` 是 installer 生成的四份源码副本和 Makefile，逐份比对相同，不提交；由 canonical installer 重建。
新增交接提交不含日志、二进制、生成物或运行数据；既有 `8bfafbb`、`37e8c81` 是证据提交，不作代码 cherry-pick。
保留 `serve/net/{net.h,src/lib.rs,Cargo.toml,Cargo.lock}` 与 Linux `drivers/modelos-net/`；owner 每 Step 全部 write 后仅一次 `mos_net_flush(now_ns)`，背压/ACK/重传仍需 poll。
已验证：同 guest 512 rps，双方 5076 请求/649728 token 精确；Linux/polled 发送 1368/1864 ns/token；5% loss 600 请求精确。
未完：无合格饱和率；固定 IP 曾耗尽 host 临时端口（现已隔离子网），并行 guest 又令高载派发超 100 us；需合并后安静 CPU 窗口。生产 owner 集成由 serve 合并确认。
下面在合并后的唯一仓库根目录执行；只列复现命令，本次不运行。需现有 Rust source、LLVM、flex/bison/libelf、text-aot/libmodelos-text、tokenizer、原始 corpus、KVM/tap/vhost 权限。
```sh
cd /workspaces/repository
export PATH=/workspaces/net/tools/root/usr/bin:/workspaces/serve/toolchain/usr/lib/llvm-19/bin:/workspaces/serve/toolchain/usr/bin:$PATH
export BISON_PKGDATADIR=/workspaces/net/tools/root/usr/share/bison
export LD_LIBRARY_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MAKEFLAGS='HOSTCFLAGS=-I/workspaces/serve/toolchain/usr/include HOSTLDFLAGS=-L/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu'
K=/workspaces/merged-net-linux; O=/workspaces/merged-net-checks; mkdir -p "$O"
git -C /workspaces/src/linux-serve worktree add --detach "$K" 7c1f30458e7fe78dfee9458cdc60abce4a489a44
bash serve/net/build-fixture.sh "$K" "$O/polled" polled
bash serve/net/build-fixture.sh "$K" "$O/linux" linux
bash serve/eval/loadgen/build.sh "$O/loadgen"
/workspaces/venvs/perf-sglang/bin/python serve/net/prepare-corpus.py --source /workspaces/serve/eval-sglang-best-r1/reference-corpus.jsonl --tokenizer /workspaces/models/qwen3-0.6b/hf/tokenizer.json --output "$O/corpus.jsonl"
for v in linux polled; do python3 serve/net/run-fixture.py --kernel "$O/$v/arch/x86/boot/bzImage" --output "$O/check-$v" --corpus "$O/corpus.jsonl" --loadgen "$O/loadgen" --rate 512 --duration 10; done
python3 serve/net/run-fixture.py --kernel "$O/polled/arch/x86/boot/bzImage" --output "$O/loss" --corpus "$O/corpus.jsonl" --loadgen "$O/loadgen" --rate 64 --duration 10 --loss 5
python3 serve/net/audit.py "$O/polled" --stack "$O/polled/stack/net-stack.o"
python3 serve/eval/loadgen/smoke.py "$O/loadgen" --output "$O/client-smoke"
```
构建脚本要求 Linux HEAD 等于 sources.env 的 7c1f30458 pin；handoff 的钩子与 installer 写入相同，供协调者统一合并，不能直接把新 HEAD 填入旧脚本绕过校验。
测试覆盖：真实 TCP/SSE 精确 IDs/text、重连/固定槽复用、部分写/背压、loss 重传；audit 检查 NET/INET 关闭和四组 Linux 网络符号消失；smoke 检查错 token/短流/拆包及三种客户端协议。
合并先将 `serve/net/{fixture.c,install-fixture.py,build-fixture.sh,run-fixture.py,prepare-corpus.py}` 的必要测试语义接入唯一 eval/CPU fixture，再删这些 lane 专用入口，禁止并行维护两套。
`serve/net/build.sh` 接入统一 Kbuild 后删独立入口；`serve/eval/{guest.py,loadgen/}` 保留为唯一 launcher/负载器，net 不再分叉。
删除 Linux `init/modelos_net_fixture/` 的重复源码副本（只允许构建时生成），以及 `/workspaces/net/{make.sh,final-sweep.py,quiet-knee.py,pinned-sweep.py,clean-sweep.py,pinned-sweep.py}` 临时编排；生成输出/日志不进代码合并。
历史 `serve/net/results/`、REPORT.md 仅作证据，不能把失败探测曲线当饱和上限；本次没有重跑任何测试或作业。
`/workspaces/worktrees/net` 和 `/workspaces/net/linux` 推送后移除，无 worktree 需保留；外部工具/资产缓存仍可供上述命令使用。
