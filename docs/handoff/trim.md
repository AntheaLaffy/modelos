# trim 合并交接（停止开发；以下命令仅供复现，本次不执行）
- ModelOS `handoff/trim`：`9eebe4b` 保存 `kernel/gpu/` 六个未资格化的适配器/构建器/runner；基于 `a634993`，本文件是随后提交。
- Linux fork `handoff/trim`：`877a9dddb` 保存全部 15 个改动；GPU Kbuild 入口、异步 CPU mailbox、EFI RSDP、PAT/MMIO 与格式化；基于 `1a79786e4`。
- 已通过的 CPU 底座：ModelOS `25d8f25`（报告 `06146b6`）+ Linux `1a79786e4`；27 项 core 测试、真实 TCP 精确流、RAM 搬移/变角色、idle/NMI、六类坏 Image。
- 最终 CPU 轮：32 GiB、5% loss，84/84 编译生成器流 + 8 条直接流，11776 tokens；GPU handoff 改动不继承这项资格。

## 已通过版本的精确复现命令
在包含上述提交的 ModelOS 仓库根目录运行；保留的 tokenizer/oracle/AOT/loadgen 是 Workspace 输入，不在 Git。
```sh
git clone --depth 2 --branch handoff/trim https://github.com/yunwei37/linux.git /workspaces/trim/linux
git -C /workspaces/trim/linux checkout --detach 1a79786e4e41aa991de2d6745a33e135980dea7e
mkdir -p /workspaces/trim/cpu-source
git archive 06146b6 | tar -x -C /workspaces/trim/cpu-source
cd /workspaces/trim/cpu-source
export PATH=/workspaces/trim/toolchain/usr/bin:/workspaces/serve/toolchain/usr/lib/llvm-19/bin:/workspaces/serve/toolchain/usr/bin:$PATH
export BISON_PKGDATADIR=/workspaces/trim/toolchain/usr/share/bison
export HOSTCFLAGS=-I/workspaces/serve/toolchain/usr/include HOSTLDFLAGS=-L/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu
ROLE_BUILD=/workspaces/trim/repro-build ROLE_TOKENIZER=/workspaces/models/qwen3-0.6b/hf/tokenizer.json ROLE_ORACLE=/workspaces/hw/eval-image/text-reference.json ROLE_TEXT_RUNTIME=/workspaces/trim/build/init/modelos_role kernel/build-role.sh
python3 kernel/test-role.py /workspaces/trim/repro-build/arch/x86/boot/bzImage /workspaces/trim/repro-check --oracle /workspaces/hw/eval-image/text-reference.json --disk /workspaces/trim/repro-build/init/modelos_role/image.raw --loadgen /workspaces/trim/final-pinned/loadgen --duration 10 --loss 5 --memory-mib 32768
python3 kernel/test-role-image.py /workspaces/trim/repro-build/arch/x86/boot/bzImage /workspaces/trim/repro-build/init/modelos_role/image.raw /workspaces/trim/repro-rejection
CARGO_TARGET_DIR=/workspaces/trim/repro-tests cargo test --manifest-path serve/core/Cargo.toml
python3 kernel/conformance.py /workspaces/trim/repro-build --label cpu-repro --json /workspaces/trim/repro-conformance.json
```
`test-role.py` 检查输入/输出 ID、最终文本、逐 token SSE、vhost/affinity、对象迁移、角色、idle、NMI；`test-role-image.py` 检查 CRC/重叠/非 RAM/映射边界/无盘；memory.rs 六项测试在 cargo suite 内。

## GPU 状态与未完成项
- 最新 GPU 仅链接成功：`/workspaces/trim/gpu-build/arch/x86/boot/bzImage`，SHA256 `3701a8b6768297893671a5bfa7179fcaa2a9b559820f1ff04991de3e71b1e162`；不是启动/HTTP/token 资格。
- 先前无 EFI stub 的 UEFI CPU 启动失败；增加 ACPI/EFI_STUB 后只完成构建，未复测。新 mailbox/PAT/MMIO/formatter 也未做 CPU 回归。
- GPU 未运行、未排队；B1/B64、64/1、512/1、当前 Image pair、cold 与 GPU conformance 全部未完成。
- `build.py` 依赖 hw 的 `generic64-boot-build`/`generic64-core`/plan、`http-components.json` 和原 payload；拷贝旧 Rust bridge、通过字符串改写平台，尚非可维护的统一构建接口。
- 手工 GPU 构建命令：在本分支根目录使用上面 toolchain 环境，Linux 切回 `handoff/trim`，执行 `python3 kernel/gpu/build.py`；`--code-only` 依赖已有磁盘，不能验证输入新鲜度。
- 未验证 runner 命令为 `python3 kernel/gpu/run.py submit /workspaces/trim/UNIQUE`；会启动 GPU pair/5 组 cold，不应在合并停工期执行；没有通过结果可引用。
- `/var/tmp/modelos-disk-tier/trim/image.raw` 是唯一 GPU 磁盘，build 内只有 symlink；原始结果/构建均留在 `/workspaces/trim/`，未加入此次提交。
- hw runtime/PTE 接口仅独立 fixture 资格；Qwen 仍继承捕获映射，未接 live KV/expert 搬移；AP memcpy 是角色/对象验证，不是生产 offload。

## 合并时收敛与删除
- 将 GPU 平台接口直接并入 hw/serve/core 的统一源码；替换后删除 `kernel/gpu/build.py` 的复制/字符串改写和 `kernel/gpu/run.py` 独立队列，测试收敛到 `serve/eval/guest.py` 与统一 owner/token harness。
- CPU fixture 被统一测试接管后，删除 `kernel/build-role.sh`、`kernel/role-image.py`、`kernel/test-role.py` 的独立服务路径及 Linux `init/modelos_role/service.c`；不再维护第二个服务 OS。
- MOSROLE1/MOSGPU01 两套 Image parser 合一后，删除 Linux `init/modelos_role/image.c` 或 `kernel/gpu/image.c` 的重复者；把 `kernel/test-role-image.py` 六类拒绝检查迁入统一测试后删除该 runner。
- 保留 `serve/core/src/memory.rs`、`kernel/conformance.py` 和共用 launcher；收敛 `kernel/role/runtime.rs` 的重复 FFI。旧 `docs/kernel-trim/dynamic/`、`m4/` 内逐次日志/JSON 应移出 Git，保留报告/哈希索引。
- 两个源码 worktree 在 push 后删除；没有必须保留的 worktree。`/workspaces/trim/build` 等仅留作资格证据与冻结输入，不继续开发。
