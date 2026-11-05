# M2：CPU 资格验证通过，交给 serve 集成

2026-11-05；Linux fork `modelos/v6.18.57` 的 `d3d1a85ae` 已发布，
`serve/sources.env` 保留较新的 `15e1d4132`（包含此驱动；仅另加 M4 role 路径）。
本次实测源码为 `d3d1a85ae`。独立 worktree `/workspaces/worktrees/net`。
驱动在 fork 的 `drivers/modelos-net/`：自己的 split vring、启动时固定 DMA
缓冲区、无 IRQ/netdev/NAPI/skb；smoltcp 0.12.0 使用 `no_std`，关闭
`std/alloc`，启用整数 Reno；128 连接各固定 RX 16 KiB、TX 32 KiB。

共享 launcher 的 CPU 模式使用 8 个 P-core vCPU、32 GiB、tap/vhost-net，
无 GPU 直通，也不读写 `gpu.lock` 或 GPU 配置。独立子网为 10.0.3.0/24。
同一个同步 CPL0 owner、生产 CPU tokenizer/HTTP/SSE，fixture 固定输出
421（`" if"`）。这只是网络资格测试；主机另有 guest，不是最终性能表。

| 路径 | 发送 CPU ns/token | 首读到解析/分词完成 ns/request | 完整请求/s |
|---|---:|---:|---:|
| Linux TCP | 1,580 | 388,483 | 7.67 |
| polled + smoltcp | 8,234 | 226,530 | 7.67 |
| polled + tap netem 5% loss | 8,021 | 235,012 | 7.67 |

每行投递 8 rps、30 秒，同一 Poisson trace：230/230 请求、29,440 token
精确匹配，SSE 完整；不是饱和吞吐上限。计入客户端启动及 drain 后分别为
7.666、7.665、7.566 rps。派发 P99.9 均小于 100 us；netem 实际丢了
3,742 包。超过 128 次连接，覆盖关闭/定时清理后的槽位再用。
发送 CPU 计 owner 的非阻塞调用及紧接的 smoltcp poll/egress，排除等待
轮询和 Linux 异步 softirq；接收从首次成功 owner read 计时，并非 NIC
硬件到达时间。当前发送 CPU 更贵，未声称吞吐或全栈 CPU 优势。

`nm` 检查：`tcp_v4_rcv`、`net_rx_action`、所有 `alloc_skb` 匹配项和
`virtnet_poll` 在新 ELF 中为零，四组在 Linux 对照中存在；新配置确实
`CONFIG_NET=n`、`CONFIG_INET=n`，不只依赖 LTO 消符号。
[完整证据与身份](results/m2-20261105/identity.json)、
[nm/config 审计](results/m2-20261105/audit.json)、各行原始请求、启动日志、
launcher manifest 和配置均在同一目录。首次有编译竞争的旧轮次已清理。

给 serve：打开 `CONFIG_MODELOS_POLL_NET`、关闭 `CONFIG_NET` 和旧传输，
用 `build.sh` 生成并链接 `net-stack.o`；先 `mos_nic_init(mac)`，再按
`net.h` 初始化地址/端口和随机种子。owner 每轮 `mos_net_poll(now_ns)`，
按连接索引 accept/read/write，处理部分写及 `-EAGAIN`，断线取消 Request；
终端 SSE 复制进 TCP 缓冲区后再释放 text/Request，close 后仍继续 poll，
让 TCP 完成 FIN、重传和 TIME_WAIT。NIC 只有五个 frame/DMA 接口，后续
RTL8126 可换驱动保持上层不变。测试 fixture 是同步 owner，生产 M1 owner
的 Step/HTTP 集成由 serve 接手；GPU 最终镜像尚需它的集成验证。
