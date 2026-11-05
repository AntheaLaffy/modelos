# 发送修复已通过；饱和率资格验证阻塞

Linux fork 已发布 `cfee3a48e`（批量通知/直接 DMA）和 `7c1f30458`
（兼容旧 copy-send），`serve/sources.env` 固定后者。未取 GPU 锁。

原因：旧 SSE 的三段 write 各做完整 TCP poll，约 3.1 TX 帧、5.4 次
收发 kick/token，每 kick 约 0.9 us；TCP 缓冲区写入仅约 0.19 us/token。
现按 Step 合并，遵守 virtio 通知抑制；smoltcp 直接填 DMA，去掉临时帧
清零/复制；空闲 socket 条目不再保留 128 个完整 listener。无网络分配器。

同一 CPU guest 配置、生产 HTTP/SSE/tokenizer、固定 token 421，
投递 512 rps、10 秒，双方 5,076/5,076 请求和 649,728 token 全部精确通过：

| 路径 | 发送 CPU ns/token | 首读→解析/分词 ns/request | 实际完成/s |
|---|---:|---:|---:|
| Linux TCP | 1,368 | 179,718 | 507.5 |
| polled | 1,864 | 139,059 | 507.5 |

派发 P99.9 为 13.277/15.913 us。新发送约为 Linux 的 1.36 倍，旧报告
为 5.21 倍；尚未声称发送更快。发送计 copy+Step flush，排除等待轮询和
Linux 异步 softirq。5% netem：600/600 请求、76,800 token 精确通过，
实际丢 1,861 包；这是恢复验证，不是该负载下的 SLO 通过。

**未取得有效饱和率。** 已探测至 1,536 rps。重复目标地址曾耗尽主机
临时端口（EADDRNOTAVAIL），相关曲线作废；runner 现为每轮分配独立
10.253.N.0/24，不改主机 TCP 参数。独立地址复测又遇并行 lane guest/
worker，高载派发不合格（最高约 146 ms），不能把失败/排队曲线认作
两路径的饱和上限。需要无其他 lane 压测的既定 CPU 窗口后再补此项。

给 serve：新增 **`mos_net_flush(now_ns)`**；一个 Step 内所有 Request 的
SSE 全部 write 后只调用一次，不要在 chunk 的 size/body/trailer 各次
write 后 poll。正常 owner poll 仍推进 ACK、重传、背压，且会提交；满环/
拥塞/超过有界预算时继续后续 poll。新 stack 必须配套新版 fork 的
acquire/commit/flush；旧 `mos_nic_send` 保留即时提交兼容语义。

[原始记录、身份、尝试汇总和审计](results/send-20261105/identity.json)。
仍为 `CONFIG_NET/INET=n`，四组 Linux 网络符号均消失；当前改动没有
改变 TCP 协议实现，仍是无 `std/alloc` 的 smoltcp/Reno。
