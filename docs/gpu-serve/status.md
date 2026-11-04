# Production image TCP service

Qwen3-0.6B BF16, SGLang 0.5.23 production kernels with mega's accepted tuning,
capture-restore at the original GPU VAs; ModelOS CPL 0, `mm=none`, no libcuda.
RTX 5090, 4 vCPU / 24 GiB. Three-run medians, SGLang `one_batch_server`
HTTP/SSE client through the external gateway, guest TCP and Rust objects.
Warm engine; cold restore and tokenization/detokenization excluded. These ID
boundary results cannot be divided by the text-boundary SGLang ledger.

| Shape | Full-request tok/s | Decode tok/s | Worker-reference token gate |
|---|---:|---:|---:|
| 128/128 B1 | 747.77 | 763.30 | 256/256 |
| 128/128 B4 | 2821.60 | 2904.14 | 1024/1024 |
| 128/128 B16 | 9797.72 | 10563.96 | 4096/4096 |
| 128/128 B32 | 15392.42 | 17091.50 | 8192/8192 |
| 128/128 B64 | 23333.42 | 26899.74 | 16384/16384 |
| 64/1 B1 | 349.03 | — | 2/2 |
| 512/1 B1 (prompt) | 92045.13 | — | 2/2 |
| 1024/1 B1 (prompt) | 114517.28 | — | 2/2 |

Full request = output tokens / complete latency; the two prompt rows use input
tokens / complete latency. Decode removes TTFT. All timed outputs also pass.
The original worker supplies both full-length corpora per shape before capture;
the combined gate is 29958/29958. One logical HTTP batch enters the Rust Instance
atomically; each Request retains its own handle, KV and cancellation. Independent
HTTP arrivals still join running batches with adaptive B1/2/4/8/16/32/64 buckets.
Continuous admission (208 output tokens) and cancellation pass at B4/B16/B32/B64;
these functional checks use two worker prompts whose outputs are stable across
all captured buckets. Throughput gates retain every original corpus row.
740/740 requests retire, zero live arenas and user tasks. Large Instances are
initialized in persistent storage without a batch-sized kernel-stack temporary.

The composed provider is retired from the service path (`--composed-control` only).
The default TCP runner uses `/workspaces/serve/current-image`.
[Build/run](../../serve/gpu-l1/generic/README.md): `modelos image build --serve
--fresh-reference`; `modelos image run IMAGE --batches 1 4 16 32 64 --shape ledger
--gate-shape --repeats 3`, under one `flock /workspaces/gpu.lock` reservation.
The image compiler shares immutable recordings; GPU payload bytes are unchanged.
The Rust milestone tests pass (10 tests). No same-kernel Linux TCP control is
qualified, so no OS gain is claimed. Prefix cache and chunked prefill remain
unsupported by this adapter. Next: the shared text HTTP boundary including
server tokenization/detokenization, stock SGLang and the same-kernel Linux control,
then accounting and an OS-specific change against that control.
