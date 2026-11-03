# Production image TCP service

Qwen3-0.6B BF16, SGLang 0.5.23 production kernels with mega's accepted tuning,
capture-restore at the original GPU VAs; ModelOS CPL 0, `mm=none`, no libcuda.
4 vCPU / 24 GiB, RTX 5090. The same SGLang HTTP/SSE client uses the external
token gateway, guest TCP and Rust Image/Instance/Request objects. Three-run
medians exclude cold image restoration and tokenization.

| 128/128 | TCP decode tok/s | TCP full-request tok/s | Worker-reference token gate |
|---|---:|---:|---:|
| B1 | 758.71 | 743.53 | 704/704 |
| B4 | 3011.15 | 2863.89 | 1024/1024 |

Decode = output tokens / (latency - TTFT). Full request includes prefill,
copies, scheduling, gateway and TCP. Every timed output is checked too.
Continuous admission, adaptive B1/B4 decode and cancellation pass; 42/42
requests retire, zero live arenas and user tasks. Short-stream references
come from the original production worker, before prefill is captured.

The composed provider is retired from the service path. It requires explicit
`--composed-control`; AlpinDale and DPS are controls too. The default TCP
runner uses `/workspaces/serve/current-image`. Build and run with
[`modelos image build --serve`](../../serve/gpu-l1/generic/README.md).
The image compiler shares one immutable recording across its program views;
GPU payload bytes are unchanged. No same-kernel Linux TCP control was measured,
so no OS gain is claimed. Stock SGLang Linux remains the comparison baseline.

Next: 128/128 B16/B32/B64 and B1 64/1, 512/1, 1024/1 in the image service.
Prefix cache and chunked prefill are not yet provided by this adapter.
