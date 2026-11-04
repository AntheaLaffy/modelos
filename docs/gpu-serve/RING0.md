# Bounded ring-0 HTTP default trial

Qwen3-0.6B BF16, the same captured tuned SGLang kernels and Rust service;
warm text HTTP/SSE TCP, server tokenization/detokenization included, cold
restore excluded. Each row is the median of three runs. Each engine passed
16,646 independently referenced tokens, every timed token/text, continuous
admission and cancellation; native reports zero user tasks. Linux is a fresh
control with per-shape input/output tuning, not a reused column.

Both platforms now retain 64 CPU1 HTTP workers and 64 bounded workspaces,
including persistent loopback connections. This removes request-time thread
creation and header/body/SSE-buffer allocation. Production tokenization and
opaque GPU plans are unchanged. These are service improvements, not an OS gain.

| Shape | Unit | ModelOS | Same-kernel Rust/Linux | M / L |
|---|---|---:|---:|---:|
| 128/128 B1 | output tok/s | 747.14 | 750.70 | 0.995 |
| 64/1 B1 | output tok/s | 441.34 | 447.55 | 0.986 |
| 512/1 B1 | prompt tok/s | 97737.19 | 101481.31 | 0.963 |
| 1024/1 B1 | prompt tok/s | 111138.84 | 113109.25 | 0.983 |
| 128/128 B64 | output tok/s | 22886.86 | 22713.17 | 1.008 |

The earlier native short-prefill loss is smaller but 512/1 remains 3.7% behind
Linux. The default is not switched yet. The second and final allowed job
coalesces each existing HTTP/SSE event into one send on both platforms, with
the unchanged first-token streaming boundary and no event-payload copy.
