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

| Shape | Unit | Resident pool M / L | Coalesced sends M / L (rejected) |
|---|---|---:|---:|
| 128/128 B1 | output tok/s | 747.14 / 750.70 | 747.33 / 749.73 |
| 64/1 B1 | output tok/s | 441.34 / 447.55 | 393.21 / 418.47 |
| 512/1 B1 | prompt tok/s | 97737.19 / 101481.31 | 82888.08 / 97250.21 |
| 1024/1 B1 | prompt tok/s | 111138.84 / 113109.25 | 100561.36 / 112830.52 |
| 128/128 B64 | output tok/s | 22886.86 / 22713.17 | 22871.20 / 22695.10 |

The first job retains the resident pool but leaves 512/1 3.7% behind Linux.
The second and final allowed job coalesced each HTTP/SSE event into one send,
including headers with the first event and DONE with the last. Both platforms
passed the same 16,646-token gate and all timed token/text checks again, but
short-prefill latency regressed. The experiment establishes that this framing
change is slower at this boundary; it does not isolate a TCP mechanism.
The coalescing change is reverted. Resident workers/workspaces remain.

**The two-job list is complete.** Ring-0 short-prefill parity is not achieved,
so the default image/gateway is not switched. There is no demonstrated OS
advantage. The same-kernel Rust/Linux control remains the comparison for any
future work; no further warm-throughput or HTTP-path trials are queued.
