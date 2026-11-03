# Production TCP service

Qwen3-0.6B BF16, RTX 5090, 4 vCPU / 24 GiB; five-run medians.
SGLang HTTP/SSE harness -> token gateway -> guest TCP -> Rust objects.
Warm engine; tokenization/cold binding excluded; unchanged production cubins.

| Shape / admission | TCP decode / full tok/s | SGLang | Target |
|---|---:|---:|---:|
| 128/128 B1 | 784.74 / 771.53 | 754.9 decode | 1514.6 |
| 128/128 B4 cohort | 2344.06 / 2271.53 | 2393.6 decode | 4787.1 |
| 128/128 B16 cohort | 7334.50 / 6974.87 | 7159.6 decode | 14319.1 |
| **128/128 B16 continuous** | **7354.44 / 6100.72** | 7159.6 decode | 14319.1 |
| 64/1 B1 | — / 388.53 | 145.0 full | 359.0 |

Decode = `128*B/(latency-TTFT)`; full includes copies, scheduling and TCP.
Accepted: native B16 TCP 2048/2048; cancellation/isolation and 112/112 retirement.
Bind the bundle's atomic reference, derive Image bounds, invalidate stale Cargo
crate dep-info, and preserve padding length. Native decode is 2.1663 ms/step.
Accepted: B4 continuous TCP/HTTP **404/404**, 12/12 retired, peak 4.
Accepted: B16 continuous 2048-token gate and every timed output match; late HTTP
streams **208/208** join before the old stream ends (TTFT 16.1–45.4 ms).
118/118 Requests retire; zero arenas/user tasks. CPL 0, mm=none, no init/initramfs/libcuda.
Per-Request attention partitions preserve the qualified uniform-bucket result;
129 lengths / 2064 values match SGLang's original metadata kernel in stock CUDA.
The existing copy cubin stages this vector; no attention instructions change.

One root PCAS, immutable VRAM plans, no WFI. Continuous refill recomputes resident
immutable prefixes: its extra prefill work reduces full throughput. Fixed-capacity
bucket graphs remain; adaptive switching, long prefill and selected GEMMs await gates.
B16 is 1.027x SGLang decode, below 2x. No OS-only gain is established; Linux C/TCP 64/1 pending.

[Reproduce](../../serve/gpu-l1/production): `build.sh ROOT BUNDLE [cohort|continuous]`,
then `flock /workspaces/gpu.lock python run.py --root ROOT --launch cached --command-memory vram --metadata copy`.
[Providers](../kernels/RESULTS.md) · [Targets](../perf/2x-ledger.md).
