# Production TCP service

Qwen3-0.6B BF16, RTX 5090 VFIO, 4 vCPU / 24 GiB. SGLang native
HTTP/SSE harness -> token gateway -> guest TCP -> Rust Image/Instance/Request.
Warm engine; tokenization/cold binding excluded. Five-run medians.

| Shape | TCP decode / full tok/s | SGLang matched metric | Target | Native decode ms |
|---|---:|---:|---:|---:|
| 128/128 B1 | 784.74 / 771.53 | 754.9 decode | 1514.6 | 1.2767 |
| 128/128 B4 | 2344.06 / 2271.53 | 2393.6 decode | 4787.1 | 1.7098 |
| **128/128 B16** | **7334.50 / 6974.87** | **7159.6 decode** | **14319.1** | **2.1663** |
| 64/1 B1 | — / 388.53 | 145.0 full | 359.0 | — |

Decode = `128*B/(latency-TTFT)`; full = output tokens/latency, including copies,
scheduling and TCP. Native time is CPU submission through final GPU completion.

Accepted: qualified native B16 provider over TCP, 2048/2048 exact SGLang tokens;
all timed cohorts checked. Cancellation/isolation pass, 112/112 Requests retire,
zero live arenas/user tasks. Bind the bundle's atomic SGLang reference; size the
Rust Image envelope from the arena. Clear copied Cargo crate dep-info so a new
Image cannot link the previous tree's Rust object. Keep cancelled padding at the
live sequence length: length-one padding changed attention splitting and tokens.
CPL 0, mm=none, no init/initramfs/libcuda. B1/B4 retain 449/449 and 512/512 gates.

Unchanged cubins, immutable VRAM QMD/CB0 plans, one root PCAS, no WFI. B16 prefill
is 12.46 ms; decode is near stock identical-cubin CUDA Graph (2.1647 ms, no TCP).
B16 is **1.024x SGLang**, below 2x; no OS-only gain is established.
Next: core continuous admission, longer production prefill, accepted GEMM providers,
and the stock-Linux C/TCP 64/1 control. Current batches still wait for full cohorts.

[Reproduce](../../serve/gpu-l1/production): `build.sh ROOT BUNDLE`, then
`flock /workspaces/gpu.lock python run.py --root ROOT --launch cached --command-memory vram --metadata copy`.
Providers: [kernels](../kernels/RESULTS.md); targets: [ledger](../perf/2x-ledger.md).
