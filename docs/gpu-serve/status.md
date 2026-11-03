# Production TCP service

Qwen3-0.6B BF16, RTX 5090, 4 vCPU / 24 GiB; five-run medians.
SGLang HTTP/SSE harness -> token gateway -> guest TCP -> Rust objects.
Warm engine; tokenization/cold binding excluded; unchanged production cubins.

| Shape / admission | TCP matched / full tok/s | SGLang | Target |
|---|---:|---:|---:|
| 128/128 B1 | 784.74 / 771.53 | 754.9 decode | 1514.6 |
| 128/128 B4 cohort | 2344.06 / 2271.53 | 2393.6 decode | 4787.1 |
| 128/128 B16 cohort | 7334.50 / 6974.87 | 7159.6 decode | 14319.1 |
| **128/128 B16 continuous** | **7375.37 / 6219.56** | 7159.6 decode | 14319.1 |
| **64/1 B1 ModelOS** | — / **423.61** | 145.0 full | 359.0 |
| **64/1 B1 Linux C** | — / **409.19** | 145.0 full | 359.0 |
| **512/1 B1 (prompt)** | **94306 / 91651** | 57924.8 prompt | 115849.6 |
| **1024/1 B1 (prompt)** | **111264 / 110446** | 79252.8 prompt | 158505.6 |
| **4096/1 B1 (prompt)** | **101113 / 100592** | 92833.9 prompt | 185667.8 |

Matched = decode `128*B/(latency-TTFT)`, or long prompt `N/TTFT`.
Full = generated/prompt tokens divided by complete latency; copies, scheduling
and TCP included. No shape above establishes an OS-only gain or 2x decode.

Accepted: B16 cohort 2048/2048; B4 continuous TCP/HTTP 404/404, peak 4.
B16 continuous: every timed token matches, 208 late-HTTP tokens join live decode,
118/118 Requests retire. Per-Request split metadata matches the original SGLang
kernel at 129 lengths / 2064 values; no attention instruction changes.
Accepted: production 512/1024/4096 prefill over TCP, **452/452**, 25/25 retired;
Rust prefix lifetime records 4 hits / 12 skipped tokens. Native prefill medians:
**4.486 / 8.007 / 38.944 ms**. Larger metadata is static, KV capacity covers
4096 + 128 outputs, and cache eligibility follows the captured suffix frames.
All gates: zero arenas/user tasks; CPL 0, mm=none, no init/initramfs/libcuda.

One root PCAS, VRAM plans, no WFI. Accepted shared per-Request KV: newcomer
prefill never reads/recomputes resident rows; 28-layer KV stays byte-identical.
Full continuous throughput rises **6100.72 -> 6219.56**; all timed tokens,
208 late tokens and 118/118 releases pass. Existing CUTLASS grids are cropped
to newcomers while retaining the accepted BF16 reduction; no new GPU kernel.
Prefill buckets 1/16 still pad intermediate arrivals; adaptive buckets are next. Latest accepted Linux GEMMs reach B4 2808 / B16 9211;
the corresponding qualified native providers are not published yet.

Accepted: stock Linux **C** server, CUDA Driver API/Graph, no Python in the guest
request path; same captured cubins/operands, 449/449, 12/12 retired. Adjacent
64/1 medians: ModelOS **2.361 ms**, Linux C **2.444 ms**. The 1.035x system-path
ratio has overlapping run ranges (379.9–437.0 vs 331.8–434.0 tok/s).
Kernel-selection gain is 1x here (identical binaries); **no OS-only advantage**
is established. Both remove most of SGLang's surrounding-path cost.

[Reproduce](../../serve/gpu-l1/production): `build.sh ROOT BUNDLE [cohort|continuous]`,
then `flock /workspaces/gpu.lock python run.py --root ROOT --launch cached --command-memory vram --metadata copy`.
Long shapes: `stock-guest.py --prefill-lengths`, bind that capture, then
`run.py --root ROOT --shape prefill --launch cached --command-memory vram --metadata copy`.
[Providers](../kernels/RESULTS.md) · [Targets](../perf/2x-ledger.md).

Linux control: `flock /workspaces/gpu.lock python stock-c-guest.py --image /workspaces/serve/production64`; requires the existing stock-driver reference root.

Shared KV: `stock-guest.py --shared-buckets 16`, then bind that capture with
`build.sh ROOT CAPTURE continuous` and run the TCP command above.
