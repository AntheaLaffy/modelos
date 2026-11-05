# GPU excess-time diagnostics

These are diagnostics under plan v2, not complete-request results. No serving
baseline or default changes. Final tables require `serve/eval/guest.py` and the
frozen HTTP/SSE text boundary. The temporary guest here uses the inherited
4-vCPU/24-GiB Linux 6.12.113/615.78.08 environment, RTX 5090 VFIO, default clocks.
It is used only while the shared launcher is unavailable.

`python3 serve/gpu/enqueue.py NAME` queues one bounded guest, freezes source,
reuses the unchanged `serve/perf/2x-stream.py` read/reduce and writes the lane
wait marker. All job data stays under `/workspaces/gpu`. The input is FP32;
checksum passes; there is no model, token gate or TCP. CUDA events cover 30
CUDA Graph replays/sample; median of seven shuffled-order samples, warm buffers.
The same total **logical** bytes are split into disjoint sequential nodes.
Hardware bytes await NCU; throughput is not a model token rate.

| Total read | Dispatches | ms/graph | Logical GB/s | Extra ms over one |
|---|---:|---:|---:|---:|
| 1 GiB | 1 | 0.63209 | 1698.7 | 0 |
| 1 GiB | 10 | 0.64548 | 1663.5 | 0.01339 |
| 1 GiB | 100 | 0.74675 | 1437.9 | 0.11466 |
| 1 GiB | 400 | 1.18535 | 905.8 | 0.55326 |
| 2 GiB | 1 | 1.26076 | 1703.3 | 0 |
| 2 GiB | 400 | 1.76030 | 1220.0 | 0.49954 |

Splitting recreates excess time of the same order as the model's unexplained
0.65 ms; it does not attribute that model time or separate dispatch, TLB, cache
maintenance, CTA tails and synchronization. No ModelOS speedup is claimed.
`enqueue.py NAME --counters-from PRIOR_JOB/measure` profiles four 1-GiB graphs
separately with ordinary CUPTI timing and NCU application replay, cache-control
none. NCU durations must never substitute for normal execution time.

`census.py IMAGE --headers DIR --out /workspaces/gpu/census.json` reads the
existing stream and follows both QMD dependency pointers from inline/PCAS
roots. It emits descriptor types, edges, cache/membar/latch field histograms,
publications, inline uploads and semaphore-method counts. It neither changes
bytes nor assumes reachable descriptors equal executed kernels. For the retained
B16 tuned Qwen BF16 decode+sampler image: 3 publications/3452 command bytes,
477 reachable descriptors including 16 null grids; 461 set the four texture/
shader-data invalidation flags, 311 set L1 membar, 169 set latch acquire data
invalidations. Hardware re-fetch counts, auto-invalidations and their time
remain unknown. The descriptor byte count is not measured DRAM traffic.

Header schema: NVIDIA's public
[compute methods](https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clcec0.h)
and [QMD v5](https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clcec0qmd.h).
Store downloaded headers outside Git in `/workspaces/gpu/vendor`.
