# Resident experts / rare-table disk baseline

These are controlled no-KV-reuse requests (`cache_n=0`), including a new TCP connection, JSON/SSE and response drain. Warm repeats isolate weight/table caching; they are not the maximum same-prefix serving rate with native KV reuse enabled. Random token IDs are fixed by seed and shared within each cohort; quality uses separate public text.

There is one synchronized cohort per cell (one or four requests). P99 is consequently near the maximum and does not establish a tail SLO. Native decode rate describes each sequence over generated-token gaps, not aggregate end-to-end throughput. GB/MB are decimal.

**g485 / modelos-vfio / RTX 5090; 20261102T234140Z UTC; llama.cpp b12032; GSQ-RCO mixed iq2 / IQ4_NL PLE; 32768-MiB RAM guest.**

| Input/output | Concurrency | Guest cache | Output tok/s, whole cohort | Prompt tok/s, whole cohort | TTFT P50/P99 ms | Native per-sequence decode-gap tok/s, median | Disk MB | Disk busy s | RSS peak GB | VRAM sampled peak GB | Evidence |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2048/16 | 1 | cold-guest-page-cache | 6.854 | 877.371 | 2184.078/2184.078 | 99.959 | 137.359 | 0.132 | 13.693 | 33.790 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/2048-16-b1-cold-guest-page-cache.json) |
| 2048/16 | 1 | warm-repeat | 7.681 | 983.117 | 1949.757/1949.757 | 112.520 | 0.000 | 0.000 | 13.696 | 33.790 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/2048-16-b1-warm-repeat.json) |
| 2048/16 | 4 | cold-guest-page-cache | 7.470 | 956.117 | 6242.444/8323.524 | 8.203 | 136.344 | 0.192 | 14.256 | 33.790 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/2048-16-b4-cold-guest-page-cache.json) |
| 2048/16 | 4 | warm-repeat | 7.663 | 980.872 | 6057.359/8116.273 | 8.331 | 0.000 | 0.000 | 15.111 | 33.797 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/2048-16-b4-warm-repeat.json) |
| 512/16 | 1 | cold-guest-page-cache | 20.814 | 666.049 | 623.166/623.166 | 103.234 | 35.017 | 0.036 | 11.668 | 33.774 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/512-16-b1-cold-guest-page-cache.json) |
| 512/16 | 1 | warm-repeat | 24.513 | 784.416 | 522.286/522.286 | 114.751 | 0.000 | 0.000 | 11.668 | 33.774 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/512-16-b1-warm-repeat.json) |
| 512/16 | 4 | cold-guest-page-cache | 23.921 | 765.479 | 2262.723/2424.378 | 40.814 | 35.873 | 0.056 | 12.363 | 33.776 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/512-16-b4-cold-guest-page-cache.json) |
| 512/16 | 4 | warm-repeat | 23.413 | 749.230 | 2332.294/2489.067 | 41.882 | 0.000 | 0.000 | 13.510 | 33.790 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/512-16-b4-warm-repeat.json) |
| 64/16 | 1 | cold-guest-page-cache | 48.719 | 194.877 | 189.169/189.169 | 107.745 | 4.538 | 0.012 | 10.471 | 33.751 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/64-16-b1-cold-guest-page-cache.json) |
| 64/16 | 1 | warm-repeat | 61.237 | 244.947 | 137.332/137.332 | 121.050 | 0.000 | 0.000 | 10.504 | 33.765 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/64-16-b1-warm-repeat.json) |
| 64/16 | 4 | cold-guest-page-cache | 110.610 | 442.439 | 342.653/343.359 | 63.852 | 5.296 | 0.008 | 11.025 | 33.774 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/64-16-b4-cold-guest-page-cache.json) |
| 64/16 | 4 | warm-repeat | 114.538 | 458.152 | 338.471/339.287 | 68.509 | 0.000 | 0.000 | 11.264 | 33.774 | [raw](results/20261102T234140Z-resident-flash-iq2-mlock/64-16-b4-warm-repeat.json) |

Exact command: [raw](results/20261102T234140Z-resident-flash-iq2-mlock/server-command.json); machine/RAM/limits: [raw](results/20261102T234140Z-resident-flash-iq2-mlock/boundary.json); exit/device check: [raw](results/20261102T234140Z-resident-flash-iq2-mlock/manifest.json).

## Request boundary and fault counters

**Same machine, date, engine, precision, shape and concurrency as the normal matrix above.** Client timers are CPU work, not exclusive wall-time fractions. TTFT minus the native prompt timer also contains queueing/sampling/transport; it is not a pure TCP timer.

| Input/output | C | Cache | Client JSON / SSE CPU us per request | Max TTFT minus native prompt ms | Minor / major faults | Physical QEMU CPU ms/output token |
|---|---:|---|---:|---:|---:|---:|
| 2048/16 | 1 | cold-guest-page-cache | 86.592/251.556 | 73.366 | 35985/0 | 184.375 |
| 2048/16 | 1 | warm-repeat | 70.377/259.001 | 1.447 | 1662/0 | 151.250 |
| 2048/16 | 4 | cold-guest-page-cache | 59.667/322.457 | 5704.831 | 39252/4 | 156.406 |
| 2048/16 | 4 | warm-repeat | 58.587/353.875 | 5519.766 | 10583/0 | 147.500 |
| 512/16 | 1 | cold-guest-page-cache | 34.995/239.695 | 64.834 | 10677/0 | 68.125 |
| 512/16 | 1 | warm-repeat | 35.914/252.467 | 1.595 | 934/0 | 55.625 |
| 512/16 | 4 | cold-guest-page-cache | 23.475/231.852 | 1151.020 | 14380/0 | 59.375 |
| 512/16 | 4 | warm-repeat | 23.205/227.185 | 1239.492 | 16477/0 | 57.969 |
| 64/16 | 1 | cold-guest-page-cache | 18.722/219.102 | 42.116 | 9339/2 | 35.625 |
| 64/16 | 1 | warm-repeat | 18.994/219.219 | 1.202 | 8811/0 | 28.750 |
| 64/16 | 4 | cold-guest-page-cache | 9.002/165.089 | 44.287 | 4828/0 | 14.687 |
| 64/16 | 4 | warm-repeat | 10.050/166.019 | 45.683 | 3392/0 | 14.063 |

Tokenization is outside this token-ID request boundary. Server-side allocator and network CPU not resolved by sampling remain unassigned; zero CUDA allocation API time does not prove zero host allocation. Fault counts cover server threads across the cohort.

## All-resident low-bit trial

No completed inference cell: [raw](results/20261102T235908Z-resident-flash-mixed/manifest.json), [raw](results/20261102T235908Z-resident-flash-mixed/server.log). Failure is not zero throughput.

## Same-path profiler observations

**g485 / modelos-vfio / RTX 5090; 20261102T233746Z UTC; llama.cpp b12032; IQ2_XS mixed main / IQ4_NL table; shapes and concurrency below; profiled runs.**

| Input/output | C | Cache | Window s | GPU kernel union ms | GPU copy union ms | Launch API union ms | Memcpy API while GPU inactive ms | Allocation API union ms | H2D/DtoH observed GB | GPU attribution qualified | All-GPU-kernel deletion ceiling | Named elementwise deletion ceiling |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 2048/16 | 1 | cold-guest-page-cache | 2.409 | 969.396 | 880.365 | 352.101 | 53.237 | 0.000 | 39.448/0.508 | True | 1.6736x | 1.0138x |
| 2048/16 | 1 | warm-repeat | 2.131 | 968.952 | 801.347 | 336.809 | 57.298 | 0.000 | 35.622/0.327 | True | 1.8340x | 1.0155x |
| 2048/16 | 4 | cold-guest-page-cache | 8.794 | 3814.594 | 3142.280 | 1511.154 | 245.511 | 0.000 | 138.465/1.487 | True | 1.7660x | 1.0131x |
| 2048/16 | 4 | warm-repeat | 8.605 | 3817.523 | 2995.553 | 1479.550 | 289.910 | 0.000 | 128.709/1.668 | True | 1.7974x | 1.0134x |
| 512/16 | 1 | cold-guest-page-cache | 0.794 | 323.321 | 242.285 | 100.300 | 25.239 | 0.000 | 10.284/0.404 | True | 1.6869x | 1.0201x |
| 512/16 | 1 | warm-repeat | 0.669 | 322.685 | 212.269 | 91.171 | 21.559 | 0.000 | 9.017/0.271 | True | 1.9308x | 1.0238x |
| 512/16 | 4 | cold-guest-page-cache | 2.700 | 1135.773 | 873.305 | 413.356 | 96.024 | 0.000 | 36.678/1.215 | True | 1.7263x | 1.0148x |
| 512/16 | 4 | warm-repeat | 2.789 | 1135.805 | 870.724 | 405.627 | 110.516 | 0.000 | 35.946/1.484 | True | 1.6870x | 1.0143x |
| 64/16 | 1 | cold-guest-page-cache | 0.396 | 149.174 | 81.880 | 73.772 | 16.176 | 0.000 | 2.790/0.256 | True | 1.6046x | 1.0286x |
| 64/16 | 1 | warm-repeat | 0.305 | 148.483 | 54.971 | 33.211 | 10.810 | 0.000 | 1.842/0.136 | True | 1.9499x | 1.0372x |
| 64/16 | 4 | cold-guest-page-cache | 0.645 | 264.679 | 125.170 | 63.570 | 37.519 | 0.000 | 3.710/0.665 | True | 1.6962x | 1.0212x |
| 64/16 | 4 | warm-repeat | 0.562 | 264.699 | 107.130 | 52.992 | 29.916 | 0.000 | 3.479/0.665 | True | 1.8909x | 1.0244x |

Clipped CUPTI/OSRT data and diagnostics: [raw](results/20261102T233746Z-resident-flash-nsys-iq2-mlock/nsys-decomposition.json). Overlapping intervals are not additive. Copy bytes are payloads of fully contained events; boundary events retain separate upper bounds. These are not all PCIe transactions. Deletion ceilings are optimistic upper bounds, not predicted speedups.

## CPU sample attribution

**g485 / modelos-vfio; 20261102T233746Z UTC; same profiled llama.cpp b12032 IQ2_XS requests, shapes/concurrency below.** Values are weighted CPU **core-seconds**, not a wall-time partition; sampling error and unresolved stacks remain explicit.

| Input/output | C | Cache | CPU expert operator | OpenMP runtime/synchronization | CPU dot, operator unresolved | Kernel network | Allocation/fault | Other/unresolved and remaining classes |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2048/16 | 1 | cold-guest-page-cache | 0.030 | 0.000 | 0.000 | 0.000 | 0.010 | 2.525 |
| 2048/16 | 1 | warm-repeat | 0.020 | 0.000 | 0.000 | 0.000 | 0.000 | 2.434 |
| 2048/16 | 4 | cold-guest-page-cache | 0.182 | 0.162 | 0.071 | 0.000 | 0.020 | 9.848 |
| 2048/16 | 4 | warm-repeat | 0.192 | 0.182 | 0.071 | 0.000 | 0.020 | 9.869 |
| 512/16 | 1 | cold-guest-page-cache | 0.020 | 0.000 | 0.000 | 0.000 | 0.000 | 0.838 |
| 512/16 | 1 | warm-repeat | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.758 |
| 512/16 | 4 | cold-guest-page-cache | 0.131 | 0.333 | 0.121 | 0.000 | 0.020 | 2.889 |
| 512/16 | 4 | warm-repeat | 0.071 | 0.535 | 0.202 | 0.000 | 0.000 | 3.121 |
| 64/16 | 1 | cold-guest-page-cache | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.343 |
| 64/16 | 1 | warm-repeat | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.313 |
| 64/16 | 4 | cold-guest-page-cache | 0.010 | 0.010 | 0.111 | 0.000 | 0.000 | 0.616 |
| 64/16 | 4 | warm-repeat | 0.010 | 0.000 | 0.111 | 0.000 | 0.000 | 0.556 |

Exact event filter, stacks and clipping rules: [raw](results/20261102T233746Z-resident-flash-nsys-iq2-mlock/cpu-decomposition.json). A zero category means no admitted sample, not proven zero work.

## Fixed public quality controls

**g485 / modelos-vfio / RTX 5090; UTC dates are in the run identifiers below; llama.cpp b12032; batch 1; variable public prompts; eight greedy QA tokens / sixteen general tokens. Warm engine, mixed file-cache state; quality runs are not cold-cache performance points.**

| Variant | Integer QA correct | Delta against BF16, percentage points | General sequences exactly equal /12 | General equal positions /192 |
|---|---:|---:|---:|---:|
| 20261102T234140Z-resident-flash-iq2-mlock | 12/12 | +0.0 | 2/12 | 109/192 |
| 20261103T000719Z-resident-flash-mixed-quality-only | 11/12 | -8.3 | 1/12 | 57/192 |
| BF16 reference: 20261102T192953Z-resident-flash-bf16 | 12/12 | 0.0 | 12/12 | 192/192 |

Reference outputs: [raw](results/20261102T192953Z-resident-flash-bf16/quality.json), [raw](results/20261102T192953Z-resident-flash-bf16/generation-quality.json). These twelve easy QA items do not establish general quality parity. Free-generation equality measures perturbation; contexts differ after the first divergence. The mixed candidate quality-only run keeps its PLE table disk-backed; it is not evidence that the all-resident configuration fits. BF16 is a disk-streamed correctness reference, not a matched throughput baseline.

