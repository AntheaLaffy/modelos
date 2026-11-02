# Flash-Next measured matrix: quote 52

Machine: g485 / modelos-vfio / one RTX 5090 (nominal 32-GB card), Intel Core Ultra 9 285K; 2026-11-02 UTC. Each independent stock-Linux guest has 24 vCPU, **30000 MiB = 31.45728 GB RAM**, no swap. Linux 6.12.113+deb13-amd64, NVIDIA 615.78.08. Engine oom-inference 8f20d68d48fd6ca7a1155f1fe6a619216c995973, built with CUDA 13.0.88, PTX compute_120. Precision flags: NVFP4 stored experts, --dense fp8 storage, --expert-precision bf16 and --attention-precision bf16 for prefill, K8V6 KV; decode attention stays fp32, source PLE tables FP8. These flags do not assert native NVFP4 arithmetic in every kernel. This is a successful Linux capacity/offload baseline, not ModelOS.

Checkpoint jomcgi-org/Qwen3.8-Flash-Next-NVFP4-oominf 1b59f48e8ac1f33a59bb3ac5404a61eda5e18a6f is described by its publisher as a byte-preserving RadixArk repack. We verified repack LFS hashes, not full tensor equality against the original safetensors. [Input/build provenance](results/flash-inputs/engine.json), [model config](results/flash-inputs/config.json). All rates include chat tokenizer, prompt processing and response drain; decode-only server log rates are not substituted for end-to-end throughput. Actual prompt length comes from API usage. Each table is one real cohort per shape/cache/batch, not a tail-capacity certification.

Cold means **guest page cache dropped immediately before that cohort**. Only the first measured cohort after a fresh server has empty expert tier contents; later cold-page-cache cohorts retain the engine expert tier built by earlier traffic. Warm means the immediate same-prompt repeat, not guaranteed resident experts. API cached-token counts are retained. The private ext4 model disk is read-only and QEMU cache=none bypasses host page cache; the model is not accessed through 9p. O_DIRECT expert reads still issue storage reads after guest cache warming.

## 20261102T035546Z-oominf-flash-nvfp4: uninstrumented, CPU-expert explicit 6
Machine/date/precision as above; date 20261102T035546Z. [Command](results/20261102T035546Z-oominf-flash-nvfp4/server-command.json), [boundary](results/20261102T035546Z-oominf-flash-nvfp4/boundary.json), [full counters](results/20261102T035546Z-oominf-flash-nvfp4/metrics.json), [startup tiers](results/20261102T035546Z-oominf-flash-nvfp4/startup-stats.json).

| Input/16 out | B | cache | output token/s | TTFT P50 s | TTFT P99 s | wall s | block read GB | read GB/out token | disk busy s | CPU-expert core-s | sampled RSS GB | sampled device GB | coarse NVML util % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 65 | 1 | guest-page-cache-cold | 1.977 | 7.252 | 7.252 | 8.091 | 25.747 | 1.609 | 2.884 | 0.000 | 18.389 | 32.679 | 7.420 |
| 65 | 1 | warm-repeat | 62.854 | 0.082 | 0.082 | 0.255 | 0.000 | 0.000 | 0.000 | 0.150 | 18.389 | 32.679 | 32.000 |
| 65 | 4 | guest-page-cache-cold | 43.104 | 0.365 | 0.886 | 1.485 | 6.458 | 0.101 | 0.824 | 0.860 | 18.389 | 32.847 | 49.294 |
| 65 | 4 | warm-repeat | 32.596 | 0.770 | 1.589 | 1.963 | 11.918 | 0.186 | 1.284 | 0.240 | 18.390 | 32.847 | 50.136 |
| 363 | 1 | guest-page-cache-cold | 5.955 | 2.242 | 2.242 | 2.687 | 15.217 | 0.951 | 1.668 | 0.140 | 18.392 | 32.780 | 28.267 |
| 363 | 1 | warm-repeat | 8.746 | 1.623 | 1.623 | 1.829 | 13.822 | 0.864 | 1.516 | 0.150 | 18.392 | 32.813 | 26.286 |
| 363 | 4 | guest-page-cache-cold | 9.104 | 3.263 | 6.539 | 7.030 | 54.671 | 0.854 | 5.988 | 1.040 | 18.392 | 33.417 | 26.766 |
| 363 | 4 | warm-repeat | 9.094 | 3.305 | 6.616 | 7.038 | 55.445 | 0.866 | 6.088 | 0.190 | 18.395 | 33.249 | 31.935 |
| 1388 | 1 | guest-page-cache-cold | 3.716 | 3.639 | 3.639 | 4.305 | 35.009 | 2.188 | 3.852 | 3.220 | 18.396 | 32.545 | 27.750 |
| 1388 | 1 | warm-repeat | 3.588 | 3.737 | 3.737 | 4.460 | 35.035 | 2.190 | 3.824 | 4.300 | 18.402 | 32.645 | 27.531 |
| 1388 | 4 | guest-page-cache-cold | 3.710 | 7.775 | 16.049 | 17.251 | 146.593 | 2.291 | 16.144 | 8.120 | 18.403 | 32.713 | 26.962 |
| 1388 | 4 | warm-repeat | 3.619 | 8.069 | 16.447 | 17.686 | 146.631 | 2.291 | 16.004 | 11.030 | 18.404 | 32.780 | 27.537 |

RSS maxima use 100-ms polling during traffic; device-memory maxima use 50-ms NVML polling. They can miss short transients and exclude startup. The guest physical RAM cap still applies throughout startup and traffic.

fio 3.39, same guest and model-disk path, read-only O_DIRECT 4-KiB random reads over first 4 GiB of experts.bin, 15 s per queue depth; 20261102T035546Z. These are VM/block-path measurements, not a raw-NVMe vendor number.

| queue depth | IOPS | MB/s | mean completion us |
|---|---|---|---|
| 1 | 18171.589 | 74.431 | 52.887 |
| 32 | 419743.617 | 1719.270 | 75.065 |


## 20261102T040148Z-oominf-flash-nvfp4-nsys: instrumented, CPU-expert explicit 6
Machine/date/precision as above; date 20261102T040148Z. [Command](results/20261102T040148Z-oominf-flash-nvfp4-nsys/server-command.json), [boundary](results/20261102T040148Z-oominf-flash-nvfp4-nsys/boundary.json), [full counters](results/20261102T040148Z-oominf-flash-nvfp4-nsys/metrics.json), [startup tiers](results/20261102T040148Z-oominf-flash-nvfp4-nsys/startup-stats.json).

| Input/16 out | B | cache | output token/s | TTFT P50 s | TTFT P99 s | wall s | block read GB | read GB/out token | disk busy s | CPU-expert core-s | sampled RSS GB | sampled device GB | coarse NVML util % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 363 | 1 | guest-page-cache-cold | 2.069 | 6.675 | 6.675 | 7.733 | 38.995 | 2.437 | 4.340 | 0.000 | 19.215 | 32.893 | 12.798 |
| 363 | 1 | warm-repeat | 11.232 | 1.200 | 1.200 | 1.425 | 9.439 | 0.590 | 1.048 | 0.150 | 19.230 | 32.927 | 25.882 |
| 363 | 4 | guest-page-cache-cold | 10.493 | 2.584 | 5.318 | 6.099 | 45.216 | 0.706 | 5.032 | 0.220 | 19.244 | 33.262 | 35.851 |
| 363 | 4 | warm-repeat | 10.177 | 2.948 | 5.887 | 6.288 | 47.456 | 0.742 | 5.188 | 0.170 | 19.263 | 33.161 | 24.681 |

RSS maxima use 100-ms polling during traffic; device-memory maxima use 50-ms NVML polling. They can miss short transients and exclude startup. The guest physical RAM cap still applies throughout startup and traffic.

fio 3.39, same guest and model-disk path, read-only O_DIRECT 4-KiB random reads over first 4 GiB of experts.bin, 15 s per queue depth; 20261102T040148Z. These are VM/block-path measurements, not a raw-NVMe vendor number.

| queue depth | IOPS | MB/s | mean completion us |
|---|---|---|---|
| 1 | 18813.146 | 77.059 | 51.028 |
| 32 | 413092.594 | 1692.027 | 76.282 |


Nsight Systems 2026.3.2, same profiled cohorts: [qualified CUDA ownership and clipped intervals](results/20261102T040148Z-oominf-flash-nvfp4-nsys/nsys-decomposition.json). GPU/kernel, copy, disk busy and CPU-expert core-seconds overlap and must not be added. The copy/memset time union includes every recorded direction; per-kind payload labels/bytes are in JSON. Launch/allocation unions are CPU API duration, not critical-path time. Layers 4/5 have client wall bounds and per-role CPU counters, but no exclusive engine scheduling/TCP/tokenizer duration; unknown. Kernel-internal traffic and exact memory-fault service time remain unknown.
HtoD is CUPTI memcpy kind 1, with labels retained in the JSON. Its observed payload bytes exclude DtoD and memset; GB/output-token includes prefill. These are not total PCIe transaction bytes or UVA traffic. Coarse NVML util is sampled hardware utilization, not exact busy fraction.

| row | input | B | cache | wall s | L1 kernel s | L2 copy/memset s | L3 launch s | L6 alloc s | observed HtoD bytes | HtoD GB/out token | CUDA qualified | all-kernel-delete ceiling x | named-fusion ceiling x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 363 | 1 | guest-page-cache-cold | 7.733 | 0.300 | 0.795 | 0.067 | 0.011 | 39021635128 | 2.439 | False | unqualified | unqualified |
| 1 | 363 | 1 | warm-repeat | 1.425 | 0.304 | 0.238 | 0.055 | 0.008 | 11645087304 | 0.728 | False | unqualified | unqualified |
| 2 | 363 | 4 | guest-page-cache-cold | 6.099 | 0.999 | 1.068 | 0.186 | 0.031 | 52503782612 | 0.820 | False | unqualified | unqualified |
| 3 | 363 | 4 | warm-repeat | 6.288 | 0.729 | 1.144 | 0.088 | 0.019 | 56656229592 | 0.885 | False | unqualified | unqualified |


## 20261102T040515Z-oominf-flash-nvfp4: uninstrumented, CPU-expert auto
Machine/date/precision as above; date 20261102T040515Z. [Command](results/20261102T040515Z-oominf-flash-nvfp4/server-command.json), [boundary](results/20261102T040515Z-oominf-flash-nvfp4/boundary.json), [full counters](results/20261102T040515Z-oominf-flash-nvfp4/metrics.json), [startup tiers](results/20261102T040515Z-oominf-flash-nvfp4/startup-stats.json).

| Input/16 out | B | cache | output token/s | TTFT P50 s | TTFT P99 s | wall s | block read GB | read GB/out token | disk busy s | CPU-expert core-s | sampled RSS GB | sampled device GB | coarse NVML util % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 65 | 1 | guest-page-cache-cold | 2.405 | 5.813 | 5.813 | 6.653 | 25.747 | 1.609 | 2.888 | 0.000 | 18.462 | 32.679 | 9.027 |
| 65 | 1 | warm-repeat | 63.799 | 0.082 | 0.082 | 0.251 | 0.000 | 0.000 | 0.000 | 0.000 | 18.462 | 32.679 | 36.000 |
| 65 | 4 | guest-page-cache-cold | 45.309 | 0.379 | 0.878 | 1.413 | 6.472 | 0.101 | 0.848 | 0.000 | 18.463 | 32.847 | 69.412 |
| 65 | 4 | warm-repeat | 33.031 | 0.732 | 1.555 | 1.938 | 11.531 | 0.180 | 1.284 | 0.000 | 18.463 | 32.914 | 58.864 |
| 363 | 1 | guest-page-cache-cold | 7.259 | 1.746 | 1.746 | 2.204 | 15.227 | 0.952 | 1.656 | 0.000 | 18.476 | 32.746 | 27.280 |
| 363 | 1 | warm-repeat | 8.645 | 1.643 | 1.643 | 1.851 | 13.836 | 0.865 | 1.516 | 0.000 | 18.482 | 32.746 | 30.810 |
| 363 | 4 | guest-page-cache-cold | 9.164 | 3.269 | 6.535 | 6.984 | 54.678 | 0.854 | 6.024 | 0.000 | 18.487 | 33.216 | 32.237 |
| 363 | 4 | warm-repeat | 9.096 | 3.325 | 6.618 | 7.036 | 55.234 | 0.863 | 6.040 | 0.000 | 18.490 | 33.249 | 33.727 |
| 1388 | 1 | guest-page-cache-cold | 3.881 | 3.618 | 3.618 | 4.122 | 35.035 | 2.190 | 3.844 | 0.000 | 18.494 | 32.578 | 28.435 |
| 1388 | 1 | warm-repeat | 3.863 | 3.755 | 3.755 | 4.141 | 34.946 | 2.184 | 3.828 | 0.000 | 18.494 | 32.545 | 33.261 |
| 1388 | 4 | guest-page-cache-cold | 3.834 | 7.736 | 15.902 | 16.692 | 145.859 | 2.279 | 16.000 | 0.000 | 18.501 | 32.780 | 28.183 |
| 1388 | 4 | warm-repeat | 3.822 | 7.958 | 16.181 | 16.746 | 145.857 | 2.279 | 15.900 | 0.000 | 18.507 | 32.746 | 28.309 |

RSS maxima use 100-ms polling during traffic; device-memory maxima use 50-ms NVML polling. They can miss short transients and exclude startup. The guest physical RAM cap still applies throughout startup and traffic.

fio 3.39, same guest and model-disk path, read-only O_DIRECT 4-KiB random reads over first 4 GiB of experts.bin, 15 s per queue depth; 20261102T040515Z. These are VM/block-path measurements, not a raw-NVMe vendor number.

| queue depth | IOPS | MB/s | mean completion us |
|---|---|---|---|
| 1 | 18703.953 | 76.611 | 51.342 |
| 32 | 419243.050 | 1717.220 | 75.141 |

