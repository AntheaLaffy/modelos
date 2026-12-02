# Prefill-only matrix: quote 50

Machine: g485 / modelos-vfio / RTX 5090 VFIO; 2026-11-02 UTC. Linux 6.12.113+deb13-amd64, driver 615.78.08, 4 vCPU / 24 GiB guest. Qwen3-0.6B. Exact package versions and commands are linked per run.

Warm engine after two 128/8 requests, fresh independently sampled input IDs, loopback HTTP/SSE, tokenizer excluded. Per-shape first-use work can remain in this uninstrumented sweep and all its samples are retained. Each cell has three repeats of 16 requests; closed-loop batches include final response drain. Prompt-token/s is input tokens divided by complete cell wall time. 2048/4 includes three decode steps; output=1 performs prefill plus first-token sampling. TTFT P50/P99 are pooled across the 48 individual requests, not percentiles of per-repeat percentiles. B4 is offered concurrency, not a promise that every engine step packs all four requests. This is not a cold model-load measurement.

## vllm 0.32.0, bf16; 20261102T030138Z
[Manifest/config](results/20261102T030138Z-vllm-prefill/manifest.json), [environment](results/20261102T030138Z-vllm-prefill/environment.json), [server command](results/20261102T030138Z-vllm-prefill/server-command.json). GPU/host shape and date as above; precision bf16.

| Input/output | B | prompt token/s | output token/s | TTFT P50 ms | TTFT P99 ms | sampled device peak GB incl. KV | L5 client encode CPU us/req | L5 SSE JSON CPU us/req |
|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 65978.216 | 128.864 | 7.476 | 10.059 | unknown | 27.973 | 40.270 |
| 512/1 | 4 | 92813.228 | 181.276 | 21.163 | 23.343 | unknown | 24.112 | 31.402 |
| 1024/1 | 1 | 85956.965 | 83.942 | 11.488 | 16.748 | unknown | 39.870 | 55.279 |
| 1024/1 | 4 | 118370.655 | 115.596 | 33.080 | 38.312 | unknown | 44.509 | 53.519 |
| 2048/4 | 1 | 82493.855 | 161.121 | 21.113 | 25.301 | unknown | 90.013 | 136.572 |
| 2048/4 | 4 | 120403.154 | 235.162 | 64.070 | 66.889 | unknown | 78.295 | 108.006 |
| 4096/1 | 1 | 96612.605 | 23.587 | 41.792 | 50.281 | unknown | 153.433 | 229.083 |
| 4096/1 | 4 | 111471.325 | 27.215 | 111.395 | 149.577 | unknown | 322.200 | 242.366 |

Device-memory peak is the maximum of 50-ms NVML samples during traffic; short transients can be missed. It is not just model weights. Unknown means this field was absent from the frozen meter, not zero allocation.

## sglang 0.5.23, bf16; 20261102T030426Z
[Manifest/config](results/20261102T030426Z-sglang-prefill/manifest.json), [environment](results/20261102T030426Z-sglang-prefill/environment.json), [server command](results/20261102T030426Z-sglang-prefill/server-command.json). GPU/host shape and date as above; precision bf16.

| Input/output | B | prompt token/s | output token/s | TTFT P50 ms | TTFT P99 ms | sampled device peak GB incl. KV | L5 client encode CPU us/req | L5 SSE JSON CPU us/req |
|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 66621.578 | 130.120 | 7.306 | 9.660 | unknown | 24.131 | 35.820 |
| 512/1 | 4 | 99069.237 | 193.495 | 19.490 | 61.907 | unknown | 23.245 | 33.415 |
| 1024/1 | 1 | 86497.290 | 84.470 | 11.740 | 14.151 | unknown | 58.807 | 79.577 |
| 1024/1 | 4 | 117575.723 | 114.820 | 33.814 | 48.213 | unknown | 38.145 | 53.048 |
| 2048/4 | 1 | 80717.610 | 157.652 | 21.171 | 25.386 | unknown | 99.304 | 162.522 |
| 2048/4 | 4 | 114458.993 | 223.553 | 64.868 | 70.357 | unknown | 80.119 | 160.404 |
| 4096/1 | 1 | 89220.941 | 21.782 | 45.093 | 54.088 | unknown | 198.405 | 284.508 |
| 4096/1 | 4 | 103743.568 | 25.328 | 118.824 | 160.194 | unknown | 135.850 | 217.588 |

Device-memory peak is the maximum of 50-ms NVML samples during traffic; short transients can be missed. It is not just model weights. Unknown means this field was absent from the frozen meter, not zero allocation.

## trtllm 1.2.1, bf16; 20261102T035042Z
[Manifest/config](results/20261102T035042Z-trtllm-prefill/manifest.json), [environment](results/20261102T035042Z-trtllm-prefill/environment.json), [server command](results/20261102T035042Z-trtllm-prefill/server-command.json). GPU/host shape and date as above; precision bf16.
TRT-LLM uses its PyTorch backend, chunked prefill, max_num_tokens=8192, max_batch_size=128. The request explicitly uses detokenize=false and token-ID output. The vLLM/SGLang rows retain server detokenization; these output paths are not identical.

| Input/output | B | prompt token/s | output token/s | TTFT P50 ms | TTFT P99 ms | sampled device peak GB incl. KV | L5 client encode CPU us/req | L5 SSE JSON CPU us/req |
|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 12739.592 | 24.882 | 43.915 | 48.022 | unknown | 36.082 | 29.463 |
| 512/1 | 4 | 50686.039 | 98.996 | 43.706 | 47.908 | unknown | 22.347 | 14.171 |
| 1024/1 | 1 | 24489.515 | 23.916 | 43.860 | 55.684 | unknown | 64.370 | 36.559 |
| 1024/1 | 4 | 91530.714 | 89.385 | 43.669 | 47.987 | unknown | 56.824 | 16.268 |
| 2048/4 | 1 | 48042.196 | 93.832 | 43.825 | 48.471 | unknown | 83.561 | 48.213 |
| 2048/4 | 4 | 114878.475 | 224.372 | 63.914 | 67.668 | unknown | 115.089 | 45.679 |
| 4096/1 | 1 | 89487.015 | 21.847 | 43.981 | 47.974 | unknown | 144.965 | 27.684 |
| 4096/1 | 4 | 107070.941 | 26.140 | 114.989 | 154.582 | unknown | 158.519 | 22.605 |

Device-memory peak is the maximum of 50-ms NVML samples during traffic; short transients can be missed. It is not just model weights. Unknown means this field was absent from the frozen meter, not zero allocation.

## sglang 0.5.23, nvfp4; 20261102T042022Z
[Manifest/config](results/20261102T042022Z-sglang-prefill-nvfp4/manifest.json), [environment](results/20261102T042022Z-sglang-prefill-nvfp4/environment.json), [server command](results/20261102T042022Z-sglang-prefill-nvfp4/server-command.json). GPU/host shape and date as above; precision nvfp4.
All measured NVFP4 prefill configurations select FP8 KV from the checkpoint, as recorded in their server logs. BF16-KV controls are separate. Model weights and whole-service KV allocation are different footprint boundaries.

| Input/output | B | prompt token/s | output token/s | TTFT P50 ms | TTFT P99 ms | sampled device peak GB incl. KV | L5 client encode CPU us/req | L5 SSE JSON CPU us/req |
|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 85692.653 | 167.368 | 5.620 | 8.330 | 30.075 | 26.186 | 38.521 |
| 512/1 | 4 | 147814.112 | 288.699 | 13.123 | 496.956 | 30.096 | 24.625 | 31.490 |
| 1024/1 | 1 | 131693.524 | 128.607 | 7.408 | 9.169 | 30.096 | 38.160 | 53.243 |
| 1024/1 | 4 | 207243.544 | 202.386 | 18.208 | 76.090 | 30.096 | 38.303 | 51.273 |
| 2048/4 | 1 | 121717.801 | 237.730 | 12.901 | 15.159 | 30.096 | 83.708 | 135.024 |
| 2048/4 | 4 | 190755.813 | 372.570 | 37.175 | 84.205 | 30.111 | 96.828 | 120.127 |
| 4096/1 | 1 | 132562.673 | 32.364 | 30.380 | 35.555 | 30.113 | 149.682 | 212.348 |
| 4096/1 | 4 | 157588.903 | 38.474 | 78.352 | 106.516 | 30.129 | 155.387 | 180.373 |

Device-memory peak is the maximum of 50-ms NVML samples during traffic; short transients can be missed. It is not just model weights. Unknown means this field was absent from the frozen meter, not zero allocation.

## trtllm 1.2.1, nvfp4; 20261102T050004Z
[Manifest/config](results/20261102T050004Z-trtllm-prefill-nvfp4/manifest.json), [environment](results/20261102T050004Z-trtllm-prefill-nvfp4/environment.json), [server command](results/20261102T050004Z-trtllm-prefill-nvfp4/server-command.json). GPU/host shape and date as above; precision nvfp4.
All measured NVFP4 prefill configurations select FP8 KV from the checkpoint, as recorded in their server logs. BF16-KV controls are separate. Model weights and whole-service KV allocation are different footprint boundaries.
TRT-LLM uses its PyTorch backend, chunked prefill, max_num_tokens=8192, max_batch_size=128. The request explicitly uses detokenize=false and token-ID output. The vLLM/SGLang rows retain server detokenization; these output paths are not identical.

| Input/output | B | prompt token/s | output token/s | TTFT P50 ms | TTFT P99 ms | sampled device peak GB incl. KV | L5 client encode CPU us/req | L5 SSE JSON CPU us/req |
|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 12102.342 | 23.637 | 43.918 | 48.129 | 30.837 | 31.941 | 29.416 |
| 512/1 | 4 | 48853.729 | 95.417 | 43.535 | 47.779 | 30.889 | 23.083 | 13.806 |
| 1024/1 | 1 | 26221.535 | 25.607 | 43.809 | 59.143 | 30.889 | 45.674 | 26.475 |
| 1024/1 | 4 | 93012.632 | 90.833 | 43.350 | 48.437 | 30.994 | 43.275 | 15.544 |
| 2048/4 | 1 | 48153.534 | 94.050 | 43.876 | 48.104 | 30.994 | 82.796 | 43.804 |
| 2048/4 | 4 | 167150.426 | 326.466 | 42.573 | 51.330 | 31.124 | 79.097 | 33.083 |
| 4096/1 | 1 | 99098.088 | 24.194 | 43.891 | 48.021 | 31.124 | 126.514 | 27.055 |
| 4096/1 | 4 | 253721.874 | 61.944 | 51.429 | 65.541 | 31.225 | 122.842 | 20.242 |

Device-memory peak is the maximum of 50-ms NVML samples during traffic; short transients can be missed. It is not just model weights. Unknown means this field was absent from the frozen meter, not zero allocation.

## vllm 0.32.0, nvfp4; 20261102T050355Z
[Manifest/config](results/20261102T050355Z-vllm-prefill-nvfp4/manifest.json), [environment](results/20261102T050355Z-vllm-prefill-nvfp4/environment.json), [server command](results/20261102T050355Z-vllm-prefill-nvfp4/server-command.json). GPU/host shape and date as above; precision nvfp4.
All measured NVFP4 prefill configurations select FP8 KV from the checkpoint, as recorded in their server logs. BF16-KV controls are separate. Model weights and whole-service KV allocation are different footprint boundaries.

| Input/output | B | prompt token/s | output token/s | TTFT P50 ms | TTFT P99 ms | sampled device peak GB incl. KV | L5 client encode CPU us/req | L5 SSE JSON CPU us/req |
|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 29393.001 | 57.408 | 16.559 | 25.932 | 29.823 | 32.120 | 49.187 |
| 512/1 | 4 | 52861.883 | 103.246 | 37.210 | 46.475 | 29.865 | 28.240 | 30.029 |
| 1024/1 | 1 | 55421.754 | 54.123 | 17.427 | 23.333 | 29.865 | 38.892 | 61.050 |
| 1024/1 | 4 | 104883.086 | 102.425 | 37.492 | 46.216 | 29.928 | 55.615 | 50.070 |
| 2048/4 | 1 | 94648.338 | 184.860 | 18.821 | 30.121 | 29.928 | 77.069 | 125.503 |
| 2048/4 | 4 | 166433.016 | 325.064 | 45.519 | 55.304 | 30.162 | 106.620 | 103.443 |
| 4096/1 | 1 | 137248.693 | 33.508 | 29.701 | 31.371 | 30.162 | 129.769 | 184.747 |
| 4096/1 | 4 | 178590.548 | 43.601 | 73.041 | 102.921 | 30.263 | 121.994 | 173.273 |

Device-memory peak is the maximum of 50-ms NVML samples during traffic; short transients can be missed. It is not just model weights. Unknown means this field was absent from the frozen meter, not zero allocation.
## Current ModelOS graph TCP service, BF16; 2026-11-02 UTC

Same g485/RTX 5090; four-vCPU, 8-GiB ModelOS guest; graph image SHA e8b440575e2e5a64568f5fc19493a7b940df19e365a64fc4fc3079876e411113. Raw TCP/token-ID boundary differs from Linux HTTP; one cohort per cell gives no stable tail distribution. Unsupported lengths are explicit rejections, not throughput results.

| Input/output, config | B | completed | rejected | prompt token/s | TTFT P50 ms |
|---|---|---|---|---|---|
| [512/1](results/20261102T032800Z-native-current-512-1-b1/manifest.json) | 1 | 1 | 0 | 1260.302 | 400.322 |
| [512/1](results/20261102T033236Z-native-current-512-1-b4/manifest.json) | 4 | 4 | 0 | 1284.673 | 1414.273 |
| [1024/1](results/20261102T033620Z-native-current-1024-1-b1/manifest.json) | 1 | 1 | 0 | 938.928 | 1089.131 |
| [1024/1](results/20261102T033735Z-native-current-1024-1-b4/manifest.json) | 4 | 4 | 0 | 939.737 | 3688.223 |
| [2048/4](results/20261102T033951Z-native-current-2048-4-b1/manifest.json) | 1 | 0 | 1 | unknown | unknown |
| [2048/4](results/20261102T034018Z-native-current-2048-4-b4/manifest.json) | 4 | 0 | 4 | unknown | unknown |
| [4096/1](results/20261102T034025Z-native-current-4096-1-b1/manifest.json) | 1 | 0 | 1 | unknown | unknown |
| [4096/1](results/20261102T034033Z-native-current-4096-1-b4/manifest.json) | 4 | 0 | 4 | unknown | unknown |


ModelOS native account, same image/date/precision as above: per-request mean milliseconds. GPU globaltimer measures the graph body, including in-kernel memory traffic; ktime measures submission, scheduler waiting, send calls and descriptor allocation. Residual retains completion/loop plus uncovered boundary; it is not assigned to TCP or the OS. The request phase partition and counters are in each native-decomposition.json. Boot weight copy remains outside warm requests; in-request KV/control byte volume is unknown.

| I/O | B | wall ms | L1 GPU body ms | L3 submit ms | L4 waits ms | L5 send calls ms | L6 descriptor alloc ms | explicit residual ms |
|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 400.366 | 398.298 | 0.018 | 0.013 | 0.023 | 0.004 | 2.010 |
| 512/1 | 4 | 1555.300 | 397.071 | 0.018 | 873.946 | 0.017 | 0.001 | 284.247 |
| 1024/1 | 1 | 1089.200 | 1087.422 | 0.026 | 0.003 | 0.013 | 0.002 | 1.734 |
| 1024/1 | 4 | 4008.102 | 1087.598 | 0.035 | 2549.445 | 0.019 | 0.001 | 371.004 |

## Layers 1-6: instrumented observations

Machine/date/precision/engine as the linked run. These durations overlap: name-selected scheduler/HTTP annotations can span an entire request while waiting for GPU work. They are coverage, not exclusive CPU costs. Never add the six columns or call the residual OS time. Profiler wall time is shown so perturbation is visible. Native page faults are counts, not fault service time. Device kernel duration includes VRAM traffic; it does not reveal DRAM byte volume.

Layers: (1) CUDA kernel union; (2) explicit memcpy/memset union; (3) launch API union; (4) scheduling/batching annotation coverage; (5) request-path annotation coverage; (6) allocation API/annotation union plus process fault counts. A missing annotation is unknown, not negligible. Copies within kernels/UVA and unmapped driver allocations are outside the explicit-copy measurement.

### Kineto: 20261102T030138Z-vllm-prefill, bf16
[Raw attribution and tool boundary](results/20261102T030138Z-vllm-prefill/path-decomposition.json); versions in the same run's environment.json.

| I/O | B | profile wall ms | L1 ms | L2 ms | L3 ms | L4 coverage ms | L5 coverage ms | L6 ms | minor faults | major faults | named fusion delete ceiling x |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 26.858 | 4.213 | 0.003 | 0.888 | 22.028 | 26.858 | 1.856 | 95 | 0 | 1.006 |
| 512/1 | 4 | 39.165 | 14.172 | 0.016 | 1.660 | 31.260 | 39.165 | 4.038 | 507 | 0 | 1.013 |
| 1024/1 | 1 | 21.777 | 7.500 | 0.002 | 0.857 | 16.017 | 21.777 | 1.788 | 2 | 0 | 1.011 |
| 1024/1 | 4 | 54.980 | 27.037 | 0.020 | 2.509 | 46.646 | 54.980 | 5.459 | 0 | 0 | 1.017 |
| 2048/4 | 1 | 35.077 | 20.526 | 0.008 | 2.462 | 30.390 | 35.077 | 3.375 | 3 | 0 | 1.022 |
| 2048/4 | 4 | 83.141 | 61.479 | 0.012 | 3.800 | 75.888 | 83.141 | 7.917 | 48 | 0 | 1.032 |
| 4096/1 | 1 | 50.686 | 33.912 | 0.002 | 1.245 | 41.622 | 50.686 | 3.749 | 2 | 0 | 1.020 |
| 4096/1 | 4 | 157.494 | 132.061 | 0.033 | 3.709 | 144.604 | 157.494 | 12.493 | 68 | 0 | 1.032 |


### Kineto: 20261102T030426Z-sglang-prefill, bf16
[Raw attribution and tool boundary](results/20261102T030426Z-sglang-prefill/path-decomposition.json); versions in the same run's environment.json.

| I/O | B | profile wall ms | L1 ms | L2 ms | L3 ms | L4 coverage ms | L5 coverage ms | L6 ms | minor faults | major faults | named fusion delete ceiling x |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 16.259 | 4.472 | 0.009 | 0.823 | 16.259 | 0.866 | 1.396 | 22 | 4 | 1.021 |
| 512/1 | 4 | 31.697 | 14.893 | 0.037 | 1.797 | 31.697 | 1.385 | 2.272 | 3 | 0 | 1.034 |
| 1024/1 | 1 | 15.454 | 8.018 | 0.008 | 0.795 | 15.454 | 0.674 | 1.193 | 0 | 0 | 1.034 |
| 1024/1 | 4 | 43.228 | 28.447 | 0.041 | 1.656 | 43.228 | 12.354 | 2.229 | 0 | 0 | 1.041 |
| 2048/4 | 1 | 30.765 | 21.991 | 0.022 | 1.648 | 30.765 | 8.475 | 1.849 | 1 | 0 | 1.048 |
| 2048/4 | 4 | 77.329 | 65.522 | 0.041 | 2.627 | 77.329 | 40.352 | 3.118 | 1 | 0 | 1.056 |
| 4096/1 | 1 | 48.953 | 39.024 | 0.009 | 0.846 | 48.953 | 31.100 | 1.625 | 0 | 0 | 1.034 |
| 4096/1 | 4 | 165.271 | 151.276 | 0.054 | 2.659 | 165.271 | 118.048 | 3.787 | 0 | 0 | 1.045 |


### Nsight Systems 2026.3.2: 20261102T035803Z-trtllm-prefill-nsys, bf16
[CUDA completeness diagnostics, exact bytes and engine counters](results/20261102T035803Z-trtllm-prefill-nsys/nsys-decomposition.json). OSRT waits overlap compute. Incomplete-CUDA rows cannot support idle/fusion conclusions.
Native queue/prefill histogram means below are admitted only when count deltas equal this cohort request count. They are per-request engine intervals and overlap GPU work; they are not exclusive scheduler CPU time. Client JSON encode and SSE-parse CPU durations appear separately in the uninstrumented tables above.

| I/O | B | profile wall ms | L1 ms | L2 ms | L3 ms | L6 CUDA ms | L4 mean queue ms/req | mean engine prefill ms/req | CUDA qualified | named fusion delete ceiling x |
|---|---|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 44.757 | 4.573 | 0.004 | 1.639 | 0.000 | unknown | unknown | False | unqualified |
| 512/1 | 4 | 44.565 | 14.879 | 0.020 | 2.974 | 0.000 | unknown | unknown | False | unqualified |
| 1024/1 | 1 | 26.815 | 8.254 | 0.004 | 2.402 | 0.000 | unknown | unknown | False | unqualified |
| 1024/1 | 4 | 47.572 | 28.504 | 0.027 | 3.065 | 0.000 | unknown | unknown | False | unqualified |
| 2048/4 | 1 | 27.492 | 16.800 | 0.028 | 2.065 | 0.000 | unknown | unknown | False | unqualified |
| 2048/4 | 4 | 72.817 | 58.086 | 0.041 | 2.930 | 0.000 | unknown | unknown | False | unqualified |
| 4096/1 | 1 | 49.144 | 37.387 | 0.006 | 1.656 | 0.000 | unknown | unknown | False | unqualified |
| 4096/1 | 4 | 155.954 | 143.803 | 0.042 | 4.514 | 0.000 | unknown | unknown | False | unqualified |


### Nsight Systems 2026.3.2: 20261102T040313Z-sglang-prefill-nsys, bf16
[CUDA completeness diagnostics, exact bytes and engine counters](results/20261102T040313Z-sglang-prefill-nsys/nsys-decomposition.json). OSRT waits overlap compute. Incomplete-CUDA rows cannot support idle/fusion conclusions.
Native queue/prefill histogram means below are admitted only when count deltas equal this cohort request count. They are per-request engine intervals and overlap GPU work; they are not exclusive scheduler CPU time. Client JSON encode and SSE-parse CPU durations appear separately in the uninstrumented tables above.

| I/O | B | profile wall ms | L1 ms | L2 ms | L3 ms | L6 CUDA ms | L4 mean queue ms/req | mean engine prefill ms/req | CUDA qualified | named fusion delete ceiling x |
|---|---|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 12.398 | 4.399 | 0.009 | 0.795 | 0.000 | 0.189 | unknown | False | unqualified |
| 512/1 | 4 | 22.851 | 14.780 | 0.038 | 1.621 | 0.039 | 0.215 | unknown | False | unqualified |
| 1024/1 | 1 | 13.102 | 7.960 | 0.009 | 0.741 | 0.000 | 0.144 | unknown | False | unqualified |
| 1024/1 | 4 | 38.052 | 28.373 | 0.043 | 1.602 | 0.000 | 0.204 | unknown | False | unqualified |
| 2048/4 | 1 | 26.237 | 21.713 | 0.018 | 1.096 | 0.000 | 0.143 | unknown | False | unqualified |
| 2048/4 | 4 | 72.688 | 65.211 | 0.038 | 2.197 | 0.000 | 0.250 | unknown | False | unqualified |
| 4096/1 | 1 | 47.430 | 39.067 | 0.012 | 0.794 | 0.000 | 0.167 | unknown | False | unqualified |
| 4096/1 | 4 | 161.560 | 151.245 | 0.068 | 2.404 | 0.000 | 9.294 | unknown | False | unqualified |


### Kineto: 20261102T042022Z-sglang-prefill-nvfp4, nvfp4
[Raw attribution and tool boundary](results/20261102T042022Z-sglang-prefill-nvfp4/path-decomposition.json); versions in the same run's environment.json.

| I/O | B | profile wall ms | L1 ms | L2 ms | L3 ms | L4 coverage ms | L5 coverage ms | L6 ms | minor faults | major faults | named fusion delete ceiling x |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 18.169 | 2.706 | 0.008 | 1.001 | 18.169 | 0.863 | 1.705 | 9 | 4 | 1.020 |
| 512/1 | 4 | 18.859 | 5.430 | 0.013 | 0.994 | 18.859 | 0.878 | 1.740 | 0 | 0 | 1.047 |
| 1024/1 | 1 | 16.773 | 4.411 | 0.008 | 0.922 | 16.773 | 0.726 | 1.273 | 0 | 0 | 1.031 |
| 1024/1 | 4 | 32.873 | 13.770 | 0.021 | 2.002 | 32.873 | 1.305 | 2.738 | 0 | 0 | 1.053 |
| 2048/4 | 1 | 24.670 | 13.729 | 0.016 | 1.840 | 24.670 | 2.272 | 1.975 | 1 | 0 | 1.061 |
| 2048/4 | 4 | 51.481 | 37.044 | 0.033 | 2.954 | 51.481 | 13.248 | 3.261 | 0 | 0 | 1.078 |
| 4096/1 | 1 | 35.426 | 24.980 | 0.009 | 1.030 | 35.426 | 16.163 | 1.869 | 0 | 0 | 1.045 |
| 4096/1 | 4 | 110.358 | 97.215 | 0.035 | 3.105 | 110.358 | 61.155 | 4.451 | 0 | 0 | 1.066 |


### Nsight Systems 2026.3.2: 20261102T043230Z-vllm-prefill-nsys, bf16
[CUDA completeness diagnostics, exact bytes and engine counters](results/20261102T043230Z-vllm-prefill-nsys/nsys-decomposition.json). OSRT waits overlap compute. Incomplete-CUDA rows cannot support idle/fusion conclusions.
Native queue/prefill histogram means below are admitted only when count deltas equal this cohort request count. They are per-request engine intervals and overlap GPU work; they are not exclusive scheduler CPU time. Client JSON encode and SSE-parse CPU durations appear separately in the uninstrumented tables above.

| I/O | B | profile wall ms | L1 ms | L2 ms | L3 ms | L6 CUDA ms | L4 mean queue ms/req | mean engine prefill ms/req | CUDA qualified | named fusion delete ceiling x |
|---|---|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 11.921 | 4.132 | 0.003 | 0.950 | 0.027 | 0.018 | 8.057 | False | unqualified |
| 512/1 | 4 | 22.410 | 13.754 | 0.005 | 2.438 | 0.045 | 0.008 | 13.032 | False | unqualified |
| 1024/1 | 1 | 11.860 | 7.417 | 0.003 | 1.234 | 0.000 | 0.007 | 9.133 | False | unqualified |
| 1024/1 | 4 | 37.766 | 26.921 | 0.022 | 2.518 | 0.000 | 0.010 | 21.143 | False | unqualified |
| 2048/4 | 1 | 25.635 | 20.298 | 0.052 | 1.795 | 0.000 | 0.009 | 17.527 | False | unqualified |
| 2048/4 | 4 | 69.334 | 61.086 | 0.015 | 2.261 | 0.000 | 0.008 | 41.204 | False | unqualified |
| 4096/1 | 1 | 42.798 | 33.935 | 0.003 | 0.959 | 0.000 | 0.006 | 36.266 | False | unqualified |
| 4096/1 | 4 | 146.227 | 131.997 | 0.034 | 3.834 | 0.039 | 6.733 | 79.561 | False | unqualified |


### Kineto: 20261102T050355Z-vllm-prefill-nvfp4, nvfp4
[Raw attribution and tool boundary](results/20261102T050355Z-vllm-prefill-nvfp4/path-decomposition.json); versions in the same run's environment.json.

| I/O | B | profile wall ms | L1 ms | L2 ms | L3 ms | L4 coverage ms | L5 coverage ms | L6 ms | minor faults | major faults | named fusion delete ceiling x |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512/1 | 1 | 62.303 | 2.601 | 0.005 | 2.146 | 57.570 | 62.303 | 3.146 | 14 | 0 | 1.003 |
| 512/1 | 4 | 88.275 | 7.168 | 0.008 | 2.733 | 79.470 | 88.275 | 4.901 | 20 | 0 | 1.006 |
| 1024/1 | 1 | 41.894 | 4.747 | 0.004 | 1.346 | 38.010 | 41.894 | 2.448 | 5 | 0 | 1.006 |
| 1024/1 | 4 | 85.678 | 13.243 | 0.008 | 2.641 | 76.858 | 85.678 | 5.330 | 14 | 0 | 1.011 |
| 2048/4 | 1 | 51.071 | 14.117 | 0.012 | 2.166 | 46.822 | 51.071 | 3.487 | 5 | 0 | 1.016 |
| 2048/4 | 4 | 116.615 | 34.378 | 0.041 | 4.644 | 109.321 | 116.615 | 9.639 | 36 | 0 | 1.019 |
| 4096/1 | 1 | 52.432 | 21.958 | 0.004 | 1.358 | 40.835 | 52.432 | 3.471 | 5 | 0 | 1.017 |
| 4096/1 | 4 | 153.253 | 81.194 | 0.048 | 4.703 | 134.971 | 153.253 | 13.093 | 83 | 0 | 1.029 |

## NVFP4 short-decode capacity point

g485 / modelos-vfio / RTX 5090; 20261102T052113Z; vLLM 0.32.0 / Torch 2.13.0, Qwen3-0.6B W4A4 NVFP4, explicit BF16 KV. 128 input / 32 output, B1/B16, three synchronized one-cohort repeats per batch. B1 has only three latency observations. Host CPU is physical QEMU user+system CPU, including guest/client/kernel and bracketing overhead. [Command and boundary](results/20261102T052113Z-vllm-path-nvfp4-kvbf16-traffic/manifest.json).

| B | output token/s | TTFT P50 ms | TTFT P99 ms | host CPU ms/out token | sampled device GB incl. KV |
|---|---|---|---|---|---|
| 1 | 602.610 | 10.480 | 11.756 | 2.708 | 29.395 |
| 16 | 5934.838 | 36.031 | 37.338 | 0.273 | 29.504 |

## NVFP4 free-generation token equality

g485 / modelos-vfio / RTX 5090, 2026-11-02 UTC; engine versions per row. Twelve fixed text prompts, identical pretokenized input IDs, B1, greedy 32-output requests; 384 output tokens. Candidate W4A4 NVFP4, reference BF16; an explicit KV override is listed where used. Rate includes each request submission through response drain, excludes inter-request client setup; it is not the separate batch-capacity sweep. vLLM auto-FP8 KV loading warns of scale 1.0. Same-engine BF16 references are preferred; any cross-engine comparison is explicitly labelled. Sequence/position equality after autoregressive divergence is not a general accuracy score.

[Full generated-ID comparison and reference runs](results/nvfp4-quality.json).

| BF16 reference run | engine/version | output token/s |
|---|---|---|
| 20261102T033304Z-vllm-quality | vllm/0.32.0 | 579.590 |
| 20261102T054317Z-trtllm-quality | trtllm/1.2.1 | 541.266 |


| candidate run | engine/version | reference engine | KV override | equal 32-token sequences | equal token positions | output token/s |
|---|---|---|---|---|---|---|
| 20261102T040722Z-vllm-quality-nvfp4 | vllm/0.32.0 | vllm | auto (FP8 in server log) | 1/12 | 68/384 | 753.162 |
| 20261102T043403Z-vllm-quality-nvfp4 | vllm/0.32.0 | vllm | auto (FP8 in server log) | 1/12 | 68/384 | 746.307 |
| 20261102T044731Z-vllm-quality-nvfp4-kvbf16 | vllm/0.32.0 | vllm | bfloat16 | 1/12 | 54/384 | 643.830 |
| 20261102T053333Z-trtllm-quality-nvfp4 | trtllm/1.2.1 | trtllm | auto (FP8 in server log) | 1/12 | 42/384 | 508.192 |

