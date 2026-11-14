# 2x ledger — quote 56 / quote 57

**g485 RTX 5090 VFIO · 2026-11-03 UTC · SGLang 0.5.23 / Torch 2.14.1+cu130 · NCU 2026.3.1.2 / driver 615.78.08 · Qwen3-0.6B BF16.** Stock Linux, 4 vCPU/24 GiB; native `one_batch_server.run_one_case`, fresh batched HTTP/SSE, tokenizer excluded, warm engine/empty initial radix cache; median of 3. T=Triton, N=T plus disabled overlap, C=T plus Torch compile. Each admitted setting passes 128/128 and five short streams against stock SGLang at the same precision.

| Shape / B | Best eligible SGLang tok/s | 2x target | HTTP decode-gap ms / NCU range ms | NCU read / write GB | Read-only ceiling tok/s |
|---|---:|---:|---:|---:|---:|
| 128/128 B1 | 754.9 T | 1,514.6 | 1.274 / 9.226 | 1.1433 / 0.0069 D | 1,491 |
| 128/128 B4 | 2,393.6 T | 4,787.1 | 1.613 / 12.706 | 1.2529 / 0.0141 D | 5,445 |
| 128/128 B16 | 7,159.6 T | 14,319.1 | 2.094 / 16.349 | 1.4311 / 0.0382 D | 19,084 |
| 128/128 B64 | 6,956.0 N | 13,911.9 | 8.780 / — | — | — |
| 64/1 B1 | 145.0 T | 359.0 | — / 35.464 | 1.1958 / 0.0160 | 1,426 |
| 64/1 B4 | 526.0 N | 1,051.9 | — / 42.480 | 1.1961 / 0.0554 | 5,701 |
| 512/1 B1 | 57,924.8 N | 115,849.6 | — / 41.113 | 1.1959 / 0.0726 | 729,945 |
| 512/1 B4 | 107,348.6 T | 214,697.3 | — / 37.656 | 1.2146 / 2.6253 | 2,874,649 |
| 1024/1 B1 | 79,252.8 N | 158,505.6 | — / 58.563 | 1.1989 / 0.4116 | 1,456,211 |
| 1024/1 B4 | 125,393.9 N | 250,787.8 | — / 53.930 | 1.7019 / 5.2421 | 4,103,112 |
| 2048/4 B1 | 150.2 T | 300.5 | 1.570 / 64.597 | 5.5225 / 2.6361 | 1,235 |
| 2048/4 B4 | 224.7 T | 449.5 | 2.074 / 101.425 | 12.0391 / 12.5139 | 2,266 |
| 4096/1 B1 | 92,833.9 N | 185,667.8 | — / 62.389 | 1.7470 / 5.2358 | 3,997,372 |
| 4096/1 B4 | 106,624.7 T | 213,249.3 | — / 164.918 | 11.3203 / 24.8499 | 2,467,539 |

**Read streaming: 1704.9 GB/s attained**, 2-GiB read/reduce buffer, CUDA events (7 x 30 launches), independent NCU byte counter; no model/TCP. Ceiling uses unchanged measured reads / attained bandwidth, ignores writes/compute/host work, and is conditional, not a hardware limit. Decode rows use measured P + 127 x D (KV-growth extrapolation); D denotes one decode forward. NCU milliseconds include profiler perturbation, not normal step latency. Long output=1 rows use prompt tok/s; 64/1 and output>1 use output tok/s.

**Targets:** retain the brief as a floor and raise it for stronger eligible settings. Independently require 1.3x the strongest matched alternative: historical OpenAI B64 vLLM 20,974.29 implies 27,266.58; a native-batch headline needs its own matched alternative. Auto attention and Torch compile failed the five-short-stream gate. The old 1.192-GB counter and 74% GEMV share are respectively eager and B1 measurements; neither is a B16 fact.

**Changed / next:** use production SGLang kernels and its HTTP harness; no new inference kernel or OS gain is claimed. Raw files stay in `/workspaces/perf/q56/` (none committed). `PERF_SUITE=ceiling PERF_2X_MODE=tune PERF_2X_CONFIG=triton serve/perf/run.sh sglang`; change mode to `ncu` for counters. The wrapper holds `flock /workspaces/gpu.lock`. B16 already reads about one model image per batch, not sixteen: merging 113 calls is not a 113x traffic saving. Host layers are not separately attributed here and no residual is credited to the OS. Hand off the B16 traffic budget to mega; perf stops after publishing. No additional Flash-Next runs.
