# Whole-path measurements

Generated 2026-11-02T02:12:08Z. Every row is **g485 / modelos-vfio / RTX 5090 VFIO**, four vCPUs.
The run ID supplies the UTC measurement date/time; links bind commands, versions, image/source hashes and measurement boundary.
Server latency cells are medians of repeat statistics (P99 is the median repeat P99, not a pooled tail or confidence interval).
GPU profiles are separate instrumented cohorts. Their layer intervals overlap and must not be added to partition request latency.
Short-output throughput is output tokens/s; compare request rates/TTFT as well. One output token makes output tokens/s equal requests/s.

## Ordinary Linux service and offload matrices

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

| Run / engine version / tool | Input/output | Batch | Repeats / requests | Output token/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput lower/upper token/s | QEMU CPU ms/output token |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 64/1 | 1 | 3 / 48 | 185.28 | 5.161/6.678 | n/a | 185.28/185.28 | 7.500 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 64/1 | 16 | 3 / 96 | 797.82 | 18.851/19.608 | n/a | 797.82/797.82 | 2.500 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 128/128 | 1 | 3 / 48 | 624.31 | 6.676/8.137 | 1.562/1.979 | 585.29/624.31 | 1.670 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 128/128 | 16 | 3 / 96 | 6400.63 | 25.624/27.081 | 2.304/2.846 | 6400.63/6400.63 | 0.159 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 512/8 | 1 | 3 / 48 | 402.93 | 9.364/10.987 | 1.546/1.852 | 402.93/402.93 | 2.734 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 512/8 | 16 | 3 / 96 | 1709.40 | 58.878/61.707 | 2.635/3.436 | 1678.09/1709.40 | 0.508 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 1024/16 | 1 | 3 / 48 | 452.13 | 11.794/12.742 | 1.603/1.963 | 451.00/452.13 | 2.305 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 1024/16 | 16 | 3 / 96 | 1627.03 | 70.486/117.654 | 3.207/43.028 | 822.50/1627.03 | 0.449 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 2048/32 | 1 | 3 / 48 | 445.56 | 21.256/22.093 | 1.665/2.249 | 417.72/445.56 | 2.031 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/manifest.json) / vllm 0.32.0 / resident weights / kineto | 2048/32 | 16 | 3 / 96 | 1411.14 | 144.427/232.243 | 4.444/55.000 | 619.46/705.57 | 0.391 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 64/1 | 1 | 3 / 48 | 170.10 | 5.608/7.576 | n/a | 170.10/170.10 | 10.625 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 64/1 | 16 | 3 / 96 | 753.73 | 18.702/21.084 | n/a | 753.73/753.73 | 3.437 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 128/128 | 1 | 3 / 48 | 758.00 | 6.919/8.376 | 1.274/1.637 | 758.00/758.00 | 2.007 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 128/128 | 16 | 3 / 96 | 6900.29 | 25.895/37.047 | 2.095/2.826 | 6900.29/6900.29 | 0.251 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 512/8 | 1 | 3 / 48 | 470.44 | 7.763/8.940 | 1.344/1.716 | 470.44/470.44 | 3.281 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 512/8 | 16 | 3 / 96 | 1753.05 | 56.794/58.850 | 2.164/5.448 | 1753.05/1753.05 | 0.977 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 1024/16 | 1 | 3 / 48 | 466.55 | 11.917/13.057 | 1.503/1.940 | 466.55/466.55 | 3.125 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 1024/16 | 16 | 3 / 96 | 1601.56 | 72.719/117.729 | 3.038/44.414 | 1501.46/1501.46 | 0.898 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 2048/32 | 1 | 3 / 48 | 439.55 | 21.509/22.373 | 1.676/2.135 | 439.55/439.55 | 3.164 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/manifest.json) / sglang 0.5.23 / resident weights / kineto | 2048/32 | 16 | 3 / 96 | 1349.01 | 145.634/243.651 | 4.287/158.549 | 590.19/590.19 | 0.986 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=4 / kineto | 64/1 | 1 | 3 / 48 | 3.95 | 252.603/255.330 | n/a | 3.95/3.95 | 33.125 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=4 / kineto | 64/1 | 16 | 3 / 96 | 5.08 | 3127.287/3149.434 | n/a | 0.32/0.32 | 19.375 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=4 / kineto | 128/32 | 1 | 3 / 48 | 9.76 | 310.652/315.944 | 95.702/98.256 | 0.00/0.00 | 12.656 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=4 / kineto | 128/32 | 16 | 3 / 96 | 62.44 | 5152.797/5254.541 | 96.809/101.921 | 0.00/0.00 | 1.748 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=4 / kineto | 512/8 | 1 | 3 / 48 | 5.53 | 774.329/783.134 | 95.745/99.109 | 0.00/0.00 | 20.000 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=4 / kineto | 512/8 | 16 | 3 / 96 | 7.61 | 16124.419/16162.946 | 97.088/99.993 | 0.00/0.00 | 11.836 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 64/1 | 1 | 3 / 48 | 180.43 | 5.196/7.645 | n/a | 180.43/180.43 | 7.500 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 64/1 | 16 | 3 / 96 | 692.76 | 16.839/25.076 | n/a | 692.76/692.76 | 2.813 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 128/128 | 1 | 3 / 48 | 621.21 | 6.653/8.718 | 1.566/1.951 | 621.21/621.21 | 1.660 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 128/128 | 16 | 3 / 96 | 6283.27 | 25.800/30.457 | 2.333/2.938 | 6283.27/6283.27 | 0.173 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 512/8 | 1 | 3 / 48 | 389.92 | 10.034/12.589 | 1.547/1.890 | 389.92/389.92 | 3.047 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 512/8 | 16 | 3 / 96 | 1636.80 | 61.879/63.379 | 2.597/3.770 | 1574.55/1636.80 | 0.664 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 1024/16 | 1 | 3 / 48 | 447.07 | 12.456/13.596 | 1.597/1.936 | 447.07/447.07 | 2.344 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 1024/16 | 16 | 3 / 96 | 1606.00 | 73.308/115.862 | 3.203/43.275 | 1606.00/1606.00 | 0.469 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 2048/32 | 1 | 3 / 48 | 443.94 | 21.427/23.173 | 1.669/2.040 | 443.94/443.94 | 2.070 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/manifest.json) / vllm 0.32.0 / resident weights / kineto | 2048/32 | 16 | 3 / 96 | 1400.04 | 145.374/237.633 | 4.457/55.033 | 697.20/697.20 | 0.420 |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=4 / kineto | 128/32 | 1 | 3 / 3 | 9.72 | 310.575/310.575 | 96.151/97.779 | 0.00/0.00 | 13.437 |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=4 / kineto | 128/32 | 16 | 3 / 48 | 61.65 | 5271.640/5271.736 | 98.065/102.801 | 0.00/0.00 | 1.543 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=4 / kineto | 64/1 | 1 | 3 / 48 | 10.23 | 96.315/100.832 | n/a | 10.23/10.23 | 117.500 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=4 / kineto | 64/1 | 16 | 3 / 96 | 64.34 | 244.673/249.501 | n/a | 64.34/64.34 | 21.875 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=4 / kineto | 128/32 | 1 | 3 / 48 | 11.03 | 98.605/102.549 | 90.397/92.553 | 0.00/0.00 | 99.063 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=4 / kineto | 128/32 | 16 | 3 / 96 | 162.04 | 321.042/322.542 | 91.518/95.221 | 0.00/0.00 | 6.982 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=4 / kineto | 512/8 | 1 | 3 / 48 | 10.57 | 123.730/127.726 | 90.397/92.513 | 0.00/0.00 | 104.297 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=4 / kineto | 512/8 | 16 | 3 / 96 | 91.59 | 710.368/793.444 | 92.148/96.510 | 0.00/0.00 | 12.461 |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=0 / kineto | 128/32 | 1 | 3 / 3 | 96.02 | 18.143/18.143 | 10.128/10.836 | 96.02/96.02 | 4.062 |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/manifest.json) / vllm 0.32.0 / --cpu-offload-gb=0 / kineto | 128/32 | 16 | 3 / 48 | 1030.57 | 151.651/152.050 | 11.072/11.929 | 966.16/966.16 | 0.391 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 64/1 | 1 | 3 / 48 | 172.32 | 5.293/7.765 | n/a | 172.32/172.32 | 13.125 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 64/1 | 16 | 3 / 96 | 654.97 | 20.093/25.530 | n/a | 654.97/654.97 | 6.562 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 128/128 | 1 | 3 / 48 | 758.43 | 6.766/8.887 | 1.275/1.620 | 758.43/758.43 | 2.061 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 128/128 | 16 | 3 / 96 | 7008.56 | 22.360/29.807 | 2.094/3.917 | 7008.56/7008.56 | 0.276 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 512/8 | 1 | 3 / 48 | 465.86 | 7.906/9.407 | 1.346/1.707 | 465.86/465.86 | 3.672 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 512/8 | 16 | 3 / 96 | 1818.00 | 55.858/59.079 | 1.507/42.378 | 1818.00/1818.00 | 1.328 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 1024/16 | 1 | 3 / 48 | 469.03 | 11.897/13.368 | 1.507/1.893 | 469.03/469.03 | 3.359 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 1024/16 | 16 | 3 / 96 | 1615.26 | 70.722/111.601 | 3.061/44.313 | 1514.31/1514.31 | 1.074 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 2048/32 | 1 | 3 / 48 | 438.60 | 21.513/23.078 | 1.672/2.165 | 438.60/438.60 | 3.359 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/manifest.json) / sglang 0.5.23 / resident weights / kineto | 2048/32 | 16 | 3 / 96 | 1340.53 | 149.585/247.423 | 4.282/156.035 | 586.48/586.48 | 1.074 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/manifest.json) / llama b12032 / --n-gpu-layers=24 / nsys | 128/32 | 1 | 3 / 3 | 7.36 | 415.285/415.285 | unknown/unknown | 0.00/7.36 | 500.000 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/manifest.json) / llama b12032 / --n-gpu-layers=24 / nsys | 128/32 | 16 | 3 / 48 | 45.18 | 2770.903/2826.479 | unknown/unknown | 0.00/0.00 | 74.375 |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=4 / kineto | 128/32 | 1 | 3 / 3 | 10.98 | 98.411/98.411 | 90.499/92.678 | 0.00/0.00 | 101.562 |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=4 / kineto | 128/32 | 16 | 3 / 48 | 162.29 | 321.770/322.635 | 91.627/95.051 | 0.00/0.00 | 7.109 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/manifest.json) / llama b12032 / --n-gpu-layers=24 / kineto | 64/1 | 1 | 3 / 48 | 2.45 | 407.181/420.594 | n/a | 0.00/2.45 | 652.500 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/manifest.json) / llama b12032 / --n-gpu-layers=24 / kineto | 64/1 | 16 | 3 / 96 | 11.31 | 1384.788/1436.166 | n/a | 0.00/0.00 | 129.688 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/manifest.json) / llama b12032 / --n-gpu-layers=24 / kineto | 128/32 | 1 | 3 / 48 | 7.40 | 418.633/437.364 | unknown/unknown | 0.00/7.40 | 495.215 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/manifest.json) / llama b12032 / --n-gpu-layers=24 / kineto | 128/32 | 16 | 3 / 96 | 45.93 | 2828.133/2887.204 | unknown/unknown | 0.00/0.00 | 70.898 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/manifest.json) / llama b12032 / --n-gpu-layers=24 / kineto | 512/8 | 1 | 3 / 48 | 5.75 | 468.586/618.010 | unknown/unknown | 0.00/5.75 | 529.531 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/manifest.json) / llama b12032 / --n-gpu-layers=24 / kineto | 512/8 | 16 | 3 / 96 | 9.96 | 7447.338/11412.002 | unknown/unknown | 0.00/0.00 | 213.477 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=0 / kineto | 128/32 | 1 | 3 / 3 | 100.39 | 17.479/17.479 | 9.697/10.309 | 100.39/100.39 | 15.937 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/manifest.json) / sglang 0.5.23 / --cpu-offload-gb=0 / kineto | 128/32 | 16 | 3 / 48 | 1036.46 | 161.905/163.875 | 10.778/13.304 | 971.68/971.68 | 1.445 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/manifest.json) / vllm 0.32.0 / --offload-group-size=3, --offload-num-in-group=1, --offload-prefetch-step=1 / kineto | 128/32 | 1 | 3 / 3 | 10.66 | 105.050/105.050 | 93.514/95.732 | 0.00/0.00 | 13.125 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/manifest.json) / vllm 0.32.0 / --offload-group-size=3, --offload-num-in-group=1, --offload-prefetch-step=1 / kineto | 128/32 | 16 | 3 / 48 | 156.52 | 353.659/353.767 | 93.940/98.935 | 0.00/0.00 | 1.055 |
| [20261102T014322Z-llama-offload-traffic](20261102T014322Z-llama-offload-traffic/manifest.json) / llama b12032 / --n-gpu-layers=24 / kineto | 128/32 | 1 | 3 / 3 | 7.50 | 418.698/418.698 | unknown/unknown | 0.00/7.50 | 491.250 |
| [20261102T014322Z-llama-offload-traffic](20261102T014322Z-llama-offload-traffic/manifest.json) / llama b12032 / --n-gpu-layers=24 / kineto | 128/32 | 16 | 3 / 48 | 46.32 | 2721.718/2727.781 | unknown/unknown | 0.00/0.00 | 70.996 |

## Separate Kineto cohorts: measured intervals along layers 1–6

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

All rows: g485 RTX 5090, versions/date/command from the named run, exact shape and batch below. Units are **milliseconds per complete client cohort**, not per output token.
L1 kernel union; L2 memcpy/memset union; L3 CUDA launch API union; L4 scheduling-name CPU annotation union; L5 request/protocol-name CPU annotation union; L6 allocation-name CPU/API annotation union.
L4/L5 include enclosing scopes and waiting; these are trace coverage, not exclusive CPU execution or causal time. Fault counts do not measure fault service duration.

| Run | Input/output | Batch | Profiled client wall | L1 | L2 | L3 | L4 coverage | L5 coverage | L6 coverage | Minor/major faults |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 64/1 | 1 | 23.593 | 1.509 | 0.003 | 0.880 | 19.449 | 23.593 | 1.272 | 94/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 64/1 | 16 | 49.974 | 7.749 | 0.005 | 2.115 | 34.334 | 49.974 | 4.533 | 520/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 128/128 | 1 | 239.953 | 200.180 | 0.252 | 28.644 | 233.132 | 239.953 | 14.974 | 3359/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 128/128 | 16 | 359.412 | 306.795 | 0.354 | 26.996 | 342.625 | 359.412 | 41.553 | 78/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 512/8 | 1 | 42.639 | 15.165 | 0.015 | 2.272 | 39.479 | 42.639 | 2.373 | 120/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 512/8 | 16 | 102.934 | 63.051 | 0.022 | 3.080 | 85.701 | 102.934 | 8.127 | 28/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 1024/16 | 1 | 48.759 | 31.388 | 0.037 | 3.545 | 42.231 | 48.759 | 3.315 | 20/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 1024/16 | 16 | 177.196 | 145.978 | 0.068 | 6.712 | 168.197 | 177.196 | 16.251 | 46/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 2048/32 | 1 | 80.968 | 66.936 | 0.082 | 6.905 | 74.780 | 80.968 | 5.596 | 3/0 |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 2048/32 | 16 | 386.865 | 353.875 | 0.166 | 14.529 | 374.048 | 386.865 | 31.795 | 137/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 64/1 | 1 | 18.553 | 1.634 | 0.009 | 0.932 | 18.553 | 0.977 | 1.570 | 21/4 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 64/1 | 16 | 42.340 | 8.034 | 0.038 | 1.917 | 42.340 | 2.345 | 2.828 | 1/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 128/128 | 1 | 244.963 | 164.178 | 0.358 | 23.476 | 244.963 | 33.870 | 18.493 | 1/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 128/128 | 16 | 342.005 | 278.535 | 0.288 | 25.905 | 342.005 | 81.400 | 21.530 | 60/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 512/8 | 1 | 30.501 | 14.025 | 0.023 | 2.313 | 30.501 | 3.148 | 2.326 | 0/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 512/8 | 16 | 92.127 | 62.457 | 0.084 | 3.525 | 92.127 | 37.704 | 4.967 | 0/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 1024/16 | 1 | 47.234 | 30.586 | 0.041 | 3.941 | 47.234 | 5.381 | 4.061 | 0/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 1024/16 | 16 | 169.371 | 145.418 | 0.183 | 6.083 | 169.371 | 87.056 | 7.109 | 0/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 2048/32 | 1 | 83.169 | 68.551 | 0.083 | 6.760 | 83.169 | 16.114 | 6.142 | 0/0 |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 2048/32 | 16 | 387.378 | 365.251 | 0.258 | 11.321 | 387.378 | 246.462 | 12.390 | 2/0 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 64/1 | 1 | 261.248 | 250.352 | 0.026 | 1.316 | 257.521 | 261.248 | 1.431 | 105/1 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 64/1 | 16 | 3010.055 | 2974.101 | 0.032 | 2.021 | 2981.158 | 3010.055 | 4.086 | 866/0 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 128/32 | 1 | 3262.585 | 3251.762 | 0.120 | 27.349 | 3252.708 | 3262.585 | 13.254 | 26/0 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 128/32 | 16 | 7206.038 | 7193.186 | 0.196 | 21.251 | 7196.525 | 7206.038 | 23.870 | 589/0 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 512/8 | 1 | 1406.571 | 1394.616 | 0.079 | 4.665 | 1401.032 | 1406.571 | 3.538 | 293/0 |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 512/8 | 16 | 16351.085 | 16330.524 | 0.084 | 6.125 | 16336.405 | 16351.085 | 10.738 | 665/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 64/1 | 1 | 130.325 | 1.514 | 0.003 | 0.628 | 126.697 | 130.325 | 1.069 | 101/1 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 64/1 | 16 | 64.878 | 7.477 | 0.004 | 1.451 | 28.825 | 64.878 | 3.773 | 536/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 128/128 | 1 | 257.945 | 200.544 | 0.222 | 32.852 | 247.769 | 257.945 | 15.782 | 3357/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 128/128 | 16 | 378.312 | 315.257 | 0.379 | 33.826 | 362.738 | 378.312 | 42.514 | 55/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 512/8 | 1 | 48.005 | 15.190 | 0.013 | 2.995 | 43.105 | 48.005 | 2.635 | 7/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 512/8 | 16 | 105.516 | 63.352 | 0.023 | 4.845 | 95.315 | 105.516 | 9.238 | 37/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 1024/16 | 1 | 53.599 | 31.427 | 0.031 | 4.952 | 48.401 | 53.599 | 3.560 | 17/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 1024/16 | 16 | 182.340 | 145.999 | 0.066 | 7.620 | 171.117 | 182.340 | 15.699 | 58/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 2048/32 | 1 | 84.489 | 66.930 | 0.075 | 7.791 | 78.110 | 84.489 | 5.851 | 0/0 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 2048/32 | 16 | 399.903 | 355.452 | 0.193 | 19.864 | 385.016 | 399.903 | 34.896 | 54/0 |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/path-decomposition.json) | 128/32 | 1 | 3293.408 | 3282.256 | 0.123 | 19.049 | 3286.405 | 3293.408 | 7.880 | 140/1 |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/path-decomposition.json) | 128/32 | 16 | 7956.799 | 7938.166 | 0.210 | 21.202 | 7941.263 | 7956.799 | 17.844 | 328/0 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 64/1 | 1 | 124.370 | 11.071 | 80.224 | 2.106 | 124.370 | 76.147 | 23.269 | 21/7 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 64/1 | 16 | 251.384 | 75.172 | 161.217 | 3.070 | 251.384 | 208.560 | 3.520 | 11/0 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 128/32 | 1 | 2916.640 | 313.008 | 2590.433 | 22.117 | 2916.640 | 2811.796 | 9.222 | 2/0 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 128/32 | 16 | 3154.944 | 468.280 | 2662.900 | 25.388 | 3154.944 | 3008.281 | 14.892 | 3/0 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 512/8 | 1 | 762.375 | 106.889 | 645.392 | 6.670 | 762.375 | 722.575 | 3.762 | 0/0 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 512/8 | 16 | 1362.628 | 620.015 | 724.537 | 8.481 | 1362.628 | 1290.880 | 9.614 | 0/0 |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/path-decomposition.json) | 128/32 | 1 | 339.196 | 326.989 | 0.105 | 8.540 | 333.091 | 339.196 | 4.763 | 146/0 |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/path-decomposition.json) | 128/32 | 16 | 507.916 | 485.429 | 0.116 | 16.323 | 491.473 | 507.916 | 15.824 | 333/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 64/1 | 1 | 16.614 | 1.639 | 0.008 | 0.826 | 16.614 | 0.831 | 1.666 | 24/4 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 64/1 | 16 | 36.727 | 8.028 | 0.038 | 1.722 | 36.727 | 2.036 | 2.559 | 1/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 128/128 | 1 | 237.850 | 164.322 | 0.334 | 22.911 | 237.850 | 33.115 | 17.675 | 1/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 128/128 | 16 | 337.471 | 278.465 | 0.307 | 26.220 | 337.471 | 79.183 | 21.216 | 76/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 512/8 | 1 | 32.426 | 14.015 | 0.022 | 2.552 | 32.426 | 3.271 | 2.518 | 0/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 512/8 | 16 | 89.234 | 62.469 | 0.093 | 3.762 | 89.234 | 37.103 | 4.601 | 0/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 1024/16 | 1 | 46.133 | 30.588 | 0.048 | 3.828 | 46.133 | 5.265 | 3.821 | 0/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 1024/16 | 16 | 169.246 | 145.497 | 0.168 | 6.253 | 169.246 | 87.432 | 7.084 | 1/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 2048/32 | 1 | 82.633 | 68.599 | 0.079 | 7.041 | 82.633 | 16.192 | 6.059 | 0/0 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 2048/32 | 16 | 387.175 | 365.410 | 0.271 | 11.567 | 387.175 | 240.128 | 13.721 | 0/0 |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/path-decomposition.json) | 128/32 | 1 | 2900.646 | 312.799 | 2572.370 | 21.719 | 2900.646 | 2795.433 | 9.801 | 24/7 |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/path-decomposition.json) | 128/32 | 16 | 3160.070 | 484.208 | 2652.177 | 23.620 | 3160.070 | 3021.642 | 10.799 | 44/0 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/path-decomposition.json) | 128/32 | 1 | 326.835 | 314.064 | 0.199 | 8.613 | 326.835 | 253.395 | 10.138 | 12/4 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/path-decomposition.json) | 128/32 | 16 | 508.423 | 476.166 | 0.237 | 11.146 | 508.423 | 282.996 | 8.005 | 32/0 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/path-decomposition.json) | 128/32 | 1 | 3007.794 | 329.980 | 2771.608 | 36.004 | 2999.535 | 3007.794 | 11.678 | 380/1 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/path-decomposition.json) | 128/32 | 16 | 3202.125 | 489.631 | 2861.327 | 35.159 | 3181.478 | 3202.125 | 32.027 | 488/0 |

## Copy volumes and fusion ceilings in those same cohorts

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

Machine, versions, date, shape and batch match the linked Kineto cohorts above. HtoD/DtoH/DtoD are **observed memcpy payload bytes**; memset is excluded from byte totals.
UVA loads from host memory occur inside GPU kernels and are not memcpy events. They must not be reported as zero PCIe traffic.
The kernel-reduction requirement is `(1-1/1.3)*client_wall/kernel_union`; >100% means kernel deletion alone cannot reach 1.3x at that boundary.
Named elementwise deletion is an optimistic upper bound from norm/activation/RoPE/KV-store symbols, not a prediction that fusion removes all their math.

| Run | Input/output | Batch | HtoD / DtoH / DtoD bytes per output token | Kernel share of profiled client wall | Kernel reduction required for 1.3x | Delete all named elementwise ceiling | Delete all GPU copies ceiling |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 64/1 | 1 | 548.0 / 12.0 / 0.0 | 6.40% | 360.83% | 1.00419x | 1.00011x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 64/1 | 16 | 96.5 / 12.0 / 0.0 | 15.51% | 148.82% | 1.00675x | 1.00009x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 128/128 | 1 | 524.6 / 12.0 / 0.0 | 83.42% | 27.66% | 1.04738x | 1.00105x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 128/128 | 16 | 41.3 / 12.0 / 0.0 | 85.36% | 27.03% | 1.03406x | 1.00099x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 512/8 | 1 | 541.5 / 12.0 / 0.0 | 35.56% | 64.89% | 1.01811x | 1.00035x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 512/8 | 16 | 61.8 / 12.0 / 0.0 | 61.25% | 37.67% | 1.03320x | 1.00021x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 1024/16 | 1 | 540.8 / 12.0 / 0.0 | 64.37% | 35.85% | 1.03220x | 1.00077x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 1024/16 | 16 | 61.1 / 12.0 / 0.0 | 82.38% | 28.01% | 1.04028x | 1.00038x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 2048/32 | 1 | 540.5 / 12.0 / 0.0 | 82.67% | 27.91% | 1.04051x | 1.00102x |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/path-decomposition.json) | 2048/32 | 16 | 60.8 / 12.1 / 0.0 | 91.47% | 25.23% | 1.03800x | 1.00043x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 64/1 | 1 | 580.0 / 8.0 / 1048.0 | 8.81% | 262.07% | 1.01221x | 1.00049x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 64/1 | 16 | 587.5 / 8.0 / 1048.0 | 18.97% | 121.62% | 1.01700x | 1.00090x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 128/128 | 1 | 8.5 / 8.0 / 32.1 | 67.02% | 34.43% | 1.08929x | 1.00147x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 128/128 | 16 | 8.5 / 8.0 / 32.1 | 81.44% | 28.34% | 1.08696x | 1.00084x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 512/8 | 1 | 520.5 / 8.0 / 1041.0 | 45.98% | 50.19% | 1.05037x | 1.00077x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 512/8 | 16 | 520.5 / 8.0 / 1041.0 | 67.79% | 34.04% | 1.06222x | 1.00092x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 1024/16 | 1 | 516.2 / 8.0 / 1040.5 | 64.75% | 35.64% | 1.07296x | 1.00087x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 1024/16 | 16 | 516.2 / 8.0 / 1040.5 | 85.86% | 26.88% | 1.06924x | 1.00108x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 2048/32 | 1 | 514.1 / 8.0 / 1040.2 | 82.42% | 28.00% | 1.08442x | 1.00100x |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/path-decomposition.json) | 2048/32 | 16 | 514.3 / 8.0 / 1008.3 | 94.29% | 24.47% | 1.06120x | 1.00067x |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 64/1 | 1 | 548.0 / 12.0 / 0.0 | 95.83% | 24.08% | 1.01788x | 1.00010x |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 64/1 | 16 | 96.5 / 12.0 / 0.0 | 98.81% | 23.36% | 1.00635x | 1.00001x |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 128/32 | 1 | 525.5 / 12.0 / 0.0 | 99.67% | 23.15% | 1.00428x | 1.00004x |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 128/32 | 16 | 43.8 / 12.0 / 0.0 | 99.82% | 23.12% | 1.01052x | 1.00003x |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 512/8 | 1 | 541.5 / 12.0 / 0.0 | 99.15% | 23.27% | 1.00983x | 1.00006x |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/path-decomposition.json) | 512/8 | 16 | 61.8 / 12.0 / 0.0 | 99.87% | 23.11% | 1.00435x | 1.00001x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 64/1 | 1 | 548.0 / 12.0 / 0.0 | 1.16% | 1986.03% | 1.00076x | 1.00002x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 64/1 | 16 | 96.5 / 12.0 / 0.0 | 11.52% | 200.24% | 1.00532x | 1.00007x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 128/128 | 1 | 524.6 / 12.0 / 0.0 | 77.75% | 29.68% | 1.04421x | 1.00086x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 128/128 | 16 | 41.1 / 12.0 / 0.0 | 83.33% | 27.69% | 1.03252x | 1.00100x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 512/8 | 1 | 541.5 / 12.0 / 0.0 | 31.64% | 72.93% | 1.01616x | 1.00028x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 512/8 | 16 | 61.8 / 12.0 / 0.0 | 60.04% | 38.44% | 1.03275x | 1.00021x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 1024/16 | 1 | 540.8 / 12.0 / 0.0 | 58.63% | 39.36% | 1.02957x | 1.00058x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 1024/16 | 16 | 61.1 / 12.0 / 0.0 | 80.07% | 28.82% | 1.03930x | 1.00036x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 2048/32 | 1 | 540.5 / 12.0 / 0.0 | 79.22% | 29.13% | 1.03868x | 1.00088x |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/path-decomposition.json) | 2048/32 | 16 | 60.8 / 12.1 / 0.0 | 88.88% | 25.96% | 1.03683x | 1.00048x |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/path-decomposition.json) | 128/32 | 1 | 525.5 / 12.0 / 0.0 | 99.66% | 23.16% | 1.00417x | 1.00004x |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/path-decomposition.json) | 128/32 | 16 | 43.8 / 12.0 / 0.0 | 99.77% | 23.13% | 1.00947x | 1.00003x |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 64/1 | 1 | 4295154244.0 / 8.0 / 1048.0 | 8.90% | 259.25% | 1.00329x | 2.81726x |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 64/1 | 16 | 536894794.5 / 8.0 / 1272.0 | 29.90% | 77.17% | 1.00923x | 2.78797x |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 128/32 | 1 | 4295153698.1 / 8.0 / 80.2 | 10.73% | 215.03% | 1.00265x | 8.94108x |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 128/32 | 16 | 276836110.1 / 8.0 / 91.2 | 14.84% | 155.48% | 1.00466x | 6.41191x |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 512/8 | 1 | 4295154184.5 / 8.0 / 1041.0 | 14.02% | 164.59% | 1.00371x | 6.51696x |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/path-decomposition.json) | 512/8 | 16 | 302003512.4 / 8.0 / 1013.0 | 45.50% | 50.72% | 1.02169x | 2.13548x |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/path-decomposition.json) | 128/32 | 1 | 525.5 / 12.0 / 0.0 | 96.40% | 23.94% | 1.01438x | 1.00031x |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/path-decomposition.json) | 128/32 | 16 | 42.8 / 12.0 / 0.0 | 95.57% | 24.15% | 1.02126x | 1.00023x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 64/1 | 1 | 580.0 / 8.0 / 1048.0 | 9.86% | 233.97% | 1.01372x | 1.00051x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 64/1 | 16 | 587.5 / 8.0 / 1048.0 | 21.86% | 105.57% | 1.01976x | 1.00104x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 128/128 | 1 | 8.5 / 8.0 / 32.1 | 69.09% | 33.40% | 1.09216x | 1.00141x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 128/128 | 16 | 8.5 / 8.0 / 32.1 | 82.52% | 27.97% | 1.08823x | 1.00091x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 512/8 | 1 | 520.5 / 8.0 / 1041.0 | 43.22% | 53.39% | 1.04725x | 1.00069x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 512/8 | 16 | 520.5 / 8.0 / 1041.0 | 70.01% | 32.96% | 1.06438x | 1.00104x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 1024/16 | 1 | 516.2 / 8.0 / 1040.5 | 66.30% | 34.81% | 1.07490x | 1.00103x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 1024/16 | 16 | 516.2 / 8.0 / 1040.5 | 85.97% | 26.84% | 1.06933x | 1.00099x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 2048/32 | 1 | 514.1 / 8.0 / 1040.2 | 83.02% | 27.80% | 1.08516x | 1.00096x |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/path-decomposition.json) | 2048/32 | 16 | 514.3 / 8.0 / 1008.3 | 94.38% | 24.45% | 1.06129x | 1.00070x |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/path-decomposition.json) | 128/32 | 1 | 4295153698.1 / 8.0 / 80.2 | 10.78% | 214.00% | 1.00264x | 8.83600x |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/path-decomposition.json) | 128/32 | 16 | 276836110.1 / 8.0 / 80.2 | 15.32% | 150.61% | 1.00483x | 6.22192x |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/path-decomposition.json) | 128/32 | 1 | 34.1 / 8.0 / 80.2 | 96.09% | 24.02% | 1.02428x | 1.00061x |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/path-decomposition.json) | 128/32 | 16 | 34.1 / 8.0 / 80.2 | 93.66% | 24.64% | 1.03073x | 1.00047x |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/path-decomposition.json) | 128/32 | 1 | 4630714893.5 / 12.0 / 0.0 | 10.97% | 210.35% | 1.00148x | 12.73486x |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/path-decomposition.json) | 128/32 | 16 | 298464054.8 / 12.0 / 0.0 | 15.29% | 150.92% | 1.00299x | 9.39596x |

## Sampled PCIe traffic controls

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

All rows: g485 RTX 5090 VFIO, the linked run identifies versions/date. NVML RX/TX rates cover 20-ms hardware windows and are sampled at 50 ms.
Integrals are approximate **reported KB/output token**, not cumulative hardware bytes or memcpy-only traffic. Raw samples are retained outside Git with each run.

| Run | Input/output | Batch | PCIe RX KB/output token | PCIe TX KB/output token | Output token/s |
| --- | --- | ---: | ---: | ---: | ---: |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 64/1 | 1 | 120.3 | 31.5 | 180.43 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 64/1 | 16 | 1.4 | 4.5 | 692.76 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 128/128 | 1 | 59.4 | 18.9 | 621.21 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 128/128 | 16 | 7.9 | 2.9 | 6283.27 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 512/8 | 1 | 118.8 | 30.5 | 389.92 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 512/8 | 16 | 16.7 | 4.1 | 1636.80 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 1024/16 | 1 | 93.9 | 25.9 | 447.07 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 1024/16 | 16 | 11.3 | 5.4 | 1606.00 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 2048/32 | 1 | 76.9 | 24.0 | 443.94 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 2048/32 | 16 | 13.3 | 5.7 | 1400.04 |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/metrics.json) | 128/32 | 1 | 5476946.7 | 1065179.7 | 9.72 |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/metrics.json) | 128/32 | 16 | 637694.1 | 101161.2 | 61.65 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 64/1 | 1 | 5440355.1 | 394893.7 | 10.23 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 64/1 | 16 | 574499.6 | 48022.1 | 64.34 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 128/32 | 1 | 4822250.4 | 404779.3 | 11.03 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 128/32 | 16 | 303342.0 | 26480.9 | 162.04 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 512/8 | 1 | 4757261.2 | 386128.4 | 10.57 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 512/8 | 16 | 349733.5 | 27764.0 | 91.59 |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/metrics.json) | 128/32 | 1 | 64.5 | 37.9 | 96.02 |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/metrics.json) | 128/32 | 16 | 10.3 | 4.8 | 1030.57 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 64/1 | 1 | 187.2 | 59.7 | 172.32 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 64/1 | 16 | 1.6 | 3.5 | 654.97 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 128/128 | 1 | 43.0 | 12.3 | 758.43 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 128/128 | 16 | 2.7 | 0.8 | 7008.56 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 512/8 | 1 | 65.1 | 21.7 | 465.86 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 512/8 | 16 | 8.9 | 3.3 | 1818.00 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 1024/16 | 1 | 58.2 | 16.7 | 469.03 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 1024/16 | 16 | 9.1 | 3.4 | 1615.26 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 2048/32 | 1 | 50.7 | 15.8 | 438.60 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 2048/32 | 16 | 8.6 | 3.0 | 1340.53 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/metrics.json) | 128/32 | 1 | 171270.9 | 15374.6 | 7.36 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/metrics.json) | 128/32 | 16 | 76108.7 | 7842.4 | 45.18 |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/metrics.json) | 128/32 | 1 | 4828636.5 | 389704.0 | 10.98 |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/metrics.json) | 128/32 | 16 | 301832.8 | 25621.8 | 162.29 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 64/1 | 1 | 5735351.3 | 490398.0 | 2.45 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 64/1 | 16 | 1213374.2 | 103733.5 | 11.31 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 128/32 | 1 | 182936.0 | 17138.2 | 7.40 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 128/32 | 16 | 74772.5 | 7878.9 | 45.93 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 512/8 | 1 | 725409.9 | 74468.4 | 5.75 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 512/8 | 16 | 966998.9 | 93691.1 | 9.96 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/metrics.json) | 128/32 | 1 | 49.0 | 27.7 | 100.39 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/metrics.json) | 128/32 | 16 | 8.2 | 3.7 | 1036.46 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/metrics.json) | 128/32 | 1 | 5165619.0 | 435530.0 | 10.66 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/metrics.json) | 128/32 | 16 | 345823.9 | 26856.9 | 156.52 |
| [20261102T014322Z-llama-offload-traffic](20261102T014322Z-llama-offload-traffic/metrics.json) | 128/32 | 1 | 175290.2 | 15675.7 | 7.50 |
| [20261102T014322Z-llama-offload-traffic](20261102T014322Z-llama-offload-traffic/metrics.json) | 128/32 | 16 | 73649.6 | 7213.2 | 46.32 |

## Nsight Systems cross-checks

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

All rows: g485 RTX 5090 VFIO, Nsight Systems 2026.3.2.476. Engine/version/date are in the linked run. Each row is one instrumented cohort; API/OSRT unions overlap GPU work and each other.
Wall/kernel/copy/launch/allocator/OSRT units are ms. OSRT includes blocked waits, not just active CPU or networking work. Explicit UTC export aligns same-guest client and trace clocks.

| Run | Input/output | Batch | Client wall | GPU kernel | GPU copies | Launch API | Allocator API | OSRT coverage | Kernel share | Kernel reduction for 1.3x |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 1 | 7.962 | 1.561 | 0.008 | 0.998 | 0.021 | 7.962 | 19.60% | 117.74% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 16 | 27.358 | 7.847 | 0.030 | 1.837 | 0.253 | 27.358 | 28.68% | 80.45% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 1 | 171.627 | 156.360 | 0.526 | 13.852 | 0.000 | 171.627 | 91.10% | 25.33% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 16 | 302.763 | 269.172 | 0.342 | 17.827 | 0.032 | 302.763 | 88.91% | 25.96% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 1 | 19.074 | 13.482 | 0.030 | 1.819 | 0.185 | 19.074 | 70.68% | 32.65% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 16 | 78.024 | 64.481 | 0.096 | 3.972 | 0.238 | 78.024 | 82.64% | 27.92% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | 35.330 | 29.488 | 0.051 | 2.633 | 0.000 | 35.330 | 83.46% | 27.65% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | 156.413 | 143.994 | 0.160 | 5.031 | 0.256 | 156.413 | 92.06% | 25.07% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | 74.075 | 66.258 | 0.087 | 4.049 | 0.000 | 74.075 | 89.45% | 25.80% |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | 385.632 | 368.283 | 0.293 | 8.748 | 0.133 | 385.632 | 95.50% | 24.16% |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 64/1 | 1 | 7.389 | 1.447 | 0.003 | 1.072 | 0.025 | 7.389 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 64/1 | 16 | 44.613 | 8.558 | 0.007 | 2.874 | 0.258 | 44.613 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 128/128 | 1 | 208.196 | 189.298 | 2.012 | 18.208 | 0.029 | 208.196 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 128/128 | 16 | 326.622 | 296.772 | 0.329 | 18.529 | 0.364 | 326.622 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 512/8 | 1 | 24.724 | 14.536 | 0.112 | 2.426 | 0.250 | 24.724 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 512/8 | 16 | 78.472 | 62.688 | 0.022 | 2.692 | 0.434 | 78.472 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 1024/16 | 1 | 35.664 | 30.191 | 0.242 | 2.497 | 0.000 | 35.664 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 1024/16 | 16 | 158.639 | 144.938 | 0.070 | 8.825 | 0.237 | 158.639 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 2048/32 | 1 | 73.144 | 64.552 | 0.495 | 6.037 | 0.000 | 73.144 | unqualified | unqualified |
| [20261102T000620Z-vllm-path-nsys](20261102T000620Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 2048/32 | 16 | 374.848 | 229.258 | 0.148 | 10.929 | 0.025 | 374.848 | unqualified | unqualified |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 1 | 4432.676 | 220.182 | 373.872 | 9.066 | 0.000 | 4432.676 | 4.97% | 464.58% |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 1 | 4347.226 | 220.177 | 372.905 | 9.382 | 0.000 | 4347.226 | 5.06% | 455.64% |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 1 | 4315.139 | 220.161 | 372.525 | 8.868 | 0.000 | 4315.139 | 5.10% | 452.31% |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 16 | 12392.047 | 482.484 | 2719.584 | 632.377 | 0.003 | 12392.047 | 3.89% | 592.70% |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 16 | 11268.566 | 442.545 | 2419.099 | 25.339 | 0.000 | 11268.566 | 3.93% | 587.61% |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 16 | 11331.846 | 442.592 | 2388.210 | 23.048 | 0.000 | 11331.846 | 3.91% | 590.85% |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 64/1 | 1 | 7.993 | 1.442 | 0.002 | 0.760 | 0.000 | 7.993 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 64/1 | 16 | 21.428 | 7.598 | 0.004 | 1.551 | 0.000 | 21.428 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 128/128 | 1 | 207.033 | 189.405 | 1.974 | 13.778 | 0.000 | 207.033 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 128/128 | 16 | 322.488 | 296.458 | 0.308 | 21.143 | 0.259 | 322.488 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 512/8 | 1 | 23.500 | 14.548 | 0.110 | 2.480 | 0.000 | 23.500 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 512/8 | 16 | 77.571 | 62.720 | 0.021 | 2.616 | 0.168 | 77.571 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 1024/16 | 1 | 35.910 | 30.253 | 0.238 | 2.657 | 0.000 | 35.910 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 1024/16 | 16 | 161.339 | 144.974 | 0.071 | 4.341 | 0.000 | 161.339 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 2048/32 | 1 | 72.798 | 64.574 | 0.483 | 4.631 | 0.000 | 72.798 | unqualified | unqualified |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 2048/32 | 16 | 374.717 | 101.436 | 0.046 | 2.629 | 0.000 | 374.717 | unqualified | unqualified |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 1 | 7.063 | 1.566 | 0.008 | 0.732 | 0.000 | 7.063 | 22.17% | 104.08% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 16 | 26.612 | 8.953 | 0.055 | 2.701 | 0.045 | 26.612 | 33.64% | 68.59% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 1 | 172.182 | 156.482 | 0.663 | 14.146 | 0.000 | 172.182 | 90.88% | 25.39% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 16 | 297.972 | 267.366 | 0.355 | 15.717 | 0.029 | 297.972 | 89.73% | 25.72% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 1 | 18.151 | 13.545 | 0.027 | 1.636 | 0.000 | 18.151 | 74.62% | 30.92% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 16 | 74.765 | 61.733 | 0.086 | 3.124 | 0.000 | 74.765 | 82.57% | 27.95% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | 35.432 | 29.334 | 0.049 | 2.482 | 0.000 | 35.432 | 82.79% | 27.87% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | 159.343 | 146.746 | 0.144 | 5.401 | 0.049 | 159.343 | 92.09% | 25.06% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | 73.877 | 66.256 | 0.070 | 4.225 | 0.000 | 73.877 | 89.68% | 25.73% |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | 388.401 | 369.543 | 0.278 | 8.676 | 0.064 | 388.401 | 95.14% | 24.25% |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 64/1 | 1 | 8.362 | 1.438 | 0.002 | 0.756 | 0.000 | 8.362 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 64/1 | 16 | 20.377 | 7.595 | 0.005 | 1.417 | 0.000 | 20.377 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 128/128 | 1 | 207.812 | 189.416 | 2.011 | 19.118 | 0.000 | 207.812 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 128/128 | 16 | 320.612 | 296.538 | 0.307 | 20.757 | 0.000 | 320.612 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 512/8 | 1 | 23.266 | 14.534 | 0.111 | 2.412 | 0.000 | 23.266 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 512/8 | 16 | 81.627 | 62.648 | 0.023 | 4.039 | 0.000 | 81.627 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 1024/16 | 1 | 36.966 | 30.253 | 0.241 | 3.586 | 0.000 | 36.966 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 1024/16 | 16 | 160.554 | 145.229 | 0.068 | 4.446 | 0.000 | 160.554 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 2048/32 | 1 | 72.932 | 64.544 | 0.494 | 5.970 | 0.000 | 72.932 | unqualified | unqualified |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) **CUDA completeness unverified** | 2048/32 | 16 | 373.625 | 352.628 | 0.163 | 11.632 | 0.029 | 373.625 | unqualified | unqualified |

## Exclusive observed wall intervals and engine scheduling counters

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

These five intervals partition the same profiled client cohort exactly. Before/after GPU and internal gaps remain unattributed across CPU, submission, scheduling and protocol unless a native counter identifies them. Incomplete CUDA captures cannot establish idle time.

| Run | Input/output | Batch | Before GPU ms | Kernel ms | Copy without kernel ms | Internal GPU gaps ms | After GPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 1 | 1.234 | 1.561 | 0.008 | 4.093 | 1.067 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 16 | 2.096 | 7.847 | 0.030 | 11.883 | 5.503 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 1 | 1.642 | 156.360 | 0.193 | 12.819 | 0.612 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 16 | 5.130 | 269.172 | 0.093 | 26.105 | 2.263 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 1 | 1.835 | 13.482 | 0.015 | 2.973 | 0.768 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 16 | 4.617 | 64.481 | 0.074 | 6.531 | 2.321 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | 2.103 | 29.488 | 0.025 | 3.000 | 0.715 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | 3.969 | 143.994 | 0.110 | 5.609 | 2.731 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | 2.354 | 66.258 | 0.028 | 4.785 | 0.650 |
| [20261102T000222Z-sglang-path-nsys](20261102T000222Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | 6.705 | 368.283 | 0.184 | 7.881 | 2.579 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 1 | 5.609 | 220.182 | 373.872 | 3832.137 | 0.876 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 1 | 5.325 | 220.177 | 372.905 | 3747.903 | 0.918 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 1 | 5.720 | 220.161 | 372.525 | 3716.008 | 0.725 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 16 | 6.295 | 482.484 | 2719.584 | 9180.583 | 3.101 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 16 | 6.210 | 442.545 | 2419.099 | 8395.028 | 5.683 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/nsys-decomposition.json) | 128/32 | 16 | 6.324 | 442.592 | 2388.210 | 8488.980 | 5.738 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 1 | 1.102 | 1.566 | 0.008 | 3.390 | 0.997 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 16 | 2.166 | 8.953 | 0.055 | 11.483 | 3.955 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 1 | 1.491 | 156.482 | 0.210 | 13.068 | 0.931 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 16 | 7.380 | 267.366 | 0.108 | 19.998 | 3.119 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 1 | 1.437 | 13.545 | 0.016 | 2.356 | 0.798 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 16 | 2.742 | 61.733 | 0.036 | 7.342 | 2.912 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | 1.901 | 29.334 | 0.025 | 3.107 | 1.064 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | 3.782 | 146.746 | 0.100 | 5.424 | 3.291 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | 2.257 | 66.256 | 0.038 | 4.604 | 0.721 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | 7.100 | 369.543 | 0.189 | 7.889 | 3.679 |

| Run | Input/output | Batch | Engine histogram | Count-matched mean ms | Client mean ms |
| --- | --- | ---: | --- | ---: | ---: |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:time_to_first_token_seconds | 7.011 | 7.915 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:e2e_request_latency_seconds | 7.011 | 7.915 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:request_queue_time_seconds | 0.010 | 7.915 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:request_inference_time_seconds | 6.076 | 7.915 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:request_prefill_time_seconds | 6.076 | 7.915 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:request_decode_time_seconds | 0.000 | 7.915 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:time_to_first_token_seconds | 16.796 | 20.081 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:e2e_request_latency_seconds | 16.796 | 20.081 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:request_queue_time_seconds | 0.013 | 20.081 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:request_inference_time_seconds | 8.394 | 20.081 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:request_prefill_time_seconds | 8.394 | 20.081 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:request_decode_time_seconds | 0.000 | 20.081 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:time_to_first_token_seconds | 6.473 | 206.860 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:e2e_request_latency_seconds | 206.004 | 206.860 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:request_queue_time_seconds | 0.006 | 206.860 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:request_inference_time_seconds | 205.224 | 206.860 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:request_prefill_time_seconds | 5.498 | 206.860 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:request_decode_time_seconds | 199.726 | 206.860 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:time_to_first_token_seconds | 25.282 | 321.007 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:e2e_request_latency_seconds | 318.157 | 321.007 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:request_queue_time_seconds | 0.020 | 321.007 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:request_inference_time_seconds | 308.737 | 321.007 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:request_prefill_time_seconds | 15.492 | 321.007 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:request_decode_time_seconds | 293.245 | 321.007 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:time_to_first_token_seconds | 11.748 | 23.233 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:e2e_request_latency_seconds | 22.347 | 23.233 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:request_queue_time_seconds | 0.010 | 23.233 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:request_inference_time_seconds | 21.356 | 23.233 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:request_prefill_time_seconds | 10.680 | 23.233 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:request_decode_time_seconds | 10.676 | 23.233 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:time_to_first_token_seconds | 50.881 | 74.690 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:e2e_request_latency_seconds | 71.233 | 74.690 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:request_queue_time_seconds | 0.013 | 74.690 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:request_inference_time_seconds | 61.550 | 74.690 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:request_prefill_time_seconds | 40.997 | 74.690 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:request_decode_time_seconds | 20.552 | 74.690 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:time_to_first_token_seconds | 10.449 | 35.444 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:e2e_request_latency_seconds | 34.557 | 35.444 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:request_queue_time_seconds | 0.006 | 35.444 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:request_inference_time_seconds | 33.663 | 35.444 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:request_prefill_time_seconds | 9.336 | 35.444 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:request_decode_time_seconds | 24.327 | 35.444 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:time_to_first_token_seconds | 83.250 | 155.907 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:e2e_request_latency_seconds | 152.985 | 155.907 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:request_queue_time_seconds | 3.119 | 155.907 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:request_inference_time_seconds | 137.631 | 155.907 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:request_prefill_time_seconds | 67.357 | 155.907 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:request_decode_time_seconds | 70.274 | 155.907 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:time_to_first_token_seconds | 19.084 | 71.954 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:e2e_request_latency_seconds | 70.995 | 71.954 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:request_queue_time_seconds | 0.010 | 71.954 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:request_inference_time_seconds | 69.997 | 71.954 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:request_prefill_time_seconds | 17.867 | 71.954 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:request_decode_time_seconds | 52.130 | 71.954 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:time_to_first_token_seconds | 155.116 | 364.195 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:e2e_request_latency_seconds | 361.589 | 364.195 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:request_queue_time_seconds | 41.054 | 364.195 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:request_inference_time_seconds | 307.825 | 364.195 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:request_prefill_time_seconds | 100.246 | 364.195 |
| [20261102T004151Z-vllm-path-nsys](20261102T004151Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:request_decode_time_seconds | 207.579 | 364.195 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 1 | sglang:time_to_first_token_seconds | 6.169 | 6.974 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 1 | sglang:e2e_request_latency_seconds | 6.169 | 6.974 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 1 | sglang:queue_time_seconds | 0.127 | 6.974 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 16 | sglang:time_to_first_token_seconds | 17.643 | 23.475 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 16 | sglang:e2e_request_latency_seconds | 17.643 | 23.475 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 64/1 | 16 | sglang:queue_time_seconds | 0.667 | 23.475 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 1 | sglang:time_to_first_token_seconds | 8.247 | 171.992 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 1 | sglang:e2e_request_latency_seconds | 171.171 | 171.992 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 1 | sglang:queue_time_seconds | 0.166 | 171.992 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 16 | sglang:time_to_first_token_seconds | 22.507 | 296.058 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 16 | sglang:e2e_request_latency_seconds | 291.390 | 296.058 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 128/128 | 16 | sglang:queue_time_seconds | 0.569 | 296.058 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 1 | sglang:time_to_first_token_seconds | 7.799 | 17.860 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 1 | sglang:e2e_request_latency_seconds | 17.085 | 17.860 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 1 | sglang:queue_time_seconds | 0.156 | 17.860 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 16 | sglang:time_to_first_token_seconds | 47.181 | 72.137 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 16 | sglang:e2e_request_latency_seconds | 68.219 | 72.137 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 512/8 | 16 | sglang:queue_time_seconds | 0.638 | 72.137 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | sglang:time_to_first_token_seconds | 11.131 | 35.017 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | sglang:e2e_request_latency_seconds | 34.090 | 35.017 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | sglang:queue_time_seconds | 0.162 | 35.017 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | sglang:time_to_first_token_seconds | 71.777 | 155.510 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | sglang:e2e_request_latency_seconds | 151.149 | 155.510 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | sglang:queue_time_seconds | 2.611 | 155.510 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | sglang:time_to_first_token_seconds | 20.369 | 73.039 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | sglang:e2e_request_latency_seconds | 72.179 | 73.039 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | sglang:queue_time_seconds | 0.159 | 73.039 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | sglang:time_to_first_token_seconds | 146.641 | 381.064 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | sglang:e2e_request_latency_seconds | 376.283 | 381.064 |
| [20261102T010018Z-sglang-path-nsys](20261102T010018Z-sglang-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | sglang:queue_time_seconds | 40.015 | 381.064 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:time_to_first_token_seconds | 7.153 | 8.277 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:e2e_request_latency_seconds | 7.153 | 8.277 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:request_queue_time_seconds | 0.020 | 8.277 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:request_inference_time_seconds | 5.059 | 8.277 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:request_prefill_time_seconds | 5.059 | 8.277 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 1 | vllm:request_decode_time_seconds | 0.000 | 8.277 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:time_to_first_token_seconds | 16.097 | 19.173 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:e2e_request_latency_seconds | 16.097 | 19.173 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:request_queue_time_seconds | 0.016 | 19.173 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:request_inference_time_seconds | 8.187 | 19.173 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:request_prefill_time_seconds | 8.187 | 19.173 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 64/1 | 16 | vllm:request_decode_time_seconds | 0.000 | 19.173 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:time_to_first_token_seconds | 7.725 | 207.629 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:e2e_request_latency_seconds | 206.829 | 207.629 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:request_queue_time_seconds | 0.007 | 207.629 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:request_inference_time_seconds | 206.096 | 207.629 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:request_prefill_time_seconds | 6.613 | 207.629 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 1 | vllm:request_decode_time_seconds | 199.483 | 207.629 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:time_to_first_token_seconds | 23.642 | 319.067 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:e2e_request_latency_seconds | 316.511 | 319.067 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:request_queue_time_seconds | 0.019 | 319.067 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:request_inference_time_seconds | 308.172 | 319.067 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:request_prefill_time_seconds | 14.831 | 319.067 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 128/128 | 16 | vllm:request_decode_time_seconds | 293.341 | 319.067 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:time_to_first_token_seconds | 11.691 | 22.936 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:e2e_request_latency_seconds | 22.040 | 22.936 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:request_queue_time_seconds | 0.009 | 22.936 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:request_inference_time_seconds | 21.106 | 22.936 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:request_prefill_time_seconds | 10.510 | 22.936 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 1 | vllm:request_decode_time_seconds | 10.596 | 22.936 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:time_to_first_token_seconds | 56.374 | 78.706 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:e2e_request_latency_seconds | 75.769 | 78.706 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:request_queue_time_seconds | 0.022 | 78.706 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:request_inference_time_seconds | 62.457 | 78.706 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:request_prefill_time_seconds | 42.215 | 78.706 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 512/8 | 16 | vllm:request_decode_time_seconds | 20.242 | 78.706 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:time_to_first_token_seconds | 11.812 | 36.469 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:e2e_request_latency_seconds | 35.476 | 36.469 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:request_queue_time_seconds | 0.007 | 36.469 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:request_inference_time_seconds | 34.405 | 36.469 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:request_prefill_time_seconds | 10.555 | 36.469 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 1 | vllm:request_decode_time_seconds | 23.850 | 36.469 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:time_to_first_token_seconds | 82.313 | 155.661 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:e2e_request_latency_seconds | 152.013 | 155.661 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:request_queue_time_seconds | 3.215 | 155.661 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:request_inference_time_seconds | 137.552 | 155.661 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:request_prefill_time_seconds | 67.138 | 155.661 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 1024/16 | 16 | vllm:request_decode_time_seconds | 70.414 | 155.661 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:time_to_first_token_seconds | 19.048 | 72.100 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:e2e_request_latency_seconds | 71.067 | 72.100 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:request_queue_time_seconds | 0.007 | 72.100 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:request_inference_time_seconds | 69.827 | 72.100 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:request_prefill_time_seconds | 17.639 | 72.100 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 1 | vllm:request_decode_time_seconds | 52.189 | 72.100 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:time_to_first_token_seconds | 155.170 | 362.324 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:e2e_request_latency_seconds | 359.619 | 362.324 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:request_queue_time_seconds | 40.217 | 362.324 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:request_inference_time_seconds | 304.965 | 362.324 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:request_prefill_time_seconds | 99.424 | 362.324 |
| [20261102T013240Z-vllm-path-nsys](20261102T013240Z-vllm-path-nsys/nsys-decomposition.json) | 2048/32 | 16 | vllm:request_decode_time_seconds | 205.541 | 362.324 |

## Linux fault and client-protocol observations

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

All rows: g485 RTX 5090 VFIO; engine/version/date are linked. Faults come from the sampled server process tree, not from subtracting guest-wide totals. Minor-fault counts do not establish service duration.
Client encoding/parse numbers are medians of per-request thread CPU measurements where recorded. Connection duration is aiohttp callback wall time for newly created connections, not an exclusive server TCP cost.

| Run | Input/output | Batch | Minor faults/request | Total major faults | Client JSON encode P50 us | Client SSE JSON parse P50 us | New-connection P50 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 64/1 | 1 | 0.479 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 64/1 | 16 | 2.354 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 128/128 | 1 | 0.729 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 128/128 | 16 | 1.010 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 512/8 | 1 | 0.229 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 512/8 | 16 | 2.792 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 1024/16 | 1 | 0.896 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 1024/16 | 16 | 4.344 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 2048/32 | 1 | 0.000 | 0 | unknown | unknown | unknown |
| [20261101T230648Z-vllm-path](20261101T230648Z-vllm-path/metrics.json) | 2048/32 | 16 | 3.896 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 64/1 | 1 | 3.146 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 64/1 | 16 | 7.208 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 128/128 | 1 | 0.917 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 128/128 | 16 | 1.406 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 512/8 | 1 | 1.521 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 512/8 | 16 | 8.792 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 1024/16 | 1 | 1.229 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 1024/16 | 16 | 3.646 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 2048/32 | 1 | 0.000 | 0 | unknown | unknown | unknown |
| [20261101T231540Z-sglang-path](20261101T231540Z-sglang-path/metrics.json) | 2048/32 | 16 | 4.844 | 0 | unknown | unknown | unknown |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/metrics.json) | 64/1 | 1 | 0.667 | 0 | unknown | unknown | unknown |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/metrics.json) | 64/1 | 16 | 10.885 | 0 | unknown | unknown | unknown |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/metrics.json) | 128/32 | 1 | 0.542 | 0 | unknown | unknown | unknown |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/metrics.json) | 128/32 | 16 | 11.250 | 0 | unknown | unknown | unknown |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/metrics.json) | 512/8 | 1 | 142.458 | 0 | unknown | unknown | unknown |
| [20261101T232205Z-vllm-offload](20261101T232205Z-vllm-offload/metrics.json) | 512/8 | 16 | 20.073 | 0 | unknown | unknown | unknown |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 64/1 | 1 | 0.479 | 0 | 11.270 | 21.244 | 0.183 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 64/1 | 16 | 2.042 | 0 | 5.873 | 8.669 | 1.037 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 128/128 | 1 | 0.625 | 0 | 16.742 | 777.529 | 0.157 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 128/128 | 16 | 1.583 | 0 | 8.387 | 372.161 | 0.674 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 512/8 | 1 | 0.208 | 0 | 32.110 | 101.501 | 0.150 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 512/8 | 16 | 2.719 | 0 | 22.060 | 56.971 | 1.086 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 1024/16 | 1 | 1.042 | 0 | 47.786 | 200.067 | 0.186 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 1024/16 | 16 | 3.521 | 0 | 34.898 | 98.614 | 1.007 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 2048/32 | 1 | 0.000 | 0 | 77.808 | 364.294 | 0.184 |
| [20261101T233956Z-vllm-path-cpu1](20261101T233956Z-vllm-path-cpu1/metrics.json) | 2048/32 | 16 | 3.094 | 0 | 65.499 | 181.738 | 1.577 |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/metrics.json) | 128/32 | 1 | 2.333 | 0 | 25.185 | 829.154 | unknown |
| [20261101T234437Z-vllm-offload-traffic](20261101T234437Z-vllm-offload-traffic/metrics.json) | 128/32 | 16 | 11.104 | 0 | 7.813 | 122.197 | 1.205 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 64/1 | 1 | 2.312 | 0 | 14.648 | 29.034 | 0.142 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 64/1 | 16 | 6.385 | 0 | 5.975 | 11.601 | 0.810 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 128/32 | 1 | 0.521 | 0 | 17.782 | 917.306 | 0.147 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 128/32 | 16 | 0.396 | 0 | 8.242 | 214.431 | 0.891 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 512/8 | 1 | 0.083 | 0 | 31.465 | 266.976 | 0.151 |
| [20261101T234830Z-sglang-offload](20261101T234830Z-sglang-offload/metrics.json) | 512/8 | 16 | 0.646 | 0 | 20.548 | 92.388 | 1.142 |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/metrics.json) | 128/32 | 1 | 4.333 | 0 | 34.780 | 346.815 | 0.343 |
| [20261101T235534Z-vllm-offload-traffic](20261101T235534Z-vllm-offload-traffic/metrics.json) | 128/32 | 16 | 17.146 | 0 | 7.121 | 155.411 | 0.640 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 64/1 | 1 | 3.604 | 0 | 12.505 | 23.650 | unknown |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 64/1 | 16 | 7.385 | 0 | 6.431 | 11.309 | 0.866 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 128/128 | 1 | 0.562 | 0 | 17.002 | 887.149 | 0.182 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 128/128 | 16 | 0.792 | 0 | 8.151 | 432.177 | 0.922 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 512/8 | 1 | 0.562 | 0 | 29.737 | 99.596 | 0.168 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 512/8 | 16 | 7.771 | 0 | 21.545 | 105.101 | 1.267 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 1024/16 | 1 | 0.188 | 0 | 47.663 | 172.593 | 0.170 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 1024/16 | 16 | 3.958 | 0 | 37.439 | 104.588 | 1.417 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 2048/32 | 1 | 0.042 | 0 | 77.084 | 337.774 | 0.179 |
| [20261102T000433Z-sglang-path-cpu1](20261102T000433Z-sglang-path-cpu1/metrics.json) | 2048/32 | 16 | 5.927 | 0 | 67.305 | 234.726 | 1.906 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/metrics.json) | 128/32 | 1 | 1586.333 | 0 | 20.981 | 627.736 | 0.207 |
| [20261102T000928Z-llama-offload-nsys-traffic](20261102T000928Z-llama-offload-nsys-traffic/metrics.json) | 128/32 | 16 | 2440.417 | 13 | 6.412 | 183.120 | 1.015 |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/metrics.json) | 128/32 | 1 | 3.667 | 0 | 21.585 | 707.934 | unknown |
| [20261102T001054Z-sglang-offload-traffic](20261102T001054Z-sglang-offload-traffic/metrics.json) | 128/32 | 16 | 8.208 | 0 | 9.916 | 221.361 | 1.110 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 64/1 | 1 | 630.438 | 1 | 15.795 | 35.022 | 0.185 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 64/1 | 16 | 515.948 | 3 | 6.473 | 22.662 | 1.119 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 128/32 | 1 | 678.292 | 0 | 16.744 | 642.459 | 0.156 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 128/32 | 16 | 1111.260 | 155 | 8.257 | 197.483 | 1.162 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 512/8 | 1 | 718.812 | 13 | 28.943 | 174.541 | 0.154 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 512/8 | 16 | 941.875 | 89 | 15.918 | 65.403 | 1.122 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/metrics.json) | 128/32 | 1 | 5.333 | 0 | 23.075 | 423.638 | 0.454 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/metrics.json) | 128/32 | 16 | 9.312 | 0 | 8.318 | 165.315 | 1.022 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/metrics.json) | 128/32 | 1 | 43.667 | 0 | 32.475 | 927.644 | unknown |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/metrics.json) | 128/32 | 16 | 39.792 | 0 | 7.474 | 217.740 | 2.884 |
| [20261102T014322Z-llama-offload-traffic](20261102T014322Z-llama-offload-traffic/metrics.json) | 128/32 | 1 | 964.667 | 0 | 19.140 | 609.548 | 0.189 |
| [20261102T014322Z-llama-offload-traffic](20261102T014322Z-llama-offload-traffic/metrics.json) | 128/32 | 16 | 604.938 | 3 | 6.758 | 208.928 | 0.981 |

## Host and guest CPU/storage boundaries

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

All rows: g485 RTX 5090 VFIO, linked versions/date and exact shape/batch. Guest process-tree user/system CPU is execution time, not exclusive critical-path time. Physical QEMU storage read_bytes includes all guest file reads, not pure model/expert reads. Unrecorded counters stay unknown.

| Run | Input/output | Batch | Guest server user ms/output | Guest server system ms/output | Physical QEMU storage read bytes/output |
| --- | --- | ---: | ---: | ---: | ---: |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 64/1 | 1 | unknown | unknown | 0.000 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 64/1 | 16 | unknown | unknown | 0.000 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 128/32 | 1 | unknown | unknown | 0.000 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 128/32 | 16 | unknown | unknown | 8840.000 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 512/8 | 1 | unknown | unknown | 0.000 |
| [20261102T002344Z-llama-offload](20261102T002344Z-llama-offload/metrics.json) | 512/8 | 16 | unknown | unknown | 0.000 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/metrics.json) | 128/32 | 1 | unknown | unknown | 0.000 |
| [20261102T003204Z-sglang-offload-traffic](20261102T003204Z-sglang-offload-traffic/metrics.json) | 128/32 | 16 | unknown | unknown | 0.000 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/metrics.json) | 128/32 | 1 | 3.750 | 0.937 | 0.000 |
| [20261102T011047Z-vllm-offload-traffic-prefetch](20261102T011047Z-vllm-offload-traffic-prefetch/metrics.json) | 128/32 | 16 | 0.410 | 0.059 | 0.000 |
| [20261102T014322Z-llama-offload-traffic](20261102T014322Z-llama-offload-traffic/metrics.json) | 128/32 | 1 | 484.062 | 0.312 | 0.000 |
| [20261102T014322Z-llama-offload-traffic](20261102T014322Z-llama-offload-traffic/metrics.json) | 128/32 | 16 | 69.844 | 0.156 | 0.000 |

## Current ModelOS TCP service

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

All rows: g485 RTX 5090, four-vCPU/eight-GiB kernel-only service, BF16 weights/FP32 arithmetic, source/image/date in each manifest. One cohort per cell; no reliable P99 is implied.
The earlier persistent core accepts prompts up to 128; the frozen current graph TCP image accepts up to 1024. Both admit at most eight domains. Rejections remain part of the result.
GPU globaltimer intervals measure productive body work; a polling resident kernel being NVML-busy does not mean productive work or occupancy.
CPU submission, ready-queue waiting and socket-send totals overlap GPU work and other requests. Different host/guest/GPU clocks prohibit subtracting absolute epochs.

| Run | Input/output | Offered batch | Completed / errors | Cohort wall ms | Output token/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput lower/upper token/s | Productive GPU union ms | CPU submission union ms | Ready wait sum ms | Token send sum ms | Domain allocation sum us |
| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [20261101T233337Z-native-64-1-b1](20261101T233337Z-native-64-1-b1/manifest.json) / partial, QEMU -9 | 64/1 | 1 | 1 / 0 | 65374.510 | 0.0153 | 65361.748/65361.748 | n/a | 0.000/0.000 | 65253.995 | 0.006 | 1.434 | 0.037 | 0.538 |
| [20261101T233337Z-native-64-1-b1](20261101T233337Z-native-64-1-b1/manifest.json) / partial, QEMU -9 | 512/8 | 1 | 0 / 1 | 0.622 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261101T233337Z-native-64-1-b1](20261101T233337Z-native-64-1-b1/manifest.json) / partial, QEMU -9 | 1024/16 | 1 | 0 / 1 | 0.663 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261101T233337Z-native-64-1-b1](20261101T233337Z-native-64-1-b1/manifest.json) / partial, QEMU -9 | 2048/32 | 1 | 0 / 1 | 0.672 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261101T235950Z-native-64-1-b1](20261101T235950Z-native-64-1-b1/manifest.json) / pass | 64/1 | 1 | 1 / 0 | 64280.998 | 0.0156 | 64273.830/64273.830 | n/a | 0.000/0.000 | 64167.384 | 0.006 | 0.816 | 0.023 | 0.338 |
| [20261101T235950Z-native-64-1-b1](20261101T235950Z-native-64-1-b1/manifest.json) / pass | 512/8 | 1 | 0 / 1 | 0.546 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261101T235950Z-native-64-1-b1](20261101T235950Z-native-64-1-b1/manifest.json) / pass | 1024/16 | 1 | 0 / 1 | 0.591 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261101T235950Z-native-64-1-b1](20261101T235950Z-native-64-1-b1/manifest.json) / pass | 2048/32 | 1 | 0 / 1 | 0.745 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261102T003359Z-native-64-1-b16](20261102T003359Z-native-64-1-b16/manifest.json) / pass | 64/1 | 16 | 8 / 8 | 127271.476 | 0.0629 | 124989.163/127256.633 | n/a | 0.000/0.000 | 127002.599 | 0.055 | 494791.232 | 0.148 | 2.517 |
| [20261102T003359Z-native-64-1-b16](20261102T003359Z-native-64-1-b16/manifest.json) / pass | 512/8 | 16 | 0 / 16 | 1044.155 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261102T003359Z-native-64-1-b16](20261102T003359Z-native-64-1-b16/manifest.json) / pass | 1024/16 | 16 | 0 / 16 | 7.342 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261102T003359Z-native-64-1-b16](20261102T003359Z-native-64-1-b16/manifest.json) / pass | 2048/32 | 16 | 0 / 16 | 8.359 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261102T004605Z-native-128-128-b1](20261102T004605Z-native-128-128-b1/manifest.json) / pass | 128/128 | 1 | 1 / 0 | 382061.726 | 0.3350 | 151285.890/151285.890 | 1815.984/2116.100 | 0.000/0.000 | 381499.112 | 0.030 | 1.832 | 4.128 | 0.156 |
| [20261102T011537Z-native-128-128-b16](20261102T011537Z-native-128-128-b16/manifest.json) / pass | 128/128 | 16 | 8 / 8 | 747251.855 | 1.3704 | 293294.413/297709.868 | 3544.214/4127.984 | 0.000/0.000 | 746243.784 | 0.241 | 2968218.956 | 18.878 | 1.748 |
| [20261102T015306Z-native-current-64-1-b1](20261102T015306Z-native-current-64-1-b1/manifest.json) / pass | 64/1 | 1 | 1 / 0 | 36.844 | 27.1413 | 35.274/35.274 | n/a | 27.141/27.141 | 34.882 | 0.003 | 0.002 | 0.018 | 0.816 |
| [20261102T015314Z-native-current-64-1-b16](20261102T015314Z-native-current-64-1-b16/manifest.json) / pass | 64/1 | 16 | 16 / 0 | 1435.822 | 11.1434 | 1177.121/1431.960 | n/a | 2.786/2.786 | 556.911 | 0.053 | 443.428 | 0.218 | 10.775 |
| [20261102T015323Z-native-current-128-128-b1](20261102T015323Z-native-current-128-128-b1/manifest.json) / pass | 128/128 | 1 | 1 / 0 | 722.331 | 177.2040 | 84.783/84.783 | 4.944/9.120 | 177.204/177.204 | 700.969 | 0.061 | 0.637 | 3.186 | 0.207 |
| [20261102T015403Z-native-current-128-128-b16](20261102T015403Z-native-current-128-128-b16/manifest.json) / pass | 128/128 | 16 | 8 / 8 | 5609.378 | 182.5514 | 302.861/1372.950 | 37.418/55.588 | 0.000/0.000 | 5586.352 | 0.668 | 14390.975 | 4.342 | 6.238 |
| [20261102T015416Z-native-current-512-8-b1](20261102T015416Z-native-current-512-8-b1/manifest.json) / pass | 512/8 | 1 | 1 / 0 | 463.814 | 17.2483 | 398.810/398.810 | 8.974/9.054 | 17.248/17.248 | 460.356 | 0.020 | 0.013 | 0.043 | 0.423 |
| [20261102T015425Z-native-current-512-8-b16](20261102T015425Z-native-current-512-8-b16/manifest.json) / pass | 512/8 | 16 | 8 / 8 | 3688.230 | 17.3525 | 1909.683/3294.334 | 71.768/1565.022 | 0.000/0.000 | 3677.346 | 0.201 | 9635.368 | 0.532 | 9.101 |
| [20261102T015436Z-native-current-1024-16-b1](20261102T015436Z-native-current-1024-16-b1/manifest.json) / pass | 1024/16 | 1 | 1 / 0 | 1317.876 | 12.1407 | 1089.175/1089.175 | 15.152/15.407 | 0.000/0.000 | 1314.270 | 0.031 | 0.028 | 0.059 | 0.454 |
| [20261102T015445Z-native-current-1024-16-b16](20261102T015445Z-native-current-1024-16-b16/manifest.json) / pass | 1024/16 | 16 | 8 / 8 | 10537.572 | 12.1470 | 4804.493/8789.094 | 121.231/4760.660 | 0.000/0.000 | 10520.545 | 0.420 | 38237.011 | 1.124 | 6.198 |
| [20261102T015504Z-native-current-2048-32-b1](20261102T015504Z-native-current-2048-32-b1/manifest.json) / pass | 2048/32 | 1 | 0 / 1 | 4.254 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261102T015511Z-native-current-2048-32-b16](20261102T015511Z-native-current-2048-32-b16/manifest.json) / pass | 2048/32 | 16 | 0 / 16 | 1021.178 | rejected; n/a | unknown/unknown | unknown/unknown | 0.000/0.000 | unknown | unknown | unknown | unknown | unknown |
| [20261102T015831Z-native-current-64-1-b16](20261102T015831Z-native-current-64-1-b16/manifest.json) / pass | 64/1 | 16 | 16 / 0 | 3152.535 | 5.0753 | 1171.912/3148.760 | n/a | 1.269/1.269 | 556.913 | 0.048 | 80.746 | 0.183 | 38.667 |
| [20261102T015842Z-native-current-64-1-b16](20261102T015842Z-native-current-64-1-b16/manifest.json) / pass | 64/1 | 16 | 13 / 3 | 1379.925 | 9.4208 | 1183.520/1376.015 | n/a | 2.899/2.899 | 452.680 | 0.047 | 475.018 | 0.184 | 9.627 |

## Frozen current native graph image: per-completed-request accounting

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

Image e8b440575e2e, Linux f152463669f2 plus retained c11a8ad9 patch. Columns are means over completed requests, in ms. Allocation is in us. These per-request queue waits overlap other requests and must not be added across the batch. Completion/loop and boundary residuals retain unknown causes; the boundary includes any account-lock wait before OUT_DONE. GPU body sums are serialized by the executor lock.

| Run | Input/output | Offered batch | Completed | Request wall mean ms | GPU ms | Submission ms | Executor mutex wait ms | Completion/loop residual ms | Ready wait ms | Token send ms | Allocation us | Boundary residual ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [20261102T015306Z-native-current-64-1-b1](20261102T015306Z-native-current-64-1-b1/native-decomposition.json) | 64/1 | 1 | 1 | 35.312 | 34.882 | 0.003 | 0.000 | 0.066 | 0.002 | 0.018 | 0.816 | 0.340 |
| [20261102T015314Z-native-current-64-1-b16](20261102T015314Z-native-current-64-1-b16/native-decomposition.json) | 64/1 | 16 | 16 | 1001.384 | 34.807 | 0.003 | 50.286 | 0.065 | 27.714 | 0.014 | 0.673 | 888.494 |
| [20261102T015323Z-native-current-128-128-b1](20261102T015323Z-native-current-128-128-b1/native-decomposition.json) | 128/128 | 1 | 1 | 720.161 | 700.969 | 0.061 | 0.003 | 14.959 | 0.637 | 3.186 | 0.207 | 0.347 |
| [20261102T015403Z-native-current-128-128-b16](20261102T015403Z-native-current-128-128-b16/native-decomposition.json) | 128/128 | 16 | 8 | 5124.520 | 698.294 | 0.083 | 2071.457 | 2.321 | 1798.872 | 0.543 | 0.780 | 552.950 |
| [20261102T015416Z-native-current-512-8-b1](20261102T015416Z-native-current-512-8-b1/native-decomposition.json) | 512/8 | 1 | 1 | 461.572 | 460.356 | 0.020 | 0.001 | 0.800 | 0.013 | 0.043 | 0.423 | 0.338 |
| [20261102T015425Z-native-current-512-8-b16](20261102T015425Z-native-current-512-8-b16/native-decomposition.json) | 512/8 | 16 | 8 | 3622.775 | 459.668 | 0.025 | 1351.454 | 0.673 | 1204.421 | 0.067 | 1.138 | 606.465 |
| [20261102T015436Z-native-current-1024-16-b1](20261102T015436Z-native-current-1024-16-b1/native-decomposition.json) | 1024/16 | 1 | 1 | 1316.340 | 1314.270 | 0.031 | 0.002 | 1.299 | 0.028 | 0.059 | 0.454 | 0.649 |
| [20261102T015445Z-native-current-1024-16-b16](20261102T015445Z-native-current-1024-16-b16/native-decomposition.json) | 1024/16 | 16 | 8 | 10495.920 | 1315.068 | 0.052 | 3908.018 | 1.466 | 4779.626 | 0.140 | 0.775 | 491.548 |
| [20261102T015831Z-native-current-64-1-b16](20261102T015831Z-native-current-64-1-b16/native-decomposition.json) | 64/1 | 16 | 16 | 1486.988 | 34.807 | 0.003 | 48.284 | 0.079 | 5.047 | 0.011 | 2.417 | 1398.754 |
| [20261102T015842Z-native-current-64-1-b16](20261102T015842Z-native-current-64-1-b16/native-decomposition.json) | 64/1 | 16 | 13 | 931.147 | 34.822 | 0.004 | 66.978 | 0.077 | 36.540 | 0.014 | 0.741 | 792.712 |

## Current native TCP connection cross-check

Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.

All requests with recorded connection milestones, including rejected requests. socket.create_connection wall ends before the payload is submitted; it is not GPU execution or an exclusive server TCP-kernel counter. One offered B16 cohort per run.

| Run | Input/output | Batch | Connection observations | Connection P50/P99 ms | Completed / errors | GPU body / cohort wall |
| --- | --- | ---: | ---: | --- | --- | --- |
| [20261102T015831Z-native-current-64-1-b16](20261102T015831Z-native-current-64-1-b16/native-decomposition.json) | 64/1 | 16 | 16 | 1030.520/3077.990 | 16/0 | 17.67% |
| [20261102T015842Z-native-current-64-1-b16](20261102T015842Z-native-current-64-1-b16/native-decomposition.json) | 64/1 | 16 | 16 | 1060.875/1062.435 | 13/3 | 32.80% |
