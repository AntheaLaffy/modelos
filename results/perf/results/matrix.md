# Full measured matrix

Every table: g485 RTX 5090 VFIO, UTC date/versions in its run heading. Fixed-batch cells summarize three repeats; open-loop cells have one finite arrival train. Quantiles are medians of per-repeat quantiles, except direct TTFT P99 is the maximum of three observations. Unknown means unobservable, not zero. NVML utilization is coarse activity, not SM occupancy or exact GPU busy fraction.
TTFT uses actual submission; scheduled-arrival latency and dispatch delay remain separate in summary.json. Open-loop goodput uses the half-open N/rate arrival window, with responses drained afterwards; synchronized closed-loop rows use complete batch-cycle time. Drain-inclusive output throughput remains a separate metric. Goodput bounds reflect unobservable bundled-token intervals, not statistical confidence intervals. See [metric corrections](../metric-corrections.md) for the historical definitions and corrections. A completed process does not qualify custom-kernel numerics.

Physical-host QEMU CPU brackets each traffic cell and includes guest client/kernel/monitor/KVM plus the boundary rendezvous. It excludes boot/warmup and unrelated host/controller processes. Counter endpoints, resolution, round trips and the slightly wider CPU window are retained in metrics; old boot-to-exit totals are never substituted for missing per-cell CPU.

## 20261101T185700Z-eager / eager 2.13.0

g485 RTX 5090, 20261101T185700Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: direct-ID reference. Energy qualified: False. [Command](20261101T185700Z-eager/manifest.json), [environment](20261101T185700Z-eager/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 95.552 | 15.057 / 27.258 | 10.174 / 11.326 | 95.552 | 37.714 | 10.789 | unknown | unknown |
| 32/32 | B4 | 371.071 | 13.730 / 14.361 | 10.673 / 11.106 | 371.071 | 48.000 | 2.787 | unknown | unknown |
| 32/32 | B16 | 1496.744 | 13.651 / 13.752 | 10.529 / 11.238 | 1496.744 | 53.714 | 0.693 | unknown | unknown |
| 32/32 | B64 | 5638.040 | 20.915 / 21.127 | 11.000 / 11.796 | 5638.040 | 58.000 | 0.185 | unknown | unknown |
| 128/128 | B1 | 94.876 | 13.843 / 13.849 | 10.513 / 10.969 | 94.876 | 42.346 | 10.921 | unknown | unknown |
| 128/128 | B4 | 371.175 | 13.932 / 14.066 | 10.691 / 11.584 | 371.175 | 49.407 | 2.808 | unknown | unknown |
| 128/128 | B16 | 1488.227 | 21.661 / 22.502 | 10.620 / 11.537 | 1488.227 | 58.630 | 0.702 | unknown | unknown |
| 128/128 | B64 | 5544.612 | 76.203 / 76.489 | 10.951 / 12.106 | 5544.612 | 87.786 | 0.191 | unknown | unknown |
| 512/128 | B1 | 94.624 | 13.702 / 14.190 | 10.470 / 11.555 | 94.624 | 43.654 | 10.997 | unknown | unknown |
| 512/128 | B4 | 372.103 | 26.483 / 26.672 | 10.583 / 11.523 | 372.103 | 54.667 | 2.804 | unknown | unknown |
| 512/128 | B16 | 1441.365 | 113.858 / 114.156 | 10.246 / 11.647 | 1441.365 | 79.370 | 0.732 | unknown | unknown |
| 512/128 | B64 | 2309.921 | 514.982 / 515.056 | 23.822 / 26.288 | 2309.921 | 98.273 | 0.467 | unknown | unknown |

## 20261101T190445Z-profile / profile 2.13.0

g485 RTX 5090, 20261101T190445Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: direct-ID reference. Energy qualified: False. [Command](20261101T190445Z-profile/manifest.json), [environment](20261101T190445Z-profile/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 128/128 | B1 | 96.728 | 13.986 / 27.699 | 10.258 / 11.371 | 96.728 | 41.962 | 10.690 | unknown | unknown |

## 20261101T191359Z-megakernel / megakernel 2.13.0

g485 RTX 5090, 20261101T191359Z; Torch 2.13.0, Transformers 5.19.0. custom kernel numeric checks FAILED. Contract: direct-ID reference. Energy qualified: False. [Command](20261101T191359Z-megakernel/manifest.json), [environment](20261101T191359Z-megakernel/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 503.234 | 32.930 / 43.893 | 0.963 / 0.968 | 503.234 | 80.000 | 2.058 | unknown | unknown |
| 128/128 | B1 | 487.560 | 126.080 / 126.303 | 1.075 / 1.147 | 487.560 | 97.000 | 2.145 | unknown | unknown |
| 512/128 | B1 | 162.282 | 588.914 / 589.440 | 1.569 / 1.739 | 162.282 | 99.000 | 6.490 | unknown | unknown |

## 20261101T191732Z-vllm / vllm 0.32.0

g485 RTX 5090, 20261101T191732Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: False. [Command](20261101T191732Z-vllm/server-command.json), [environment](20261101T191732Z-vllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 602.527 | 6.597 / 8.257 | 1.496 / 1.940 | unknown [585.428, 602.527] | 89.758 | 1.182 | unknown | unknown |
| 32/32 | B4 | 1921.850 | 11.112 / 16.824 | 1.771 / 2.247 | 1921.850 | 90.182 | 0.371 | unknown | unknown |
| 32/32 | B16 | 5725.812 | 20.360 / 28.935 | 2.082 / 2.586 | 5725.812 | 91.000 | 0.146 | unknown | unknown |
| 32/32 | B64 | 19445.765 | 39.689 / 43.269 | 1.874 / 5.186 | unknown [16255.444, 19445.765] | 72.000 | 0.073 | unknown | unknown |
| 128/128 | B1 | 648.059 | 6.464 / 15.851 | 1.501 / 1.899 | unknown [648.059, 648.059] | 97.521 | 1.021 | unknown | unknown |
| 128/128 | B4 | 2074.838 | 14.280 / 23.212 | 1.819 / 2.279 | unknown [2072.809, 2074.838] | 98.316 | 0.325 | unknown | unknown |
| 128/128 | B16 | 6345.554 | 26.481 / 31.188 | 2.303 / 2.852 | 6345.554 | 94.000 | 0.112 | unknown | unknown |
| 128/128 | B64 | 20956.047 | 58.910 / 71.257 | 2.505 / 5.608 | unknown [19916.607, 20956.047] | 97.333 | 0.054 | unknown | unknown |
| 512/128 | B1 | 635.413 | 9.595 / 11.526 | 1.511 / 1.935 | 635.413 | 97.797 | 1.057 | unknown | unknown |
| 512/128 | B4 | 1924.306 | 20.789 / 24.531 | 1.912 / 2.360 | 1924.306 | 93.825 | 0.330 | unknown | unknown |
| 512/128 | B16 | 4949.046 | 62.180 / 63.617 | 2.763 / 3.344 | unknown [4942.293, 4949.046] | 95.188 | 0.120 | unknown | unknown |
| 512/128 | B64 | 10881.311 | 130.477 / 215.302 | 4.251 / 41.706 | unknown [10881.311, 10881.311] | 100.000 | 0.062 | unknown | unknown |
| 128/128 | 8 rps | 1018.250 | 7.195 / 8.585 | 1.769 / 2.632 | unknown [1008.000, 1024.000] | 99.348 | 0.638 | unknown | unknown |
| 128/128 | 32 rps | 3894.593 | 7.810 / 9.917 | 1.875 / 4.131 | 4096.000 | 97.300 | 0.206 | unknown | unknown |
| 128/128 | 128 rps | 12958.823 | 9.639 / 14.390 | 2.116 / 4.665 | 16384.000 | 98.500 | 0.093 | unknown | unknown |

## 20261101T192119Z-vllm / vllm 0.32.0

g485 RTX 5090, 20261101T192119Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T192119Z-vllm/server-command.json), [environment](20261101T192119Z-vllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 595.764 | 6.660 / 7.751 | 1.523 / 1.925 | unknown [577.147, 595.764] | 90.353 | 1.182 | unknown | 2.562 |
| 32/32 | B4 | 1892.473 | 11.405 / 12.631 | 1.810 / 2.294 | 1892.473 | 91.417 | 0.371 | unknown | 9.990 |
| 32/32 | B16 | 5973.170 | 17.391 / 20.746 | 2.116 / 2.551 | 5973.170 | 73.600 | 0.137 | unknown | 28.629 |
| 32/32 | B64 | 18699.941 | 36.477 / 50.728 | 1.872 / 6.901 | unknown [12859.391, 18699.941] | 76.000 | 0.081 | unknown | 83.193 |
| 128/128 | B1 | 635.430 | 6.662 / 16.821 | 1.531 / 1.915 | unknown [615.572, 635.430] | 96.605 | 1.016 | unknown | 2.448 |
| 128/128 | B4 | 2065.072 | 13.909 / 24.509 | 1.826 / 2.306 | unknown [2065.072, 2065.072] | 86.051 | 0.322 | unknown | 9.266 |
| 128/128 | B16 | 6260.595 | 25.623 / 27.227 | 2.339 / 3.002 | 6260.595 | 95.357 | 0.107 | unknown | 26.282 |
| 128/128 | B64 | 20618.883 | 47.761 / 74.137 | 2.527 / 10.768 | unknown [10309.441, 20618.883] | 90.688 | 0.052 | unknown | 60.702 |
| 512/128 | B1 | 623.409 | 9.728 / 19.174 | 1.540 / 1.919 | unknown [602.653, 623.409] | 97.102 | 1.057 | unknown | 2.322 |
| 512/128 | B4 | 1898.917 | 21.805 / 23.532 | 1.947 / 2.367 | 1898.917 | 95.262 | 0.332 | unknown | 7.528 |
| 512/128 | B16 | 4841.250 | 43.645 / 65.766 | 2.832 / 10.397 | 4841.250 | 97.706 | 0.122 | unknown | 16.638 |
| 512/128 | B64 | 10338.339 | 139.887 / 265.433 | 4.275 / 16.211 | unknown [10332.734, 10338.339] | 100.000 | 0.074 | unknown | 26.551 |
| 128/128 | 8 rps | 1017.884 | 7.285 / 8.882 | 1.806 / 2.530 | 1024.000 | 99.300 | 0.632 | unknown | 4.527 |
| 128/128 | 32 rps | 3893.923 | 7.974 / 10.153 | 1.870 / 4.209 | 4096.000 | 97.148 | 0.210 | unknown | 16.017 |
| 128/128 | 128 rps | 12885.709 | 9.545 / 15.393 | 2.152 / 4.730 | 16384.000 | 87.240 | 0.093 | unknown | 41.285 |

## 20261101T192431Z-sglang / sglang 0.5.23

g485 RTX 5090, 20261101T192431Z; Torch 2.14.1, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T192431Z-sglang/server-command.json), [environment](20261101T192431Z-sglang/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 692.114 | 6.537 / 20.934 | 1.281 / 1.653 | 692.114 | 78.931 | 1.787 | unknown | 2.565 |
| 32/32 | B4 | 2054.151 | 11.198 / 13.008 | 1.630 / 2.506 | 2054.151 | 87.846 | 0.625 | unknown | 10.070 |
| 32/32 | B16 | 6264.384 | 17.959 / 21.936 | 1.964 / 4.757 | 6264.384 | 49.600 | 0.234 | unknown | 25.527 |
| 32/32 | B64 | 6801.403 | 51.180 / 57.278 | 7.705 / 14.893 | 6801.403 | 34.308 | 0.210 | unknown | 48.679 |
| 128/128 | B1 | 713.899 | 7.009 / 18.322 | 1.355 / 1.727 | 713.899 | 93.763 | 1.714 | unknown | 2.569 |
| 128/128 | B4 | 2211.696 | 11.437 / 13.410 | 1.724 / 2.299 | 2211.696 | 94.417 | 0.559 | unknown | 9.226 |
| 128/128 | B16 | 6776.222 | 25.477 / 30.050 | 2.158 / 3.237 | 6776.222 | 98.769 | 0.205 | unknown | 27.981 |
| 128/128 | B64 | 7459.323 | 75.779 / 91.810 | 7.876 / 9.849 | 6900.067 | 37.442 | 0.181 | unknown | 44.521 |
| 512/128 | B1 | 692.399 | 9.017 / 9.708 | 1.385 / 1.756 | 692.399 | 96.070 | 1.721 | unknown | 2.421 |
| 512/128 | B4 | 2061.823 | 20.823 / 22.589 | 1.786 / 2.458 | 2061.823 | 100.000 | 0.593 | unknown | 8.208 |
| 512/128 | B16 | 5309.035 | 55.647 / 59.127 | 2.583 / 4.373 | 5309.035 | 100.000 | 0.244 | unknown | 18.849 |
| 512/128 | B64 | 6590.755 | 127.661 / 217.369 | 7.919 / 10.185 | 2013.039 | 62.146 | 0.200 | unknown | 25.513 |
| 128/128 | 8 rps | 1019.249 | 7.384 / 10.161 | 1.669 / 2.541 | 1024.000 | 97.416 | 1.180 | unknown | 4.170 |
| 128/128 | 32 rps | 3880.524 | 15.123 / 17.737 | 2.156 / 12.044 | 4096.000 | 74.512 | 0.333 | unknown | 19.689 |
| 128/128 | 128 rps | 7850.714 | 25.880 / 945.376 | 7.968 / 61.506 | 5120.000 | 46.098 | 0.176 | unknown | 45.982 |

## 20261101T192856Z-eager / eager 2.13.0

g485 RTX 5090, 20261101T192856Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: direct-ID reference. Energy qualified: True. [Command](20261101T192856Z-eager/manifest.json), [environment](20261101T192856Z-eager/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 97.680 | 11.662 / 11.922 | 10.204 / 11.233 | 97.680 | 37.000 | 10.637 | unknown | 0.991 |
| 32/32 | B4 | 380.340 | 11.714 / 11.980 | 10.446 / 10.942 | 380.340 | 44.500 | 2.748 | unknown | 2.925 |
| 32/32 | B16 | 1504.237 | 11.678 / 11.784 | 10.520 / 11.578 | 1504.237 | 52.250 | 0.694 | unknown | 13.323 |
| 32/32 | B64 | 5683.020 | 18.932 / 18.956 | 10.965 / 11.902 | 5683.020 | 56.500 | 0.184 | unknown | 32.114 |
| 128/128 | B1 | 96.735 | 12.139 / 12.884 | 10.266 / 11.562 | 96.735 | 42.333 | 10.707 | unknown | 0.900 |
| 128/128 | B4 | 380.815 | 11.777 / 11.800 | 10.423 / 11.611 | 380.815 | 50.852 | 2.749 | unknown | 3.327 |
| 128/128 | B16 | 1510.803 | 19.812 / 19.833 | 10.457 / 11.505 | 1510.803 | 59.593 | 0.690 | unknown | 10.133 |
| 128/128 | B64 | 5605.027 | 74.339 / 74.506 | 10.794 / 12.256 | 5605.027 | 86.897 | 0.189 | unknown | 16.498 |
| 512/128 | B1 | 97.063 | 11.455 / 11.790 | 10.218 / 11.444 | 97.063 | 44.630 | 10.737 | unknown | 0.821 |
| 512/128 | B4 | 379.039 | 24.810 / 24.889 | 10.434 / 11.722 | 379.039 | 56.000 | 2.757 | unknown | 2.570 |
| 512/128 | B16 | 1454.110 | 112.035 / 112.074 | 10.183 / 11.422 | 1454.110 | 80.643 | 0.726 | unknown | 5.458 |
| 512/128 | B64 | 2312.031 | 514.175 / 514.283 | 23.862 / 26.314 | 2312.031 | 98.269 | 0.467 | unknown | 5.619 |

## 20261101T193025Z-vllm / vllm 0.32.0

g485 RTX 5090, 20261101T193025Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T193025Z-vllm/server-command.json), [environment](20261101T193025Z-vllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 607.086 | 6.452 / 8.786 | 1.495 / 1.905 | unknown [601.496, 607.086] | 91.559 | 1.143 | unknown | 2.586 |
| 32/32 | B4 | 1890.527 | 11.260 / 21.909 | 1.773 / 2.386 | 1890.527 | 87.000 | 0.371 | unknown | 10.605 |
| 32/32 | B16 | 5807.641 | 18.652 / 22.289 | 2.104 / 2.708 | 5807.641 | 89.000 | 0.137 | unknown | 26.778 |
| 32/32 | B64 | 19427.828 | 37.407 / 51.089 | unknown / unknown | unknown [15236.784, 19427.828] | 69.200 | 0.073 | unknown | 74.409 |
| 128/128 | B1 | 647.526 | 6.677 / 8.427 | 1.503 / 1.888 | unknown [628.020, 647.526] | 97.582 | 1.057 | unknown | 2.530 |
| 128/128 | B4 | 2095.043 | 14.400 / 22.962 | 1.801 / 2.232 | 2095.043 | 93.184 | 0.327 | unknown | 9.226 |
| 128/128 | B16 | 6334.289 | 24.652 / 30.202 | 2.316 / 2.907 | 6334.289 | 98.286 | 0.112 | unknown | 27.594 |
| 128/128 | B64 | 20974.291 | 56.177 / 70.398 | 2.502 / 4.788 | unknown [20974.291, 20974.291] | 97.500 | 0.054 | unknown | 60.450 |
| 512/128 | B1 | 635.112 | 9.710 / 15.414 | 1.509 / 1.920 | 635.112 | 96.608 | 1.072 | unknown | 2.376 |
| 512/128 | B4 | 1919.770 | 22.225 / 30.086 | 1.916 / 2.426 | unknown [1919.770, 1919.770] | 92.927 | 0.349 | unknown | 7.384 |
| 512/128 | B16 | 4960.624 | 59.148 / 64.813 | 2.779 / 3.452 | unknown [4900.125, 4960.624] | 97.176 | 0.122 | unknown | 18.859 |
| 512/128 | B64 | 10915.538 | 128.990 / 216.696 | 4.241 / 43.531 | 10915.538 | 93.793 | 0.064 | unknown | 27.334 |
| 128/128 | 8 rps | 1018.138 | 7.551 / 9.255 | 1.772 / 2.486 | unknown [960.000, 1024.000] | 99.222 | 0.669 | unknown | 4.439 |
| 128/128 | 32 rps | 3887.879 | 9.152 / 12.455 | 2.007 / 4.695 | unknown [3840.000, 4096.000] | 93.543 | 0.231 | unknown | 16.702 |
| 128/128 | 128 rps | 12855.892 | 11.085 / 19.521 | 2.143 / 5.627 | 16384.000 | 90.160 | 0.104 | unknown | 40.042 |

## 20261101T193353Z-sglang / sglang 0.5.23

g485 RTX 5090, 20261101T193353Z; Torch 2.14.1, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T193353Z-sglang/server-command.json), [environment](20261101T193353Z-sglang/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 690.364 | 7.050 / 10.524 | 1.278 / 1.662 | 690.364 | 79.867 | 1.826 | unknown | 2.579 |
| 32/32 | B4 | 2018.182 | 11.890 / 14.617 | 1.632 / 2.571 | 2018.182 | 84.818 | 0.645 | unknown | 10.284 |
| 32/32 | B16 | 5821.041 | 18.307 / 31.423 | 1.971 / 4.691 | 5821.041 | 87.000 | 0.254 | unknown | 33.845 |
| 32/32 | B64 | 6305.868 | 50.291 / 60.075 | 8.202 / 25.035 | 6256.603 | 22.929 | 0.229 | unknown | 51.694 |
| 128/128 | B1 | 714.722 | 7.281 / 11.144 | 1.353 / 1.734 | 714.722 | 96.532 | 1.719 | unknown | 2.580 |
| 128/128 | B4 | 2205.000 | 12.253 / 14.387 | 1.725 / 2.337 | 2205.000 | 98.889 | 0.574 | unknown | 9.685 |
| 128/128 | B16 | 6767.589 | 26.701 / 28.996 | 2.152 / 2.764 | 6767.589 | 97.692 | 0.212 | unknown | 28.850 |
| 128/128 | B64 | 6953.394 | 58.596 / 84.733 | 8.547 / 10.931 | 5455.275 | 37.000 | 0.203 | unknown | 43.119 |
| 512/128 | B1 | 691.338 | 8.920 / 19.026 | 1.386 / 1.734 | 691.338 | 97.496 | 1.731 | unknown | 2.441 |
| 512/128 | B4 | 2059.383 | 20.817 / 22.708 | 1.783 / 2.422 | 2059.383 | 99.231 | 0.596 | unknown | 8.061 |
| 512/128 | B16 | 5160.322 | 45.510 / 65.662 | 2.582 / 5.199 | 5153.461 | 95.625 | 0.244 | unknown | 18.596 |
| 512/128 | B64 | 6474.689 | 140.986 / 247.819 | 7.834 / 9.818 | 1226.344 | 63.673 | 0.204 | unknown | 25.551 |
| 128/128 | 8 rps | 1019.261 | 7.488 / 9.805 | 1.665 / 2.498 | 1024.000 | 99.377 | 1.185 | unknown | 4.109 |
| 128/128 | 32 rps | 3880.939 | 14.923 / 17.614 | 2.155 / 11.665 | 4096.000 | 75.780 | 0.330 | unknown | 19.745 |
| 128/128 | 128 rps | 7925.762 | 24.745 / 907.221 | 8.001 / 59.825 | 5248.000 | 40.878 | 0.178 | unknown | 48.452 |

## 20261101T193737Z-megakernel / megakernel 2.13.0

g485 RTX 5090, 20261101T193737Z; Torch 2.13.0, Transformers 5.19.0. custom kernel numeric checks FAILED. Contract: direct-ID reference. Energy qualified: True. [Command](20261101T193737Z-megakernel/manifest.json), [environment](20261101T193737Z-megakernel/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 525.313 | 30.997 / 31.097 | 0.965 / 0.970 | 525.313 | 53.000 | 2.062 | unknown | unknown |
| 128/128 | B1 | 489.955 | 124.685 / 124.710 | 1.086 / 1.148 | 489.955 | 99.000 | 2.148 | unknown | 1.460 |
| 512/128 | B1 | 161.854 | 589.294 / 589.309 | 1.580 / 1.754 | 161.854 | 99.000 | 6.502 | unknown | 0.607 |

## 20261101T193826Z-sglang / sglang 0.5.23

g485 RTX 5090, 20261101T193826Z; Torch 2.14.1, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T193826Z-sglang/server-command.json), [environment](20261101T193826Z-sglang/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 674.973 | 6.519 / 7.753 | 1.326 / 1.791 | 674.973 | 87.567 | 1.797 | unknown | 2.582 |
| 32/32 | B4 | 2037.416 | 10.771 / 12.070 | 1.660 / 2.418 | 2037.416 | 61.727 | 0.615 | unknown | 8.266 |
| 32/32 | B16 | 6376.491 | 18.217 / 20.474 | 1.967 / 4.132 | 6376.491 | 70.600 | 0.254 | unknown | 25.782 |
| 32/32 | B64 | 5374.604 | 108.737 / 123.316 | 8.569 / 15.341 | 5248.637 | 25.438 | 0.232 | unknown | 51.904 |
| 128/128 | B1 | 711.661 | 6.695 / 18.180 | 1.361 / 1.729 | 711.661 | 97.495 | 1.680 | unknown | 2.572 |
| 128/128 | B4 | 2232.472 | 11.175 / 12.464 | 1.710 / 2.310 | 2232.472 | 95.778 | 0.549 | unknown | 9.591 |
| 128/128 | B16 | 6899.424 | 24.463 / 28.077 | 2.124 / 2.809 | 6899.424 | 99.538 | 0.198 | unknown | 31.638 |
| 128/128 | B64 | 7020.694 | 65.782 / 79.374 | 8.478 / 10.812 | 6801.297 | 35.913 | 0.185 | unknown | 44.392 |
| 512/128 | B1 | 691.473 | 8.573 / 10.331 | 1.388 / 1.769 | 691.473 | 97.772 | 1.714 | unknown | 2.432 |
| 512/128 | B4 | 2058.771 | 20.129 / 21.762 | 1.791 / 2.584 | 2058.771 | 100.000 | 0.591 | unknown | 8.146 |
| 512/128 | B16 | 5340.986 | 57.965 / 62.954 | 2.549 / 4.883 | 5340.986 | 94.312 | 0.239 | unknown | 19.500 |
| 512/128 | B64 | 6152.459 | 140.566 / 210.135 | 8.727 / 11.923 | 2666.142 | 58.750 | 0.211 | unknown | 25.568 |
| 128/128 | 8 rps | 1019.289 | 7.363 / 9.343 | 1.660 / 2.438 | 1024.000 | 97.222 | 1.176 | unknown | 4.172 |
| 128/128 | 32 rps | 2804.723 | 2439.001 / 4326.398 | 8.784 / 12.018 | 0.000 | 16.877 | 0.157 | unknown | 29.564 |
| 128/128 | 128 rps | 7647.835 | 17.527 / 601.348 | 8.801 / 27.298 | 16384.000 | 47.929 | 0.184 | unknown | 44.050 |

## 20261101T194359Z-vllm / vllm 0.32.0

g485 RTX 5090, 20261101T194359Z; Torch 2.13.0, Transformers 5.19.0. failed/superseded attempt. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T194359Z-vllm/server-command.json), [environment](20261101T194359Z-vllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 591.362 | 6.545 / 9.375 | 1.531 / 1.968 | 591.362 | 91.029 | 1.221 | unknown | 2.569 |
| 32/32 | B4 | 1892.144 | 10.882 / 14.547 | 1.811 / 2.257 | 1892.144 | 86.500 | 0.381 | unknown | 10.285 |
| 32/32 | B16 | 5807.574 | 17.853 / 26.247 | 2.136 / 2.590 | 5807.574 | 86.400 | 0.146 | unknown | 28.358 |
| 32/32 | B64 | 19542.023 | 39.222 / 45.640 | 1.902 / 4.186 | unknown [12824.452, 19542.023] | 70.400 | 0.071 | unknown | 85.465 |
| 128/128 | B1 | 632.028 | 6.768 / 9.221 | 1.539 / 1.941 | unknown [622.162, 632.028] | 94.844 | 1.072 | unknown | 2.492 |

## 20261101T194608Z-sglang / sglang 0.5.23

g485 RTX 5090, 20261101T194608Z; Torch 2.14.1, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T194608Z-sglang/server-command.json), [environment](20261101T194608Z-sglang/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 697.650 | 6.933 / 10.237 | 1.262 / 1.638 | 697.650 | 87.207 | 1.816 | unknown | 2.558 |
| 32/32 | B4 | 2117.106 | 11.632 / 13.668 | 1.549 / 2.429 | 2117.106 | 79.545 | 0.615 | unknown | 9.659 |
| 32/32 | B16 | 6596.134 | 16.982 / 21.434 | 1.926 / 4.434 | 6596.134 | 69.000 | 0.225 | unknown | 27.878 |
| 32/32 | B64 | 6222.020 | 45.781 / 53.881 | 8.928 / 13.160 | 6222.020 | 31.500 | 0.220 | unknown | 46.069 |
| 128/128 | B1 | 757.306 | 7.201 / 10.460 | 1.275 / 1.638 | 757.306 | 95.295 | 1.614 | unknown | 2.608 |
| 128/128 | B4 | 2339.167 | 12.978 / 14.011 | 1.617 / 2.261 | 2339.167 | 96.500 | 0.547 | unknown | 9.434 |
| 128/128 | B16 | 6965.255 | 26.108 / 30.382 | 2.093 / 3.778 | 6965.255 | 93.538 | 0.205 | unknown | 27.910 |
| 128/128 | B64 | 6205.463 | 78.885 / 83.271 | 9.674 / 11.851 | 5963.062 | 27.797 | 0.220 | unknown | 43.031 |
| 512/128 | B1 | 701.838 | 9.025 / 9.828 | 1.364 / 1.766 | 701.838 | 96.690 | 1.748 | unknown | 2.472 |
| 512/128 | B4 | 2105.618 | 20.716 / 26.404 | 1.740 / 2.555 | 2105.618 | 100.000 | 0.596 | unknown | 8.175 |
| 512/128 | B16 | 5413.608 | 54.927 / 59.872 | 2.519 / 3.097 | 5413.608 | 96.875 | 0.249 | unknown | 18.776 |
| 512/128 | B64 | 5855.708 | 131.007 / 203.078 | 9.274 / 11.421 | 2163.671 | 53.061 | 0.219 | unknown | 24.691 |
| 128/128 | 8 rps | 1020.181 | 8.315 / 9.349 | 1.516 / 2.353 | 1024.000 | 96.421 | 1.192 | unknown | 3.822 |
| 128/128 | 32 rps | 3894.270 | 13.532 / 15.142 | 2.080 / 10.396 | 4096.000 | 78.580 | 0.332 | unknown | 19.126 |
| 128/128 | 128 rps | 7430.938 | 24.125 / 959.013 | 9.305 / 52.169 | 5888.000 | 41.047 | 0.189 | unknown | 45.867 |

## 20261101T194959Z-sglang / sglang 0.5.23

g485 RTX 5090, 20261101T194959Z; Torch 2.14.1, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T194959Z-sglang/server-command.json), [environment](20261101T194959Z-sglang/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 690.085 | 6.569 / 20.843 | 1.282 / 1.669 | 690.085 | 81.533 | 1.777 | unknown | 2.500 |
| 32/32 | B4 | 2058.413 | 11.383 / 12.413 | 1.630 / 2.517 | 2058.413 | 85.182 | 0.635 | unknown | 10.145 |
| 32/32 | B16 | 6532.910 | 14.792 / 18.364 | 1.961 / 4.358 | 6532.910 | 91.000 | 0.205 | unknown | 28.427 |
| 32/32 | B64 | 6848.992 | 46.043 / 62.337 | 7.764 / 13.625 | 6848.992 | 27.846 | 0.208 | unknown | 51.771 |
| 128/128 | B1 | 715.423 | 6.731 / 8.342 | 1.356 / 1.704 | 715.423 | 97.072 | 1.680 | unknown | 2.560 |
| 128/128 | B4 | 2215.595 | 11.393 / 13.932 | 1.722 / 2.310 | 2215.595 | 96.694 | 0.557 | unknown | 9.365 |
| 128/128 | B16 | 6771.372 | 24.375 / 29.932 | 2.157 / 2.766 | 6771.372 | 96.000 | 0.203 | unknown | 28.022 |
| 128/128 | B64 | 7426.319 | 76.440 / 84.319 | 7.924 / 9.929 | 6440.011 | 32.349 | 0.181 | unknown | 43.592 |
| 512/128 | B1 | 691.367 | 9.080 / 18.187 | 1.385 / 1.762 | 691.367 | 97.649 | 1.736 | unknown | 2.413 |
| 512/128 | B4 | 2066.179 | 20.449 / 21.992 | 1.781 / 2.473 | 2066.179 | 100.000 | 0.588 | unknown | 7.990 |
| 512/128 | B16 | 5289.416 | 59.603 / 63.615 | 2.579 / 3.512 | 5289.416 | 95.500 | 0.244 | unknown | 19.407 |
| 512/128 | B64 | 6518.279 | 181.013 / 229.618 | 7.923 / 10.225 | 2807.660 | 56.429 | 0.200 | unknown | 24.612 |
| 128/128 | 8 rps | 1019.296 | 7.973 / 19.034 | 1.657 / 4.162 | 1024.000 | 96.964 | 1.200 | unknown | 4.150 |
| 128/128 | 32 rps | 3881.139 | 15.079 / 17.406 | 2.150 / 11.940 | 4096.000 | 74.427 | 0.332 | unknown | 19.795 |
| 128/128 | 128 rps | 7792.625 | 25.116 / 946.908 | 7.922 / 61.864 | 4224.000 | 47.561 | 0.182 | unknown | 46.350 |

## 20261101T195307Z-vllm / vllm 0.32.0

g485 RTX 5090, 20261101T195307Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T195307Z-vllm/server-command.json), [environment](20261101T195307Z-vllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 592.702 | 6.553 / 7.984 | 1.533 / 1.927 | 592.702 | 85.971 | 1.211 | unknown | 2.550 |
| 32/32 | B4 | 1875.230 | 11.385 / 12.770 | 1.813 / 2.264 | 1875.230 | 90.833 | 0.400 | unknown | 10.509 |
| 32/32 | B16 | 5933.838 | 18.069 / 19.819 | 2.142 / 2.730 | 5933.838 | 89.000 | 0.146 | unknown | 29.992 |
| 32/32 | B64 | 18483.103 | 38.804 / 49.355 | 1.899 / 4.459 | unknown [18483.103, 18483.103] | 69.000 | 0.078 | unknown | 81.905 |
| 128/128 | B1 | 629.935 | 6.746 / 16.423 | 1.543 / 1.923 | 629.935 | 97.320 | 1.096 | unknown | 2.470 |
| 128/128 | B4 | 2072.147 | 14.585 / 24.682 | 1.823 / 2.302 | 2072.147 | 90.564 | 0.330 | unknown | 9.542 |
| 128/128 | B16 | 6221.332 | 25.351 / 28.587 | 2.376 / 3.228 | 6221.332 | 100.000 | 0.117 | unknown | 25.780 |
| 128/128 | B64 | 20573.804 | 51.855 / 73.474 | 2.532 / 5.972 | unknown [18484.277, 20573.804] | 96.062 | 0.056 | unknown | 58.842 |
| 512/128 | B1 | 616.377 | 10.842 / 18.772 | 1.549 / 1.997 | unknown [598.178, 616.377] | 97.164 | 1.191 | unknown | 2.339 |
| 512/128 | B4 | 1922.624 | 22.693 / 26.451 | 1.916 / 2.459 | 1922.624 | 95.317 | 0.371 | unknown | 7.424 |
| 512/128 | B16 | 4920.249 | 61.072 / 64.125 | 2.799 / 3.429 | 4920.249 | 98.118 | 0.129 | unknown | 18.840 |
| 512/128 | B64 | 10893.615 | 133.439 / 212.545 | unknown / unknown | unknown [2042.553, 8170.211] | 91.000 | 0.071 | unknown | 26.943 |
| 128/128 | 8 rps | 1017.832 | 8.165 / 34.367 | 1.809 / 2.749 | unknown [944.000, 1024.000] | 94.376 | 0.712 | unknown | 4.676 |
| 128/128 | 32 rps | 3893.503 | 7.562 / 9.977 | 1.892 / 4.037 | 4096.000 | 97.741 | 0.201 | unknown | 16.390 |
| 128/128 | 128 rps | 12889.896 | 9.147 / 14.687 | 2.181 / 4.405 | 16384.000 | 99.000 | 0.089 | unknown | 42.562 |

## 20261101T203224Z-trtllm / trtllm 1.2.1

g485 RTX 5090, 20261101T203224Z; Torch 2.9.1+cu130, Transformers 4.57.3. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T203224Z-trtllm/server-command.json), [environment](20261101T203224Z-trtllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 557.199 | 42.031 / 48.081 | 1.115 / 1.893 | 557.199 | 79.278 | 2.100 | unknown | 2.408 |
| 32/32 | B4 | 1625.845 | 42.445 / 52.221 | 1.688 / 3.098 | 1625.845 | 68.308 | 0.752 | unknown | 8.099 |
| 32/32 | B16 | 5042.529 | 45.631 / 59.933 | 2.246 / 3.795 | 5042.529 | 70.800 | 0.254 | unknown | 30.102 |
| 32/32 | B64 | 17110.365 | 48.883 / 61.228 | 1.983 / 10.781 | 17110.365 | 74.000 | 0.103 | unknown | 92.070 |
| 128/128 | B1 | 634.159 | 12.739 / 46.610 | 1.480 / 2.091 | 634.159 | 93.136 | 1.868 | unknown | 2.515 |
| 128/128 | B4 | 1993.867 | 36.694 / 50.507 | 1.811 / 3.112 | 1993.867 | 92.951 | 0.615 | unknown | 9.016 |
| 128/128 | B16 | 6043.975 | 46.993 / 51.291 | 2.398 / 4.495 | 6043.975 | 99.000 | 0.225 | unknown | 25.773 |
| 128/128 | B64 | 20256.514 | 67.302 / 83.184 | 2.467 / 10.120 | 20256.514 | 82.059 | 0.087 | unknown | 62.441 |
| 512/128 | B1 | 630.046 | 13.203 / 42.700 | 1.488 / 2.127 | 630.046 | 94.056 | 1.875 | unknown | 2.363 |
| 512/128 | B4 | 1936.138 | 42.682 / 51.892 | 1.859 / 3.323 | 1936.138 | 97.122 | 0.630 | unknown | 7.938 |
| 512/128 | B16 | 5075.399 | 62.112 / 64.060 | 2.667 / 5.143 | 5075.399 | 99.000 | 0.256 | unknown | 17.559 |
| 512/128 | B64 | 10608.729 | 127.157 / 226.227 | 4.279 / 46.902 | 4226.915 | 89.100 | 0.140 | unknown | 27.789 |
| 128/128 | 8 rps | 1017.721 | 14.019 / 44.385 | 1.729 / 8.780 | 1024.000 | 90.552 | 1.174 | unknown | 4.660 |
| 128/128 | 32 rps | 3864.523 | 15.630 / 47.635 | 2.311 / 11.843 | 4096.000 | 76.988 | 0.337 | unknown | 19.560 |
| 128/128 | 128 rps | 7387.485 | 32.173 / 618.902 | 9.889 / 14.732 | 16384.000 | 44.750 | 0.192 | unknown | 46.111 |

## 20261101T203503Z-trtllm / trtllm 1.2.1

g485 RTX 5090, 20261101T203503Z; Torch 2.9.1+cu130, Transformers 4.57.3. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T203503Z-trtllm/server-command.json), [environment](20261101T203503Z-trtllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 560.119 | 41.921 / 48.359 | 1.135 / 2.009 | 560.119 | 79.622 | 2.080 | unknown | 2.437 |
| 32/32 | B4 | 1620.341 | 41.632 / 49.583 | 1.713 / 2.943 | 1620.341 | 72.308 | 0.762 | unknown | 8.718 |
| 32/32 | B16 | 4945.271 | 43.837 / 58.514 | 2.281 / 2.970 | 4945.271 | 69.000 | 0.273 | unknown | 26.087 |
| 32/32 | B64 | 16286.033 | 53.431 / 65.586 | 0.032 / 16.105 | 16286.033 | 28.500 | 0.107 | unknown | 55.985 |
| 128/128 | B1 | 633.856 | 13.122 / 44.978 | 1.477 / 2.016 | 633.856 | 92.920 | 1.868 | unknown | 2.456 |
| 128/128 | B4 | 1993.205 | 42.797 / 48.318 | 1.809 / 3.142 | 1993.205 | 94.725 | 0.620 | unknown | 8.880 |
| 128/128 | B16 | 5982.004 | 41.741 / 54.493 | 2.405 / 4.117 | 5982.004 | 93.000 | 0.232 | unknown | 25.062 |
| 128/128 | B64 | 19640.144 | 57.219 / 77.216 | 2.557 / 12.535 | 19640.144 | 78.647 | 0.092 | unknown | 55.206 |
| 512/128 | B1 | 616.951 | 15.272 / 47.715 | 1.485 / 2.382 | 616.951 | 90.305 | 1.978 | unknown | 2.328 |
| 512/128 | B4 | 1870.578 | 42.053 / 52.491 | 1.858 / 3.317 | 1870.578 | 90.372 | 0.686 | unknown | 7.790 |
| 512/128 | B16 | 4956.983 | 57.238 / 75.121 | 2.670 / 5.705 | 4956.983 | 91.647 | 0.281 | unknown | 18.468 |
| 512/128 | B64 | 9548.458 | 149.200 / 275.899 | 4.313 / 16.382 | 9548.458 | 91.909 | 0.165 | unknown | 28.183 |
| 128/128 | 8 rps | 1017.405 | 16.238 / 45.620 | 1.734 / 9.694 | 1024.000 | 87.376 | 1.219 | unknown | 4.787 |
| 128/128 | 32 rps | 3860.928 | 17.244 / 48.457 | 2.347 / 12.974 | 4096.000 | 76.463 | 0.349 | unknown | 19.845 |
| 128/128 | 128 rps | 6995.103 | 38.051 / 802.503 | 10.502 / 16.127 | 16384.000 | 34.152 | 0.211 | unknown | 49.238 |

## 20261101T203728Z-trtllm / trtllm 1.2.1

g485 RTX 5090, 20261101T203728Z; Torch 2.9.1+cu130, Transformers 4.57.3. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T203728Z-trtllm/server-command.json), [environment](20261101T203728Z-trtllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 546.993 | 15.026 / 48.457 | 1.346 / 2.013 | 546.993 | 74.553 | 2.207 | unknown | 2.417 |
| 32/32 | B4 | 1568.748 | 42.841 / 47.821 | 1.711 / 2.444 | 1568.748 | 71.714 | 0.781 | unknown | 9.248 |
| 32/32 | B16 | 4858.201 | 35.065 / 47.931 | 2.300 / 3.846 | 4858.201 | 21.200 | 0.293 | unknown | 30.068 |
| 32/32 | B64 | 12096.248 | 54.291 / 62.097 | 0.031 / 21.978 | 12096.248 | 37.136 | 0.139 | unknown | 51.149 |
| 128/128 | B1 | 630.485 | 41.327 / 53.880 | 1.471 / 2.220 | 630.485 | 90.448 | 1.931 | unknown | 2.437 |
| 128/128 | B4 | 1998.753 | 42.701 / 47.896 | 1.811 / 3.048 | 1998.753 | 84.475 | 0.615 | unknown | 9.182 |
| 128/128 | B16 | 6038.921 | 45.636 / 47.602 | 2.402 / 4.027 | 6038.921 | 96.429 | 0.229 | unknown | 24.685 |
| 128/128 | B64 | 20085.323 | 66.809 / 76.335 | 2.537 / 9.886 | 20085.323 | 98.647 | 0.089 | unknown | 60.947 |
| 512/128 | B1 | 627.979 | 12.896 / 46.713 | 1.491 / 2.181 | 627.979 | 94.200 | 1.885 | unknown | 2.352 |
| 512/128 | B4 | 1879.760 | 43.431 / 53.414 | 1.870 / 3.404 | 1879.760 | 91.395 | 0.708 | unknown | 7.769 |
| 512/128 | B16 | 5028.064 | 65.425 / 67.391 | 2.662 / 4.653 | 5028.064 | 99.000 | 0.278 | unknown | 17.971 |
| 512/128 | B64 | 10701.275 | 129.180 / 223.224 | 4.272 / 10.497 | 5350.637 | 87.300 | 0.142 | unknown | 28.540 |
| 128/128 | 8 rps | 1017.791 | 15.313 / 44.301 | 1.739 / 9.381 | 1024.000 | 97.458 | 1.216 | unknown | 4.731 |
| 128/128 | 32 rps | 3865.052 | 15.903 / 48.878 | 2.304 / 11.947 | 4096.000 | 76.293 | 0.336 | unknown | 19.623 |
| 128/128 | 128 rps | 7343.083 | 31.918 / 665.561 | 10.201 / 15.433 | 16384.000 | 41.386 | 0.191 | unknown | 47.975 |

## 20261101T205409Z-vllm / vllm 0.32.0

g485 RTX 5090, 20261101T205409Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T205409Z-vllm/server-command.json), [environment](20261101T205409Z-vllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 609.256 | 6.321 / 8.933 | 1.493 / 1.858 | unknown [609.256, 609.256] | 91.118 | 1.152 | 1.816 | 2.589 |
| 32/32 | B4 | 1914.811 | 11.408 / 14.063 | 1.766 / 2.141 | 1914.811 | 88.750 | 0.381 | 0.586 | 9.393 |
| 32/32 | B16 | 6073.011 | 17.898 / 19.808 | 2.100 / 2.537 | 6073.011 | 83.800 | 0.146 | 0.215 | 30.380 |
| 32/32 | B64 | 18453.435 | 36.485 / 55.873 | 1.863 / 5.664 | unknown [16435.090, 18453.435] | 39.200 | 0.073 | 0.115 | 100.343 |
| 128/128 | B1 | 649.453 | 6.595 / 8.455 | 1.500 / 1.899 | unknown [649.440, 649.453] | 96.164 | 1.042 | 1.677 | 2.610 |
| 128/128 | B4 | 2054.441 | 12.980 / 16.461 | 1.853 / 2.278 | 2054.441 | 100.000 | 0.317 | 0.498 | 9.590 |
| 128/128 | B16 | 6426.190 | 24.470 / 25.644 | 2.306 / 3.144 | unknown [6426.190, 6426.190] | 100.000 | 0.110 | 0.166 | 26.664 |
| 128/128 | B64 | 20739.831 | 57.696 / 70.253 | 2.510 / 8.669 | unknown [20739.831, 20739.831] | 99.438 | 0.055 | 0.082 | 61.107 |
| 512/128 | B1 | 636.578 | 9.851 / 11.260 | 1.508 / 1.875 | 636.578 | 96.524 | 1.060 | 1.697 | 2.430 |
| 512/128 | B4 | 1909.853 | 22.079 / 23.683 | 1.940 / 2.429 | 1909.853 | 97.571 | 0.327 | 0.525 | 7.798 |
| 512/128 | B16 | 5004.829 | 61.834 / 63.478 | 2.763 / 3.406 | unknown [2503.021, 5004.829] | 100.000 | 0.117 | 0.183 | 18.269 |
| 512/128 | B64 | 10891.074 | 127.254 / 215.211 | 4.250 / 43.578 | unknown [10890.411, 10891.074] | 99.069 | 0.063 | 0.097 | 27.146 |
| 128/128 | 8 rps | 1018.118 | 8.013 / 48.444 | 1.769 / 2.637 | unknown [944.000, 1024.000] | 95.777 | 0.687 | 1.027 | 4.606 |
| 128/128 | 32 rps | 3897.773 | 7.906 / 11.368 | 1.834 / 4.097 | unknown [3872.000, 4096.000] | 96.346 | 0.215 | 0.314 | 16.085 |
| 128/128 | 128 rps | 12899.585 | 9.544 / 19.328 | 2.109 / 6.318 | unknown [7040.000, 16384.000] | 95.280 | 0.095 | 0.134 | 41.252 |

## 20261101T205739Z-sglang / sglang 0.5.23

g485 RTX 5090, 20261101T205739Z; Torch 2.14.1, Transformers 5.19.0. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T205739Z-sglang/server-command.json), [environment](20261101T205739Z-sglang/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 701.800 | 6.682 / 9.147 | 1.263 / 1.670 | 701.800 | 78.862 | 1.748 | 2.227 | 2.576 |
| 32/32 | B4 | 2121.501 | 11.539 / 13.395 | 1.546 / 2.495 | 2121.501 | 52.727 | 0.615 | 0.781 | 10.061 |
| 32/32 | B16 | 6514.777 | 17.704 / 19.383 | 1.930 / 4.381 | 6514.777 | 73.000 | 0.225 | 0.303 | 31.472 |
| 32/32 | B64 | 6116.854 | 39.426 / 60.190 | 8.895 / 29.598 | 6116.854 | 26.857 | 0.220 | 0.288 | 45.536 |
| 128/128 | B1 | 758.941 | 6.861 / 7.860 | 1.276 / 1.640 | 758.941 | 97.356 | 1.592 | 2.002 | 2.591 |
| 128/128 | B4 | 2346.495 | 11.554 / 12.949 | 1.619 / 2.254 | 2346.495 | 96.676 | 0.535 | 0.669 | 9.942 |
| 128/128 | B16 | 6993.558 | 21.585 / 29.066 | 2.096 / 3.874 | 6993.558 | 96.308 | 0.200 | 0.254 | 29.482 |
| 128/128 | B64 | 6320.939 | 66.063 / 72.436 | 9.634 / 11.149 | 5975.263 | 30.471 | 0.216 | 0.269 | 43.305 |
| 512/128 | B1 | 700.964 | 8.996 / 11.216 | 1.362 / 1.799 | 700.964 | 97.239 | 1.758 | 2.185 | 2.458 |
| 512/128 | B4 | 2110.901 | 20.365 / 21.774 | 1.739 / 2.494 | 2110.901 | 95.500 | 0.593 | 0.732 | 8.257 |
| 512/128 | B16 | 5376.514 | 59.328 / 61.137 | 2.525 / 3.128 | 5376.514 | 100.000 | 0.244 | 0.308 | 19.193 |
| 512/128 | B64 | 5558.320 | 133.090 / 207.606 | 9.706 / 12.012 | 2040.945 | 47.093 | 0.241 | 0.291 | 25.159 |
| 128/128 | 8 rps | 1020.202 | 8.142 / 9.751 | 1.515 / 2.260 | 1024.000 | 95.191 | 1.198 | 1.490 | 3.786 |
| 128/128 | 32 rps | 3894.223 | 13.180 / 15.862 | 2.094 / 9.907 | 4096.000 | 84.198 | 0.332 | 0.405 | 18.741 |
| 128/128 | 128 rps | 7327.982 | 24.448 / 1015.534 | 9.124 / 69.843 | 4736.000 | 37.091 | 0.190 | 0.240 | 46.488 |

## 20261101T210231Z-trtllm / trtllm 1.2.1

g485 RTX 5090, 20261101T210231Z; Torch 2.9.1+cu130, Transformers 4.57.3. harness completed. Contract: submission-ttft-half-open-arrivals-v2. Energy qualified: True. [Command](20261101T210231Z-trtllm/server-command.json), [environment](20261101T210231Z-trtllm/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 558.086 | 41.529 / 47.761 | 1.203 / 1.848 | 558.086 | 79.222 | 2.090 | 2.920 | 2.474 |
| 32/32 | B4 | 1610.893 | 41.993 / 48.338 | 1.737 / 3.102 | 1610.893 | 72.643 | 0.732 | 1.045 | 9.636 |
| 32/32 | B16 | 5120.936 | 27.558 / 47.580 | 2.326 / 3.849 | 5120.936 | 63.000 | 0.264 | 0.391 | 28.757 |
| 32/32 | B64 | 17377.535 | 48.439 / 60.186 | 1.660 / 11.643 | 17377.535 | 31.286 | 0.103 | 0.166 | 87.791 |
| 128/128 | B1 | 634.500 | 13.106 / 45.291 | 1.475 / 2.052 | 634.500 | 93.144 | 1.863 | 2.673 | 2.462 |
| 128/128 | B4 | 2002.138 | 41.702 / 47.848 | 1.812 / 2.953 | 2002.138 | 94.925 | 0.615 | 0.872 | 9.102 |
| 128/128 | B16 | 6083.157 | 28.873 / 46.796 | 2.412 / 4.074 | 6083.157 | 98.429 | 0.222 | 0.332 | 25.317 |
| 128/128 | B64 | 20203.710 | 59.064 / 69.036 | 2.558 / 8.845 | 20203.710 | 87.632 | 0.088 | 0.143 | 61.410 |
| 512/128 | B1 | 630.447 | 41.522 / 48.433 | 1.478 / 2.036 | 630.447 | 94.184 | 1.875 | 2.688 | 2.351 |
| 512/128 | B4 | 1941.131 | 41.880 / 45.728 | 1.864 / 3.317 | 1941.131 | 91.854 | 0.630 | 0.894 | 7.602 |
| 512/128 | B16 | 5076.284 | 62.326 / 65.297 | 2.657 / 4.046 | 5076.284 | 99.000 | 0.261 | 0.374 | 18.513 |
| 512/128 | B64 | 10591.493 | 127.926 / 223.524 | 4.264 / 43.905 | 7722.435 | 77.600 | 0.142 | 0.205 | 29.091 |
| 128/128 | 8 rps | 1017.839 | 14.230 / 45.081 | 1.726 / 8.830 | 1024.000 | 92.101 | 1.174 | 1.652 | 4.656 |
| 128/128 | 32 rps | 3867.791 | 15.460 / 47.912 | 2.324 / 11.974 | 4096.000 | 76.976 | 0.338 | 0.477 | 19.575 |
| 128/128 | 128 rps | 7208.827 | 31.804 / 696.936 | 10.248 / 15.237 | 16384.000 | 32.533 | 0.194 | 0.264 | 49.146 |

## 20261101T210532Z-eager / eager 2.13.0

g485 RTX 5090, 20261101T210532Z; Torch 2.13.0, Transformers 5.19.0. harness completed. Contract: direct-ID reference. Energy qualified: True. [Command](20261101T210532Z-eager/manifest.json), [environment](20261101T210532Z-eager/environment.json).

| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32/32 | B1 | 96.751 | 12.111 / 15.266 | 10.191 / 11.109 | 96.751 | 37.000 | 10.738 | 10.938 | 0.734 |
| 32/32 | B4 | 377.984 | 12.351 / 12.364 | 10.548 / 11.754 | 377.984 | 47.000 | 2.755 | 2.812 | 3.067 |
| 32/32 | B16 | 1530.571 | 11.764 / 12.241 | 10.426 / 11.052 | 1530.571 | 48.000 | 0.685 | 0.684 | 10.710 |
| 32/32 | B64 | 5712.783 | 19.197 / 19.305 | 10.832 / 12.199 | 5712.783 | 54.125 | 0.183 | 0.186 | 29.165 |
| 128/128 | B1 | 96.677 | 12.082 / 12.513 | 10.295 / 11.620 | 96.677 | 42.296 | 10.715 | 10.937 | 0.862 |
| 128/128 | B4 | 380.761 | 11.865 / 12.028 | 10.455 / 11.845 | 380.761 | 51.333 | 2.743 | 2.793 | 3.265 |
| 128/128 | B16 | 1519.620 | 19.957 / 20.199 | 10.397 / 11.873 | 1519.620 | 59.852 | 0.688 | 0.698 | 9.493 |
| 128/128 | B64 | 5601.571 | 74.612 / 74.708 | 10.850 / 12.285 | 5601.571 | 88.241 | 0.189 | 0.193 | 16.905 |
| 512/128 | B1 | 97.031 | 12.353 / 12.631 | 10.248 / 11.572 | 97.031 | 44.259 | 10.748 | 10.937 | 0.824 |
| 512/128 | B4 | 379.410 | 24.919 / 25.107 | 10.378 / 11.621 | 379.410 | 55.148 | 2.753 | 2.793 | 2.675 |
| 512/128 | B16 | 1394.176 | 112.222 / 112.417 | 10.679 / 11.735 | 1394.176 | 77.379 | 0.758 | 0.762 | 5.357 |
| 512/128 | B64 | 2304.957 | 514.572 / 514.745 | 23.961 / 26.340 | 2304.957 | 98.000 | 0.468 | 0.472 | 5.744 |
