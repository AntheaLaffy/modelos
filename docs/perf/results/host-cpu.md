# Physical host CPU follow-up

Machine: g485 / Intel Core Ultra 9 285K / RTX 5090 VFIO; four-vCPU 24-GiB Debian guests, NVIDIA 615.78.08, Qwen3-0.6B BF16. UTC date and complete engine/Torch/Transformers versions accompany each table. Counts use medians of three repeats at 128 input / 128 output; all other shapes and open-loop loads are in [matrix.md](matrix.md).

Physical QEMU CPU is host user+system CPU across all QEMU threads, including guest server/client/kernel/monitor and KVM. It brackets the traffic interval, includes the boundary rendezvous, and excludes boot/warmup, the outer controller and unrelated host processes. Guest server/direct CPU is a separate counter with a narrower work boundary. Their difference is not isolated OS overhead.

Counter tick rates are recorded per run (100 Hz gives 10-ms tick resolution). Unique serial requests and shared-file replies avoid guest/host clock synchronization. Endpoints, actual CPU windows and round trips are retained in metrics. Response delay after the final host sample lies outside the CPU bracket; a maximum round trip is not the same as maximum bracket excess. No unmeasured CPU correction is applied.

## 20261101T205409Z-vllm / vllm 0.32.0

g485 RTX 5090, 20261101T205409Z; Torch 2.13.0, Transformers 5.19.0. [Command](20261101T205409Z-vllm/server-command.json), [environment](20261101T205409Z-vllm/environment.json), [measured cells and counter endpoints](20261101T205409Z-vllm/metrics.json).

| Batch | Output t/s | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token |
| ---: | ---: | ---: | ---: |
| 1 | 649.453 | 1.042 | 1.677 |
| 4 | 2054.441 | 0.317 | 0.498 |
| 16 | 6426.190 | 0.110 | 0.166 |
| 64 | 20739.831 | 0.055 | 0.082 |

39 measured CPU brackets, counter tick rates [100] Hz. CPU-window excess over the traffic interval: median 12.696 ms, maximum 26.851 ms. Rendezvous round trip: median 6.775 ms, maximum 30.840 ms.

## 20261101T205739Z-sglang / sglang 0.5.23

g485 RTX 5090, 20261101T205739Z; Torch 2.14.1, Transformers 5.19.0. [Command](20261101T205739Z-sglang/server-command.json), [environment](20261101T205739Z-sglang/environment.json), [measured cells and counter endpoints](20261101T205739Z-sglang/metrics.json).

| Batch | Output t/s | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token |
| ---: | ---: | ---: | ---: |
| 1 | 758.941 | 1.592 | 2.002 |
| 4 | 2346.495 | 0.535 | 0.669 |
| 16 | 6993.558 | 0.200 | 0.254 |
| 64 | 6320.939 | 0.216 | 0.269 |

39 measured CPU brackets, counter tick rates [100] Hz. CPU-window excess over the traffic interval: median 12.395 ms, maximum 32.060 ms. Rendezvous round trip: median 6.781 ms, maximum 190.421 ms.

## 20261101T210231Z-trtllm / trtllm 1.2.1

g485 RTX 5090, 20261101T210231Z; Torch 2.9.1+cu130, Transformers 4.57.3. [Command](20261101T210231Z-trtllm/server-command.json), [environment](20261101T210231Z-trtllm/environment.json), [measured cells and counter endpoints](20261101T210231Z-trtllm/metrics.json).

| Batch | Output t/s | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token |
| ---: | ---: | ---: | ---: |
| 1 | 634.500 | 1.863 | 2.673 |
| 4 | 2002.138 | 0.615 | 0.872 |
| 16 | 6083.157 | 0.222 | 0.332 |
| 64 | 20203.710 | 0.088 | 0.143 |

39 measured CPU brackets, counter tick rates [100] Hz. CPU-window excess over the traffic interval: median 12.116 ms, maximum 36.390 ms. Rendezvous round trip: median 6.610 ms, maximum 31.104 ms.

## 20261101T210532Z-eager / eager 2.13.0

g485 RTX 5090, 20261101T210532Z; Torch 2.13.0, Transformers 5.19.0. [Command](20261101T210532Z-eager/manifest.json), [environment](20261101T210532Z-eager/environment.json), [measured cells and counter endpoints](20261101T210532Z-eager/metrics.json).

| Batch | Output t/s | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token |
| ---: | ---: | ---: | ---: |
| 1 | 96.677 | 10.715 | 10.937 |
| 4 | 380.761 | 2.743 | 2.793 |
| 16 | 1519.620 | 0.688 | 0.698 |
| 64 | 5601.571 | 0.189 | 0.193 |

36 measured CPU brackets, counter tick rates [100] Hz. CPU-window excess over the traffic interval: median 10.306 ms, maximum 21.715 ms. Rendezvous round trip: median 6.438 ms, maximum 9.388 ms.
