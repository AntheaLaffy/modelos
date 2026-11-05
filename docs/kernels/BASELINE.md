# Exact-flags SGLang baseline and numerical gate

Run: `20261102T045851Z-measure`, stock Linux 6.12.113 / NVIDIA 615.78.08,
RTX 5090 VFIO, four vCPUs and 24 GiB. The server command is copied from
`20261101T200049Z-sglang`: BF16, Triton attention, 8192 chunked prefill,
2048 context, CUDA graphs and radix cache. There is no CUPTI, Triton dump
hook or cuBLAS logging in this measurement. Each cell has three repeats of
32 requests, with synchronized closed-loop batches, pretokenized prompts,
temperature zero, fixed output budget and EOS ignored.

| Shape | Batch | Median output tok/s | Observed range | Original SGLang comparison |
| --- | ---: | ---: | ---: | ---: |
| 128/128 | 1 | 759.01 | 758.91–759.71 | 757.31 |
| 128/128 | 4 | 2349.91 | 2332.62–2352.41 | 2339.17 |
| 64/1 | 1 | 179.52 | 176.48–182.30 | Previously unmeasured |
| 64/1 | 4 | 299.37 | 284.67–345.54 | Previously unmeasured |

All 12 cells have zero request errors. These are drain-inclusive client
throughputs, not isolated GPU arithmetic rates. The 64/1 cells are short
and visibly noisy; their ranges are part of the result. Sources and raw
requests remain at `/workspaces/kernels/20261102T045851Z-measure/`.
The [retained result files](../../results/archive/docs/kernels/results/20261102T045851Z-measure) include
metrics, timed golden requests, the exact command and the guest manifest.
All four device IDs/drivers were unchanged after the guest exited.

## The unchanged BF16 engine fails the short FP32 token gate

The CPU/FP32 reference is the existing `docs/minimal-serve/reference.json`.
Every output ID was returned by SGLang and compared; missing IDs cause a
hard harness error. This is an independent numerical check, not a native
ModelOS result.

| Short case | Exact full 64-token stream | Matching prefix | First differing token (one-based) |
| --- | --- | ---: | ---: |
| 0 | No | 8 | 9 |
| 1 | No | 45 | 46 |
| 2 | Yes | 64 | None |
| 3 | No | 17 | 18 |
| 4 | Yes | 64 | None |

All 320 output IDs were checked; **2/5 complete streams pass**, and the
sum of matching prefixes is 198/320. The strict 320/320 gate fails already
under the original BF16 engine. Copying its unchanged kernels cannot be
claimed to satisfy that gate. This does not identify the first internal
operator responsible for the numerical difference.

The first four 128/128 cases from
`docs/gpu-serve/l1-throughput-reference.json` all match: **512/512 IDs**.
Their full timed request records are retained separately from the random
traffic used for the throughput table. They do not cancel the short-stream
failure. No reference IDs, kernel arithmetic or server precision were
changed to hide the discrepancy.

The remaining qualification needs a numerical-contract resolution. A
different precision/accumulation policy would need new compiled kernels,
fresh provenance and its own SGLang baseline; it would not be the unchanged
BF16 cubin experiment requested here. Native copied-kernel arithmetic
fixtures may proceed independently, but do not qualify a Qwen serving path.
