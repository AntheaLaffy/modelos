# High concurrency and arrival goodput

Qwen3-0.6B BF16, SGLang 0.5.23, RTX 5090; stock Linux 6.12.113,
615.78.08, 4 vCPU / 24 GiB. 128/128, one warm run then median of three.

| Per-request OpenAI HTTP, including tokenization | B32 tok/s | B64 tok/s |
|---|---:|---:|
| Stock, automatic graph maximum 48 | 14452 | 6688 |
| Stock, graph buckets 1/4/16/64 | rejected padding control | **21289** |
| Tuned high preset, default buckets through 128 | 14327 | 20923 |

Installed `srt/arg_groups/memory_hook.py` chooses max 48 for <35-GiB GPUs,
TP<4; B64 therefore uses eager decode. Changing graph coverage alone gives
3.18x at B64: 28672/28672 gate tokens exact. Kineto diagnostic active/idle
ms per step: 1.772/10.768 -> 1.719/.225; kernel-launch API ~226 -> 1,
plus one graph launch. These are sampled profile intervals, not normal latency.
Matched ShareGPT IDs: native-batch full HTTP 6935 -> 22761 tok/s;
individual OpenAI 6802 -> 21900; server CPU per native B64 cohort 1.45 -> .63 s.
Native `output_throughput` excludes TTFT: use `overall_throughput/2` here.
**13912 is exceeded; 27267 is not. Stock can use the same setting: no relative
kernel or OS gain is claimed.** The native boundary needs its own matched alternative.

| Poisson requests/s | Stock max128 SLO tok/s | Tuned max128 SLO tok/s |
|---|---:|---:|
| 48 | 5971 | 5971 |
| 96 | 11782 | 11782 |
| 160 | 18771 | 18650 |
| 192 | 21843 | 23878 |

5-s warmup + 20-s half-open cohort, drained responses, three matched seeds;
8192 unique ShareGPT 128-token prompts, pretokenized OpenAI SSE, no client cap.
TTFT<=1s and **every** ITL<=50ms per complete request; no errors or unobservable
ITLs. At 192, repeat ranges overlap: stock 19443-23667, tuned 22573-24122;
medians are not evidence of a significant advantage or sustained capacity.
Automatic max48 at 96 yields 7744 tok/s; its 192 ablation has only two runs
(control-plane disconnect before repeat3), so no median is admitted.

High preset: `triton-b16-exhaustive-kv8`, row-warp/warp-b4-o/qk-stock-fma/qkv-warp;
prefill-gate off, graph max128/default buckets, other settings as README.
Stock and tuned max128 each match the same-shape automatic-graph oracle
43008/43008. Rejected: carrying B16 KV2/prefill-gate to B32 fails its gate;
stock B32 padded to64 matches only 11648/14336 of the unpadded oracle.
Existing B4 2808 / B16 9211 remain unchanged. No inference kernel was added.
STANDALONE remains rejected by exact-token gate; information-only rate awaits GPU.
