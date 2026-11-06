# High concurrency and arrival goodput

Qwen3-0.6B BF16, SGLang 0.5.23, RTX 5090; Linux 6.12.113,
615.78.08, 4 vCPU / 24 GiB. One warm run, then median of three.

| 128/128 metric / boundary | Stock | Tuned high preset |
|---|---:|---:|
| B32 OpenAI HTTP, tokenization included, tok/s | auto48: 14452 | max128: 14327 |
| B64 OpenAI HTTP, tokenization included, tok/s | auto48: 6688 -> graph64: **21289** | max128: 20923 |
| SLO goodput, 48 requests/s, tok/s | 5971 | 5971 |
| SLO goodput, 96 requests/s, tok/s | 11782 | 11782 |
| SLO goodput, 160 requests/s, tok/s | 18771 | 18650 |
| SLO goodput, 192 requests/s, tok/s | 21843 | 23878 |

Installed `srt/arg_groups/memory_hook.py` selects graph max48 for <35-GiB GPUs,
TP<4; B64 falls back to eager. Graph coverage alone gives **3.18x** at B64,
28672/28672 gate tokens exact. Kineto active/idle ms: 1.772/10.768 ->
1.719/.225; kernel-launch API ~226 -> 1, plus one graph launch. These are
profile diagnostics, not normal latency. Native B64 server CPU/cohort: 1.45 -> .63 s.
Matched ShareGPT IDs: full native-batch HTTP 6935 -> 22761; individual OpenAI
6802 -> 21900 tok/s. Native `output_throughput` excludes TTFT; use `overall_throughput/2`.
**13912 is exceeded, 27267 is not. Stock can use the same setting; no relative
kernel or OS gain is claimed. Native HTTP needs its own matched alternative.**

SLO cells use max128/default graph buckets on both engines: seeded Poisson,
8192 unique ShareGPT prompts, pretokenized OpenAI SSE, no client cap; 5-s warmup +
20-s half-open cohort, drained responses. Complete requests must meet TTFT<=1s
and every ITL<=50ms; zero errors/unknown ITLs. At 192, repeat ranges overlap:
stock 19443-23667, tuned 22573-24122; no significant or sustained-capacity gain claimed.
Auto48 at 96: 7744 tok/s; at 192 only two runs completed before a control-plane
disconnect, so no three-repeat median is admitted.

High preset: `triton-b16-exhaustive-kv8`, row-warp/warp-b4-o/qk-stock-fma/qkv-warp,
prefill-gate off, graph max128/default buckets; other settings as README.
Stock and tuned max128 each match the same-shape stock oracle 43008/43008.
Rejected: B16 KV2/prefill-gate carried to B32 fails; B32 padded64 matches only
11648/14336. The initial single-B64 no-overlap numerical rejection used incompatible prefix-cache
states and is withdrawn: the matched cold control passes28672/28672, but
**17130 vs 21228tok/s** is slower. The [final B64 round](B64_ACCOUNTING.md)
finds no accepted high-batch kernel gain.
Existing B4 **2808** / B16 **9211** remain. No inference kernel was added.

Information only: STANDALONE BF16 target / FP8 draft, window5: **3287 tok/s**
B16 HTTP, 6864/7168 exact (429/448 per sequence). The operator's stock
BF16-vs-FP32 figure is 327/448, a different precision comparison. STANDALONE
is unqualified and available to stock SGLang too; no relative gain is claimed.
