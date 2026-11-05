# Open-loop text tails

**Historical diagnostics.** These measurements predate the frozen plan-v2 setup and quiet-host protocol. They guide work and must all be rerun through `serve/eval/guest.py`; they are not final evaluation tables.

Qwen3-0.6B BF16, the same captured tuned SGLang kernels and Rust objects.
SGLang's native async client sends text over HTTP/SSE TCP, including server
tokenization/detokenization; warm engine, cold restore excluded. Adaptive
buckets are B1/2/4/8/16/32/64. Three independent Poisson traces per shape/rate,
approximately 4000 requests per trace. TTFT starts at scheduled arrival;
TBT is each observed SSE-token gap. The SLO is TTFT <= 100 ms and every TBT
<= 10 ms. Incorrect, incomplete or missing-first-token requests have zero
goodput; missing first tokens give infinite TTFT. Responses drain after the
fixed arrival window. Cells are M / L medians of three per-run quantiles.

The expanded independent original-worker oracle confirms the four old failing
decode texts vary at the same token positions and choices, before either Rust
measurement. It rejects 123 of 128 decode candidates, retaining five ShareGPT
128/128 texts plus two each at 64/1, 512/1 and 1024/1. Mixed traffic is 64%
128/128 and 12% each of the prefill shapes. No Rust response selects this corpus.

Across 72,302 offered requests per side, ModelOS has zero exact mismatches;
Linux has 628, all at 192 req/s. Both 32/96 rows have zero mismatches and no
failed streams. **The saturation comparison remains unqualified.** The new
Linux preparation used checkout HTTP code with a resident worker pool, while
the frozen native image uses the earlier HTTP component; that admission
boundary also differs. A fresh saturation pair freezes Linux's HTTP sources
to the retained native image's component and reuses the independently qualified
corpus, without running the long oracle on the measurement's retained graphs.
Whether that preparation explains the token failures is not yet established.

| Shape | Offered req/s | TTFT P50 / P99 / P99.9, M ; L (ms) | TBT P50 / P99 / P99.9, M ; L (ms) | Exact-SLO goodput req/s, M ; L [range] |
|---|---:|---|---|---|
| 128/128 | 32 | 4.24 / 6.68 / 9.53 ; 5.86 / 8.24 / 10.02 | 1.61 / 3.67 / 4.24 ; 1.65 / 3.69 / 4.25 | 31.45 [30.77–32.21] ; 31.58 [30.77–32.21] |
| 128/128 | 96 | 4.51 / 8.95 / 167.36 ; 6.61 / 12.26 / 261.54 | 1.94 / 4.69 / 5.71 ; 2.08 / 4.91 / 6.13 | 96.38 [95.90–98.40] ; 96.24 [94.70–97.34] |
| 128/128 | 192 | 5.84 / ∞ / ∞ ; unqualified | 2.59 / 6.07 / 6.94 ; unqualified | 147.84 [144.67–150.14] ; unqualified (481 mismatches) |
| mixed | 32 | 4.54 / 14.67 / 20.10 ; 6.14 / 16.38 / 21.94 | 1.63 / 5.87 / 9.55 ; 1.67 / 5.90 / 9.55 | 31.08 [30.57–31.48] ; 31.15 [30.70–31.23] |
| mixed | 96 | 5.18 / 21.13 / 142.82 ; 7.02 / 21.31 / 28.83 | 1.75 / 9.66 / 13.67 ; 1.84 / 9.79 / 13.78 | 65.90 [63.74–69.82] ; 62.40 [58.73–64.44] |
| mixed | 192 | 9.93 / ∞ / ∞ ; unqualified | 2.75 / 15.14 / 23.88 ; unqualified | 60.14 [58.51–60.24] ; unqualified (147 mismatches) |

Idle-to-busy now has twenty five-second idles per side. All twenty complete
128/128 B1 streams match exactly (2560/2560 tokens per engine). TTFT median
[min–max] is **21.30 [3.76–23.25] / 3.53 [3.02–5.07] ms**, M / L: ModelOS loses
this measurement. Three samples are interleaved with load repetitions and
seventeen follow the load matrix. GPU/CPU power and link states are uncontrolled;
no device query occurs during the idle interval. This is a median and spread,
not an idle P99.9 estimate. Neither this table nor differing HTTP admission
implementations establishes an OS advantage.

The frozen-component saturation retry reduces Linux mismatches to eight,
all in 128/128 at 192 req/s; mixed saturation is token-exact. ModelOS again
has zero mismatches. Inspection finds a text-owner lifetime error: terminal
serialization frees a slot, then HTTP cleanup frees that same numeric ID
a second time after a new owner may have reused it. The actual production
text library reproduces that interleaving with one slot. Slot release now
belongs only to HTTP cleanup. The same fix passes on both systems; no response-based corpus exclusion is added.

The next paired run also uses existing service/GPU/gateway counters for isolated
128/1 requests after five-second idle intervals. Ten samples each with and
without a preceding CPU-only HTTP GET distinguish the host wake path from the
backend; an immediately warm request supplies a paired comparison. These
instrumented first-token probes have a separate 1/1 gate, not a 128-token gate.

The repaired legacy run completes all three traces at each rate/shape with zero
exact mismatches on either engine. The first part ran before the 01:45 UTC host
udev-loop removal and the rest after it, so the whole run remains diagnostic.
Scope: Qwen3-0.6B BF16, adaptive B1–B64; 128/128 and the stated mixed workload;
32/96/192 req/s; text HTTP/SSE TCP including server text processing; cold restore
excluded. Counts include the warm gate, twenty full idle streams and forty
single-token accounting probes on each engine:

| Legacy diagnostic engine | Qualified output tokens | Exact stream mismatches |
|---|---:|---:|
| ModelOS, repaired text ownership | 7,106,066 | 0 |
| Same-kernel Rust/Linux, same repair | 7,022,980 | 0 |

For isolated 128/1 idle-accounting probes, median native TTFT is 41.04 ms and
backend GPU+gaps 37.54 ms, against Linux 4.51 and 1.88 ms. Ten probes per mode
pass exact first-token checks. A preceding CPU-only HTTP GET leaves native
TTFT 40.38 ms and backend 37.55 ms; it does not explain the gap as host HTTP
wake-up alone. An immediate second 128/1 request also remains slow. These are
instrumented diagnostics with different work from the uninstrumented 128/128
idle row, not an additive partition of that 21 ms result. GPU clock/link/RM
behavior needs the new setup before further attribution.
