# Open-loop text tails

Qwen3-0.6B BF16, the same tuned captured SGLang kernels and Rust service.
The same SGLang native async client sends text over HTTP/SSE TCP, including
server tokenization/detokenization; warm engine, cold restore excluded.
Admission uses adaptive B1/2/4/8/16/32/64 buckets. The frozen ShareGPT subset
contains 10 independently qualified 128-token texts and two each at 64, 512
and 1024 tokens. Mixed traffic is 64% 128/128 and 12% each 64/1, 512/1, 1024/1.

Each side ran three independent Poisson traces per shape/rate, approximately
4000 requests per trace. Cells below are **M / L**, medians of the three
per-run quantiles, in ms; goodput includes each run's min–max range.
The SLO is scheduled-arrival TTFT <= 100 ms and **every** observed token gap
<= 10 ms. Incorrect/incomplete requests contribute zero goodput over the fixed
arrival window; responses drain afterwards. Missing first tokens count as
infinite TTFT. TBT uses individual received SSE-token gaps, without averaging
coalesced events. P99.9 has only a few tail observations per run.

**Numerically unqualified:** M/L have 100/105 exact token/text mismatches across
72302 offered requests each. These failures remain errors; the corpus was not
further filtered using measured Rust responses. Both services retire all admitted
Requests. Results diagnose this boundary and do not establish an OS advantage.

| Shape | Offered req/s | TTFT P50 / P99 / P99.9, M ; L | TBT P50 / P99 / P99.9, M ; L | Exact-SLO goodput req/s, M ; L [range] | All failed streams, M / L |
|---|---:|---|---|---|---:|
| 128/128 | 32 | 4.20 / 6.50 / 9.22 ; 5.86 / 8.24 / 11.60 | 1.61 / 3.67 / 4.24 ; 1.65 / 3.68 / 4.26 | 31.28 [30.68–32.05] ; 31.35 [30.71–32.11] | 33 / 29 |
| 128/128 | 96 | 4.48 / 9.07 / 160.09 ; 6.62 / 10.64 / 176.92 | 1.94 / 4.68 / 5.69 ; 2.08 / 4.89 / 6.08 | 96.14 [95.02–98.16] ; 96.07 [95.54–97.99] | 33 / 39 |
| 128/128 | 192 | 5.76 / ∞ / ∞ ; 8.55 / ∞ / ∞ | 2.59 / 6.01 / 7.14 ; 2.82 / 6.34 / 7.98 | 146.45 [144.29–147.31] ; 141.55 [136.99–142.80] | 2712 / 3160 |
| mixed | 32 | 4.52 / 14.58 / 20.54 ; 6.13 / 16.10 / 21.75 | 1.63 / 5.88 / 9.57 ; 1.66 / 5.89 / 9.56 | 31.28 [30.44–31.30] ; 31.26 [30.36–31.29] | 18 / 12 |
| mixed | 96 | 5.14 / 21.22 / 146.39 ; 7.05 / 23.28 / 181.46 | 1.75 / 9.59 / 13.48 ; 1.84 / 9.77 / 13.84 | 68.86 [62.81–69.02] ; 63.43 [59.40–64.03] | 14 / 24 |
| mixed | 192 | 10.08 / ∞ / ∞ ; 12.89 / ∞ / ∞ | 2.74 / 15.38 / 23.41 ; 3.04 / 15.54 / 22.67 | 59.57 [59.09–61.06] ; 57.31 [57.02–58.18] | 1705 / 2027 |

Scheduled TTFT includes client dispatch. At 96 req/s, the median per-run client
dispatch P99.9 is 147.21 / 154.15 ms for 128/128 and 110.05 / 112.39 ms for mixed
traffic. Thus the scheduled P99.9 outliers cannot be attributed to the guest OS.
The Linux control here uses the existing pinned-copy input/output mode; its
previous closed-loop per-shape BAR tuning is not an open-loop tuning result.

After five seconds idle, the first 128/128 B1 request has TTFT median [range]
**4.44 [3.93–4.80] / 3.32 [3.22–4.87] ms**, M / L, with all three complete
128-token streams exact on each side. This is three idle samples per engine,
not a defensible estimate of an idle P99.9 tail. GPU/CPU power and link states
are uncontrolled parts of this idle-to-busy boundary; no device query is issued
during the idle interval. No OS advantage is established; proceed to cold start.

Mismatch diagnosis: all 100 ModelOS failures and 104 of 105 Linux failures
start at the same small set of generation positions in four 128/128 texts;
the remaining Linux failure is a 1024/1 first token. This is a shared symptom,
not yet proof of BF16 variation or an adapter bug. None of these texts is
excluded on that observation. The independent original-worker oracle now
also covers 32 req/s and mixed lengths in three repeated traces, before either
Rust service is measured. Only original-worker variability may exclude a
corpus entry. Idle-to-busy sampling is expanded to twenty five-second idles
per engine; the current table remains unqualified until the rerun finishes.
