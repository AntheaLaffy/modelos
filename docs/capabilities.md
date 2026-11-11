# ModelOS capability table: best ever against current

Compiled 2026-11-09 UTC, read-only, from `results/index.jsonl` (1115 lines) and the repo docs as fetched from `main` around 10:30 to 10:45 UTC, historical file versions via the contents API, and Workspace job receipts under `/workspaces/modelos/jobs/`. **This table only reports. It gates nothing, blocks nothing and changes no plan or lane.** Every number is a diagnostic and predates the final quiet-host pass (`docs/osdi/plan.md` section 6: "Every row stays diagnostic until the final pass on a quiet host").

How to read it. Source `results/index.jsonl:N` means line N of that file (append-only). Ratio is current divided by best in the row's unit, so for rates lower is worse and for latencies higher is worse. Status values are the five requested, plus `setup differs` where the two numbers cannot be compared; such rows are reported as differing and never counted as regressions. Unverified items carry a "could not verify" remark. Line numbers in docs refer to the fetched head versions.

Abbreviations: "captured" is the replayed SGLang-program path; "native" is the Step path that launches kernels from the OS; "owner" is the single-owner HTTP/TCP loop inside the guest. Frozen setup is plan section 1 (8 P-core vCPUs small guest, 20 vCPUs offload guest, tap/vhost, local NVMe timing disk).

---

## Regressed and lost, ranked by project priority

Ranking follows `docs/osdi/plan.md` line 120 (quote 163: many-model scene with Flash first, then short and complete requests with long prompts, then offload, then training) and its statement "the worst today are Flash completion time and 2048/128".

| # | Capability | Configuration | Best ever (date, job or commit, source) | Current (date, job, source) | Ratio | Status | Boundary and caveat |
|---|---|---|---|---|---|---|---|
| 1 | Flash output throughput | Qwen3.8-Flash-Next IQ3_S/IQ4_NL, 128/128 C1, T8 prefill + T1 decode, 18 CPU workers, 32 GiB, 20 pinned vCPUs | 33.715 tok/s, 11-05, `ce555e758`, `docs/osdi/strata.md:364` | 57.7 tok/s, 11-11, `results/index.jsonl` (flash-128-128-cold-prompt-path, build of `d1ce0653`); 49.4 tok/s on 11-10 | 1.71 | best ever | Pure native owner, Qwen unloaded first, whole Expert bank resident, Strata draft head with min_p windows, kernel parameter blocks and driver controls in VRAM (8c84af0b), timed disk on the local NVMe. One cold request after activation, shared host. Warm on the fair x86 prompt: 78.6-83.0 tok/s; Strata on the same prompt 165-178 tok/s |
| 2 | Flash first token | 128/128 C1, same | 0.846 s, 11-05, `ce555e758`, `docs/osdi/strata.md:364` | 0.556-0.590 s, 11-11 (the prompt's Expert copies on the copy-engine channel, `core-flash-mtp-g154`, x86 scene 5 requests, results line `flash-4-clients-copy-channel-x86` boundary); 0.693 s before it, same row as the 57.7 tok/s result (prompt read by the batched prompt path: 0.58 s prompt, 0.09 s session reset, 0.017 s final window); 1.092 s on 11-10 | 0.82x | best ever | Pure native owner, Qwen unloaded first, whole Expert bank resident, Strata draft head with min_p windows, kernel parameter blocks and driver controls in VRAM (8c84af0b), timed disk on the local NVMe. One cold request after activation, shared host. This first request also pays 172 ms of placement moves and 342 ms of CPU Expert work; warm first token 624-781 ms. The prompt still runs in 8-row windows; Strata uses a long prefill |
| 3 | Flash time per decode step | 128/128 C1 | 23.2 ms (derived: (3.797 - 0.846) s / 127), 11-05, `docs/osdi/strata.md:364` | 5.94-6.95 ms TPOT (fair x86 scene, 128 output tokens, warm requests 2-5), 11-11, `results/index.jsonl` (flash-decode-row-workers-up-x86-5, build of `2700232b` plus the commit named there); 16.64 ms on 11-09 | 0.26x | best ever | Strata draft head (MTP) with 6-row verify windows, 2.67 tokens per window; pure native owner, Qwen unloaded first, whole Expert bank resident, N-gram rows read in flight together, timed disk on the local NVMe. One request, shared host, HTTP and tokenizer inside ModelOS, one sample. A 6-row window takes about 41 ms and yields 2.67 tokens. 11-11: 2.0 tokens per window at 66 windows per 128 tokens (10.4 ms per window); the 18 CPU row workers now stay up between windows (CPU Expert time per request 186 -> 56 ms, step time -15%); Strata's own warm decode on this machine is about 3.3-3.8 ms per token |
| 4 | Flash Expert bytes read per request | 128/128 C1 | Zero Expert reads, 2,404,864 guest disk bytes all PLE, 11-05, `docs/osdi/strata.md:450` | Move bytes during the request 0; Experts resident: 26.40 GB VRAM and 24.04 GB RAM, about 99.4% of the bank, 11-09 22:11, `results/index.jsonl:1156` | met | restored | A dedicated Expert disk byte counter is absent from this profile; residency comes from activation bytes |
| 5 | Long prompts over TCP | Qwen3-0.6B, 4096/1 B1 (prompt tok/s); also 2048/128, up to P=4096 | 101113 tok/s prompt, prefill 38.944 ms, 452/452 tokens, 11-03, `4e27c6eb1`, `docs/gpu-serve/status.md@4e27c6eb1:16,26-28` | 2048/128 over HTTP/SSE: TTFT 452.2 ms, TPOT 2.61 ms; 16 tied 2048/128 requests and an 8064+128 = 8192 context request complete, 21/21, 11-09, `results/index.jsonl:1135` (functional pass, no reference comparison). 4096/1 not re-measured | n/a | setup differs | Corrected 2026-11-11 after the tenth detour audit; the row had said unavailable |
| 6 | Cold start, frozen setup | Qwen 128/1, QEMU start to first exact token | 12.685 s [11.382-14.613], 11-06, `a885b908`, `results/index.jsonl:41` | 6.826 s [6.705-6.994], 11-10 06:20, `56db2cac`, `results/index.jsonl` case `cold-start-native-path-qwen3-0.6b` | 0.54 | best ever | Five fresh OVMF/NVMe guests, native GPU path only, local NVMe timing disk, memfd guest RAM populated on host workers, tokenizer parsed once; shared host. The canonical Image with both GPU paths measured 10.224 s. Baselines on the same disk: CRIU 26.746 s, SGLang fresh process 65.610 s |
| 7 | Cold start, excluding QEMU init | Qwen 128/1, guest resume to first token | 5.755 s [5.742-5.931], 11-06, `a885b908`, `results/index.jsonl:42` | 3.379 s, 11-10 06:20, same row | 0.59 | best ever | Five fresh OVMF/NVMe guests, native GPU path only, local NVMe timing disk, memfd guest RAM populated on host workers, tokenizer parsed once; shared host. QEMU initialization about 3.5 s on the host clock; the guest part runs firmware 0.64 s, GPU replay about 1.1 s (0.8 s GSP replies), model Image read, load and tokenizer |
| 8 | Linux to ModelOS kexec/KHO handoff | Real GPU KV across kexec, 120 exact continuation tokens, 15 guests | 6.030/6.138 s pause medians, 11-01, `4a5e8e714`, `docs/gpu-serve/kexec.md:6-7` | Retired, no replacement (`experiments/gpu-kexec/RETIRED.md`) | n/a | lost | Plan v2 explicitly drops kernel replacement (`docs/osdi/plan.md:64`) |
| 9 | SmolLM2-135M serving | Captured-prefix first decode, resident | 0.685 ms, 11-05, `experiments/pre-one-system/serve/multi/README.md:139` | Dropped as a model (plan line 20, quote 150), old pair images archived | n/a | lost | Deliberate removal by plan; listed for completeness |

> Boundary of the Flash rows (added 2026-11-11 after the tenth detour audit): every Flash scene so far repeats one x86 prompt (`corpus_unique_prompts` 1), and both ModelOS and Strata learn it across requests (Strata's hit rate climbs 74.7% to 98.5%). The warm values are values on that prompt. Distinct-prompt reruns report the first request and the steady state apart.

---

## Qwen3-0.6B closed-loop serving

Complete text HTTP/SSE over TCP, server tokenizer and detokenizer, warm engine, exact IDs unless noted. Shared host. Latency in ms; n is samples per point.

| Capability | Shape | Path | Best ever (date, commit, source) | Boundary | Current (date, source) | Ratio | Status |
|---|---|---|---|---|---|---|---|
| Complete latency | 128/128 B1 | captured | 169.488 ms, 11-06, `conformance.md:96` (n=50) | Frozen setup, merge pair | 169.672 ms, 11-08, `index:1033` (n=5) | 1.001 | same |
| Complete latency | 128/128 B4 | captured | 180.764 ms (2832 tok/s), 11-06, `index:592` | Frozen setup, n=5 | not re-measured since 11-06 | n/a | not re-measured |
| Complete latency | 128/128 B16 | captured | 206.85 ms (9901.42 tok/s), 11-05, `docs/gpu-serve/status.md:22` (n=3) | Owner image, 8P/32 GiB tap/vhost | not re-measured since 11-06 (207.358 ms, `index:593`) | 1.002 at 11-06 | not re-measured |
| Complete latency | 128/128 B32 | captured | 264.467 ms, 11-06, `index:594` | Frozen setup, n=5 | not re-measured since 11-06 | n/a | not re-measured |
| Complete latency | 128/128 B24 / B48 | captured | 12827 / 19671 tok/s, 11-05, `status.md:162-163` (n=3) | Separate B24/B48 asset, 18432/18432 tokens | not re-measured since 11-05 | n/a | not re-measured |
| Complete latency | 128/128 B64 | captured | 351.167 ms (23327 tok/s), 11-06, `docs/proposals/one-system-merge.md:421` (n=10) | Frozen setup | 352.269 ms, 11-08, `index:1034` (n=5) | 1.003 | same |
| Complete latency | 128/128 B1 | native | 179.353 ms, 11-08, `index:665` | n=5 | 179.632 ms, 11-08 23:43, `index:1035` | 1.002 | same |
| Complete latency | 128/128 B4 | native | 196.340 ms, 11-08, `index:759` | n=5 | same row | 1.000 | same |
| Complete latency | 128/128 B16 | native | 225.845 ms, 11-08, `index:667` | n=5 | 226.044 ms, 11-08, `index:760` | 1.001 | same |
| Complete latency | 128/128 B32 | native | 285.532 ms, 11-08, `index:761` | n=5 | same row | 1.000 | same |
| Complete latency | 128/128 B64 | native | 377.165 ms, 11-08, `index:669` | n=5 | 377.994 ms, 11-08 23:43, `index:1036` | 1.002 | same |
| Complete latency | 128/128 B128 | native | 653.128 ms (25087 tok/s), 11-09, `index:1108` | n=5, first sample 1220.5 ms promotion; reference is batch64, token mismatch 43.7% report-only | same row | 1.000 | same (first measurement) |

Native path history for context: 8489 ms B1 on 11-07 (legacy native, `index:72`) to 179.6 ms today.

## Short requests

| Capability | Shape | Path | Best ever | Boundary | Current | Ratio | Status |
|---|---|---|---|---|---|---|---|
| First-output latency | 64/1 B1 | captured | 2.280 ms, 11-06, `index:28` (n=5) | Upstream client matrix | not re-measured since 11-06 | n/a | not re-measured |
| First-output latency | 64/1 B1 | captured | 1.815 ms, 11-06, `conformance.md:96` (n=50) | Merge-pair harness; a different measurement session from the matrix above | see row above | 1.26 vs matrix | setup differs |
| First-output latency | 512/1 B1 | captured | 4.681 ms, 11-06, `conformance.md:96` (n=50) | Same merge-pair harness | 5.032 ms, 11-06, `index:29` (matrix, n=5) | 1.075 | setup differs |
| First-output latency | 1024/1 B1 | captured | 9.105 ms, 11-06, `index:30` (n=5) | Matrix | not re-measured since 11-06 | n/a | not re-measured |
| First-output latency | 64/1 B1 | native | 2.287 ms, 11-08, `index:763` | n=5 | same | 1.000 | same |
| First-output latency | 512/1 B1 | native | 5.187 ms, 11-08, `index:764` | n=5 | same | 1.000 | same |
| First-output latency | 1024/1 B1 | native | 9.698 ms, 11-08, `index:672` | n=5 | 9.754 ms, 11-08, `index:765` | 1.006 | same |

Older comparable: 11-04 ring-0 text 64/1 2.278 ms (438.93 tok/s), 1024/1 9.54 ms (107353 tok/s), 4 vCPU, `status.md:521,523` (setup differs from frozen setup).

## Long prompts and chunked prefill (Qwen)

| Capability | Shape | Best ever | Boundary | Current | Ratio | Status |
|---|---|---|---|---|---|---|
| Prefill over TCP | 4096/1 B1 | 101113 tok/s, 38.944 ms; see top table row 5 | ID boundary, 4 vCPU, `status@4e27c6eb1:16,28` | 4096/1 not re-measured; 2048/128 TTFT 452.2 ms, 11-09, `index:1135` | n/a | setup differs |
| Prefill over TCP | 1024/1 B1 | 8.007 ms prefill, 11-03, `status@4e27c6eb1:28` | ID boundary | 9.105 ms complete (text boundary, 11-06) | n/a | setup differs |
| Chunked prefill | 512/128 B1, 128-token chunks | 626.26 tok/s owner, 11-05, `status.md:128` (n=3) | Text HTTP/SSE, in-guest tokenizer, opt-in single-entry cache image | not re-measured since 11-05 | n/a | not re-measured |
| Prefix cache | 128-token hit, 4 hits/12 skipped (11-03) and 128-token prefix hit exact (11-05) | Passed, 1280/1280 tokens, 11-05, `status.md:125-142`; earlier 4 hits/12 skipped tokens, 11-03, `status@4e27c6eb1:26-27` | Bounded single-entry opt-in cache, separate asset, B1 chunk image | Code present at `serve/gpu-l1/generic/engine.h:615`; `docs/STATUS.md:26` marks partial; shared-prefix row unrun for ModelOS | n/a | not re-measured |

## Open-loop SLO, host CPU, idle

| Capability | Configuration | Best ever | Boundary | Current | Ratio | Status |
|---|---|---|---|---|---|---|
| Highest SLO rate, captured | 128/128, MLPerf interactive and server | 128 rps, 11-08, `index:999` | 3 seeds, 20 s traces, tested grid | same row | 1.0 | same (first measurement at this boundary) |
| Highest SLO rate, captured | mixed | 160 rps, 11-08, `index:1000` | as above | same row | 1.0 | same |
| Highest SLO rate, native | 128/128 | 96 rps, 11-08, `index:1001` | as above | same row | 1.0 | same |
| Highest SLO rate, native | mixed | 64 rps, 11-08, `index:1002` | as above | same row | 1.0 | same |
| TTFT P50 | captured 128/128, 32 rps | 3.063 ms, 11-06, `index:45` | Poisson, 3 traces | 3.138 ms, 11-08, `index:971` | 1.02 | same |
| TPOT P99 | captured 128/128, 32 rps | 1.811 ms, 11-06, `index:48` | as above | 1.812 ms, 11-08, `index:971` | 1.00 | same |
| TTFT P99 native mixed | 32 rps | 73.2 ms, 11-09, `index:1113` | 5 traces, 10 s | same; 74.5 ms on 11-08, `index:992` | 1.0 | same |
| Host CPU s per 1000 tokens | captured 128/128 @ 32 rps | 0.2553, 11-08, `index:971` | accounting-v2, excludes generator | same | 1.0 | same |
| Host CPU s per 1000 tokens | native 128/128 @ 32 rps | 0.257, 11-08, `index:985` | as above | same | 1.0 | same |
| Idle first token | 128/128 B1 after 5 s idle | 5.28 ms (5 samples, 4.12-22.30), 11-05, `status.md:101` | Owner B1 chunk image, 8P/32 GiB; bimodal | 20.109 ms (100 samples, 3.15-22.68), 11-06, `index:63`; 11-07 at 1/10/60 s idle: 3.84/39.83/38.85 ms HLT, `index:144` | 3.8 (11-06) | setup differs (5 vs 100 samples; 5 s row last taken 11-06) |
| Idle CPU | owner idle, 60 s | 0.0 s vCPU with HLT, 119.9 s spin, 11-07, `index:144` | Spin/HLT pair on the same Image | same | 1.0 | same |

## GPU and decode step time

Device interval per decode Step, profiled separately from timed requests.

| Capability | Configuration | Best ever | Current | Ratio | Status |
|---|---|---|---|---|---|
| GPU ms per decode Step | captured B1 | 1.317, 11-08, `index:538` | same | 1.0 | same |
| GPU ms per decode Step | captured B64 | 2.336, 11-07, `perfaudit-20261107-frame-sections-components-captured-B64` | 2.337, 11-08, `index:542` | 1.0 | same |
| GPU ms per decode Step | native B1 | 1.431, 11-08, `index:543` | same | 1.0 | same |
| GPU ms per decode Step | native B64 | 2.577, 11-08, `index:547` | same | 1.0 | same |
| GPU + gaps, pre-merge | B1, B64 | 1.3119, 2.6239 ms, 11-04, `status.md:329` | n/a | n/a | setup differs (span includes prefill share; older clock) |

## Flash on ModelOS (Qwen3.8-Flash-Next IQ3_S/IQ4_NL)

| Capability | Configuration | Best ever | Boundary | Current | Ratio | Status |
|---|---|---|---|---|---|---|
| Output throughput | 128/128 C1 | 33.715 tok/s; see top | as top table | 57.7 tok/s, top row 1 | 1.71 | best ever |
| Output throughput | 128/128 C4 | 33.562 tok/s, 11-05, `strata.md:471` | Same chunk8 diagnostic, serialized requests, single run | 122.8 tok/s, 11-11 19:31, `flash-4-clients-multi-prompt-x86`; 115.7 tok/s with the prompts gathered into one batch, `flash-4-clients-gathered-prompts-x86` (before it 104.6 tok/s, `index:1292`): four requests admitted together; the first prompt alone, the other three read together; decoded in the 4-row slot window (no draft rounds); x86 chat prompt 140/128, so a different shape from the 11-05 row. Strata on the same prompt and 4 clients: 192-219 tok/s (`fair-strata-x86-4-clients`) | 3.66 | best ever; behind Strata |
| Input rate | 2048/16 C4 | 109.916 tok/s, 11-05, `strata.md:472` (output 0.859) | Same | not re-measured since 11-05 | n/a | not re-measured |
| First token | 128/128 C4, P50 | 6.685 s, 11-05, `strata.md:471` | Same | 1.183 s P50 (all four first tokens 1.18 s), 11-11, `flash-4-clients-copy-channel-x86` (0.71 / 1.40 / 1.40 / 1.40 s before the gather window and the copy channel); Strata: 0.19 / 0.59 / 0.78 / 0.98 s | 0.48x | best ever; behind Strata |
| Time per decode step | 128/128 C1 | 23.2 ms; see top | | 16.64 ms, top row 3 | 0.72x | best ever |
| Expert reads per request | 128/128 C1 | zero Expert reads; see top | | 0 Move bytes during the request, top row 4 | met | restored |
| Disk per request | 2048/16 C4 | 18.893 MB (PLE only), 11-05, `strata.md:472,474` | Guest virtio reads | not re-measured since 11-05 | n/a | not re-measured |
| Flash text quality | 128/128 | Coherent 128-token text, 11-09 00:25, `index:1041` | Reference is earlier ModelOS path, no independent oracle | Coherent text, 11-09 10:07, `index:1111` | n/a | same |
| Flash activation to ready | Qwen serving alongside | 35.479 s, 11-08, `index:943` (RAM Expert LRU, 480 objects) | One sample, shared host | 63.066 s, 11-09, `index:1106` | 1.78 | setup differs (11-09 loads much larger Expert residency, 17.49 GB RAM + 18.56 GB VRAM, against the 11-08 480-object RAM LRU) |
| Flash activation to first token | Qwen alongside | 45.456 s, 2-token request, 11-08, `index:943` | Short request shape | 118.428 s, 128/1, 11-09, `index:1106` | 2.6 | setup differs (shape) |
| Flash warm-reset first token | 2 tokens / 128-1 | 6.968 s, 11-09 00:25, `index:1041` | Different request shape from the current row | 49.161 s, 11-09 08:50, `index:1097` | 7.1 | setup differs (could not verify equal shape) |
| Park to retained | Flash cold park | 0.337 s, 11-08, `index:1006` (5 samples, 0.337-0.679) | Shared host | not re-measured since 11-08 | n/a | not re-measured |
| Restore to ready / first token | Flash same Instance | 36.99 s / 152.5 s, 11-08, `index:1006` | Old 480-slot algorithm | not re-measured since 11-08 | n/a | not re-measured |

Early-Flash ladder for context: 2.445 tok/s (serial T1), 15.5, 15.98, 23.7, then 33.715; `strata.md:298,360-364`.

## Other models

| Capability | Configuration | Best ever | Current | Ratio | Status |
|---|---|---|---|---|---|
| SmolLM2-135M | Resident first decode, parked Images | 0.685 ms, 40-copy capacity, 11-05, `experiments/pre-one-system/serve/multi/README.md:13,139` | Dropped | n/a | lost (top table row 9) |
| Qwen3-8B on ModelOS | 128/128 and 2048/128, native path, full HTTP/SSE | first run 11-10 | BF16, one guest, context 8192 | 128/128 TTFT 19.55 ms, TPOT 13.75 ms; 2048/128 TTFT 265.8 ms, TPOT 13.22 ms (11-10, `index:1241`); 16 requests TPOT median 13.15 ms (`index:1242`) | n/a | runs (corrected 2026-11-11; the row had said never ran) |
| Qwen3.8-27B, Qwen3.6-35B-A3B | Plan-listed only | Could not verify any run on ModelOS | n/a | n/a | could not verify |

## Cold start and boot

| Capability | Configuration | Best ever | Boundary | Current | Ratio | Status |
|---|---|---|---|---|---|---|
| Cold start, QEMU to first exact token | 128/1, frozen setup | 12.685 s; see top | | 6.826 s, top row 6 | 0.54 | best ever |
| Cold start, resume to first token | 128/1 | 5.755 s; see top | | 3.379 s, top row 7 | 0.59 | best ever |
| Cold start, older path | 128/1, RM path | 9.875 s median of 3, 11-04, `a99cd674d`, `docs/gpu-serve/COLD.md:78` | 4 vCPU, RM, QEMU loader image, native image restore | 26.174 s (11-09) | 2.65x | setup differs (RM path, 4 vCPU, direct kernel; see the frozen-setup rows above) |
| RM or GSP startup | Bring-up time | 2.486 s RM interval, 11-04, `COLD.md:78` | RM kernel path | gpu_boot_restore 5 s per guest (RM-free), 11-09 cold job | n/a | setup differs (RM-free GSP replay) |
| CPU-fixture boot | QEMU to ready | 2.2 s, `index:128` and neighbours | CPU protocol fixture, no GPU | 2.5-3.1 s, 11-08 `index:854` | about 1.3 | same (suite guest noise; 11-08 values cluster 2.5-3.1 s) |

## Activation, parking, restore, capacity

| Capability | Configuration | Best ever | Boundary | Current | Ratio | Status |
|---|---|---|---|---|---|---|
| Qwen disk activation | Running system, Smol serving | 502.512 ms, one sample, 11-05, `experiments/pre-one-system/serve/multi/README.md:118` | Captured-prefix BAR path, internal only (no HTTP, no prefill); RM live | 282.6 ms to ready (five samples, 280.9-284.8 ms), first token 493-501 ms over HTTP, Flash resident beside it, 11-10, native-only owner build of `3200687c`, timed disk on the local NVMe, `results/index.jsonl` (`443cd9ff`); Qwen alone 284.0 ms | 0.56 | best ever (setup differs: Step engine, HTTP first token, Flash resident) |
| Qwen RAM rematerialization | Retained allocation | 205.215 ms, 11-05, same file line 138 | First token after captured restore, no HTTP | not re-measured | n/a | not re-measured |
| Parked Images count | 32 GiB guest | 40 copies, 40/40 exact, 30.76 GB payload, 11-05, same file line 13,250-258 | Two GPU slots, captured-prefix decode, no HTTP | 2 models (Qwen, Flash) park and restore on one system, 11-08, `index:1006`; count unmeasured | n/a | not re-measured |
| Parked cost | 40 copies | 32 B record; +0.024 cores, 11-05, same file 14,257 | Native captured-prefix | Parked process path, unmeasured on Step engine | n/a | not re-measured |
| RAM returned on cold park | Flash | 10.58 GB RAM + 1.28 GB VRAM, 11-08, `index:966` | Actual ObjectMemory accounting | same | 1.0 | same |

## Memory and limits

| Capability | Configuration | Best ever | Boundary | Current | Ratio | Status |
|---|---|---|---|---|---|---|
| VRAM owned, shared serving | Both paths | 21.00 GB (4.89x), 11-08, `index:1032` | Captured reservation plus native owner | same | 1.0 | better than 4.0 GiB prior (`index:1032`) |
| VRAM owned, pure native | 33.76 GB producer allocation, 11-08, `index:1008` | Producer only, no serving | Pure-native scene still pending, `index:1112` | n/a | better (allocated); serving not re-measured |
| Max batch | Native | 128 (B128), 11-09, `index:1108` | Token mismatch report-only | same | 1.0 | better than B64 |
| Max prompt | Qwen | 4096 over TCP, 11-03 | see top table | 8064+128 = 8192 context complete, 11-09, `index:1135` | n/a | runs |
| Flash Expert memory | Bank placement | 17.49 GB RAM + 18.56 GB VRAM, 11-09, `index:1097` | Bank partly resident in the current design | same | 1.0 | same |

## Feature-level abilities

Last evidence named; "working" means the shared GPU/CPU suites passed on that date unless stated otherwise.

| Feature | Evidence | Last shown | Status |
|---|---|---|---|
| HTTP and tokenizer inside ModelOS, no host gateway | Owner milestone `ba4c4d9e7` 11-05; current suites | 11-09, `index:1041` and later | same (working) |
| TCP stack inside OS, polled NIC, CONFIG_NET off | 5% loss suite, `docs/STATUS.md:36`; current | 11-09 | same (working) |
| RM-free GPU bring-up | 254 sends/270 replies, `docs/STATUS.md:35` | 11-09 | better than RM path |
| UEFI boot from NVMe | `index:129` onwards; default image boots this way | 11-09 | same (working) |
| Both GPU paths in one image | 33288 exact tokens per suite | 11-09 | same (working) |
| Live placement moves (KV, weights) | 14 moves 11-06 `conformance.md:104`; placement_pass 11-07 `index:194` | 11-08 suites | same (working; Move 1.21 GB in 1.04 s 11-07, `index:91`) |
| Reload and unload of models through control interface | `index:122,129`, 3 cycles | 11-08 suites | same (working) |
| Idle HLT with sole wake path | `index:144` | 11-07 | same (working) |
| Flash and Qwen on one running system | `index:1006,1097,1115` | 11-09 | same (working) |
| Chunked prefill, Qwen | Passed 11-05 (`status.md:90-99`) | 11-05 | not re-measured |
| Prefix cache, Qwen | Passed 11-05 bounded single entry | 11-05 | not re-measured |
| Continuous admission, cancellation | 826/826 retired, 11-04 `status.md:318` | Could not verify current suite coverage; `docs/STATUS.md:20` says migration pending | could not verify |
| MTP on ModelOS | Capture and metadata only; "Pending" `strata.md:502`, host staging 11-09 `index:1054` | Full native MTP never ran | never demonstrated |
| Training | Native forward loss 2.8953 vs 2.8954 reference 11-07 `index:467`; gradients for layers through attention `index:1030,1042`; AdamW kernels qualified 11-07 (commit `0679b9267`) | Full backward and loss curve: 11-09 backbone attempts failing before completion (`index:1051,1067`) | better (components), loss curve never reached |
| GPU page faults | Attempt with zero completed samples, 11-09 `index:1050` | Never worked | never demonstrated |
| Multi-GPU, multi-tenant, recovery after GPU fault | Items 6, 9, 11 unstarted per `docs/osdi/plan.md` | Never | never demonstrated |
| Bare-metal boot | Plan only (`docs/bare-metal.md`, quote 129) | Never | never demonstrated |
| Kexec handoff | See top table row 8 | 11-01 | lost |
| Hand-written DPS engine | 740.884 tok/s B1, `docs/megakernel/README.md:12` | Superseded by production kernels (752 tok/s) | better (dropped by plan line 64) |

## Items I could not verify

- Whether continuous admission and cancellation run in the current GPU suite.
- Whether the merge-pair harness (`conformance.md:96` short-request medians) and the perfaudit matrix use the same client; recorded as `setup differs`.
- Runs of Qwen3.8-27B or Qwen3.6-35B-A3B on ModelOS.
- A Qwen-specific disk or RAM activation time on the current Step engine; none is recorded in `results/index.jsonl` through line 1115.
