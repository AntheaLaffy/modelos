# Production image TCP service

Plan v3 stops baseline work until M5 and drops attribution columns from future
results. All numbers here are diagnostics. M1 starts with the captured GPU Op:
post publishes the original commands and returns; poll observes the original
root and cross-channel fences. It now uses core's `step.rs` Device/Step/Ticket
mechanism, with immutable descriptors until the Step drains or is quarantined.
The direct single-owner HTTP/text loop passes its diagnostic milestone.
Generic chunked prefill and the prefix cache remain required M1 work.

The last completed full-shape pair uses one owner with a production encode helper ring and direct Step calls and
polled smoltcp/NIC, versus the threaded HTTP/loopback path. Both use the same
Qwen3-0.6B BF16 captured kernels and shared 8P/32 GiB tap/vhost setup. Warm
complete text HTTP/SSE TCP includes in-guest tokenizer/detokenizer; cold restore
is excluded. Three closed samples per row, median output tokens / complete
latency (one-output rows also count requests/s):

| Shape | Owner tok/s | Threaded tok/s | Each exact token gate |
|---|---:|---:|---:|
| 128/128 B1 | 752.07 | 749.18 | 256/256 |
| 128/128 B16 | 9901.42 | 9798.25 | 4096/4096 |
| 128/128 B64 | 23326.87 | 22811.03 | 16384/16384 |
| 64/1 B1 | 492.67 | 465.46 | 2/2 |
| 512/1 B1 | 198.41 | 197.99 | 2/2 |

Each variant passes 20740/20740 independent-worker gate tokens, plus all timed
outputs checked. Both pass HTTP disconnect/cancellation: one stream stops
after four observed tokens, the survivor produces 128 exact tokens; all
583 admitted Requests retire, with zero live arenas. The owner observes a
cancelled fence before release and drops its text slot only after terminal
publication or cancellation. It has no loopback, per-connection kthread or
core_lock, and CONFIG_NET is off. The released M2 stream ABI also works with
the newer NIC batch-publication boundary through an optional flush.

A single compiled 5-second 32 requests/s mixed-length trace completes 161/161
on both. Exact streams are 98/161 on each side, so strict SLO
fails on both. Owner versus threaded TTFT P50/P99 is 3.35/11.64 versus
3.93/16.02 ms; TPOT P50/P99 is 1.644/1.863 versus 1.670/1.887 ms.
Dispatch P99.9 is 2.07 versus 6.59 us. CPU cost is 1.694 versus 0.968 host
seconds per 1000 complete output tokens, QEMU plus vhost, excluding the
generator. Owner component timers are enabled only for this trace. This is
not a capacity result or a final comparison with production systems.

Idle diagnostics are true first TCP requests after 5 s: cache reset occurs
before sleeping and no untimed metrics request wakes the service. Five
128/128 B1 samples, each 128/128 exact: owner median 5.52 ms (5.42–22.22),
threaded 7.91 ms (7.05–24.60). Both retain slow samples; no idle fix is claimed
and final tables still require 100 samples. Earlier reset-primed idle numbers
are superseded as idle-boundary measurements.

The helper diagnostic reduces the largest poll gap with a GPU Op outstanding
from 1.341 ms to 55.21 us. Observed completion-to-post-return is 15.51 us;
the last unsatisfied full-fence observation to next-post-return gives a
conservative hardware-completion-to-doorbell upper bound of 16.51 us for
back-to-back eligible Steps. It is not an exact GPU completion timestamp.
The unchanged encode runs for up to 1.726 ms on CPU1 while the owner continues
GPU and NIC polling. Event serialization is at most 34.42 us, network polling
20.82 us. The intervals overlap and cannot be added.

The capacity-one SPSC descriptor retains the body, wire buffer, text IDs and
Request arenas until completion; event/drop calls remain serialized with the
encode. Cancellation/reuse passes with 583/583 retired and one fenced cancel.
The helper spins when idle: host CPU cost rises from the earlier inline-owner
0.870 to 1.694 seconds per 1000 output tokens on the same single mixed trace.
This is a scheduling-bound improvement with a CPU-cost regression, not a
throughput win. Helper parking/role changes remain part of M4/M5 integration.

The B1 chunk builder passes its input-selected diagnostic: 128/128 B1 and
512/128 B1 with 128-token chunks, guest-loopback HTTP/SSE with input IDs,
without tokenization. All 12 captured output tokens match the original worker;
its complete 128-token sequences remain the independent oracle. Five opaque
programs include prefix lengths 128, 256 and 384. B24/B48 and the full family
remain pending; this is not a serving-rate result.

Thirty full-checkpoint observations give median 20.432 s: CUDA-copy calls
0.435 s, DMA scan/emission 1.365 s, remaining CPU scan/emission 18.625 s,
with log I/O 0.0018 s inside those spans. They overlap. Parallel BAR staging
and CUDA reads of RM-witnessed aliases did not remove the capture bottleneck.
No snapshot speedup is claimed.

Core now latches the engine-selected prefill quantum with each Flight. The
owner can change the next round's token and batch limits while that Flight
runs, and queries current ready prefill/decode work. The generic adapter
selects observed prefix frames and binds positions, sequence/extend lengths,
prefix indptr/indices and KV output locations. GPU program bytes remain opaque.
Fifteen object tests pass, including budget and batch-limit changes before an
outstanding chunk fences, followed by cancellation and arena release.

The B1 chunk image now passes complete text TCP gates. Qwen3-0.6B BF16,
accepted SGLang production kernels, shared 8P/32 GiB tap/vhost; warm complete
HTTP/SSE includes in-guest tokenization/detokenization and excludes cold restore.
These are pre-M5 diagnostics, three-sample medians, not final comparisons.

| Measure | Owner | Threaded ModelOS control |
|---|---:|---:|
| 128/128 B1, output tok/s | 751.52 | 747.50 |
| 512/128 B1, 128-token chunks, output tok/s | 625.04 | 621.70 |
| Repeated-input Poisson 32 rps, complete/offered | 156/165 | 37/165 |
| Same trace, guest/vhost CPU s per 1,000 completed tokens | 5.438 | 3.019 |
| After 5 s idle, TTFT median (min–max), ms | 5.28 (4.12–22.30) | 8.44 (6.59–24.30) |

An untimed original worker supplies four genuine ShareGPT text vectors,
independently of the image's non-round-trippable ID fixtures. Each transport
passes 512/512 gate tokens and every timed token/text check, cancellation,
and complete Request drain/release. Both use the same captured image.

The five-second Poisson diagnostic repeats two independently qualified inputs
with prefix caching absent and fixed B1 capacity. Completed streams are all
exact; failed/short streams count as zero goodput. Dispatch P99.9 is
24.795/6.039 us. Owner queues more work, while the threaded path rejects more;
neither meets the 99% SLO. CPU includes the arrival window and response drain,
excludes the generator, and is higher for owner. These counts are not a
capacity or SLO advantage. Idle has five samples each and all 128-token outputs
exact; the 22–24 ms outliers remain. This is not the plan's final idle table.
The missing static IP in the first threaded attempt is fixed by restoring
IP_PNP when rebuilding from NET=n.

The fence failure came from a retained QMD outside the submitted graph DAG
being treated as that graph's completion. Family compilation follows captured
shaderless or direct-schedule entries and qualifies retained release candidates
by their original dependency links; explicitly uploaded QMDs keep their own
release checks. Counter values are observed across both captured inputs. No
packet, dependency, kernel or QMD is generated or edited, and the runtime
polling deadline is unchanged. QMD-v5 release enable is bit 288, not CB0-valid
bit 1856. Restoring dependent QMD versions did not fix the failure and was
retired. Host-entry observations ruled out observer DMA as this counter's
cause; those extra snapshots remain opt-in to avoid growing ordinary captures.

Additional B24/B48 results remain pre-M5 diagnostics: Qwen3-0.6B BF16,
accepted captured SGLang kernels, shared 8P/32 GiB tap/vhost. Text rows are
warm complete HTTP/SSE TCP with in-guest tokenizer/detokenizer, cold restore
excluded. Rates are three-sample medians. Source checkpoints report no rate.

| Diagnostic and boundary | Result | Exact gate |
|---|---|---|
| 128/128 B48, text TCP | Owner 19718.91 / threaded ModelOS 19405.95 output tok/s | 12288/12288 tokens each; every timed token/text exact |
| 128/128 B24, text TCP | No qualified rate; all first tokens differ | 0/24 complete streams |
| 128/128 B24+B48 production graphs, ID loopback TCP, no tokenizer | Four coupled programs | 18432/18432 generated tokens |
| First native B24 prefill, text TCP, opt-in input readback | Live 24, bucket 24; source input-ID hash matches; zero ID/position/KV-write/length/request-row mismatches before and after full fences | Full stream gate still fails |
| Native B24 BAR versus DMA output, text TCP | All 24 complete sequences identical | Both 0/24 worker streams |
| Production B24 sampler input checkpoints, no TCP measurement | FP32 logits: zero NaNs; all 48 row argmax values match across two inputs | Source graph gate above |
| Native B24 returned-index logits, text TCP, opt-in reads | 0/24 NaN words; first is finite -2.0625, equal to that source location | Full stream gate still 0/24 |
| Native B24 sampler control, text TCP, opt-in reads | 13/15 source words match; two first-CTA staging words differ | Full stream gate still 0/24 |
| Native B24 reduction layout, text TCP, opt-in reads | Remaining 16/16 stride, division, identity, base-index and flag words match source | Full stream gate still 0/24 |
| Native B24, text TCP, diagnostic 1 ms model-to-sampler gap | Owner and threaded ModelOS both pass; 120/120 Requests retire each, zero live arenas | 6144/6144 tokens each; every timed token/text exact |
| CUDA non-timing completion-event capture, ID loopback TCP, no tokenizer | Four source programs pass; B24 still has 58 model publications, 17104 command bytes and the original completion flags | 18432/18432 generated tokens; native repair not established |
| CUDA timestamped completion-event capture, ID loopback TCP, no tokenizer | B24 has 59 model publications and 17168 command bytes; explicit driver FIFO acquire is present | 18432/18432 generated tokens; zero-gap native qualification pending |

The independent text oracle uses the release's batch tokenizer, verifies one
full cohort and requires identical repeated outputs. Its former sequential
text admission produced 1+23 or 1+47 prefill, giving 23/24 or 45/48 matches
against the full-cohort worker; those references did not qualify these buckets.
Inputs and old vectors are retained, with new vectors kept at their job.
This changes an untimed oracle, not any measured production baseline. B48
retires 240/240 Requests on each transport with zero live arenas.

B24 remains incorrect after restoration, despite the full source graph gate.
The native source-token logit equals the source's 24.25, while its returned
index has -2.0625, also equal to the source at that index. Sampler source/dest
pointers, sizes, CTA count, grid, program-address word and semaphore match;
the first reduction staging pair does not. This narrows the fault to sampling
but has not established its cause. Source CB0 bytes equal the final image
bytes, so no speculative restoration is added. The remaining reduction layout
words also match. A single 1 ms gap after the 58 observed model publications
and before sampling makes both complete independent batches and every timed
output exact on both transports. The original observed completion therefore
does not establish the required producer/consumer ordering. The delay is not
retained as a production repair or throughput result. The first release-CUDA
event capture passes the source gate, but its disable-timing event adds no
visible model publication, command bytes or changed completion flags. It does
not establish a native repair. The builder instead prewarms and retains a
timestamp-enabled CUDA event after each model graph, requiring the driver to
record a hardware marker. That capture passes the unchanged full gate and
adds an observed FIFO acquire on a counter advancing 6 to 10, then 10 to 14.
The static QMD-chain filter had excluded its producer, leaving the final
snapshot's counter unreset and able to satisfy the acquire prematurely. The
compiler now also qualifies counters by exact driver FIFO acquire address and
payload across both captured inputs, preserving the submitted dependency and
its observed reset. Other unsubmitted pool descriptors remain excluded. No
semaphore, QMD or kernel is constructed or patched. Native qualification must
pass with the diagnostic gap disabled. Production retains captured DMA and
the complete independent worker token/text gate. Prefix cache and the combined
family remain required M1 work.

The owner builds a fresh Step from the current batch and selects captured
entry points for that round. B1 chunked execution passes its text gate; prefix cache, the full batch family and
B24 native text qualification remain pending. RCU still receives a nonblocking quiescent-state report
until M4. The standard conformance tool ran on the accepted owner kernel; its
local report is `/workspaces/serve/m1-http-r1/conformance.json`. This is a
pre-M5 diagnostic milestone, not conformance of the complete Target OS.

Plan-v2 production diagnostics now use the shared launcher: eight pinned
P-core vCPUs, 32 GiB, tap/vhost-net, default clocks. They are not quiet-host
final results. Qwen3-0.6B BF16, warm text HTTP/SSE TCP including server
tokenization/detokenization. Output tokens / complete request latency; one
diagnostic sample per cell, not final five-run interleaving:

| Shape | Stock SGLang tok/s; exact tokens | Best-flag SGLang tok/s; exact tokens | vLLM tok/s; stream mismatch | TRT-LLM tok/s; exact final texts |
|---|---:|---:|---:|---:|
| 128/128 B1 | 706.57; 128/128 | 752.57; 128/128 | 609.63; 0.00% | 611.79; 1/1 |
| 128/128 B4 | 2228.66; 512/512 | 2835.12; 512/512 | 2123.24; 50.00% | 1857.06; 4/4 |
| 128/128 B16 | 6905.26; 2048/2048 | 9660.47; 2048/2048 | 6344.79; 37.50% | 5999.35; 16/16 |
| 128/128 B32 | 14645.99; 4096/4096 | 14890.69; 4096/4096 | 12895.92; 12.50% | 12844.56; 32/32 |
| 128/128 B64 | 21942.81; 8192/8192 | 22366.56; 8192/8192 | 21643.47; 7.81% | 20295.42; 29/64 |
| 64/1 B1 | 183.86; 1/1 | 138.20; 1/1 | 202.31; 0.00% | 44.57; 1/1 |
| 512/1 B1 | 117.37; 1/1 | 108.82; 1/1 | 117.56; 0.00% | 51.70; 1/1 |
| 1024/1 B1 | 72.68; 1/1 | 59.91; 1/1 | 79.55; 0.00% | 38.14; 1/1 |
| 2048/128 B1 | 591.97; 128/128 | 541.76; 128/128 | 535.93; 0.00% | 530.66; 1/1 |
| 2048/128 B16 | 2583.50; 2048/2048 | 2795.46; 2048/2048 | 2477.63; 0.00% | 2562.35; 16/16 |

Both SGLang columns use 0.5.23 and graph limit 64; all their closed rows
pass original-worker token and text gates. Best-flag is one fixed accepted
large/open profile from [baselines.py](../../serve/eval/baselines.py): Triton
attention, KV8 cap, exhaustive B16 GEMM, row/QKV warp and stock-FMA QK/RoPE,
without the small-profile prefill gate. This is a flags gain, not an OS result.
vLLM is 0.32.0; per the updated plan its rate and mismatch rate are both kept.

Stock SGLang automatically resolves prefill to `breakable` CUDA Graph; the
128- and 8192-token prefills both execute through it. That production feature
is already enabled in this setup. Its compiled Poisson diagnostic at 128/128 and 32 offered requests/s runs
three 10-second traces after representative warmup: 941/941 complete, 615 exact
stream mismatches against original-worker batch-64 vectors, no exclusions.
The median of per-trace TTFT P50/P99 is 8.63/13.89 ms and TPOT P50/P99 is
2.27/2.63 ms. Median interactive/server goodput is 30.5 requests/s without
exactness and 11.1 with it; only the non-exact rule meets the 99% SLO in all
three traces. Dispatch P99.9 is 8.68–12.55 us. Median host CPU cost is 0.721
CPU seconds per 1000 complete output tokens, counting QEMU plus vhost and
excluding the generator. At 96 requests/s one of three traces misses dispatch
qualification (3245 us); at 192 all three miss (277–1745 us), with 76 failed or
short streams across 5703 requests. These rates do not establish qualified
capacity. Dispatch counters now separate producer lateness, owner-queue delay
and libcurl admission cost, retaining the full existing dispatch gate.

vLLM completes every closed stream, but B4 through B64 do not reproduce all
original-worker tokens on the repeated identical logical batch; no cause is yet
established. Their throughput is retained with the mismatch rate under the updated plan;
no cases are removed. Its three short 2-second Poisson traces at 32 offered
requests/s complete 209/209 requests with 121 exact-stream mismatches. Dispatch
P99.9 is 2.96–6.07 us, but one trace coalesces tokens in 11 streams, so these are
not qualified per-token tail rows or a saturation result. Longer traces at
several rates use an independent representative warmup at each rate.

Best-flag open-loop diagnostics also complete three 10-second traces per
rate/shape at 32, 96 and 192 requests/s, with the frozen mixed workload as well
as 128/128. At 128/128 and 96, producer P99.9 is 0.50–2.02 us while owner-queue
P99.9 is 118.54–144.70 us: the full dispatch gate fails before claiming
capacity. At 32 all three traces pass dispatch for both shapes. Uniform
requests have 610/941 exact mismatches; mixed has 399/969, without exclusions.

TensorRT-LLM 1.2.1 completes the same one-pass diagnostic with block reuse
disabled through public `kv_cache_config` and detokenization on. Its gate is
exact final text against the original worker. B64 differs in 35/64 streams
(54.69%); the other closed rows reproduce all final texts. No missing token IDs
are inferred by re-tokenization, and no prefix-reset route is called/emulated.
At uniform 96 offered requests/s, three 10-second open-loop traces complete
2813/2813 with 985 exact final texts. All three pass per-token SSE and dispatch
(P99.9 30.22–37.64 us). Median TTFT P50/P99 is 32.37/363.31 ms and TPOT P50/P99
8.95/10.93 ms; median goodput is 93.7 requests/s without exactness and 33.4 with
it, for both SLOs. Non-exact SLO passes all three; exact SLO passes none. Median
host CPU cost is 0.434 seconds per 1000 output tokens. This is one sampled rate,
not a final capacity claim. Mixed/192 completes every request, but some rate/shape traces
still miss dispatch qualification, so no saturation capacity is stated.
The shared-prefix row must turn reuse back on and is separate from this runner.

Each engine keeps its release Torch: SGLang 2.14.1+cu130, vLLM 2.13.0,
TensorRT-LLM 2.9.1+cu130, as now stated in the plan. Version recording uses
`torch.__version__`; distribution metadata alone omits SGLang's CUDA suffix.
Final rows still require quiet-host five-run interleaving. Historical tables
below remain guidance, not final evaluation results.

The next ModelOS milestone splits Engine submission from fence polling. Instance
owns an in-flight step and persistent descriptors/output storage; cancellation
cannot emit/release/reuse a submitted request before its full fence. The native
adapter polls the original recorded root and cross-channel completion counters;
program segments and mixed-prefill groups retain their recorded order. The
threaded `advance` adapter still waits, so this step alone does not overlap HTTP
work. A same-image synchronous/submit-poll ablation is pending; no speedup is
claimed. CPU contract tests cover delayed cancellation and an uncertain fence.

One serving configuration: Qwen3-0.6B BF16, SGLang 0.5.23 production kernels
with mega's accepted tuning, capture-restore at the original GPU VAs; ModelOS
CPL 0, `mm=none`, no libcuda. RTX 5090, 4 vCPU / 24 GiB.

The table uses the same SGLang `one_batch_server` HTTP/SSE TCP text client,
including server tokenization, detokenization, prefill and final SSE reception.
Warm engine; cold image restore excluded. Three complete-request runs per row,
median tokens / complete request latency; the last two rows count prompt tokens.
Stock SGLang is the production comparison. The Linux Rust control uses the same
captured tuned model/sampler kernels and Rust Image/Instance/Request objects as
ModelOS, on the stock driver/libcuda, pinned CPU and busy polling. It selects the
fastest qualified existing pinned-copy/BAR mode per shape; BAR mappings also work
in Linux userspace. ModelOS is slower on the decode rows; no OS gain is claimed.

| Shape | ModelOS tok/s | Stock SGLang tok/s | Same-kernel Rust/Linux tok/s | Each engine's token gate |
|---|---:|---:|---:|---:|
| 128/128 B1 | 749.38 | 719.35 | 750.89 | 256/256 |
| 128/128 B4 | 2622.18 | 2315.99 | 2833.20 | 1024/1024 |
| 128/128 B16 | 9103.40 | 7059.44 | 9799.42 | 4096/4096 |
| 128/128 B32 | 14454.19 | 14866.53 | 15319.17 | 8192/8192 |
| 128/128 B64 | 21988.33 | 22098.03 | 23069.51 | 16384/16384 |
| 64/1 B1 | 318.92 | 72.26 | 337.89 | 2/2 |
| 512/1 B1 (prompt) | 86502.65 | 35441.29 | 85792.22 | 2/2 |
| 1024/1 B1 (prompt) | 103850.12 | 69423.63 | 102729.25 | 2/2 |

Every engine passes both exact-length ShareGPT text corpora per shape:
29958/29958 tokens, plus every timed token ID and final decoded text. BF16 kernel
choices can change output tokens: stock and tuned kernels each use their own
independent original-worker oracle, with identical input texts and lengths.
These results supersede the earlier ID-only table, which excluded tokenization
and detokenization. Decode-only rates and that ID table are different boundaries.

One logical HTTP batch enters the Rust Instance atomically; each Request owns
its handle, KV and cancellation. Independent HTTP arrivals join live batches
with adaptive B1/2/4/8/16/32/64 buckets. The continuous-admission and cancellation
milestone passes on both Rust services; its two prompts are worker-qualified
across all buckets. Performance gates retain every original corpus row. The accounting-enabled native milestone
retires 826/826 requests; Linux retires 1546/1546, with zero live arenas; native has
zero userspace tasks. The latter count includes Linux's three I/O tuning modes.

Accounting uses one additional strictly checked text request per profile,
excluded from the throughput median. Each cell is **ModelOS / same-kernel Rust Linux / stock SGLang**, in
**ms per output step**: request totals divided by 128, or by 1 for 512/1 B1.
It uses the same warm HTTP/SSE TCP boundary and BF16 model. The ModelOS GPU
clock is valid for all 128/128 steps in every decode profile, and 1/1 in prefill.

| Component, ms/step (M / L / S) | 128/128 B1 | B4 | B16 | B64 | 512/1 B1 |
|---|---:|---:|---:|---:|---:|
| GPU + graph gaps | 1.3119 / 1.3119 / 1.4202 | 1.3915 / 1.3850 / 1.7345 | 1.5780 / 1.5802 / 2.2262 | 2.6239 / 2.6419 / 2.7014 | 4.1548 / 4.1536 / 10.6075 |
| Launch/doorbell CPU | 0.0186 / 0.0032 / 0.1434 | 0.1234 / 0.0040 / 0.1481 | 0.1314 / 0.0035 / 0.1541 | 0.1395 / 0.0040 / 0.1724 | 0.1963 / 0.0213 / 0.9538 |
| Prefill GPU share (in GPU row) | 0.0146 / 0.0146 / 0.0823 | 0.0290 / 0.0289 / 0.0778 | 0.0915 / 0.0914 / 0.1093 | 0.3270 / 0.3263 / 0.3435 | 4.1548 / 4.1536 / 10.6075 |
| CPU↔GPU copy host/API CPU | 0.0013 / 0.0012 / 0.0176 | 0.0032 / 0.0025 / 0.0184 | 0.0115 / 0.0030 / 0.0214 | 0.0448 / 0.0083 / 0.0275 | 0.0030 / 0.0189 / 0.1664 |
| Scheduling/admission, backend excluded | 0.0005 / 0.0052 / 0.7820 | 0.0012 / 0.0088 / 0.8336 | 0.0027 / 0.0162 / 0.9382 | 0.0091 / 0.0142 / 1.2344 | 0.0056 / 0.6152 / 15.4882 |
| Guest TCP CPU | 0.0031 / 0.0032 / 0.0075 | 0.0040 / 0.0064 / 0.0211 | 0.0052 / 0.0083 / 0.0650 | 0.0097 / 0.0229 / 0.2287 | 0.0124 / 0.0512 / 0.0887 |
| NET_RX/TX elapsed | 0.0048 / 0.0079 / 0.0073 | 0.0149 / 0.0138 / 0.0155 | 0.0136 / 0.0169 / 0.0378 | 0.0230 / 0.0193 / 0.1541 | 0.0530 / 0.1080 / 0.1640 |
| Gateway/event-loop CPU, token processing excluded | 0.0723 / 0.0461 / 0.1081 | 0.1485 / 0.1506 / 0.2073 | 0.2692 / 0.3808 / 0.5366 | 1.0093 / 0.8535 / 1.6896 | 0.3421 / 0.5909 / 0.7954 |
| Tokenizer CPU | 0.0026 / 0.0027 / 0.0023 | 0.0063 / 0.0151 / 0.0056 | 0.0155 / 0.0516 / 0.0201 | 0.0564 / 0.0601 / 0.0705 | 0.6596 / 0.7035 / 0.9311 |
| Detokenizer CPU | 0.0307 / 0.0218 / 0.0164 | 0.0444 / 0.0465 / 0.0291 | 0.0724 / 0.0890 / 0.0774 | 0.2590 / 0.2385 / 0.2242 | 0.0428 / 0.0564 / 0.0770 |

GPU spans include gaps from first submission to final completion (native
USERMODE/completion timestamps; Linux Rust and stock CUDA events on the forward
stream). The Linux Rust column is from the already-qualified same-kernel TCP
control, including its strict token/text checks. These older GPU spans use
different start/end mechanisms; a common USERMODE-clock backend interval is
being recorded before attributing their difference to execution or graph gaps.
Prefill is already part of that span. Host copy time means native BAR memory
copies or stock CUDA copy API CPU time; the stock service returned no timestamped
CUPTI DMA records even after successful flush. Its separate DMA duration is
**unavailable**, not zero; asynchronous DMA is not a complete separate column.
Launch CPU contains command publication and doorbell work, not a separately
observable hardware doorbell interval. Scheduling excludes measured backend
calls/copies; stock also subtracts measured CUDA synchronization CPU time.
Gateway is the residual active event-loop CPU; detokenization is separately
measured in its actual execution context. NET time covers existing softirq
boundaries. GPU time and CPU time overlap; rows are not an additive latency
partition. Optional probes perturb these accounting requests, so their full
latencies are not throughput measurements.

The native adapter replays observed graph submissions and completion ordering;
Linux joins the retained model and production-sampler child graphs through CUDA.
The same-kernel control does not establish identical graph-launch overhead.
Native launch/publication remains an optimization target. The largest measured
native host CPU component at B64 is the shared gateway, outside the guest;
changing it cannot establish a ModelOS-specific advantage. Linux userspace can
already replace slow BAR output reads with pinned CUDA copies.

The optional single CPL-0 TCP owner removes the receiver-kthread handoff.
Its complete text milestone passes 29958/29958 tokens and final text, continuous
admission and B64 cancellation, with 826/826 requests retired. Its 128/128 B64
three-run median is 21808.27 output tok/s at the same text HTTP/SSE TCP boundary,
versus 23069.51 for the same-kernel Linux control. It establishes no OS gain and
remains experimental (`--owner-tcp`); the threaded service remains the default.
Storage stalls affected this trial's prefill measurements, so they do not
replace the qualified table. No additional verification suite was introduced.

The composed provider is retired (`--composed-control` only). The default TCP
runner uses `/workspaces/serve/current-image`; bound text references make the
text boundary the default and survive CPU-runtime rebuilding.
[Build/run and accounting](../../serve/gpu-l1/generic/README.md):
`modelos image build --serve --fresh-reference --text-reference ORACLE`; then
`modelos image run IMAGE --batches 1 4 16 32 64 --shape ledger --gate-shape
--repeats 3`. The CLI holds `flock /workspaces/gpu.lock`; low-level runners
require the caller to hold it. All recordings, cache files and counter data
stay under `/workspaces`, outside Git. Prefix cache and chunked prefill remain
unsupported by this adapter.

The resident command plan now retains immutable recorded bytes at their original
VAs and resets only observed mutable bytes. Original publication order and
completion fences are preserved. This removes the repeated multi-megabyte BAR
command copies; grouped publication failed the B1 token gate and stays opt-in.
The original full-reset B1 control passes 256/256 tokens at 752.83 output tok/s.
The resident path passes 29958/29958 tokens, every timed ID and final text,
continuous admission and cancellation, and retires 826/826 requests.

The following three-run medians use **Qwen3-0.6B BF16, warm text HTTP/SSE over
TCP, including server tokenization/detokenization, excluding cold restore**.
The Linux and stock columns reuse the qualified controls above; there is no
fresh Linux measurement or OS-gain claim. Units are output tok/s except the two
marked prompt rows. Resident plans are now the default for joined-graph images;
the original full-reset path remains an explicit control.

| Shape | ModelOS resident | Same-kernel Rust/Linux | Stock SGLang | Token gate |
|---|---:|---:|---:|---:|
| 128/128 B1 | 753.20 | 750.89 | 719.35 | 256/256 |
| 128/128 B4 | 2838.83 | 2833.20 | 2315.99 | 1024/1024 |
| 128/128 B16 | 9829.93 | 9799.42 | 7059.44 | 4096/4096 |
| 128/128 B32 | 15282.93 | 15319.17 | 14866.53 | 8192/8192 |
| 128/128 B64 | 22915.08 | 23069.51 | 22098.03 | 16384/16384 |
| 64/1 B1 | 361.92 | 337.89 | 72.26 | 2/2 |
| 512/1 B1 (prompt) | 85358.71 | 85792.22 | 35441.29 | 2/2 |
| 1024/1 B1 (prompt) | 103236.78 | 102729.25 | 69423.63 | 2/2 |

Existing counters measure resident launch CPU at 0.0030, 0.0037, 0.0037 and
0.0070 ms/output step for 128/128 B1/B4/B16/B64, against the reused Linux
0.0032/0.0040/0.0035/0.0040 ms. Native B64 copy CPU remains 0.0442 ms/step;
DMA output is the next item. Native version-3 USERMODE spans and the reused
Linux version-2 CUDA-event spans still have different endpoints, so they do
not establish a GPU execution-time difference.

Before the producer-wait fix, the DMA image's B1 gate failed when reading its pinned-host slot. Reading the
device slot on the identical frozen image passes all 256 scoped reference
tokens and timed IDs/text, isolating the failure to readback/dependency order.
This is a diagnostic control, not a qualified DMA service. Its three-run median
uses the same warm BF16 Qwen3-0.6B text HTTP/SSE TCP boundary above (including
tokenization/detokenization, excluding cold restore); Linux is the reused control.

| 128/128 B1, output tok/s | ModelOS DMA image, device read | Same-kernel Linux | Gate |
|---|---:|---:|---:|
| Readback control | 750.83 | 750.89 | 256/256 |

Waiting for the observed inline producer before publishing the copy-engine
dependency state fixes DMA readback. The following **Qwen3-0.6B BF16, warm text
HTTP/SSE TCP** medians include server tokenization/detokenization and exclude
cold restore. DMA and BAR are measured on the same image; BAR still executes
the captured DMA graph, then reads the device slot. Linux is the reused qualified
same-kernel Rust control. All three pass 29958/29958 reference tokens; both new
native modes also check every timed token/text and retire 826/826 requests.
There is no OS-gain claim, and prefill is still below Linux in this DMA run.

| Shape | ModelOS DMA | Same-image BAR read | Same-kernel Linux | Token gate |
|---|---:|---:|---:|---:|
| 128/128 B1 | 747.43 | 743.87 | 750.89 | 256/256 |
| 128/128 B4 | 2815.33 | 2809.88 | 2833.20 | 1024/1024 |
| 128/128 B16 | 9776.37 | 9712.88 | 9799.42 | 4096/4096 |
| 128/128 B32 | 15315.47 | 15188.89 | 15319.17 | 8192/8192 |
| 128/128 B64 | 23086.30 | 22659.18 | 23069.51 | 16384/16384 |
| 64/1 B1 | 273.02 | 370.40 | 337.89 | 2/2 |
| 512/1 B1 (prompt) | 78891.07 | 84166.91 | 85792.22 | 2/2 |
| 1024/1 B1 (prompt) | 96140.95 | 102495.08 | 102729.25 | 2/2 |

Units are output tok/s except the marked prompt rows. B64 output-read CPU drops
from 0.0393 to 0.0002 ms/step; total input/output copy CPU is 0.0441 versus
0.0053 ms/step (BAR versus DMA), measured by the existing accounting request.
Its native GPU spans use version 3; reused Linux spans are version 2, so a
common-clock M/L GPU comparison remains unavailable. The next trials change RM
page requests, allocation order, PTE kind/compression and single-tenant scheduling
while sharing this immutable payload. All are opt-in controls; defaults stay
unchanged until their token gates and matched measurements pass.

One RM-policy trial per case uses the same frozen DMA payload, kernel bytes and
original VAs. The existing full text milestone passes 29958/29958 tokens for
the original, explicit-page, reverse-allocation, pitch and compression modes.
At **Qwen3-0.6B BF16, 128/128 B64, warm text HTTP/SSE TCP including
tokenization/detokenization, cold restore excluded**, the reused same-kernel
Linux control is **23069.51 output tok/s**. Native medians and existing
version-3 USERMODE backend spans are:

| RM policy | Native output tok/s | Native GPU backend ms/step | Full token gate |
|---|---:|---:|---:|
| Captured policy | 23178.40 | 2.6452 | 29958/29958 |
| Largest eligible pages | 23100.98 | 2.6459 | 29958/29958 |
| Reverse backing allocation order | 23012.99 | 2.6481 | 29958/29958 |
| VIDMEM pitch-kind override | 23108.59 | 2.6483 | 29958/29958 |
| Required compression on large backings | 22904.79 | 2.6771 | 29958/29958 |
| WFI preemption + 100 ms timeslice (retry) | 23122.56 | 2.6451 | 29958/29958 |

No B64 improvement is kept. RM returns 2 MiB pages for all 233 eligible VIDMEM
backings; no allocation/mapping in the original-VA layout qualifies for 512 MiB.
The compression request returns kind 8 for 33 large backings and kind 6 for the
remaining 200, but is slower. Pitch 0 is a mapping override; the physical
allocation descriptor remains kind 6. These are RM descriptors and requested
mapping attributes, not hardware PTE readback. GPU spans overlap native launch
CPU time; the reused Linux timer has different endpoints, so no M/L GPU-time or
OS-gain claim follows. The WFI/timeslice RM calls succeed. After one transient connection reset, the
same frozen runtime passes the full token/text, continuous-admission and
cancellation milestone and retires 826/826 requests. It also gives no B64 win,
so the captured scheduling policy remains the default. The gateway/tokenizer
migration to ring 0 is next.


The direct guest HTTP/SSE adapter and same-component Linux control now build
with the production HF tokenizer/stream decoder and JSON codec. The CPU-only
AOT codec milestone checks 240 prompts, all SSE token-ID prefixes and final text
for 29958 output tokens, without TCP or GPU timing. The native kernel links
the component with dedicated FPU/stack context and preallocated memory; both
GPU-backed adapters now pass the full text TCP milestone. Timed requests bypass the host
Python gateway. Both wrappers retain a loopback TCP hop to the same Rust objects;
this is not a copy-free or receive-to-doorbell claim.

The latest direct ring-0 HTTP/SSE trial and its qualified same-component Linux control pass
**29958/29958** reference tokens on each, every timed ID/final text, continuous
admission and cancellation. ModelOS retires 826/826 requests with zero userspace
tasks; Linux retires 1546/1546 including all three I/O modes. The same production
HF tokenizer, stream decoder, JSON codec and C HTTP/SSE frontend run on both.
The frontend now reuses bounded resident wire buffers and the existing persistent
binary connections. A connection is retained only after all terminal frames have
been drained; failed or incomplete streams are closed. Both QEMU host TCP
forwarders use backlog 128 so simultaneous arrivals reach the guest listener.

Three-run medians use **Qwen3-0.6B BF16, warm text HTTP/SSE TCP with server
tokenization/detokenization, cold restore excluded**. Stock SGLang is the reused
same-boundary production comparison, not a fresh post-reboot measurement.

| Shape | ModelOS ring-0 text | Same-component Rust/Linux (reused) | Stock SGLang (reused) | Each engine's token gate |
|---|---:|---:|---:|---:|
| 128/128 B1 | 748.34 | 751.51 | 719.35 | 256/256 |
| 128/128 B4 | 2818.71 | 2834.00 | 2315.99 | 1024/1024 |
| 128/128 B16 | 9795.92 | 9770.88 | 7059.44 | 4096/4096 |
| 128/128 B32 | 15329.44 | 15228.08 | 14866.53 | 8192/8192 |
| 128/128 B64 | 22871.76 | 22679.81 | 22098.03 | 16384/16384 |
| 64/1 B1 | 438.93 | 459.57 | 72.26 | 2/2 |
| 512/1 B1 (prompt) | 88342.35 | 100428.25 | 35441.29 | 2/2 |
| 1024/1 B1 (prompt) | 107353.48 | 112521.22 | 69423.63 | 2/2 |

Units are output tok/s except the marked prompt rows. Existing accounting returns
all five required profiles using the common version-3 USERMODE backend clock on
both systems. B64 backend spans remain near the same measured GPU limit on both systems. The CPU
migration passes but does not meet Linux at every shape: short requests and
prefill remain slower, while B64 is slightly faster. This establishes no broad
OS advantage. Both still use a loopback TCP hop to the Rust objects. The direct
adapter remains opt-in. HTTP listeners and handlers are now bound to CPU1
before their first wakeup, matching Linux's existing CPU1 inheritance. This
native-only placement trial reuses the immediately preceding qualified Linux
control; the CPU text/HTTP component, Rust core and captured kernel profile are
unchanged. Relative to the prior native placement, 64/1 changes from 432.23 to
438.93 output tok/s and 512/1 from 90320.61 to 88342.35 prompt tok/s. The short
request gap narrows, but these trials establish no consistent prefill gain.

The requested launch/DMA, listed RM-policy and ring-0 CPU-component trials are
complete. The objective of matching Linux at every shape remains unmet, and
there is no significant OS advantage. The production image default is retained. That list is closed; subsequent work
measures open-loop SLO tails and cold/restart latency, rather than adding warm
decode-throughput trials.


The post-reboot B16/B64 pair passes **20480/20480** scoped reference tokens
on each engine, every timed token/text, continuous admission and cancellation.
At **Qwen3-0.6B BF16, 128/128, warm HTTP/SSE TCP text including server
tokenization/detokenization, cold restore excluded**, three-run medians are:

| Batch | ModelOS output tok/s | Fresh same-profile Rust/Linux output tok/s | Common USERMODE backend ms/step, M / L | Each engine's token gate |
|---|---:|---:|---:|---:|
| B16 | 9781.98 | 9803.08 | 1.5913 / 1.5917 | 4096/4096 |
| B64 | 23136.12 | 23124.88 | 2.6465 / 2.6493 | 16384/16384 |

Both clocks return all 128/128 backend intervals. Relative to the earlier DMA
rows, native changes by +0.06% / +0.22%, Linux by +0.04% / +0.24%. The previously
slower Linux result is superseded by this fresh qualified pair. Preparation
retains the original auxiliary CUDA DMA setup/calls without storing another
GPU snapshot. This does not establish an isolated noise-removal effect; neither
shape establishes an OS advantage. The full direct CPU-component pair above
uses the identical production text/HTTP code on Linux and ModelOS ring 0.

The first [open-loop tail table](TAILS.md) is complete at the text TCP boundary,
with three runs per condition and a frozen worker-qualified ShareGPT subset.
Exact mismatches remain zero-goodput failures; the experiment is numerically
unqualified, and client-dispatch outliers prevent attributing P99.9 to the guest
OS. Cold start and restart are the next axis.

The first [cold/restart text TCP table](COLD.md) is complete with 30/30 first-token
gates. Linux rebuilds live production graphs while native restores a capture;
that startup/artifact difference is not an isolated OS result. The subsequent
read-only snapshot mapping trial passed its gates but did not improve cold or
hot-file restart latency; it remains opt-in. Cold-start trials are closed.

The [bounded ring-0 HTTP trials](RING0.md) are complete: both jobs pass
16,646 scoped tokens per engine and every timed token/text check. Resident
workers/workspaces remain; coalesced HTTP/SSE sends regress short prefill and
are reverted. The retained native 512/1 is still 3.7% behind the fresh
Rust/Linux control, so the default is not switched. The tail, cold/restart and
two-job ring-0 trial list is closed, with no demonstrated OS advantage and no
further GPU jobs queued.

The newer [public checkpoint control](CHECKPOINT.md) is in progress. The original
Linux process is rejected by CRIU at an io_uring mapping; the documented guest
I/O compatibility setting is being tried with the same kernels and Rust service.
A historical public CUDA/CRIU Linux restore control now exists (22.026 s, BF16 B1 128/1 text TCP, three exact first-token gates; see CHECKPOINT.md). It restores a larger live process tree and does not isolate the OS. Plan-v2 production comparisons and lifecycle rows must all be rerun.
