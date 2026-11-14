# Flash: Strata and ModelOS from HTTP to the first token

2026-11-14; operator quote 249. E1 below uses valid `full-r1-c1` requests
and retained cold Strata evidence, without a new GPU run. Later sections
retain earlier investigations and their original epochs. The seventeenth
audit withdraws their 47 garbled Flash jobs and warm/fastest-prompt floor
comparisons; they are not current performance targets.

## E1: valid full-r1-c1, cold request boundary

All five ModelOS requests completed with 128 output tokens each in
`/workspaces/modelos/jobs/bench-flash-full-r1-c1`. HTTP values come from
`requests-observed.jsonl`; other columns come from corresponding records in
`guest/eval-boot.log`. No row comes from the withdrawn garbled jobs.

| Case | Input / prefill rows | HTTP first token ms | Foreground reset ms | Prompt path ms | Batched prefill ms | Final window ms |
|---|---:|---:|---:|---:|---:|---:|
|sg5-0|158 / 157|477.412816|0.212468|457.917343|450.303047|10.201290|
|sg5-1|158 / 157|435.903418|0.237670|417.918332|410.740865|8.712896|
|sg5-2|154 / 153|415.205399|0.200598|399.100105|391.930395|8.404219|
|sg5-3|142 / 141|400.417550|0.202261|384.695678|377.528268|8.142588|
|sg5-4|155 / 154|451.987559|0.202902|421.269649|414.156377|22.359640|

The median HTTP first token is **435.903418 ms**. Prefill is contained in
prompt path; these elapsed columns are not a sum of kernel execution times.
Foreground reset is only 0.201–0.238 ms here: the historical 464.5 MB clearing
cost has already moved to activation/idle preparation. HTTP also contains
admission, tokenization and stream delivery.

The fair retained Strata reference is each prompt's first occurrence,
about **234 ms HTTP / 224 ms prompt**, rather than its timed repeat after
an untimed identical reference. The old 213 ms warm median and 186.47 ms
fastest prompt cannot be paired with this cold ModelOS median. The gap is
about **202 ms at HTTP**, not a measured pure GPU or OS-overhead component.
[Existing QMD evidence](prompt-envelope-r1.md) contains completion boundaries,
not per-kernel start/end pairs: ModelOS's kernel union remains unavailable.
Strata's observed cold unions are 113.77–118.27 ms in the separate matched-
clock capture, subject to its documented clock/capture limitations.
Instrumented wall time is not the production HTTP floor.

This retakes E1 from the requested baseline. The later
[full-r2 confirmation](full-r2.md) measured 360.220513 ms c1 and
100.834300 tok/s c4 with different routes/outputs. At c4 compare whole-span
with whole-span (full-r1 101.36 versus Strata about 138.8 tok/s), or decode
with decode (123.8 versus 147.7); the denominators do not mix. Completion
does not establish output quality; agreement belongs with paired output
receipts rather than these timing partitions.

Source references below use these roots:

- **S**: `/workspaces/modelos/assets/offload-original-worker-r2/state/source`,
  the retained original worker's Strata source. The captured engine identifies
  itself as **0.1.45.3**. These are actual runtime implementations, rather than
  interpretations of the comments alone.
- **M**: this repository. ModelOS references start from `fb0fbd15`; the later
  consumer reset repair is `8a05a009`, as explained below. The CPU-share repair is `2b4f45f8`;
  earlier measurements below predate it. Line numbers are anchors at this
  revision, not an assertion that subsequent edits preserve line numbers.

Reset correction from the actual consumer audit: reverting producer
metadata at `b2ed2151` did **not** disable `model.c`'s independent byte-prefix
bound, introduced by `d4d2f1af`. The consumer does not read that metadata.
`8a05a009` removes this bound and truly restores whole-span clearing.
Even a single all-zero bank divisible by the window can contain multiple
layer planes; divisibility does not establish token-major layout. The
actual reset regression covers this counterexample. The reset row below
describes the restored behavior; the old 57ms figure remains historical,
and a measurement of the corrected current build is pending.

The historical **681.67 ms ModelOS vs 186.47 ms Strata** comparison is
withdrawn by the seventeenth audit; use E1 above and the
[floor table](../../docs/osdi/single-model-floor.md) with current dispositions.
The following costs describe earlier investigations and overlap; they must
not be summed to explain the current cold gap.
In particular, a wait contains kernels, copies and dependencies, and a
per-launch completion delta is not necessarily kernel execution time.

| Priority / difference | Strata: file and line, behavior | ModelOS: file and line, behavior | Cost and evidence boundary / next action |
|---|---|---|---|
| 1. CPU-share split and enable policy | **S `src/prefill/prefill.cpp:232`, `:1015`, `:3826`, `:3880`, `:3927`**: half-share bootstrap; quarter-EMA of CPU ns/CPU Expert and GPU ns/streamed GPU Expert; balance at **g/(c+g)**, clipped 5–90%. Eligible stable/pinned nonresident Experts with at most 8 tokens are sorted by `(tokens, expert)`. **The actual enable gate compares whole eligible-layer wall time per nonresident Expert**, alternating arms until three ratios, then probing the opposite arm every 29 eligible layers; the upper median of the last five shared/unshared ratios must be below one. The first eligible layer and allocation-cold observations are excluded. | **M `serve/offload/prefill.c:546`, `:1068`, `:1102`; `serve/offload/prefill-share.h:1`**: the old reversed formula and wrong denominator are repaired in `2b4f45f8`; half seed, quarter EMA, g/(c+g), stable fewest-token candidates and streamed-count denominator now exist. **Auto still gates on c < g, not Strata's whole-arm comparison.** Default is still fixed 450 for the requested control. | Historical fixed450 vs off: **648 vs 738 ms median**, 3 runs/arm, as recorded in the todo; this is not a measurement of the new repair. Example c=47.9 us, g=159 us gives 0.7685 rather than 0.2315, but the old g was wait/copy and cannot predict the new share or gain. **Next: port the actual runtime wall gate before calling this line-by-line Strata parity.** The advisor's simpler c<g description is not what this source executes. |
| 1. CPU/GPU join and what is timed | **S `src/prefill/prefill.cpp:3853`, `:4078`, `:4112`, `:4898`**: input D2H completes at routing sync, CPU runs asynchronously alongside GPU Experts. GPU event ends **before** joining the CPU future; only CPU output H2D/its consumers wait. CPU cost is pool work, GPU denominator is `n_stream - n_cpu`. | **M `serve/offload/prefill.c:195`, `:217`, `:225`, `:593`, `:637`, `:649`, `:1115`**: repaired H readback lifetime (`ead8e880`) and CPU work run after posting GPU work. New private CAB5 timestamps bracket GPU Expert work before CPU X join. CPU output H2D/Y acquire is in the compute stream immediately before combine; Expert CE has no CPU X dependency. | Old stale-input **714 vs 816 ms result is withdrawn**, not evidence of gain. Host regression checks pass the actual submit/segment/join functions; no new GPU concurrency/cost claim yet. New GPU `g` must be checked for valid timestamps before using it. The isolated CE overlap result below does not validate this CPU implementation. |
| 2. Remaining compute and kernel selection | **S `src/prefill/gemm.cu:1372`, `:1428`; `src/prefill/kernels.cu:2125`, `:2149`; `src/prefill/prefill.cpp:4606`**: native quantized shared/dense weights are dequantized to scratch then GEMM; streamed native Experts use grouped MMQ/gather where selected. CUDA library dispatch and shape/environment choices select the GEMM path. Dequantization itself is therefore not an OS-only extra. | **M `serve/offload/prefill.c:269`, `:280`, `:623`, `:627`, `:634`**: existing captured GPU modules, explicit dequant+GEMM for native dense weights, two explicit CUTLASS tile descriptions for BF16, grouped Expert gather/MMQ. No newly authored device code. Shapes, dispatch and number of host-enqueued operations need comparison, rather than assuming equal arithmetic implies equal cost. | Historical 270-prompt regression has **274 ms intercept + 0.105 ms/copy**; that intercept is a model of the complete wait, **not a pure kernel sum**. In g158, 6,486 launches/5,717 stamps span **506.295 ms**, with **378.821 ms** in completion gaps over 150 us; copy16_group alone carries 284.150 ms of gaps. Completion deltas include waits/intervening work; missing tail stamps prevent using span-minus-gaps as an exact kernel total. **Next: correlate actual GPU activity in the matched prompt interval, then compare classes/shapes.** |
| 3. Expert copy issue/order and overlap | **S `src/prefill/prefill.cpp:4559`, `:4569`, `:4606`, `:4722`**: H2D on a separate copy stream, wait only for the previous user of a ring slot; record copied event, compute waits on the last copied slot of its group. Stable pinned sources go directly to DMA; transient sources use host staging. | **M `serve/offload/prefill.c:157`, `:195`; `serve/gpu-native/src/dma.rs:80`, `:114`; `serve/offload/model.c:857`**: dedicated COPY(4) channel/runlist13, compute runlist0; two-half D/C semaphore ownership. Current Expert batches use **NONPIPELINED ordered** transfers with one final SYS release; the optional pipelined encoder exists but is not selected here. Each transfer currently repeats SET_OBJECT. | Prompt effective byte/wait ratios around **13 GB/s** include compute/dependency waits and are not a CE-only rate. Real spread Experts g90: **129,561,600 B / 2,653,822 ns = 48.821 GB/s**. Same-build block copies 44.360/49.756 GB/s; first-prompt real32-Expert probe only **3.394 GB/s**. Isolated dedicated-CE overlap: solo sum **31.972 ms**, paired **20.000/19.943 ms**, one sample/order. Thus hardware overlaps; ordering/state/contention inside a prompt remains unresolved. Compare methods on the same sources and active state; do not attribute the gap to PCIe bandwidth alone. |
| 3. Ring geometry and reuse | **S `src/prefill/prefill.cpp:350`, `:383`, `:405`, `:4559`**: ring size depends on prompt/layout, stage size at least the MMQ group; each slot carries used/copied events. | **M `serve/offload/prefill.c:375`, `:605`, `:613`; `serve/offload/prefill-share.h`**: 32 allocated slots, two halves of 16. `2b4f45f8` fixes inherited `(q%8)*16+i` addressing up to 128 slots and closes one group/segment so D/C reuse matches the actual allocation. | Concrete bounds/lifetime defect; host tests cover all indices and q−2 reuse. **No GPU performance result for the repair yet.** Earlier ring-width trials also changed ownership/state; their noisy totals do not settle the correct ring size. Do not expand the ring as a parameter sweep. |
| 4. Residency, cache capacity and adaptation | **S `src/core/expert_cache.cpp:297`, `:384`, `:418`, `:675`; `src/program/generate.cpp:17821`**: grow/shrink cache, queue slot fills, track resident table; admit at decayed use≥2 and gain≥1.5, largest gains up to swap budget, async between rounds. Prompt may borrow decode cache slots and refill them before decode. | **M `serve/offload/model.c:183`, `:269`, `:339`, `:426`, `:463`**: VRAM pool plus RAM Expert bank; explicit residency policy, same stated 7/10 decay, 96 largest gains and 1.5 admission margin; asynchronous moves with ownership/fences. Prompt counts resident vs copied Experts. No source evidence here of Strata's same cache-loan/refill capacity in the OS prompt. | Capture engine has **12,310 resident slots / 23.37 GiB**, borrowing **226 / 0.43 GiB** for prompt. Example OS Expert job first prompt copies **4,281,349,120 B / 2,113 copies** with 6,668 resident Expert hits. These are different prompt/cache histories; no causal residency gain computed. Fair comparison must count source bytes, resident hits and shape together, not just copy-call count. |
| 5. Request reset versus prefix/checkpoint reuse | **S `src/program/generate.cpp:15503`**: serve path recognizes conversation/message prefixes and restores reusable checkpoints; only new suffix is read. This is different from the distinct-prompt floor scene. | **M `serve/core/engine.c:280`, `:288`; `serve/offload/model.c:1110`, `:1523`, `:1632`**: per-request reset precedes batched prompt. The consumer ignored the producer cells/reserved field and still applied an inferred byte-prefix bound despite `b2ed2151`; `8a05a009` removes that bound and restores full reset spans. | Historical full reset: **464,517,508 B, about 57 ms** in retained reset profiling, outside `PREFILL_TIME` but inside HTTP TTFT. The reverted ~42.5 ms reset is **not a valid gain**. Captured Strata requests often reuse 47/52 or 67/72 tokens, so their 15–58 ms suffix reads cannot explain the independent-prompt 186.47 ms floor. Need producer-stated span/cell layout before reducing reset. |
| 6. PLE fetching and scheduling | **S `src/prefill/prefill.cpp:2742`, `:2764`, `:2767`, `:2881`**: batched PLE gather and a future for the next chunk; storage work can overlap a preceding chunk where there is one. **S `src/program/generate.cpp:17388`** publishes PLE history/stats. | **M `serve/offload/prefill.c:813`, `:1302`, `:1311`**: obtains PLE rows by post/poll/retire before first launch of the chunk, then PLE GPU work at layer1. Single short chunk has no prior chunk to hide its initial read. | Existing Expert job: `ple_ns` **13.35–13.67 ms** for 141–157-token prompts. This counter is row-fetch wall, not all PLE kernels. It is already inside total prompt and can overlap neither its own preceding absent chunk nor be added to total again. No matched Strata PLE-only measurement yet. |
| 7. Chunk size and layer loop | **S `src/prefill/prefill.cpp:2710`, `:2774`, `:2939`**: chunk planner/forced C, then LB..LE layers. Captured engine starts with `--prefill 512`; the 1024 constant at :222 is a **stream-all threshold**, not proof of a 1024-token chunk. | **M `serve/offload/prefill.c:1302`, `:1346`, `:1464`**: at most `MOS_PREFILL_CHUNK` rows per chunk (compiled geometry), all model layers per chunk; explicit multi-sequence path for a batch. | Retained OS prompts141–157tokens and captured Strata52/5new-token prompts all fit one chunk; changing max chunk cannot explain their difference. Long-prompt batching/shape equality still matters. No estimated short-prompt saving assigned. |
| 7. Routing readback and run/sync boundaries | **S `src/prefill/prefill.cpp:3798`, `:3853`, `:3859`, `:5183`**: IDs in host mapped storage/copy helper; synchronize compute per routed layer; optional activation D2H ordered before that sync. Final compute/copy stream waits. **Not** a single GPU-only prompt with no host route round trips. | **M `serve/offload/prefill.c:471`, `:1115`, `:1318`**: host reads routing after exact GPU ticket and activation H release; uploads descriptor list then posts each routed run; 48 routed layers plus final run = **49 runs** for one chunk. Descriptor upload/wait adds an OS operation at each run. | In existing first Expert prompt: **49 runs, 6,075 launches, 394 segments, 0.625 ms bind**, total649.296ms, wait574.480ms. These counters predate new ring/share repair. Strata's exact per-prompt launch/copy/sync counts are **not yet extracted**: capture contains graph replay as well as API launches; the 4,138-launch “busiest burst” is a whole request/decode burst, not a prompt. Host round trips alone do not establish a 270ms compute cause. |
| 8. First-token work: draft cells and cache return | **S `src/program/generate.cpp:17343`, `:17353`, `:17358`**: batched prefill integrates draft-KV/mtp prefill callback, then refills lent cache slots and syncs them before entering decode. | **M `serve/offload/prefill.c:1404`, `:1477`; `serve/core/engine.c:358`**: after each chunk, when draft mode is enabled, copy final residual rows to draft window, run draft prompt cells and wait. This is before returning from prompt, then final-token decode/sample produces first output. | Costs exist before first token on **both** sides; neither can be assumed absent. OS draft work is inside `PREFILL_TIME` while reset precedes it. No separated matched draft/refill number in these logs; do not move work beyond TTFT and claim equivalent prompt improvement without preserving decode state. |
| 9. HTTP/admission and first-token accounting | **S `serve/server.py:4978`, `:4994`, `:5020`**: admission/ensure-loaded, token IDs and sampling passed to engine.generate, streamed events emitted. Queue/load can be included in HTTP TTFT. | **M `serve/core/http-owner.c:1090`, `:1102`, `:1245`; `serve/core/engine.c:258`, `:285`, `:358`**: owner admits/batches prompt, reset, batched model prompt, token events/detokenization. `ROLE_FLASH_PROMPT last=271` is an input **token ID**, not 271ms or completion. | Existing `bench-flash-ce-expert-r1` serving: **5/5 requests, 640 tokens, TTFT p50 664.030 ms**, but one prompt's `PREFILL_TIME` is not HTTP TTFT. Current first-token event profile records a separate end boundary. No evidence that Python HTTP overhead accounts for OS's extra hundreds of ms; do not subtract unmatched admission/startup costs. |

## Retained evidence and limits

**E1 — valid fullr1 production rows**, retaken after advisor audit027f9991.
Raw job `/workspaces/modelos/jobs/bench-flash-full-r1-c1`, guest
`eval-boot.log`,5/5Requests640tokens, c1median435.903418ms; independent
oracle unavailable5. This is the valid batch confirmation, not a new run.
The old `bench-flash-ce-expert-r1` serving rows belong to the47withdrawn
garbled-output jobs; their649/577/559/565ms numbers and standalone source
probe are retained raw, excluded from the current E1 comparison. Fullr1
has no standalone32-Expert probe, so none is inferred for this build.

| tokens | total ms | PLE row-fetch ms | run wait ms | launches | copies | bytes | segments |
|---|---:|---:|---:|---:|---:|---:|---:|
| 157 | 450.303 | 15.360 | 427.112 | 6324 | 1817 | 3,723,648,000 | 592 |
| 157 | 410.741 | 13.873 | 389.102 | 6258 | 1172 | 2,373,898,240 | 526 |
| 153 | 391.930 | 12.225 | 372.202 | 5933 | 1149 | 2,323,717,120 | 492 |
| 141 | 377.528 | 11.678 | 358.460 | 6177 | 1231 | 2,585,175,040 | 512 |
| 154 | 414.156 | 10.003 | 395.943 | 6926 | 2858 | 5,801,661,440 | 721 |

These copy counters mostly cover streamed Experts; Strata's CUPTI complete
copy bytes include all kinds over generate-to-first. Kernel activity union
cannot be recovered from ModelOS PF0 phase completion timestamps; see
[prompt-envelope-r1.md](prompt-envelope-r1.md) for actual paired envelopes,
missing-start evidence and the cold-occurrence Strata unions. The later
[fullr2](full-r2.md) is360.220513ms/100.834300tok/s, with output and dispatch
limits; old garbled24.96ms/token is no longer a decode-regression baseline.

**E2 — dedicated-engine overlap**, job
`/workspaces/modelos/jobs/bench-flash-ce-overlap-r2`: one untimed warmup, then
one sample per arm/order. Solo compute12.206767ms + copy19.765305ms =
31.972072ms; paired20.000208/19.942580ms, submission offset below0.3us,
all probe rows status0/pending0. Whole serving in this job completed0/5 due
to the then-unrepaired CPU handoff cycle; **there is no serving improvement
number from E2**. This establishes the engine mechanism, not prompt overlap.

**E3 — Strata capture**, job
`/workspaces/modelos/jobs/bench-strata-capture-1794515318174973043`:
`strata/engine.log`, `strata/closed-harness.jsonl`, `kernel-capture/cupti-*.jsonl`.
Engine log records12,310resident Experts,226 borrowed slots, first cold
52-token read3498ms, then repeated conversations reading only5new tokens
(18/18/42/15ms, and48ms for47reused+5new). Closed-harness production128/128B1
reports last_ttft0.0598s. These are not the fair distinct-prompt floor.

The two CUPTI JSONL files contain14960`launch` records, all carrying the
uninformative `phase=startup`, **164086 GPU kernel activity records**, 15789
GPU copies and300graph launches over the whole captured process. Counts
include startup, warmups, serving and decode. Runtime and driver callbacks
can describe the same copy; graph replay GPU work is not counted by adding
API launch callbacks. A valid class comparison must first correlate request
and prefill completion boundaries and then count GPU activities once.
`compare.py`'s gap/busiest-burst heuristic does not do that. No new run is
needed merely to replace this ambiguity with a guessed prompt count.

## Work order from the comparison

Implementation update after publishing this comparison: `f52aa2aa` ports
Strata's actual whole-layer gate, with two alternating timestamp pairs from
before routing readback to after CPU output H2D/before combine. The ratio
median uses integer ppm instead of floating point; the first eligible layer
is excluded and layer order rejects cross-chunk pairs. It also removes the
incorrect c>=g veto from the balancing helper. This completes the missing
runtime mechanism identified in the first row; GPU validation and the A/B
remain pending. The table's historical measurements are unchanged.

1. Finish exact CPU-share runtime parity: the balance/selection/concurrency
   repair is published; port the whole-arm wall gate and exclude cold
   observations. Check only these changed mechanisms, then the requested
   same-build 3+3 against450; report output differences without an identical
   token gate. No new A/B was launched before this comparison.
2. Separate matched GPU activity, waits and PLE. Use retained Strata request
   markers and graph activity first; isolate the most expensive existing
   kernel/dispatch class that differs, without writing a GPU kernel.
3. Correct prompt copy ordering/state after CPU policy is settled. Retain
   source bytes/state boundaries and distinguish effective prompt throughput
   from CE-only bandwidth. The optional copy-method probe remains unrun.
4. Reset needs producer-backed layout; the reverted quotient is not usable.
   Activation/native residency work retains its existing owner/fences.
5. Run full c1/c4 confirmation once after the fixes. None of the numbers in
   this document is a new full-floor result.

## Capture audit after the first CPU-share build

`tools/offload/capture_activity.py` (`f5ffaa93`) reads GPU activity records,
not launch API callbacks. Without explicit `--start-ns` and `--end-ns`, its
output is labelled **whole capture, not a prompt**. It includes graph replay,
merges overlapping stream intervals, computes copy/kernel intersection, and
reports malformed input. Boundary-crossing copy intervals do not receive
invented proportional byte counts. Its CPU regression tests these cases.

On the retained capture, the parsed GPU kernel count is164086, kernel union
1045.984ms, copy union1238.171ms, intersection2.473ms. Copy bytes across all
kinds total35,276,154,168B (H2D33,255,522,860B). These are whole-process totals,
**not one prompt's cost or prompt overlap ratio**. One malformed/truncated
`gpu_kernel` line at cupti-267.jsonl:481526 is reported; it is retained, and
its missing interval is not reconstructed. The derived JSON is
`/workspaces/.agent-state/lanes/ws/dma/strata-capture-activity-r1.json`.

The absence of batched prompt work is now source-backed, not merely an
uncertain timestamp window:

- S `src/program/generate.cpp:802` defaults `short_read=64`; `:14519` chooses
  verify windows for each text segment no longer than that threshold;
  `:15586`/`:15603` dispatch to `read_windows` instead of `read_part`/`sp.run`.
- Captured engine.log:76 reads52tokens, then :83 onward mostly5-token new
  suffixes with checkpoints reused. Both fit the short path. Parsed GPU
  activity and launch names contain **zero GEMM, MMQ, gdn_chunk, dequant or
  prefill-named kernels**; the work is dominated by quantized verifier/decode
  kernels and graph replay. Only149 kernels have graph0, largely early
  fused-GR setup, rather than thousands of batched prompt kernels.
- M `serve/core/engine.c:192` also selects short reads at64. The OS standard
  five distinct prompts are142–158tokens and its actual batched chunks are
 141–157rows. This policy agrees on the threshold; the old capture exercised
  a different side of it. The official Strata distinct-prompt floor uses
  `bench/corpora/flash-sharegpt-5.jsonl`, not that old capture's reused chat.

Thus this capture cannot provide the requested matched batched-kernel class
comparison. A later instrumented run of the **existing distinct-prompt
scene** would supply the missing row; another busiest-burst heuristic would
not. Instrumented timing would remain separate from the official floor.

The first new CPU-share build succeeded (actual guarded Flash translation
unit compiled), but job `bench-flash-share-strata-r1-auto-ab-1` failed at
activation before any prompt: `ROLE_FLASH_HTTP_LOAD_ERROR status=-22`.
Producer `c368dd1c` put inferred cells in the fifth `mos_data_span` field,
which is **reserved**. Both M `serve/offload/data-image.c:21` and
`data-input.c:26` reject nonzero reserved fields. This is a producer/ABI error,
not a CPU-share timing result; no A/B number or gain exists yet. The owning
lane has the exact correction request. The validators must remain intact,
and full reset from `8a05a009` stays until actual state geometry is supplied.

Producer follow-up: Flash lane's `4da838ec` restores a literal zero in the
reserved field. DMA's `serve/hw/strata-data-abi-test.py`
(`415b3216`/`47e0816d`) executes the actual producer on a whole65536B zero
bank with8192cells, compiles its header against actual loader types, and
runs the actual `mos_data_image_start` function. Correct output is accepted;
an intentionally nonzero reserved field remains rejected. The first test
fixture compile lacked platform integer typedefs; `47e0816d` fixes the
fixture and the final test passes, including after `4da838ec`. No loader
validation was relaxed. CPU A/B resumes under `share-r2` job names, retaining
all r1 artifacts; this is still pending measurement, not a performance gain.


## Current implementation after the 23:20 advisor update

The target now compares medians: Strata about213 ms;186.47 ms was its fastest
of five prompts. Earlier rows preserve their original code/measurement epoch.
The following updates supersede their pending-status descriptions:

| Difference | Current change | Evidence boundary |
|---|---|---|
| Grouping metadata in host RAM | `aeec28b7` publishes slots, sources, identity and bounds to a private VRAM mirror, following Strata4030/4199. | Affected TTFT421.694764 vs488.900202 ms, one five-request scene each; CPU sharing/traffic also changed. [Report](group-tables-r2.md). |
| Reset on first-token path | `24636ab2` prepares full reset before initial Ready and after the last drained Request, with true pending fence/reuse semantics. | Actual foreground reset0.202–0.216 ms vs56.91–60.62 ms; affected TTFT434.036154 vs509.666641 ms, not a pure reset-only or final-floor gain. [Report](reset-idle-r1.md). |
| Parallel GEMM and ring last-reader boundary | Original cuBLAS producer/reduction,336 operations per prompt; ring reuse after the original gather reader. | Both execute on GPU, but their individual affected scenes show no serving gain. Reports retain output differences and elapsed-pair boundaries. [GEMM](parallel-gemm-r1.md), [ring](ring-reader-r1.md). |
| QSA step records in host RAM | Strata2932–2936 uploads `steps_dev`; `9053f269` places our records inside the existing published VRAM prefix, same two copies/LIST fence. | Actual scene5/5/640; TTFT439.404819 vs434.036154ms, functional with no demonstrated serving gain. [Report](qsa-steps-r1.md). |

After reset-idle-r1, the mean prompt still has170.220172 ms outside PLE and
paired Expert wall. The latter includes copies/dependencies and CPU-join
separation; neither that remainder nor an old completion gap is a pure
kernel sum. Continue by the remaining source differences, not a new sweep.


Current follow-through: [immutable run cache reuse](run-cache-r1.md) keeps
first-root global refresh after LIST while suppressing subsequent immutable
instruction/constant refresh, with all data/SYS/R/D/C and both tickets kept.
Affected PF0 TTFT399.454696 versus438.709393ms, five requests each; CPU sharing,
traffic and outputs also differ, so39.25ms is not an isolated cache cost.
The latest paired-wall remainder150.026587ms is not a pure kernel sum or a
complete all-layer partition (one fourth-prompt wall layer is unpaired).
The next [copy-free group chaining](resident-chain-r1.md) preserves Expert
order/grouping rather than repeating the old resident-prefix reordering arm.
Host/transport checks pass; GPU result is pending. Full c1/c4 remains later.


The copy-free groups now execute on original-order chains even with
resident_prefix0: actual43–140 chained groups per prompt, affected PF0
TTFT373.418838 versus399.454696ms, with CPU share/traffic/output differences
([report](resident-chain-r1.md)). This is not the old resident-prefix reorder
arm. The [direct GEMM default](direct-gemm-r1.md) now retires automatic
parallel producer/reducer dispatch after its lack of a demonstrated serving
gain; original captured parallel ABI remains diagnostic. Host/default and
original CUTLASS checks pass; the next ordinary PF0 result remains pending.
