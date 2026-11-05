# Strata baseline — resident-expert target

**Diagnostic history, excluded from plan v2 final tables.** The frozen setup,
boundary and order are in [the coordinator's plan](plan.md). All earlier rows
below guide implementation and must be rerun with the shared launcher, quiet
host and in-ModelOS HTTP/tokenizer before final tables.

Completed HTTP rows use packaged Strata 0.1.45.3 (`586dc5e`), stock Linux
6.12.113/NVIDIA 615.78.08, RTX 5090, 24 vCPUs. NVFP4 rows use GPTQ
NVFP4 experts/native dense/FP8 PLE; IQ3_S rows use public mixed IQ3_S
experts/dense, IQ4_NL PLE, production Q2_0 MTP with the CJK draft subset.
All use INT8 KV and top-10 routing. The boundary is production chat HTTP/SSE
over host TCP/QEMU user networking, including tokenization, with the common
SGLang SSE-comment-compatible client. Inputs include chat-template IDs;
every request passed its actual requested-output-ID gate. Output throughput
uses full cohort wall time, including prefill/network. Input prefill rate
excludes reused IDs and divides by summed production prompt_ms; HTTP input
rate uses full cohort wall time. TTFT ends at first nonempty content/reasoning.
Fresh guest, one 64/16 warmup, production prefix reuse retained; individual
observations, not uncertainty estimates. All performance rows have four slots.

| Guest GiB; placement; slot/max context | Input/output; C | HTTP output tok/s | Input prefill / HTTP tok/s | TTFT P50 s | Disk GB/request | Disk busy GB/s | Initial expert VRAM/RAM/file GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 32; old auto; 64K/262K | 2048/16; 4 | 1.136 | — | 34.91 | 33.85 | 2.736 | 15.28 / 21.00 / 27.0 |
| 32; old RAM20; 64K/262K | 2048/16; 4 | 1.211 | — | 31.67 | 34.51 | 2.762 | 15.28 / 20.00 / 28.0 |
| 32; old auto; 8K/262K | 2048/16; 4 | 1.397 | — | 27.73 | 29.64 | 2.789 | 18.67 / 21.00 / 23.6 |
| 52; resident; 8K/8K | 2048/16; 4 | 8.558 | 1188.90 / 1095.39 | 5.165 | 0.000301056 | 0.008137 | 21.90 / 42.56 / 0 |
| 52; resident; 8K/8K | 128/128; 1 | 83.853 | 287.19 / 83.85 | 0.458 | 0.005361664 | 0.089361 | same initial allocation |
| 52; resident; 8K/8K | 128/128; 4 | 127.175 | 324.63 / 127.17 | 1.096 | 0.000156672 | 0.005222 | same initial allocation |
| 32; UD-Q3_K_XL resident rejected; 8K/8K | startup, no tokens | — | — | — | — | — | 22.59 / needs 29.40, available 27.69 / forbidden |
| 32; pre-reboot IQ3_S resident; 8K/8K | 2048/16; 4 | 8.789 | 1179.66 / 1124.95 | 5.049 | 0.000292864 | 0.004307 | 23.38 / 23.89 / 0 |
| 32; pre-reboot IQ3_S resident; 8K/8K | 128/128; 1 | 120.789 | 532.22 / 120.79 | 0.252 | 0.009121792 | 0.099150 | same initial allocation |
| 32; pre-reboot IQ3_S resident; 8K/8K | 128/128; 4 | 179.085 | 579.71 / 179.08 | 0.650 | 0.000143360 | 0.006516 | same initial allocation |
| 32; post-reboot IQ3_S resident; 8K/8K | 2048/16; 4 | 7.404 | 984.64 / 947.77 | 6.410 | 0.000307200 | 0.006400 | 23.38 / 23.89 / 0 |
| 32; post-reboot IQ3_S resident; 8K/8K | 128/128; 1 | 122.739 | 554.59 / 122.74 | 0.242 | 0.011882496 | 0.135028 | same initial allocation |
| 32; post-reboot IQ3_S resident; 8K/8K | 128/128; 4 | 192.069 | 564.56 / 192.07 | 0.607 | 0.000141312 | 0.007437 | same initial allocation |

The post-reboot IQ3_S rows refresh the unchanged packaged engine after the
host's repeated failed NVIDIA probes were masked. Shapes, precision and placement
match the earlier IQ3_S rows; all expert-file deltas remain zero. Long-prompt
throughput decreased while short-prompt throughput increased. These individual
observations do not isolate the probe loop's causal effect or establish an OS gain.

The disk tier is the approved g485-local image through virtio-blk,
`cache=none`; all model components use it. Disk bytes are guest block sectors,
not physical NAND traffic, and cover slightly wider observer brackets.
Busy-time rate differs from wall-time rate; C4 attribution is a cohort mean.
Expert allocations exclude dense/KV/MTP/scratch; file-tier experts may be
cached by Linux. The first three rows record the old default/disk-expert placement,
which Q53/Q73 rejects. The resident control uses a 2048-token prefill chunk
and keeps all 455 lendable experts backed in RAM; RAM includes those mirrors,
so VRAM and RAM allocations overlap. Expert-file read deltas are zero in all
three resident cells. Further disk-expert tuning is stopped. These rows do not
establish an OS advantage or a same-shape comparison with llama.cpp.

The new target keeps every routed expert in VRAM/RAM; disk holds cold n-gram
rows only. First run the unchanged NVFP4 engine with enough guest RAM, then
public mixed 3-bit GGUF at 32768 MiB, falling back in bit width only if resident
placement fails. Production Strata supports these GGUF experts; preparation
uses its existing pack/MTP tools. The required HTTP shapes are 2048/16 C4 and
128/128 C1/C4. Output throughput, engine input-prefill throughput, HTTP input
wall throughput and TTFT have distinct boundaries. Cells require exact actual
output counts and no runtime expert-file reads. Both systems use the same
HTTP client and long numbered-output prompts; the old rows above used their
original prompts and cannot quantify the matched cost of disk.

Quality uses the preserved BF16 rendered IDs and EOG exclusions at HTTP C1,
batch disabled: integer QA accuracy and exact-token agreement are reported
separately. Exact agreement is sensitivity, not a quality failure rate.
The resident NVFP4 quality run scores 12/12 integer QA; full-generation token
agreement is 3/12 for QA and 5/12 for general generations, with actual 8/16
output IDs respectively. This is HTTP C1, batch disabled for hard EOG bans,
with the same BF16 rendered IDs. It does not certify C4 bitwise agreement.
The UD-Q3_K_XL row is a startup capacity result, not an HTTP measurement:
packaged engine, mixed UD experts/dense, Q4_0 PLE, production Q2_0 MTP with
the shipped CJK subset, INT8 KV; four 8K slots, max-context 8K, prefill 512,
32768 MiB, no swap. The whole complement does not fit; the resident gate
rejects its soft disk-expert fallback before any request, so no throughput or
quality follows. Continue with public IQ3_S at the same resident-only gate.
IQ3_S fits at 32768 MiB with prefill 512: all 225 lendable slots are backed
in RAM, and every measured expert-file delta is zero. Its HTTP C1/B0 quality
passes the same 8/16-output gates: QA 12/12, full-token agreement 1/12 for QA
and 7/12 for general generations. This is a complete-pack comparison, including
the changed dense/PLE formats, not an isolated expert-bit-width experiment.

A separate source-built CUPTI run passes the actual HTTP output gates and
complete prefill/decode route coverage; the source quality control also scores
12/12 QA. Outside the union of CUPTI-visible GPU activities is 26.95% at
2048/16 C4 and 14.20% / 20.99% at 128/128 C1/C4. These include observer effects
and are not packaged-baseline latency or an OS gain. Known GPU waits remain
inside that union and are reported separately. The account normalizes to each
request/committed output token; CPU/scheduler, tokenizer, socket writes, DMA,
block bytes and prefetch/exchange counters overlap. Logical expert file routes
are zero. DMA bytes omit mapped host loads/custom-copy traffic; socket API time
does not isolate TCP. These limits prevent an additive tier-time or OS-win claim.

Mapped staging roles come from the existing production allocations. Named CPU
publications feed the journal; exact device-output spans are excluded only from
the CPU-write check, while full snapshots retain their actual bytes. An unmarked
CPU neighbor on the same page still rejects capture.

Native migration has component gates for journaled host-bank capture and
concurrent read-only virtio-blk, captured immutable bank references, file-offset
Image extents and pinned ring-0
production NVFP4 expert computation. The low-bit bridge links unchanged IQ
AVX2 gate/up, IQ4_NL down and Q2_0 down/ActQ production code, covering the
accepted pack's seven format pairs (including nine Q2_0-down layers and the
IQ4_XS gate/up layer). Scratch is reserved and aligned before the FPU section.

| CPU component boundary | Same-object Linux/ring-0 CRC gate |
| --- | --- |
| Seven actual format pairs, one real expert per pair, synthetic activation widths 1/8; no GPU/TCP/LLM tokens | 14/14 pass |
| Same jobs through two pinned kernel workers, two batch epochs (14 then 3 jobs), 1-GiB guest; no GPU/TCP/LLM tokens | 17/17 pass |
| Instance tier lookup of Image RAM experts and captured verify activations, seven format pairs at widths 1/8, 32768-MiB native guest; no GPU compute submission/TCP/LLM tokens | 14/14 pass |
| Production coordinator, captured layer 47, six activation rows, top-10; IQ3_S, 32768 MiB, GPU plan off, no GPU compute submission/TCP/LLM tokens | Full CPU-contribution CRC matches same-object Linux control |
| Closed source-engine verify capture, IQ3_S, 32768 MiB, four slots, 64/16 C1 plus warmup, no TCP | 32/32 actual output IDs; one 8-token graph with pre/post state and 48 plan bindings, no file-tier experts |
| Production coordinator/math on Linux and ring 0, captured layer 47, eight rows, top-10, IQ3_S, 32768 MiB, graph copy plan; no GPU compute submission/TCP/LLM tokens | Meaningful plan fields match source capture; CPU CRC matches across Linux/ring 0; A/B publication passes |
| Native copied verify graph, IQ3_S, 32768 MiB, eight fixed graph-input rows, fixed PLE, no prefill/TCP/request-token gate | Blocked: local-memory context check failed before the first CPU ring; graph did not drain; no qualified native outputs |
| Corrected native verify graph, IQ3_S experts/IQ4_NL PLE, 32768 MiB, eight fixed input rows, fixed PLE, no separate prefill/TCP/request-token gate | 48 live GPU route/production CPU dispatch steps; verify IDs 8/8 match source; independent GPU completion and RM release pass |
| Production PLE hash/IQ4_NL decoder and host staging, same Linux objects, captured eight-row/one-row inputs and actual history; no native GPU/TCP/request-token gate | PLE bytes match source at 81,920/10,240 bytes; active one-token position/step fields match source |
| Native graph with cold IQ4_NL PLE, IQ3_S experts, 32768 MiB, eight fixed input-token rows, no separate prefill/TCP/request-token gate | 128 rows regenerate all 81,920 PLE bytes exactly; guest virtio reads 77,824 B in 128 requests during this graph; verify IDs 8/8 and GPU drain pass |
| Native greedy continuation, IQ3_S experts/IQ4_NL PLE, 32768 MiB, four vCPUs/two CPU workers, C1; imported 56-token prefix, eight prompt tokens remain; MTP off, frozen placement, no TCP/full native prefill | 16/16 output IDs match Linux source; 23 live self-commit windows, cold PLE per window, GPU drain and RM release pass |
| Initialized source capture, IQ3_S/IQ4_NL, 32768 MiB, four slots, 64/16 C1 plus warmup, token-ID pipe without TCP; observer only | 32/32 actual output IDs; six complete snapshots; typed initial model ownership and resident expert-map gates pass |
| Full native prompt and greedy output, IQ3_S/IQ4_NL, 32768 MiB, four vCPUs/two CPU workers, 64/16 C1, no TCP; serial T1 graphs, MTP off, frozen placement | 64 prompt IDs consumed from position zero; 16/16 output IDs match Linux source across 79 live self-commit windows; GPU drain and RM release pass |
| Production Strata HTTP/tokenizer over native token TCP, IQ3_S/IQ4_NL, 32768 MiB, repeated 64/16 C1, serial T1, MTP off | First request: 16/16 IDs match source. Second: rejected before GPU submission by stale handshake counters; no qualified repeated-request or performance result |

This fixes the AVX2/no-gather/no-VNNI policy on both sides. Singleton gate/up
uses production exact rows where supported, and the production multi-token
entry for IQ4_XS. It does not reproduce every packaged-engine ISA/dispatch
choice or certify complete-model parity. Expert bytes are read from the
existing local image through immutable extents; no second model fixture is
kept. The kernel pool compiles Strata's packed-head and epoch-CAS claim methods
verbatim; kernel waits and pinned threads replace its process thread adapters.
The batch fence drains every worker before buffers can be reused. This covers
whole-expert jobs, not Strata's row-partition planner. The production routing
and expert-grouping function now runs on a pinned ring-0 coordinator. TLS
containers belong to its Instance; allocator and worker-wait callbacks leave
and re-enter the FPU section. The CPU component preserves zero GPU-resident
rows with the GPU plan disabled. It uses fixed AVX2/no-gather/no-VNNI expert
kernels and fails closed on unported optional peer/file helpers; this is not
packaged-engine optimization parity. Live GPU-plan publication, graph handoff
and the complete low-bit HTTP Engine remain unported. Real-engine segmented capture now passes three complete checkpoints and the
actual 16-ID gate for each of a warmup and a measured 64/16 C1 request: source
Strata IQ3_S at 32768 MiB, four 8K slots, native token-ID pipe without TCP;
recording size 4.33 GiB. This is capture correctness, not serving performance.

| Captured main-expert placement; source IQ3_S, 32768 MiB, four slots, 64/16 C1 + warmup, no TCP | Result |
| --- | --- |
| Actual output-ID gate; complete checkpoint/tier-map admission | 32/32 IDs; 48 layers × 512 experts; RAM 12484, VRAM 12317, including 225 mirrors; disk/unknown 0 |

The production source exports resident addresses, slots and per-layer layouts
without requesting blobs, prefetches or admissions. Image compilation binds each
RAM/GPU span to a recorded allocation. Instance creation copies the immutable
initial map into caller-owned mutable residency; layer/expert lookup borrows a
WB RAM alias through the live backing owner. The pool fence precedes unbinding
and RM release; live admissions and evictions are not implemented yet.
This is main-model metadata admission, not native routing or serving.
| Native component boundary | Allocations / GPU mappings / channel objects | Result |
| --- | --- | --- |
| 32768 MiB, IQ3_S image, no TCP/compute submission/token gate | 573 / 557 / 41 | restore and doorbell lookup pass |

The native component restores fixed-VA GPU mappings and production channels. Immutable file pages pass their recorded hash before copying;
151070 merged-transfer endpoint pages pass alias readback (not a full GPU-byte
readback). With the CPU-bank option, immutable-reference metadata binds one existing
RAM expert per format pair and the captured verify activation to their restored
WB aliases. Native workers compute before releasing the RM client; their batch
fence protects all borrowed Image buffers. The same-object Linux control uses
the same restored bytes. This does not exercise live routing or a GPU doorbell.
The RM context is released after this component gate. Boundary: IQ3_S captured
image, ring 0 without user mode, no TCP, GPU compute submission or LLM token
gate. Persistent serving lifetime, production placement and live CPU/GPU handoff
remain unqualified. Direct physical NVMe-to-GPU DMA would need
another passthrough device: g485's root NVMe stays behind virtio.

The closed capture includes fixed inputs from Strata's existing CPU PLE gather,
materialized before the pre-image. Native fixed-input GPU execution and cold
PLE I/O now have component gates. Full native prompt prefill and continuous greedy decode pass a 64/16 C1
token-ID gate. HTTP remains unqualified. The bounded production
watchdog allowance covers observer snapshots only; GPU layer waits stay active.
The Image admits mapped RAM GPU aliases, and the production dispatcher exposes
its existing mode-1/2 plan buffers and publish/fetch-complete hooks. External
DMA mode is rejected pending its adapter. No GPU result is substituted for live
execution. Native plan publication passes with the same-object Linux CPU CRC and captured
plan fields. The GPU is not submitted by that component; live graph execution
remains a separate gate.

The live-window adapter copies original commands and follows only their QMD
dependencies to observe a separate GPU completion word. The Instance services
GPU-produced activation/routing buffers with the existing production CPU
dispatcher and publishes its plan and CPU-completion flags on pinned kernel
threads. Recorded model-buffer writes are excluded. The first live attempt
omitted context setup published on other streams sharing the CUDA context,
including its final shader-local-memory backing and size. The shared-context
selection and per-channel queue replay are corrected and compile. A stock
Linux 6.12.113/NVIDIA 615.78.08 guest passes an exact FP32 32x32 ATen/cuBLAS
matmul gate (8192 MiB, four vCPUs, no TCP/LLM tokens); the corrected native replay passes its eight verify-ID gate.
Guest serial output retains Xid channel/method diagnostics. After a guest fault,
VFIO teardown precedes real PCI-vendor checking and a separate stock CUDA
health guest, with the GPU lock released between guests. A guest Xid alone
does not create a shared stop; vendor 0xffff or failed CUDA health does.
This is not a native serving or performance result.

The IQ3_S PLE precision label is corrected from Q4_0 to IQ4_NL (GGUF
type 20); model bytes and prior measurements are unchanged. Preparation now
uses the production GGUF parser instead of guessing PLE precision. The native
verify gate keeps fixed input tokens/state and precomputed PLE, while its GPU
produces routing/activations and its ring-0 CPU workers compute live experts.
It is not a full request, serving benchmark or OS advantage.

The next adapter links the production n-gram translation unit and keeps only
its hash and IQ4_NL decoder. The Image owns validated table extents; the Instance
owns predecessor history, row IDs and read scratch. It poisons captured PLE
inputs, reads cold rows through virtio without the page cache, and gathers
after layer-zero plan publication before releasing that layer's CPU flag.
The production reader's row cache, deduplication and prefetch workers remain
unported; the direct-read graph gate passes, not a tuned comparison. Read bytes
are guest virtio traffic during the gather, excluding Image restore and not
physical NAND bytes; they are not full-request disk attribution.

The next capture selects a one-token window at a nonzero position and records
the engine's predecessor history, QSA geometry and actual self-commit policy.
This supplies the typed state needed to port the existing input-staging and
commit path. GPU kernels and placement policy remain production code; this
capture does not itself qualify continuous native generation.

The one-token source capture passes 32/32 actual request-output IDs at 64/16
C1 plus warmup, four slots, IQ3_S/IQ4_NL, 32768 MiB, token-ID pipe without TCP.
Its selected graph starts at position 56, inside prompt prefill, and includes
the engine's one-token state commit. It is not itself a generated-token gate.

The continuation adapter compiles the production QSA step function verbatim,
stages positions with the existing host layout, and uses the copied self-commit
graph. It imports the first 56 tokens' state, then consumes the remaining prompt
IDs and feeds back only live GPU predictions. Each window regenerates cold PLE
rows using Instance history. Reference IDs are read only for final comparison.
The gate passes 16/16 live output IDs after this imported prefix through 23
self-commit windows; it does not qualify full native prefill or TCP. MTP and adaptive placement are absent,
and CPU/reader optimization parity remains incomplete; no throughput or OS
advantage follows from this functional continuation.

Fresh-Instance capture now records allocation ownership from the engine's public
CUDA allocation calls and its existing elastic VMM map/unmap operations. A
separate optional initialized checkpoint follows production one-token graph
creation, before prompt execution. This separates model data from closed-driver
graph/QMD/program heaps; it does not reset those heaps by GPU-address heuristics.
The overlay compiler now keeps exact changed subranges of those initial model
allocations and reuses their original page/file references. It preserves
partial-page neighbors and rejects object-lifetime or expert-placement changes;
later scratch objects retain the selected snapshot, with no invented zero
initializer. Driver journals exclude model-owned ranges, including their RM
CPU aliases. The full-prompt mode starts at position zero with empty n-gram
history and consumes the complete prompt through the existing one-token graph,
then feeds back live GPU predictions. Its first cold-PLE CRC is derived with
the production Linux hash/decoder; request reference IDs remain comparison-only.
The full native prompt/output gate passes 16/16 actual outputs at 64/16 C1.
This serial functional path still
lacks chunked prefill, MTP, adaptive placement, reader/CPU optimization parity
and HTTP; it supplies no throughput or OS advantage.

The TCP adapter now retains the restored RM context, serializes one live
Request, resets only initialized model ranges between requests, and preserves
live channel cursors. It streams actual GPU predictions through the existing
ModelOS binary framing and retires native CPU workers after each drained graph.
An external gateway reuses the pinned production Strata tokenizer, chat template,
Service and HTTP/SSE handler. Its repeated 64/16 C1 gate uses the same SGLang
client and checks native IDs against the Linux source; that gate is queued.
Gateway execution is outside the kernel-only inference boundary. Continuous
batching, Rust object-core integration, MTP and optimized prefill remain absent;
this adapter is not an optimized serving or OS performance result.

The first HTTP attempt exposed counters that were zero in both recorded
checkpoints and therefore absent from the sparse model reset. After a completed
request they held the final layer epoch. The serial adapter now resets this
production per-window handshake after the prior GPU drain and CPU join, before
checking request admission. Channel cursors remain live. Repeated HTTP validation
and the first 128/128 C1 measurement are queued together. Subsequent shapes use
separate guests, releasing the GPU lock between them.

The first cost account records model-reset time, graph wall intervals, host
doorbell waits, production CPU dispatch, cold PLE gather and its virtio bytes,
TCP send calls, and production tokenizer encode calls. GPU-active time is not
yet measured: graph wall includes waits on CPU/PLE and overlaps their timers.
These intervals must not be added or called an outside-GPU fraction. The
HTTP input rate and input-to-first-native-token rate have distinct boundaries;
the latter includes reset, binary TCP and first-output work.

First ModelOS HTTP measurement: production Strata tokenizer/template/HTTP-SSE
frontend in an external gateway, the same SGLang client, IQ3_S/IQ4_NL, INT8 KV,
32768 MiB and RTX 5090. Native uses four vCPUs/two production CPU workers,
serialized T1 graphs, full prompt, frozen resident experts, no prefix reuse or
MTP. Linux uses the packaged optimized engine and 24 vCPUs; optimization parity
is absent. Rates include prefill, decode, tokenization and TCP. The native
128-output gate checks actual ID count; the preceding repeated 64/16 gate
checks 32/32 exact IDs against Linux and retires both Requests.

| HTTP boundary | Output tok/s | HTTP input tok/s | Input-to-first-native-token tok/s | TTFT P50 s | Guest disk MB/request | Gather MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ModelOS, 128/128 C1, serial T1, no MTP | 2.445 | 2.445 | 4.907 | 26.088 | 2.404864 | 0.921 |
| ModelOS, 128/128 C4, serialized T1, no MTP | 2.467 | 2.467 | 4.912 | 103.831 | 2.404352 | 1.131 |
| ModelOS, 2048/16 C4, serialized T1, no MTP | 0.03812 | 4.879 | 4.915 | 1046.770 | 18.892800 | 1.060 |
| Linux Strata, 128/128 C1, production optimizations | 122.739 | 122.739 | not this boundary | 0.242 | 11.882496 | 135.028 busy-time rate |
| Linux Strata, 128/128 C4, production optimizations | 192.069 | 192.069 | not this boundary | 0.607 | 0.141312 | 7.437 busy-time rate |
| Linux Strata, 2048/16 C4, production optimizations | 7.404 | 947.769 | not this boundary | 6.410 | 0.307200 | 0.006400 busy-time rate |

ModelOS is 98.0% below the Linux output rate. Its single request takes
52.345 s: copied-graph wall intervals total 52.307 s, host waiting for GPU
doorbells 40.429 s, production CPU dispatch 8.307 s, and cold PLE gather
2.612 s. These overlap and are not additive or a GPU-active/outside-GPU split.
The Image reset costs 16.033 ms, TCP send calls 4.160 ms, and production
tokenizer encode calls 0.059 ms. Native input-to-first-token includes reset,
binary TCP and the first output, not pure GPU prefill. Native gather rate is
virtio bytes divided by gather wall (hash, reads and decode), not the Linux
disk busy-time rate or physical NVMe bandwidth. All expert weights remain in
RAM/VRAM; RAM-to-VRAM bytes and GPU-active time remain unmeasured. No OS gain.

The trimmed build disables HIGH_RES_TIMERS with HZ=250. Thus the adapter's
50–100 microsecond sleeps can wake at four-millisecond tick boundaries. A
separate build flag enables the existing kernel high-resolution timer path
without changing compute code. This correction is pending measurement; C4
first runs the same existing build as C1. Neither timer tuning nor the
production optimizations missing here would establish an exclusive OS benefit.

The same native build at 128/128 C4 passes all 512 requested actual output
IDs and retires all four measurement Requests after its two exact 64/16
qualification Requests. It reaches 2.467 output tok/s, 98.7% below Linux
192.069, with TTFT P50/max 103.831/181.635 s. These are four concurrent HTTP
requests serialized by the current adapter, not a GPU batch. Mean native
request time is 51.853 s, doorbell wait 40.288 s, CPU dispatch 8.464 s, and
PLE gather 2.127 s; their intervals overlap. The unchanged-build 2048/16 C4
row is queued next. The binary socket timeout now scales with bounded request
length so this deliberately slow prefill can finish; GPU deadlines are unchanged.

A separate CPU-only timer builder reuses the qualified native objects and
read-only Image/index payload, enabling only the existing high-resolution
timer configuration. Its kernel output has a separate lifetime and cannot
replace the queued baseline guest's image. The timer-only measurement is
pending, not a performance result.

The unchanged native 2048/16 C4 row passes 64 actual output IDs and retires
all four measurement Requests. Output rate is 0.03812 tok/s, 99.49% below
Linux 7.404; HTTP input rate is 4.879 tok/s, TTFT P50/max
1046.770/1675.849 s. The cohort takes 1678.888 s because Requests are
serialized. Mean request time is 419.683 s, doorbell wait 317.296 s, CPU
dispatch 77.152 s, PLE gather 17.826 s, and disk traffic 18.892800 MB.
Intervals overlap; GPU-active time and outside-GPU fraction remain unmeasured
on ModelOS. The same high-resolution-timer correction is queued at 128/128 C1
with an independent build root and unchanged production compute/placement.
All three first HTTP rows are now measured; production prefill/batching/MTP
and reader/CPU parity still require implementation and measurement.

Timer diagnostic, unchanged IQ3_S/IQ4_NL compute/placement: 32768 MiB,
128/128 C1, four unpinned legacy vCPUs, two pinned expert workers, serialized
T1, no MTP or prefix reuse, production HTTP/tokenizer on the host gateway and
the common SGLang client. Both observations below follow the host udev-loop
removal. Each first passes 32/32 exact IDs on repeated 64/16 Requests, then
checks all 128 actual output IDs in the measurement Request.

| Legacy diagnostic | Output tok/s | TTFT s | Request s | Host doorbell wait s | CPU dispatch s | PLE gather s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| High-resolution timers off, 250-Hz tick | 2.449 | 26.367 | 52.268 | 39.893 | 8.949 | 2.439 |
| High-resolution timers on | 15.544 | 3.469 | 8.235 | 1.535 | 5.614 | 0.926 |
| Shared offload launcher, 20 vCPUs/18 whole-expert workers, timers on | 15.980 | 3.988 | 8.010 | 1.437 | 4.903 | 1.505 |
| Same shared offload setup, production row-phase workers | 23.700 | 2.444 | 5.401 | 2.005 | 2.067 | 1.159 |
| Same shared offload setup, production T8 prefill/commit + T1 decode | 33.715 | 0.846 | 3.797 | 1.358 | 1.497 | 0.817 |

The timer-only diagnostic improves 6.35x in this single pair. This is a
configuration correction available on Linux, not an OS gain or a production
comparison under plan v2. The intervals overlap; GPU-active time remains
unmeasured. The earlier 122.739 tok/s packaged-Strata row is also diagnostic
history under a different CPU setup, not a frozen-setup comparison.

The native build now admits twenty CPUs, reserves CPU 0 for the coordinator
and the last online CPU for transport/doorbells, and binds the other online
CPUs as expert workers (1..18 in the frozen offload guest). Existing production
math and epoch/claim code are unchanged. Whole-expert tasks still limit
parallelism; production row-phase scheduling remains to migrate. The native
controller can use the shared evaluation launcher directly for its frozen
offload topology, tap/vhost path and client affinity. A twenty-vCPU diagnostic
is queued after its CPU-only build. It remains ineligible for final tables
because HTTP/tokenization still run in the external gateway. Chunked prefill,
MTP, batching and in-ModelOS HTTP remain outstanding.

The shared launcher first reached QMP but its small-image capabilities timeout
expired while QEMU loaded the immutable capture payload. The native adapter
now allows up to 180 s for that pre-execution handshake, then restores the
launcher's normal timeout. Its QEMU flags, pinning and tap/vhost policy stay
in the shared launcher. Startup exceptions also preserve their original cause
in the end marker. The twenty-vCPU diagnostic is retried; no final result is
implied by this integration.

The twenty-vCPU diagnostic above uses the shared launcher's exact 0..19
pinning, tap/vhost network and host/client CPUs 20..23, with 32768 MiB.
It passes 32/32 exact qualification IDs and all 128 measurement output-ID
counts. It is not a final-table result: the HTTP/tokenizer gateway is still
outside ModelOS, with serial T1, no MTP and no prefix reuse. Its topology and
network differ from the preceding legacy timer pair, so their ratio is not
an isolated worker-count result or an OS advantage.

Whole-expert dispatch still left the production row parallelism behind. The
next adapter copies Strata's `phase_tasks`, `run_split_multi_native`, native
row partition and scratch layout. Kernel threads replace only publication
and phase fences. The Image's supported IQ G/U and IQ4_NL/Q2_0 down entries
call existing production row kernels; no new arithmetic is implemented.
The phase order remains gate/up rows, hidden quantization, then down rows.
Q2_0 G/U and rotated formats remain outside this Image's admission contract.
At eighteen workers the original default rule produces 54 tasks per phase.

A CPU component milestone compares those production row phases against the
same whole-expert math calls on the captured layer-47 input, one token and
two RAM experts: final contribution bytes agree exactly, and plan fields
agree with the source capture. This serial Linux component check is a
correctness oracle, not a new performance baseline. The full native HTTP
row-phase gate and 128/128 C1 diagnostic are queued on the shared launcher.
Production chunked prefill, MTP, batching and in-ModelOS HTTP remain next.

The production row-phase native HTTP diagnostic passes 32/32 exact IDs on
its qualification Requests and all 128 actual measurement output IDs. At
128/128 C1 it reaches 23.700 output tok/s with TTFT 2.444 s, versus 15.980
with whole-expert jobs in the preceding shared-launcher diagnostic. Both use
20 pinned vCPUs/18 expert workers, 32768 MiB, IQ3_S/IQ4_NL, serial T1, no MTP
and the external production HTTP/tokenizer gateway. CPU dispatch falls from
4.903 to 2.067 s in these single observations. This is production scheduling
parity work, not an OS advantage or final-table comparison.

Chunked prefill needs the engine's independent commit graph after its T8
verify graph; recording the verify graph alone does not advance recurrent
state correctly. The capture observer now admits a T8 verify/commit
transaction followed by a T1 self-commit template in one recording, with an
initialized checkpoint and typed host commit parameters. It synchronizes only
the selected observer transaction before its snapshot; ordinary production
execution remains unchanged. The source capture is queued through the shared
offload launcher. No native chunked-prefill result is claimed yet.

Image compilation can retain multiple template pairs, select the decode pair
for the existing native path, and keep the corresponding history/plan
bindings separate. A transient VFIO-busy setup releases its launcher before
a bounded retry; rejected setup diagnostics remain small and outside Git.

The native T8 prefill transaction now reuses both captured production graphs:
verify, then the separate recurrent-state commit. Templates share the same
Verifier buffers and one live FIFO; driver-journal copies exclude the union
of both graphs' GPU completion words. The Instance stages tokens, positions
and commit fields with the engine's original host loops, runs its production
CPU row phases and gathers only cold PLE rows from local virtio-blk. No
activation, route or expert result is restored after submission. The final
eight prompt tokens keep the source worker's T1 path.

The single 128/128 C1 diagnostic above passes repeated 64/16 qualification
Requests (32/32 exact source IDs) and completes all 128 measurement output
IDs. It reads 2,404,864 guest disk bytes, all PLE, with zero expert reads.
The reported gather rate is 2.942 MB/s including row I/O, hashing and IQ4_NL
decoding; it is not physical NVMe bandwidth. Production HTTP/SSE, tokenizer
and the common SGLang client still run through the external host gateway.
The shared offload launcher fixes 20 pinned vCPUs, 18 expert workers and
32768 MiB; IQ3_S/IQ4_NL, high-resolution timers, frozen placement and MTP off
apply. Overlapping CPU/wait/PLE intervals cannot give a GPU-active fraction.
This remains a diagnostic excluded from final tables, with MTP, batching,
prefix reuse and in-ModelOS HTTP outstanding.

The remaining chunk8 shapes below use that same shared offload guest and
external production HTTP/SSE/tokenizer gateway: 32768 MiB, 20 pinned vCPUs,
18 production row-phase workers, IQ3_S/IQ4_NL, T8 prefill/T1 decode, frozen
resident experts and MTP off. Four HTTP clients still retire serially; no
batching gain is implied. Each guest first passes 32/32 exact qualification
IDs on repeated 64/16 requests; measurement streams pass actual output-ID
counts (512 and 64 respectively), not a separate full-reference gate.
These are single diagnostics excluded from plan-v2 final tables.

| Chunk8 diagnostic shape | Output tok/s | Input tok/s over complete cohort | TTFT P50 s | TTFT max s | Disk MB/request |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128/128 C4 | 33.562 | 33.562 | 6.685 | 12.325 | 2.404 |
| 2048/16 C4 | 0.859 | 109.916 | 46.697 | 74.199 | 18.893 |

Disk bytes are guest virtio reads of cold PLE rows, with zero expert reads.
Gather rates are 3.029 and 5.785 decimal MB/s including row I/O, hashing and
IQ4_NL decoding, not physical NVMe throughput. For the long shape the mean
per-request CPU dispatch, host wait and PLE intervals are 10.370, 4.707 and
3.266 s respectively; they overlap, and GPU-active time remains unmeasured.

MTP migration now copies the pinned production host staging and exact-match
acceptance loops into a freestanding object; this object compiles without
process/TLS constructors or unresolved runtime dependencies. A bounded source
observer names MTP prompt-KV and draft-chain transactions, their mapped
buffers and graph identities, alongside a speculative verify/commit pair.
It uses the engine's existing synchronized mapped-input prefill option only
for capture. The production arithmetic and draft/accept decisions remain
unchanged. The annotated engine and segmented recorder build successfully;
transaction capture is queued through the shared offload launcher. Native
MTP replay and its request token gate are still pending.

MTP admission now keeps one transaction per actually executed row count, so
prompt-tail T1 KV and post-acceptance draft graphs are not confused with the
T8 prompt pass or first draft. Image readers may admit a global plan containing
later graph allocations, but reject any read of a backing absent at the
transaction's own checkpoint. Completion discovery follows inline descriptors
and publication-time journal spans without scanning or shadowing host banks.

| MTP migration gate and boundary | Result |
| --- | --- |
| Annotated Strata IQ3_S/IQ4_NL, 32768 MiB, shared 20-vCPU offload guest, 64/16 C1 warmup plus request, token-ID pipe without TCP | 32 output IDs completed, zero expert file reads; source capture only |
| First T1 draft transaction, same source recording; command/QMD metadata admission without native execution | 280 QMD instances, five independently observed GPU completion contracts |
| Full native MTP HTTP request and exact-source gate | Pending |

The graph-external prefill residual copy uses temporary libcuda descriptors
that the current pre/post transaction cannot recover. The migration capture
path now records the engine's existing `copy_from_mapped` kernel in its prefill
graph, as the production draft-round graph already does. It rejects a residual
source differing from the admitted verifier alias and skips only the redundant
external copy under the explicit MTP capture target. Production arithmetic
and the packaged baseline stay unchanged; the annotated engine builds. The
expanded capture is queued, with no native MTP performance claim.

Offload parity stops under plan v3 until M5. The last source capture, with the
existing production residual-copy kernel inside the MTP prefill graph, passed
its metadata gate. It uses the shared offload launcher, 32768 MiB, 20 vCPUs,
IQ3_S/IQ4_NL and resident experts. This is a diagnostic, not native MTP serving.

| Last source diagnostic boundary | Result |
| --- | --- |
| Strata token-ID pipe, no TCP, 64/16 C1 warmup plus 64/16 C1 request | 32 actual output IDs completed; zero expert file reads |
| Full ModelOS MTP request gate / performance | Not run; parity paused for M5 |


M5 starts with a fresh current-path control and a native disk-Step component
gate. Both are diagnostics excluded from final tables; no M5 performance pair
is available yet.

| M5 diagnostic and boundary | Result |
| --- | --- |
| Existing native Strata IQ3_S/IQ4_NL, shared offload guest (20 vCPU, 32768 MiB, RTX 5090), 128/128 C1, external production HTTP/SSE/tokenizer gateway over TCP, T8 prefill/T1 decode, MTP off | 32.279 output tok/s; TTFT 0.866 s; 2.405 MB PLE reads/request, zero expert reads |
| Same control, repeated 64/16 qualification then measurement | 32/32 exact qualification IDs; all 128 measurement IDs completed, no separate full-128 reference gate |
| Disk activation Step, shared CPU-only role guest (4 vCPU, 2048 MiB), existing production HTTP/tokenizer over COM2, no TCP/GPU/model computation or precision; two fixture requests | Image payload CRC passed; 256/256 exact fixture output IDs, exact input IDs and final text |

The activation component uses nonblocking virtio post/poll and retains DMA
ownership until the whole Step fences. `Instance` now has retained/restoring
states, but retained memory stays reserved: true eviction and the per-token
GPU/CPU/disk Step path remain pending. The component conformance report was
run against its actual linked image; raw reports stay outside Git. No fixture
time is presented as model TTFT, tok/s or storage bandwidth.


| M5 disk-to-CPU component diagnostic and boundary | Result |
| --- | --- |
| Shared CPU-only role guest, 4 vCPU / 2048 MiB, no GPU or TCP; real Strata IQ4_NL PLE decoder on fixed AP, one token's cold rows, disk -> CPU Ops in one Step | 16 rows / 10,240 decoded bytes exact against the source engine's captured PLE bytes |
| Same guest, production HTTP/tokenizer over COM2, three sequential checked-fixture requests, no model computation or precision | 384/384 exact fixture output IDs; exact input IDs and final text |

The worker uses its descriptor ring with the FPU left on; no kthread or per-Op
FPU section is used. The current M4 role-change/object-move, idle and NMI gates
also pass, and conformance was reported for the actual linked image. These
functional component gates provide no model tok/s, TTFT or NVMe bandwidth.
Per-token GPU/expert Steps and full model request qualification remain pending.


Quote 101 replaces Image-owned graphs and fixed placement with per-round owner
construction. The Step API now supports open/append/seal after data-dependent
routing and typed model-object Move Ops from `memory.rs`. Native activation
uses the polled byte-range transport, including unaligned object tails, and
commits placement only after its complete Step fence.

| Runtime-Step / expert component diagnostic boundary | Result |
| --- | --- |
| CPU unit contracts, no GPU/TCP/model precision or token gate | 27/27, including routing-dependent graph extension and fenced object moves |
| Shared CPU-only role guest, 4 vCPU / 2048 MiB, no GPU/TCP; captured layer-47 routing, two RAM experts (IQ4_XS gate/up, IQ4_NL down), production coordinator and row kernels through two worker rings and child Steps | 102,400/102,400 CPU-contribution bytes exact against the identical production objects on Linux; GPU expert rows are zero CPU contributions |
| Same guest after object Move activation, production HTTP/tokenizer over COM2, three sequential checked-fixture requests, no model computation or precision | 384/384 exact fixture output IDs; input IDs and final text exact |

The first expert fixture was rejected before DMA because its payload overlapped
kernel BSS; relocating initial segments resolved that diagnostic build error.
These gates do not establish a full-model token gate, throughput or TTFT.
Actual linked-image conformance was reported outside Git. The per-token GPU
integration, unified serving-memory ownership, load-driven placement and core
role changes, and the 128/128 C1 performance pair remain pending.


| Load-dependent CPU roles / runtime Move diagnostic boundary | Result |
| --- | --- |
| Shared CPU-only role guest, 4 vCPU / 2048 MiB, no GPU or TCP; same captured layer-47 IQ4_XS/IQ4_NL expert inputs, production row phases and descriptor rings | 1,280 routed rows use one worker; 5,120 rows use two, with real CPU/idle mailbox fences; 102,400/102,400 output bytes exact against the same production Linux objects |
| Same guest, three sequential checked HTTP/tokenizer fixture requests over COM2, no full model computation or precision | 384/384 exact output IDs; input IDs and final text exact |
| Each request boundary, runtime Tensor object from the existing M4 ObjectMemory, CPU Move Step and original verify/commit/free | Three 137-byte moves, on physical cores 1/2/3; source/destination retained through the fence and allocation budget restored |

The runtime Move path now uses the original M4 table's pending plan; an overlay
only exposes its pointer to the core. Role selection uses the current phase's
routed rows, and workers park after the acknowledged role change. Linked-image
conformance, idle and NMI diagnostics pass. These component gates still provide
no full-model token gate, throughput, TTFT or GPU offload claim. Integrating the
per-token GPU program and complete serving Instance remains M5 work.


The reusable `strata-dispatch-role` Instance binding replaces the fixture's
private dispatcher glue. Its allocator/clock/role callbacks have no Linux task,
wait queue or FPU-section dependency; optional production GPU-plan callbacks
remain available to the per-token port. The same component milestone passes
through this binding, with conformance reported for the linked native image.

| Production role-runtime diagnostic boundary | Result |
| --- | --- |
| Shared 4-vCPU / 2048-MiB CPU-only guest, no GPU/TCP; layer-47 IQ4_XS/IQ4_NL production dispatcher and expert math, owner-selected one/two worker roles | 102,400/102,400 CPU-output bytes exact against the same production Linux objects |
| Same guest, COM2 HTTP/tokenizer, three sequential checked-fixture requests, no full model computation or precision | 384/384 exact fixture output IDs; three shared-ObjectMemory Tensor moves fenced, verified and freed |

This completes the reusable CPU-dispatch binding's component gate, not M5:
the full GPU token path, complete serving Instance integration and 128/128 C1
performance pair are still unmeasured.
