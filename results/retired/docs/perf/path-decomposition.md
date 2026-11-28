# Whole-path performance account (operator quotes 46/47)

This extends the earlier GPU-window analysis to the whole request. The current
task specifies the six layers and the attribution rule: an OS gain must exceed
what tuned Linux can reproduce with the same kernels and engine. the coordinator decides
the technical direction. This report changes no design/operator text.

All measurements here use **g485 / modelos-vfio / one RTX 5090 / driver
615.78.08, 2026-11-01–02 UTC**. The ordinary Linux guest has four vCPUs and
24 GiB RAM; the native TCP guest has four vCPUs and eight GiB. Clocks are
unlocked and the host is shared. Every GPU guest holds
`flock /workspaces/gpu.lock` through teardown and PCI checks, releasing it
between guests. No host driver binding, reset or recovery is performed.

The [generated whole-path matrix](results/path-matrix.md) links each actual run
to its versions, source/image hashes, command, shape, batch and date. Original
records are preserved. The [three metric fixes](metric-corrections.md) are in
place: submission TTFT, explicit goodput window and clipped trace intervals.
Failed cleanup, unsupported shapes and unobservable intervals remain distinct
from successful numeric acceptance.

Coverage status: the Linux shape/offload matrices and native supported-cell
measurements are real; the six-layer account is **partial causal attribution**.
It measures device intervals/copies, launch APIs, engine queue histograms,
client protocol CPU, native queue/send/allocation counters and fault counts.
It does not yet separate all Linux on-CPU scheduling, server TCP/protocol,
allocation and fault-service time into exclusive critical-path shares.
Unattributed wall and unavailable counters stay explicit. No OS-only 1.3x
result follows from this report.

## Layers, tools and limits

The timing boundary starts at an actual client request invocation, before
serialization and TCP submission, and ends after the final response is read.
Input IDs are already tokenized. The Linux APIs retain their normal server
detokenization; the native protocol returns token IDs to the external client.
These are explicitly different request transports: guest loopback HTTP for
Linux versus host loopback, QEMU user networking, virtio-net and kernel TCP for
ModelOS. Their ratio cannot isolate an OS effect.

1. **Kernel work, GPU compiler/library layer.** Kineto CUDA activities and
   Nsight Systems supply device intervals and symbols. Kernel interval union
   gives activity, not SM occupancy or ALU-bound time. In particular a kernel
   reading offloaded host weights can spend most of its time waiting on PCIe.
   Native GPU globaltimer words already present in the persistent cubin give
   every step's productive body start/end; idle queue polling is excluded.
2. **Memory movement, engine/driver/interconnect layers.** CUPTI memcpy events
   supply payload bytes, direction and duration; memset is reported separately.
   Warm HtoD/D2H/D2D, one-time weight loading, KV-store kernels and remote
   host-memory reads are different operations. NVML PCIe RX/TX observations
   include device traffic that does not appear as a memcpy event. The 5090 is
   a discrete-memory device; these results do not establish GB10 copy savings.
3. **Launch/submission, framework and driver layers.** The CUDA launch API
   interval union is host occupancy, overlapping GPU execution. Native counters
   bracket queue publication and completion separately. A resident launch has
   no per-token hardware launch, while queue visibility and completion still
   cost time. Those CPU/GPU clocks have different epochs and slight rate skew.
4. **Scheduling/batching, engine/runtime layer.** Native counters measure time
   a ready Request waits to be claimed. That includes contention for GPU work;
   it is not all removable scheduler computation. Linux profiles expose
   scheduler/batch scopes, kernel batch shapes and launch counts. Enclosing
   annotation durations include waiting and are recorded as coverage, not an
   exclusive causal share. aux=1 versus aux=4 is a Linux tuning control.
5. **Request path, external client/framework/network layers.** Client endpoints
   include HTTP/binary encoding, TCP, protocol handling and stream delivery.
   Later runs retain aiohttp connection/header/body milestones, client JSON
   encode/parse CPU time and guest kernel TCP counters. Native counters measure
   token-frame `kernel_sendmsg` duration. None of those measures the omitted
   tokenizer or a public gateway. Blocking socket time includes waiting for
   compute and must not all be charged to networking.
6. **Allocation/page faults, allocator and OS layers.** Linux records sampled
   server-tree `/proc/PID/stat` minor/major faults, context switches, guest
   `/proc/vmstat`, locked/pinned status and visible allocator calls/events.
   Fault counts are not page-fault service durations. Native counters time
   descriptor `kzalloc`; its GPU arenas are preallocated before serving.
   The kernel-only service has no user `mm`; that does not eliminate kernel
   allocation or prove an advantage over warm Linux with no major faults.

CPU, API, GPU, memory and waiting intervals overlap. The honest wall partition
is measured GPU-active versus remaining wall time; the remaining part is not
silently assigned to the OS, TCP or scheduling. The raw layer tables expose
coverage and unknowns. Full exclusive attribution would require correlated
on-CPU/network/allocator probes through all server processes, including their
critical dependencies. A broad Python scope is not that measurement.

Nsight's UM counter setup returns `CUPTI_ERROR_INVALID_PARAMETER` on this
5090 stack. UM fault/copy counters are unavailable, not measured zero.
The GPU-owning processes in both earlier vLLM Nsight captures warn that not
all CUDA events were collected; their apparent gaps and fusion ceilings are
unqualified. Their original data remain visible with an incomplete-capture
label. SGLang and llama.cpp captures have no incomplete-CUDA warning in the
GPU-owning process; NVTX/OSRT diagnostics still limit interpretation. The
host importer and analyzer retain these diagnostics in JSON. A flush-before-
termination capture is the targeted vLLM follow-up, rather than treating a
successful profiler process as complete trace evidence.

That follow-up `20261102T013240Z-vllm-path-nsys` completed all ten cohorts,
and `/stop_profile` returned 200 before the live worker was terminated.
The GPU-owning process **still emits the completeness warning**. Its
observed event intervals remain diagnostic, with idle/fusion ratios
unqualified in the tables; no additional blind retry is treated as progress.
The independent Prometheus counters are usable: at 64/1 B1 mean queue is
**0.020180 ms**, engine E2E **7.153034 ms**, client **8.276862 ms**;
at 2048/32 B16 they are **40.217087/359.618917/362.323809 ms**.
All histogram count deltas match the offered cohort. Primary vLLM device
attribution therefore remains the separate Kineto cohorts, with their
documented profiling perturbation.

## Small-model shapes and profiler perturbation

Qwen3-0.6B remains pinned to
`c1899de289a04d12100db370d81485cdf75e47ca`. vLLM V1 0.32.0 and SGLang
0.5.23/Triton retain graphs, their native prefix caches and an 8192-token
prefill budget; context capacity is raised to 4096 for the 2048/32 cell.
The suite measures **64/1, 128/128, 512/8, 1024/16 and 2048/32**, each at
B1/B16, with three uninstrumented repeats and fresh prompts. Each normal
repeat contains at least 16 requests; dedicated traffic controls use one
synchronized cohort per repeat. These finite tests are not sustainable-load
qualification or representative natural-language traffic.

The initial 64/1 B1 observations have TTFT P50 **5.161 ms (vLLM)** and
**5.608 ms (SGLang)**. Their separate memory/stack-enabled Kineto cohorts
take **23.593/18.553 ms**, with only about **1.51/1.64 ms** of GPU activity.
That explicitly demonstrates severe instrumentation perturbation for this
short shape; it does not establish an uninstrumented 6–9% GPU share.
Nsight Systems controls and the separate aux=1 sweep check the short-path
conclusion with different overhead. The full tables retain each measurement
instead of mixing a profiled numerator with an unprofiled denominator.

The same-shape-warmed SGLang Nsight control
`20261102T010018Z-sglang-path-nsys` measures 64/1 B1 wall **7.062677 ms**,
kernel **1.565954 ms**, copies **0.007680 ms**, launch API **0.732332 ms**,
and no observed allocator API interval. Its exclusive observed partition is
1.101549 ms before GPU, 1.565954 ms kernels, 0.007680 ms copies outside
kernels, 3.390475 ms internal activity gaps, and 0.997019 ms after GPU.
Those gaps are not independently assigned to scheduler or TCP.
The native engine histograms give mean queue **0.126512 ms** and engine E2E
**6.169202 ms**, versus client mean **6.973900 ms**. The **0.804698 ms**
cross-boundary residual includes protocol, front/back-end and clock-boundary
choices; it is not pure kernel TCP cost. At B16, mean queue is **0.667290 ms**,
engine E2E **17.643468 ms**, client **23.475072 ms**; launch API coverage is
**2.701489 ms**, overlapping execution. These means have histogram count
deltas exactly matching the cohort; they are not tail distributions.
At 2048/32 B16, the same warm trace has **369.542660 ms** kernel time in
**388.400551 ms** wall, with mean engine queue **40.015387 ms**. Per-request
queue means and the batch GPU union overlap and must not be added.

At this short B1 point, deleting the entire measured queue mean would cap
the client-mean gain at `6.973900/(6.973900-0.126512) = 1.0185x`.
Deleting the entire client-minus-engine residual would cap it at
`6.973900/6.169202 = 1.1304x`. Neither individually supplies 1.3x, and neither
deletion is a demonstrated optimization. At the cohort boundary, 1.3x needs
1.629849 ms saved; with kernel work fixed that requires removing about 29.65%
of the observed non-kernel window. The launch API interval cannot simply be
added to those budgets because it overlaps execution and waiting.

In contrast, initial 2048/32 B16 Kineto cohorts have about **354/365 ms** GPU
activity in **387/387 ms** client windows. This is a different mixture from
64/1 and from the earlier decode-only window. Hardware and compiler work can
dominate a prefill-heavy cohort even when a one-token request exposes host
and protocol overhead. Kernel symbols, bytes and faults determine which
explanation applies to each row; output token/s alone does not.

The earlier persistent TCP image measured first has a different GPU algorithm:
one 32-thread CTA per worker evaluates each prompt position as a complete
forward, rather than performing a parallel prefill GEMM. In the first
64/1 B1 **diagnostic** (`20261101T233337Z-native-64-1-b1`), 64 GPU body intervals
sum to **65.253995 s**; CPU queue-wait brackets sum to **65.354545 s**.
Descriptor allocation takes **538 ns**, the token send call **36,635 ns**,
and ready-queue waiting **1.434 ms**. These observations make allocation and
token-frame send-call time negligible for that specific slow functional core;
they do not measure the entire TCP path. This attempt completed numerical
traffic and RM release, but QMP cleanup failed and QEMU was killed. Its
counter data remain diagnostic until the corrected controller's fresh runs
complete cleanly; the matrix exposes cleanup status.

The corrected controller has since completed clean 64/1 and 128/128 B1/B16
guests with RM release and the original PCI state restored. At 64/1 B16 only
eight requests are admitted and eight are rejected; all three long-prompt
probes are explicitly rejected. The clean 128/128 B1 cohort takes
**382.061726 s for 128 output tokens**. These are capability/functional
measurements of the current core, not competitive serving baselines.
The clean 128/128 B16 offered cohort admits eight and rejects eight,
producing **1024 outputs in 747.251855 s**. Retained counters contain all
**2040 measured forward steps** for its eight admitted requests, plus the
separate warm golden-token steps; the native validation checks those counts,
timer ordering and orderly teardown.
Native per-step memory traffic, request-frame parsing CPU and page-fault
service durations are not instrumented. The mapped queue's control accesses
and in-kernel weight/KV traffic must remain unknown byte volumes; absence of
CUDA runtime memcpy events in a kernel-only guest does not establish zero
memory movement. Boot-time model loading is outside the serving boundary.

That retained native image has `CONFIG_HIGH_RES_TIMERS` disabled and HZ=250.
Its `usleep_range(50,100)` completion polling produces measured wait durations
near a 4-ms grid. The median CPU-wait-minus-GPU-body duration is **1.334 ms**
(range **0.102–3.885 ms**) over those 64 steps; this residual includes queue
visibility, polling and CPU/GPU clock-rate skew, not only OS execution.
It is small against the present one-second body. It could dominate a future
millisecond GPU kernel. Before attributing a gain to the OS, compare the same
fast kernels and queue with high-resolution/interrupt/busy-poll completion
choices on both Linux and ModelOS. Removing a 4-ms polling granularity that
Linux can also avoid is not an OS-only gain.

## Frozen current ModelOS graph TCP service

The L1 lane produced a newer accepted TCP image while this account was
running. The one-warp persistent results above are **historical controls**,
not the current performance headline. This lane independently froze and ran
the unchanged accepted image **e8b440575e2e5a64568f5fc19493a7b940df19e365a64fc4fc3079876e411113**:
Linux **f152463669f2e3d20b6bdb814b33e6f65784d218** plus accepted source patch
**c11a8ad94598d85268e40a2872de4deec481514b96b3d230895758ac389b7603**,
NVIDIA **3751c47901dccc668830e38f8970c06788a4e314**. Exact metadata,
configuration, generated headers and source patch are in
[native-current-inputs](results/native-current-inputs/source.json). No L1
lane source/build was changed. Each cell has its own locked guest and clean
RM/QMP teardown, four vCPUs, 8 GiB, the same 5090/driver, 2026-11-02 UTC.

This image uses finite graph GPU submissions with a serialized native
executor. Existing `L1_TCP_ACCOUNT` counters provide GPU globaltimer body,
kernel-ktime submission, executor-mutex waiting, scheduler-ready waiting,
token send, descriptor allocation, compute/prefill/decode durations. Accounts
are dumped at drain. `native-analyze.py` checks graph-step counts
`ceil(input/16) + output - 1`, canaries, output lengths and per-request phase
arithmetic. It leaves completion/loop and request-boundary residuals explicit.
GPU body durations may be summed across requests because `service_lock`
serializes the executor; per-request queue durations overlap other requests.

In independent **128/128 B1**, cohort wall is **722.331 ms**, GPU body
**700.969 ms** (97.043%). Per-request CPU submission is **0.060689 ms**,
ready waiting **0.637035 ms**, token-send calls **3.185821 ms**, allocation
**0.207 us**, and completion/loop remainder **14.958648 ms**. The client
request interval is **720.161 ms**; thread-pool cohort setup is separate.
Deleting all non-GPU cohort time has only a **1.03048x** ceiling. With that
time fixed, 1.3x needs **23.78% less GPU work**, not an OS-path shortcut.
The retained launch manifest contains a model node, a resident alternative
and a boot upload node; this serving path submits the single `qwen_parallel`
model node per tile/decode step. Merely merging host launches therefore
cannot remove that GPU-body budget. Improving the already fused model body,
its math/memory work or shape-class batching is required.

For **512/8 B1**, GPU is **460.356/463.814 ms** (99.255%); for **1024/16
B1**, **1314.270/1317.876 ms** (99.726%). Their fixed-rest 1.3x targets are
**23.25%/23.14% less GPU work**. This native kernel remains GPU-bound on
these shapes even when the much faster Linux small-model server exposes
host overhead. At **128/128 B16**, eight requests complete and eight are
rejected; GPU body is **5586.352 ms** of **5609.378 ms**. Large per-request
ready/mutex waits mostly coexist with serialized GPU work and cannot all
be removed as independent scheduler CPU cost. This is request concurrency,
not a GPU batch-16 matrix kernel.

The image accepts prompts through 1024; **2048/32 is rejected**, not assigned
a zero-throughput baseline. At 64/1 B16 the short requests can finish before
later connections arrive, so the eight-domain limit does not imply exactly
eight completions. The initial cohort completes 16. Two targeted repeats
complete **16/16 and 13/16**, in **3.152535/1.379925 s**. Recorded client
connection-call P50/P99 are **1030.520/3077.990 ms** and
**1060.875/1062.435 ms**, before request payload submission. GPU body occupies
only **17.67%/32.80%** of those cohorts. The request/connection boundary is
material here. Packet traces would be needed to distinguish forwarding,
backlog and retransmission causes; these timings are not pure OS TCP cost.

Mapped control/KV traffic bytes and fault-service duration are still unknown.
Boot weight-upload bytes/time are retained separately in each decomposition,
outside the warm request boundary. Boundary residual also includes unmeasured
admission/arena handling and the service's accounting-lock wait before
`OUT_DONE`; it must not all be attributed to TCP. One cohort per primary cell
and two connection repeats do not establish stable P99 distributions. The
accepted image and rope overlay are retained outside Git for reproduction.
For example, its first 64/1 B1 guest records **1,193,283,584 boot weight bytes**
through a **4,194,304-byte staging buffer / 285 submissions**, with GPU upload
body **25.110176 ms** and CPU submission **0.161664 ms**. These are components
of cold initialization, not the full upload wall or a warm-serving copy cost.

## CPU-offload scene

Qwen3-8B is pinned to
`b968826d9c46dd6066d109eabc6255188de91218`. The BF16 checkpoint and a BF16 GGUF
conversion are kept outside Git and the shared PVC, under
`/tmp/modelos-perf/models`. This is the task's permitted **8B partial-offload
alternative**, not evidence that this model cannot fit in 32 GiB or that a
30B capacity-spill scene has been qualified. The exact downloaded and converted
file sizes/hashes are retained with the preparation receipt.

The host reported about 60 GiB total RAM and 54 GiB available at preflight;
guests remain 24 GiB. The physical endpoint reported **32.0 GT/s, x16
(PCIe 5.0 x16)**. Each run retains driver-reported active/max link information,
guest memory, `RLIMIT_MEMLOCK` and process pin/lock observations. The inherited
memlock limit is 8 MiB; it is not a measurement of CUDA's total usable pinned
allocation allowance. Successful engine pin allocations and observed status
must be distinguished from that limit.

vLLM/SGLang controls request 4 GiB CPU weight offload; zero-offload 8B controls
separate placement cost on Linux. llama.cpp **b12032**, CUDA 12.8 release,
uses BF16 GGUF and 24 GPU layers, with other layer weights kept on CPU.
It is a different engine/placement strategy and a reference, not the same
GPU weight-streaming algorithm. All temporary endpoints are guest loopback
only and are stopped with their guest.

The downloaded 8B configuration has **36 decoder layers**. This placement
does not guarantee that every operation in the other layers executes on CPU.
The pinned llama.cpp CUDA backend can route sufficiently large operations to
GPU and stage their operands. Its observed HtoD traffic therefore cannot be
approximated by activation bytes alone.

The installed [vLLM 0.32.0 UVA offloader](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/offloader/uva.py)
pins CPU weights and creates accelerator views. GPU kernels read host weights
directly; small memcpy totals do **not** imply absent PCIe traffic. SGLang's
installed CPU-offload path constructs device tensors on demand using
nonblocking copies. These implementation facts explain what to measure;
they are not substitute throughput measurements. The sampled PCIe controls
and retained traces distinguish both paths from llama.cpp's CPU-layer work.

[NVML documents](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
PCIe throughput as KB/s over 20-ms windows. The harness samples every 50 ms
and reports trapezoidal integrals in **reported KB per output token**. This is
an approximate traffic measurement, with missed bursts and boundary error;
it is not an exact cumulative byte counter. CUPTI payload bytes remain exact
for the recorded explicit copies, and neither measurement includes PCIe
protocol overhead as application payload.

For 128/32, the normal BF16 partial-offload observations are about
**9.76/62.44 token/s (vLLM B1/B16)**, **11.03/162.04 (SGLang B1/B16)** and
**7.40/45.93 (llama.cpp B1/B16)**. These are throughput observations with each
engine's declared path, not a causal comparison of copy strategies. All
three differ in CPU/GPU work placement. The initial 0.6B latency SLO remains
in the raw metrics for reference; it is not an accepted offload-model SLO.
Later traffic controls repeat selected points and retain sampler uncertainty.

At B1, SGLang explicitly transfers **4,295,153,698 HtoD bytes/output token**
in its separate 128/32 cohort. Copy activity takes **2590.433 ms**, GPU kernels
**313.008 ms**, in a **2916.640-ms** client window. vLLM's corresponding
kernel elapsed time is **3251.762 ms** in **3262.585 ms**, while its recorded
explicit HtoD payload is only **525.5 bytes/output token**. The separate vLLM
traffic control observes **5,476,947 reported PCIe RX KB/output token**.
Thus the high kernel percentage in UVA includes remote-memory access cost;
it is not proof that ALU work dominates. Conversely, staging explicit copies
can reduce remote operand re-reads and make the resulting GPU math faster.
This cross-engine evidence does not attribute their entire difference to one
mechanism.

Using the same B1 trace boundary, HtoD payload over the copy interval is
approximately `4.295154 GB * 32 / 2.590433 s = 53.06 GB/s`. The measured
32-GT/s x16 link's encoding-only upper bound is
`32e9 * 16 * (128/130) / 8 = 63.015 GB/s`, before PCIe packet overhead.
At unchanged bytes, its ideal transfer floor is about **2.181 s**. Keeping
the approximately 0.326 s non-copy remainder fixed therefore gives only
about **1.16x** from bandwidth improvement alone. This is an optimistic
hardware bound, not a measured optimized run: overlapping transfers and
math, changing batching or reducing bytes changes that equation. It explains
why faster copies alone are a weak 1.3x candidate even when copies dominate.

The same Linux engines also ran 8B zero-offload controls: about
**96.02/1030.57 token/s (vLLM B1/B16)** and **100.39/1036.46 (SGLang B1/B16)**.
This confirms the large placement cost for a model that fits on this GPU.
It is a Linux-reproducible control, not an OS advantage or a large-model
capacity result. Group-prefetch controls use the engines' own implementation
and a separately declared layer grouping; their host-weight amount must be
compared rather than assumed identical to a GiB-based offload limit.

The completed Linux vLLM grouped-prefetch control (the engine's
[documented offload configuration](https://docs.vllm.ai/en/stable/api/vllm/config/offload/))
`20261102T011047Z-vllm-offload-traffic-prefetch` reaches **10.656/156.522
token/s at 128/32 B1/B16**, versus the UVA traffic control's **9.718/61.650**.
The B16 ratio is **2.539x**, reproducible through an existing Linux engine
option. It is not an OS gain or an equal-byte causal estimate: its log reports
12 offloaded modules, **4.6307 decimal GB** host weights and a **0.3859 GB**
static device buffer (group size 3, one layer/group, prefetch distance 1).
The retained runtime source divides byte counters by `1e9`; these are not GiB.
Observed B1 HtoD bytes are **148,182,876,592 per 32-output cohort**
(4,630,714,893.5/output), matching that larger host-weight set. The profiled
cohort contains **329.980 ms** kernels and **2771.608 ms** copies in
**3007.794 ms** wall, with overlap. The normal B1 guest server executes
approximately **3.750 ms user + 0.9375 ms system CPU/output**, versus a
roughly 94-ms output period. B16 amortizes the weights/CPU; its corresponding
user/system values are **0.4102/0.0586 ms/output**. These are CPU execution
costs, not request-path critical-time partitions.

The final llama.cpp CPU-accounting repeat (`20261102T014322Z-llama-offload-traffic`)
measures **7.503/46.320 token/s at B1/B16**, with guest user CPU
**484.0625/69.84375 ms per output** and system CPU **0.3125/0.15625 ms**.
The server averages **3.630/3.246 active CPU cores** out of four. Thus the
large non-GPU portion in its Nsight trace is supported by substantial user
computation, not evidence of TCP/OS CPU overhead. Physical QEMU storage
`read_bytes` deltas are **zero** during these warmed intervals; that is a
whole-QEMU counter, not a pure expert-I/O counter. PCIe RX remains about
**175290/73650 reported KB/output**. This reference splits work across CPU
and GPU differently from the weight-streaming engines.

The same group-prefetch flags on SGLang 0.5.23 fail before serving Qwen3-8B:
[`20261102T013513Z-sglang-offload-traffic-prefetch`](results/20261102T013513Z-sglang-offload-traffic-prefetch/manifest.json)
records `TypeError: 'NoneType' object is not callable` in
`get_offloader().wrap_modules -> submodule_accessor(module)`. This is an
unsupported/failed tested combination, not zero throughput. Its ordinary
4-GiB offload path remains the measured working baseline. No SGLang source
patch or assumption that a parsed option supports this model is made.

## Fusion arithmetic and attribution

For critical-path fraction `f` improved by factor `r`, the optimistic ceiling
is `1/(1-f+f/r)`. A 1.3x improvement by deleting work requires at least
**23.077%** of the original path. The generated tables calculate both
`0.23077 * client_wall / kernel_union` and deletion ceilings for observed
copy/elementwise intervals. Values above 100% make a kernel-only 1.3x
improvement impossible at that measured boundary. Trace perturbation and
overlap mean these are optimistic diagnostic bounds, not performance forecasts.

The earlier strongest 0.6B decode window is **94.732% GPU activity**. Removing
every gap still leaves an **18.80% GPU-time reduction** requirement for 1.3x;
with gaps fixed it needs **24.36%**. Deleting the listed non-matmul kernels
has only a **1.134x** window ceiling. Those numbers belong to decode's GPU
window, not to every whole request or every shape.

For prefill-heavy cells, recompute from their own GPU and elementwise intervals;
do not carry the 18.80% value across shapes. For offload, first distinguish
ALU work from PCIe stalls inside a kernel. Fusing norm/activation cannot delete
required host-weight bytes. Batching may amortize weight movement per output
token, and prefetch may overlap it, but tuned Linux already provides both
mechanisms. A UVA view alone is not an OS-only opportunity.

The measured SGLang 8B 128/32 kernel fraction is only **10.73% at B1** and
**14.84% at B16**. Even deleting all GPU kernel work has ceilings of
**1.1202x/1.1743x**, before accounting for overlap; compute-only fusion cannot
reach 1.3x there. At 512/8 B16, kernel work rises to **45.50%**: reaching 1.3x
with the rest fixed needs **50.72% less kernel time**, approximately 2.03x
faster GPU work. Deleting the named norm/activation/RoPE/KV-store kernels
has only a **1.0217x** ceiling at that point. The other offload shapes and
their distinct copy fractions remain in the generated tables.

In the lower-overhead 0.6B SGLang Nsight control, 64/1 B1 has a **19.60% GPU
kernel fraction** of its instrumented client window; even full kernel deletion
caps at about **1.244x**, and deleting the named elementwise kernels caps at
**1.0276x**. For 2048/32 B16, the kernel fraction is about **95.50%**: 1.3x
needs **24.16% less kernel time**, while named elementwise deletion caps at
**1.0576x**. These first model-warm cohorts include any first-use shape effects;
the later same-shape-warmed Nsight controls distinguish those effects.
They are instrumented bounds, not substituted uninstrumented latency shares.

The later same-shape-warmed 64/1 B1 kernel fraction is **22.172%**. Its
full-kernel-deletion ceiling is **1.28489x**, still below 1.3x; named
elementwise deletion caps at **1.02944x**. This strengthens the need to
measure request/submission work for that shape without relying on the
first-use cohort's exact percentage.

No result here establishes the OS contribution. That still needs identical
efficient kernels, precision, engine/sampling, KV and memory-placement policy,
requests, transport and resource budget on tuned Linux and ModelOS, followed
by the same serving SLO. Faster native kernels or a better offload policy can
be valuable without making that architectural claim.

## Reproduce

The next attribution measurement should correlate request IDs across API,
tokenizer/detokenizer and scheduler processes with on-CPU stack samples,
`sched_switch`/wakeup dependencies, TCP send/receive and allocator/fault
tracepoints. It must distinguish CPU execution, runnable delay and blocked
time, and validate probe overhead against the same uninstrumented shape.
GPU memory counters are separately needed for remote reads inside UVA
kernels and native weight/KV/staging traffic. Those bytes cannot be filled in
from memcpy events or process fault counts. The current native service also
needs 2048-token prompt support and competitive, numerically qualified kernels
before an equal-work whole-path OS comparison can be made. These are explicit
remaining acceptance boundaries, not hidden zero-cost layers.

Run inside modelos-vfio from the repository. Preparation is CPU/network only.
Large traces/assets go to container-local storage; retained native image/ELF
bytes are archived on the Workspace PVC outside Git. Source/header inputs,
timing patch and hashes are bounded evidence in `results/native-timing-inputs/`.

```sh
bash serve/perf/prepare.sh nsys
PERF_SUITE=path bash serve/perf/run.sh vllm sglang
PERF_SUITE=path PERF_TOOL=nsys bash serve/perf/run.sh vllm sglang
PERF_SUITE=path PERF_THREADS=1 bash serve/perf/run.sh vllm sglang
bash serve/perf/prepare-offload.sh
PERF_SUITE=offload bash serve/perf/run.sh vllm sglang llama
PERF_SUITE=offload PERF_TRAFFIC_ONLY=1 bash serve/perf/run.sh vllm sglang
PERF_SUITE=offload PERF_TRAFFIC_ONLY=1 PERF_OFFLOAD_GB=0 bash serve/perf/run.sh vllm sglang
PERF_SUITE=offload PERF_TRAFFIC_ONLY=1 PERF_PREFETCH=1 bash serve/perf/run.sh vllm
bash serve/perf/prepare-native.sh
bash serve/perf/run.sh native
python3 serve/perf/prepare-current.py
bash serve/perf/run.sh native-current
python3 serve/perf/native-analyze.py docs/perf/results/CURRENT_NATIVE_RUN
python3 serve/perf/path-analyze.py docs/perf/results/RUN
python3 serve/perf/nsys-analyze.py docs/perf/results/NSYS_RUN
python3 serve/perf/path-report.py
```

Do not wrap `run.sh` in a second GPU lock. It owns that lock per guest. Native
build directories must be fresh; existing runs/sources are not reset or deleted.
Runtime source snapshots and original hashes identify which harness revision
each guest actually executed. Token/J remains board-only where NVML energy is
available; kernel-only native power is unknown without a separate meter.
